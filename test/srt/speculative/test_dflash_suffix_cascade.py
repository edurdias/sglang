# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""GPU kernel tests for `DFlashSuffixCascade`."""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

from sglang.srt.speculative.dflash_suffix_cascade import DFlashSuffixCascade

DEVICE = torch.device("cuda")


def _make_req(slot: int, origin_ids, output_ids=()):
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        origin_input_ids=list(origin_ids),
        output_ids=list(output_ids),
    )


def test_prefill_verify_mixed_batch_and_distinct_selector_one_hot():
    """Slot `size` (last row = max_num_reqs - 1) matches a repeated suffix and
    overrides DFlash drafts plus selector (candidate_ids, q_rows) with strictly
    distinct candidate ids that scatter cleanly to a one-hot distribution;
    slot 3 misses and keeps DFlash's drafts and selector probabilities intact."""
    # Pool size = 7 -> alloc_size = 8, slots 1..7 are handed out highest-first.
    cascade = DFlashSuffixCascade(
        max_num_reqs=8,
        block_size=16,
        min_match=4,
        min_valid=4,
        max_depth=32,
        ring_len=128,
        device=DEVICE,
    )

    # Slot 7 (= max_num_reqs - 1): includes token ids 0, 1, 2 to verify
    # distinct-candidate mapping around small ids as well as large ids.
    p0 = [0, 1, 2, 3, 4, 5, 0, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] + [
        0,
        1,
        2,
        3,
    ]
    p1 = list(range(100, 130))
    input_ids = torch.tensor(p0 + p1, dtype=torch.int64, device=DEVICE)
    next_tokens = torch.tensor([4, 130], dtype=torch.int64, device=DEVICE)
    req_pool = torch.tensor([7, 3], dtype=torch.int32, device=DEVICE)
    extend_lens = torch.tensor([len(p0), len(p1)], dtype=torch.int32, device=DEVICE)
    prefix_lens = torch.tensor([0, 0], dtype=torch.int32, device=DEVICE)
    req_gen = torch.zeros(8, dtype=torch.int64)
    req_gen[7] = 1
    req_gen[3] = 1
    reqs = [_make_req(7, p0), _make_req(3, p1)]

    cascade.record_prefill(
        input_ids=input_ids,
        next_token_ids=next_tokens,
        req_pool_indices=req_pool,
        extend_lens=extend_lens,
        prefix_lens=prefix_lens,
        reqs=reqs,
        req_generation=req_gen,
        prefix_lens_cpu=[0, 0],
    )

    draft_tokens = torch.zeros((2, 16), dtype=torch.int64, device=DEVICE)
    draft_tokens[:, 0] = next_tokens
    draft_tokens[0, 1:] = torch.arange(500, 515, device=DEVICE)
    draft_tokens[1, 1:] = torch.arange(600, 615, device=DEVICE)

    cand_ids = torch.full((2, 15, 4), 777, dtype=torch.int64, device=DEVICE)
    q_rows = torch.full((2, 15, 4), 0.25, dtype=torch.float32, device=DEVICE)

    used = cascade.apply(
        req_pool_indices=req_pool,
        draft_tokens=draft_tokens,
        selector_sample=(cand_ids, q_rows),
        reqs=reqs,
        req_generation=req_gen,
    )
    assert used.cpu().tolist() == [1, 0]

    expected_cont = [5, 0, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    assert draft_tokens[0, 1:].cpu().tolist() == expected_cont
    assert cand_ids[0, :, 0].cpu().tolist() == expected_cont
    assert torch.allclose(q_rows[0, :, 0].cpu(), torch.ones(15))
    assert (q_rows[0, :, 1:].cpu() == 0.0).all()

    # Every candidate row must have strictly distinct ids and scatter cleanly.
    c0 = cand_ids[0].cpu()
    for pos in range(15):
        row_ids = c0[pos].tolist()
        assert len(set(row_ids)) == 4, f"duplicate candidate ids at pos {pos}: {row_ids}"
    dense = torch.zeros((15, 1024), dtype=torch.float32, device=DEVICE)
    dense.scatter_(-1, cand_ids[0], q_rows[0])
    for pos, tok in enumerate(expected_cont):
        assert dense[pos, tok].item() == pytest.approx(1.0)
        assert dense[pos].sum().item() == pytest.approx(1.0)

    # Slot 3 keeps DFlash's [600..615) and original selector q_rows.
    assert draft_tokens[1, 1:].cpu().tolist() == list(range(600, 615))
    assert torch.allclose(q_rows[1].cpu(), torch.full((15, 4), 0.25))

    # Target verify commits 5 tokens on slot 7 and 2 tokens on slot 3.
    accept_tokens = torch.zeros((2, 16), dtype=torch.int64, device=DEVICE)
    accept_tokens[0, :5] = torch.tensor([5, 0, 2, 10, 11], device=DEVICE)
    accept_tokens[1, :2] = torch.tensor([600, 601], device=DEVICE)
    accept_lens = torch.tensor([5, 2], dtype=torch.int32, device=DEVICE)
    cascade.record_verify(
        accept_tokens=accept_tokens,
        accept_lens=accept_lens,
        req_pool_indices=req_pool,
    )

    draft_tokens2 = torch.zeros((1, 16), dtype=torch.int64, device=DEVICE)
    draft_tokens2[0, 0] = 11
    draft_tokens2[0, 1:] = torch.arange(500, 515, device=DEVICE)
    used2 = cascade.apply(
        req_pool_indices=torch.tensor([7], dtype=torch.int32, device=DEVICE),
        draft_tokens=draft_tokens2,
        reqs=[reqs[0]],
        req_generation=req_gen,
    )
    assert used2.cpu().tolist() == [1]
    # Next tokens after 11 in p0 are [12..21, 0, 1, 2, 3, 4].
    assert draft_tokens2[0, 1:].cpu().tolist() == [
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        0,
        1,
        2,
        3,
        4,
    ]


def test_slot_reuse_radix_cache_hit_and_pd_decode():
    """Slot reuse with prefix_len > 0 (radix-cache hit) resets stale history
    and seeds the cached prefix tail; PD decode arrivals seed on first apply."""
    cascade = DFlashSuffixCascade(
        max_num_reqs=4,
        block_size=12,
        min_match=4,
        min_valid=4,
        max_depth=16,
        ring_len=64,
        device=DEVICE,
    )
    req_gen = torch.zeros(4, dtype=torch.int64)

    # Occupant A on slot 2 with pattern [50..80).
    req_gen[2] = 1
    pa = list(range(50, 80)) + [50, 51, 52, 53]
    req_a = _make_req(2, pa)
    cascade.record_prefill(
        input_ids=torch.tensor(pa, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([54], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(pa)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([0], dtype=torch.int32, device=DEVICE),
        reqs=[req_a],
        req_generation=req_gen,
        prefix_lens_cpu=[0],
    )

    # Occupant B reuses slot 2 with a radix-cache hit (prefix_len = 80 > ring_len)
    # whose cached prefix holds pattern [10..35) in its tail; uncached extend is [10..14].
    req_gen[2] = 2
    cached_prefix = list(range(1000, 1055)) + list(range(10, 35))
    uncached = [10, 11, 12, 13]
    req_b = _make_req(2, cached_prefix + uncached)
    cascade.record_prefill(
        input_ids=torch.tensor(uncached, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([14], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(uncached)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([len(cached_prefix)], dtype=torch.int32, device=DEVICE),
        reqs=[req_b],
        req_generation=req_gen,
        prefix_lens_cpu=[len(cached_prefix)],
    )

    drafts = torch.zeros((1, 12), dtype=torch.int64, device=DEVICE)
    drafts[0, 0] = 14
    drafts[0, 1:] = torch.arange(500, 511, device=DEVICE)
    used = cascade.apply(
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        draft_tokens=drafts,
        reqs=[req_b],
        req_generation=req_gen,
    )
    assert used.cpu().tolist() == [1]
    assert drafts[0, 1:].cpu().tolist() == list(range(15, 26))

    # Occupant C arrives directly at decode (PD decode node) reusing slot 2
    # with unrelated tokens [300..320); must NOT match occupant B's history.
    req_gen[2] = 3
    req_c = _make_req(2, list(range(300, 319)), output_ids=[319])
    drafts_c = torch.zeros((1, 12), dtype=torch.int64, device=DEVICE)
    drafts_c[0, 0] = 319
    drafts_c[0, 1:] = torch.arange(600, 611, device=DEVICE)
    used_c = cascade.apply(
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        draft_tokens=drafts_c,
        reqs=[req_c],
        req_generation=req_gen,
    )
    assert used_c.cpu().tolist() == [0]
    assert drafts_c[0, 1:].cpu().tolist() == list(range(600, 611))


def test_chunked_prefill_ring_wraparound_and_partial_continuation():
    """Chunked prefill omits intermediate dummy next_token_ids, ring wraparound
    preserves matching, and a match with exact min_valid continuation tokens
    keeps DFlash's trailing drafts & selector rows intact."""
    cascade = DFlashSuffixCascade(
        max_num_reqs=4,
        block_size=12,
        min_match=4,
        min_valid=4,
        max_depth=16,
        ring_len=64,
        device=DEVICE,
    )
    # Chunk 1 (non-final): 40 unique tokens (prefix_len=0, append_next=0)
    c1 = list(range(1000, 1040))
    cascade.record_prefill(
        input_ids=torch.tensor(c1, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([99999], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(c1)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([0], dtype=torch.int32, device=DEVICE),
        append_next_mask=torch.tensor([0], dtype=torch.int8, device=DEVICE),
    )
    assert cascade.ring_len_buf[1].item() == 40

    # Chunk 2 (final): [1,2,3,4,5, 6,7,8,9] then anchor [1,2,3,4] + bonus=5.
    # Continuation after matching [1,2,3,4,5] has exactly 4 tokens before the
    # anchor repeats: [6,7,8,9, 1,2,3,4,5] -> wait, here total_len - best_pos = 9;
    # test exact min_valid=4 boundary separately below.
    c2 = [1, 2, 3, 4, 5, 6, 7, 8, 9] + [1, 2, 3, 4]
    cascade.record_prefill(
        input_ids=torch.tensor(c2, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([5], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(c2)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([40], dtype=torch.int32, device=DEVICE),
        append_next_mask=torch.tensor([1], dtype=torch.int8, device=DEVICE),
    )
    assert cascade.ring_len_buf[1].item() == 40 + len(c2) + 1

    # Exact min_valid=4 boundary on slot 2: [1,2,3,4, 1,2,3] + bonus=4 ->
    # total_len = 8, best_pos = 4, avail_cont = 4 == min_valid (< GAMMA=11).
    p_min = [1, 2, 3, 4, 1, 2, 3]
    cascade.record_prefill(
        input_ids=torch.tensor(p_min, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([4], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(p_min)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([0], dtype=torch.int32, device=DEVICE),
    )

    drafts = torch.zeros((1, 12), dtype=torch.int64, device=DEVICE)
    drafts[0, 0] = 4
    drafts[0, 1:] = torch.arange(500, 511, device=DEVICE)
    cand_ids = torch.full((1, 11, 4), 777, dtype=torch.int64, device=DEVICE)
    q_rows = torch.full((1, 11, 4), 0.25, dtype=torch.float32, device=DEVICE)

    used = cascade.apply(
        req_pool_indices=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        draft_tokens=drafts,
        selector_sample=(cand_ids, q_rows),
    )
    assert used.cpu().tolist() == [1]
    # First 4 slots overwritten by suffix continuation [1,2,3,4]; trailing 7
    # slots preserve DFlash's [504..511) and original selector q_rows.
    assert drafts[0, 1:5].cpu().tolist() == [1, 2, 3, 4]
    assert drafts[0, 5:].cpu().tolist() == list(range(504, 511))
    assert torch.allclose(q_rows[0, :4, 0].cpu(), torch.ones(4))
    assert torch.allclose(q_rows[0, 4:].cpu(), torch.full((7, 4), 0.25))
