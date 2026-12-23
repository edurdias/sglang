# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""GPU kernel tests for `DFlashSuffixCascade`."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

from sglang.srt.speculative.dflash_suffix_cascade import DFlashSuffixCascade

DEVICE = torch.device("cuda")


def test_prefill_verify_mixed_batch_and_selector_one_hot():
    """Slot 0 matches a repeated code-edit suffix and overrides DFlash drafts
    plus selector (candidate_ids, q_rows) with an exact one-hot distribution;
    slot 1 misses and keeps DFlash's drafts and selector probabilities intact."""
    cascade = DFlashSuffixCascade(
        max_num_reqs=8,
        block_size=16,
        draft_block_size=16,
        min_match=4,
        min_valid=4,
        max_depth=32,
        ring_len=128,
        device=DEVICE,
    )

    # Slot 0: pattern [10..40) followed by anchor [10..15] + bonus=15
    p0 = list(range(10, 40)) + list(range(10, 15))
    # Slot 1: unique tokens [100..130) + bonus=130
    p1 = list(range(100, 130))
    input_ids = torch.tensor(p0 + p1, dtype=torch.int64, device=DEVICE)
    next_tokens = torch.tensor([15, 130], dtype=torch.int64, device=DEVICE)
    req_pool = torch.tensor([0, 3], dtype=torch.int32, device=DEVICE)
    extend_lens = torch.tensor([len(p0), len(p1)], dtype=torch.int32, device=DEVICE)
    prefix_lens = torch.tensor([0, 0], dtype=torch.int32, device=DEVICE)

    cascade.record_prefill(
        input_ids=input_ids,
        next_token_ids=next_tokens,
        req_pool_indices=req_pool,
        extend_lens=extend_lens,
        prefix_lens=prefix_lens,
    )

    # Build synthetic DFlash drafts (tokens in [500..515)) + selector_sample.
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
    )
    assert used.cpu().tolist() == [1, 0]

    # Slot 0 gets exact continuation [16..31) and exact one-hot selector q_rows.
    assert draft_tokens[0, 1:].cpu().tolist() == list(range(16, 31))
    assert cand_ids[0, :, 0].cpu().tolist() == list(range(16, 31))
    assert torch.allclose(q_rows[0, :, 0].cpu(), torch.ones(15))
    assert (q_rows[0, :, 1:].cpu() == 0.0).all()

    # Slot 1 keeps DFlash's [600..615) and original uniform selector q_rows.
    assert draft_tokens[1, 1:].cpu().tolist() == list(range(600, 615))
    assert torch.allclose(q_rows[1].cpu(), torch.full((15, 4), 0.25))

    # Simulate target verify accepting 5 tokens on slot 0 ([16,17,18,19,20])
    # and 2 tokens on slot 3 ([600, 601]).
    accept_tokens = torch.zeros((2, 16), dtype=torch.int64, device=DEVICE)
    accept_tokens[0, :5] = torch.tensor([16, 17, 18, 19, 20], device=DEVICE)
    accept_tokens[1, :2] = torch.tensor([600, 601], device=DEVICE)
    accept_lens = torch.tensor([5, 2], dtype=torch.int32, device=DEVICE)
    cascade.record_verify(
        accept_tokens=accept_tokens,
        accept_lens=accept_lens,
        req_pool_indices=req_pool,
    )

    # Next step for slot 0 continues seamlessly from 20 -> [21..36)!
    draft_tokens2 = torch.zeros((1, 16), dtype=torch.int64, device=DEVICE)
    draft_tokens2[0, 0] = 20
    draft_tokens2[0, 1:] = torch.arange(500, 515, device=DEVICE)
    used2 = cascade.apply(
        req_pool_indices=torch.tensor([0], dtype=torch.int32, device=DEVICE),
        draft_tokens=draft_tokens2,
    )
    assert used2.cpu().tolist() == [1]
    assert draft_tokens2[0, 1:].cpu().tolist() == list(range(21, 36))


def test_chunked_prefill_and_ring_wraparound():
    """Chunked prefill omits intermediate dummy next_token_ids, and ring
    wraparound beyond ring_len preserves recent suffix matching."""
    cascade = DFlashSuffixCascade(
        max_num_reqs=4,
        block_size=12,
        draft_block_size=12,
        min_match=4,
        min_valid=4,
        max_depth=16,
        ring_len=64,
        device=DEVICE,
    )
    # Chunk 1 (non-final): 40 unique filler tokens (prefix_len=0, append_next=0)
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

    # Chunk 2 (final): pushes total_len past ring_len=64 (40 + 36 + 1 = 77)
    # with repeating pattern [1..25) + anchor [1..5] + bonus=5.
    c2 = list(range(1, 25)) + [1, 2, 3, 4]
    cascade.record_prefill(
        input_ids=torch.tensor(c2, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([5], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(c2)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([40], dtype=torch.int32, device=DEVICE),
        append_next_mask=torch.tensor([1], dtype=torch.int8, device=DEVICE),
    )
    assert cascade.ring_len_buf[1].item() == 40 + len(c2) + 1

    drafts = torch.zeros((1, 12), dtype=torch.int64, device=DEVICE)
    drafts[0, 0] = 5
    drafts[0, 1:] = torch.arange(500, 511, device=DEVICE)
    used = cascade.apply(
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        draft_tokens=drafts,
    )
    assert used.cpu().tolist() == [1]
    assert drafts[0, 1:].cpu().tolist() == list(range(6, 17))


def test_wide_verify_window_with_narrow_draft_block():
    """When block_size (33) > draft_block_size (16), suffix hits fill all 32
    slots while neural fallback pads trailing slots [16..33) with bonus token."""
    cascade = DFlashSuffixCascade(
        max_num_reqs=4,
        block_size=33,
        draft_block_size=16,
        min_match=4,
        min_valid=4,
        max_depth=32,
        ring_len=128,
        device=DEVICE,
    )
    p0 = list(range(10, 60)) + list(range(10, 15))
    p1 = list(range(200, 230))
    cascade.record_prefill(
        input_ids=torch.tensor(p0 + p1, dtype=torch.int64, device=DEVICE),
        next_token_ids=torch.tensor([15, 230], dtype=torch.int64, device=DEVICE),
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        extend_lens=torch.tensor([len(p0), len(p1)], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor([0, 0], dtype=torch.int32, device=DEVICE),
    )
    drafts = torch.full((2, 33), 999, dtype=torch.int64, device=DEVICE)
    drafts[:, 0] = torch.tensor([15, 230], device=DEVICE)
    drafts[0, 1:16] = torch.arange(500, 515, device=DEVICE)
    drafts[1, 1:16] = torch.arange(600, 615, device=DEVICE)

    used = cascade.apply(
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        draft_tokens=drafts,
    )
    assert used.cpu().tolist() == [1, 0]
    assert drafts[0, 1:].cpu().tolist() == list(range(16, 48))
    assert drafts[1, 1:16].cpu().tolist() == list(range(600, 615))
    assert drafts[1, 16:].cpu().tolist() == [230] * 17
