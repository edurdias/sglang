# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Zero-host-sync GPU suffix -> DFlash cascade for `DFlashWorkerV2`.

Maintains a lightweight per-request GPU token history ring (updated on GPU
after prefill and after target verify, with zero CPU roundtrips and full
overlap-scheduler compatibility). Before each target verify step, a single
Triton kernel scans each active request's history for the longest rightmost
suffix match; requests meeting `(match_len >= min_match, num_valid >= min_valid)`
replace DFlash's draft proposals with the exact suffix continuation—including
wider windows (`block_size > draft_block_size`, e.g. 33 or 65 verify slots with
a 16-token DFlash-2 drafter).

When stochastic rejection sampling is active (`selector_sample=(candidate_ids,
q_rows)`), suffix-selected positions receive an exact one-hot proposal
distribution (`q_rows[..., 0] = 1.0`, `q_rows[..., 1:] = 0.0`,
`candidate_ids[..., 0] = suffix_tok`) so target verification remains
mathematically lossless.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _ring_append_prefill_kernel(
    input_ids_ptr,  # *int64/int32 [total_extend_tokens]
    next_token_ids_ptr,  # *int64/int32 [B]
    append_next_ptr,  # *int8 [B] (1 to append next_token_id, 0 for chunked prefill)
    req_pool_ptr,  # *int32/int64 [B]
    extend_start_ptr,  # *int32/int64 [B]
    extend_len_ptr,  # *int32/int64 [B]
    prefix_len_ptr,  # *int32/int64 [B]
    ring_ptr,  # *int32 [max_reqs, RING_LEN]
    ring_len_ptr,  # *int32 [max_reqs] (logical total tokens written)
    RING_LEN: tl.constexpr,
    RING_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(req_pool_ptr + b).to(tl.int64)
    ext_start = tl.load(extend_start_ptr + b).to(tl.int64)
    ext_len = tl.load(extend_len_ptr + b).to(tl.int64)
    pref_len = tl.load(prefix_len_ptr + b).to(tl.int64)
    append_next = tl.load(append_next_ptr + b) != 0

    # Fresh request (prefix_len == 0) resets the ring cursor; chunked prefill
    # continues from the existing logical length.
    cur_len = tl.where(pref_len == 0, 0, tl.load(ring_len_ptr + slot).to(tl.int64))
    ring_row = ring_ptr + slot * RING_LEN

    # Only the tail RING_LEN tokens of a very long prompt can stay in the ring.
    skip = tl.maximum(ext_len - RING_LEN, 0)
    copy_len = ext_len - skip
    base_pos = cur_len + skip
    for off in range(0, copy_len, BLOCK):
        j = off + tl.arange(0, BLOCK).to(tl.int64)
        mask = j < copy_len
        tok = tl.load(input_ids_ptr + ext_start + skip + j, mask=mask, other=0).to(
            tl.int32
        )
        dst_idx = (base_pos + j) & RING_MASK
        tl.store(ring_row + dst_idx, tok, mask=mask)

    after_prompt = cur_len + ext_len
    if append_next:
        next_tok = tl.load(next_token_ids_ptr + b).to(tl.int32)
        tl.store(ring_row + (after_prompt & RING_MASK), next_tok)
        tl.store(ring_len_ptr + slot, (after_prompt + 1).to(tl.int32))
    else:
        tl.store(ring_len_ptr + slot, after_prompt.to(tl.int32))


@triton.jit
def _ring_append_verify_kernel(
    accept_tokens_ptr,  # *int64/int32 [B, BLOCK_SIZE]
    accept_stride,
    accept_lens_ptr,  # *int32/int64 [B]
    req_pool_ptr,  # *int32/int64 [B]
    ring_ptr,  # *int32 [max_reqs, RING_LEN]
    ring_len_ptr,  # *int32 [max_reqs]
    RING_LEN: tl.constexpr,
    RING_MASK: tl.constexpr,
    BLOCK_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(req_pool_ptr + b).to(tl.int64)
    n_acc = tl.load(accept_lens_ptr + b).to(tl.int64)
    cur_len = tl.load(ring_len_ptr + slot).to(tl.int64)

    # Note: the first accepted token (bonus token from the prior step) is
    # already the last token in the ring; only newly committed drafts + new
    # bonus token (tokens[1..n_acc] or tokens[0..n_acc] depending on layout)
    # need appending. In DFlashWorkerV2, accept.tokens[b, :accept_lens[b]]
    # holds the newly sampled tokens for this verify step (drafts accepted
    # plus bonus token), which have NOT been written yet.
    j = tl.arange(0, BLOCK_PO2).to(tl.int64)
    mask = j < n_acc
    tok = tl.load(accept_tokens_ptr + b * accept_stride + j, mask=mask, other=0).to(
        tl.int32
    )
    dst_idx = (cur_len + j) & RING_MASK
    tl.store(ring_ptr + slot * RING_LEN + dst_idx, tok, mask=mask)
    tl.store(ring_len_ptr + slot, (cur_len + n_acc).to(tl.int32))


@triton.jit
def _suffix_cascade_dflash_kernel(
    ring_ptr,  # *int32 [max_reqs, RING_LEN]
    ring_len_ptr,  # *int32 [max_reqs]
    req_pool_ptr,  # *int32/int64 [B]
    draft_tokens_ptr,  # *int64 [B, BLOCK_SIZE] (in/out; col 0 = bonus token)
    draft_stride,
    used_suffix_ptr,  # *int8 [B] (out)
    cand_ids_ptr,  # *int64 [B, GAMMA, TOP_K] (optional, in/out)
    cand_stride_0,
    cand_stride_1,
    q_rows_ptr,  # *fp32 [B, GAMMA, TOP_K] (optional, in/out)
    q_stride_0,
    q_stride_1,
    MIN_MATCH: tl.constexpr,
    MIN_VALID: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    DEPTH_PO2: tl.constexpr,
    RING_LEN: tl.constexpr,
    RING_MASK: tl.constexpr,
    GAMMA: tl.constexpr,
    GAMMA_PO2: tl.constexpr,
    DRAFT_GAMMA: tl.constexpr,
    HAS_SELECTOR: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PO2: tl.constexpr,
):
    """Find the longest rightmost suffix match in each request's GPU ring and
    merge suffix vs DFlash draft tokens in place."""
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(req_pool_ptr + b).to(tl.int64)
    total_len = tl.load(ring_len_ptr + slot).to(tl.int64)
    ring_row = ring_ptr + slot * RING_LEN

    avail = tl.minimum(total_len, RING_LEN)
    best_len = tl.zeros((), dtype=tl.int64)
    best_pos = tl.zeros((), dtype=tl.int64)

    if avail >= MIN_MATCH + MIN_VALID:
        start_pos = total_len - avail + 1
        end_pos = total_len - MIN_VALID
        last_tok = tl.load(ring_row + ((total_len - 1) & RING_MASK))

        d_offs = tl.arange(0, DEPTH_PO2).to(tl.int64)
        tail_valid = (d_offs < MAX_DEPTH) & (d_offs < avail)
        tail_toks = tl.load(
            ring_row + ((total_len - 1 - d_offs) & RING_MASK),
            mask=tail_valid,
            other=-1,
        )

        for pos in range(start_pos, end_pos):
            cand_last = tl.load(ring_row + ((pos - 1) & RING_MASK))
            if cand_last == last_tok:
                max_m = tl.minimum(MAX_DEPTH, pos - (total_len - avail))
                c_valid = d_offs < max_m
                c_toks = tl.load(
                    ring_row + ((pos - 1 - d_offs) & RING_MASK),
                    mask=c_valid,
                    other=-2,
                )
                mismatch = (~c_valid) | (c_toks != tail_toks)
                m = tl.min(tl.where(mismatch, d_offs, max_m), axis=0).to(tl.int64)
                # Longer match wins; ties prefer the rightmost (most recent) match.
                if m >= best_len:
                    best_len = m
                    best_pos = pos

    avail_cont = tl.where(best_len > 0, total_len - best_pos, 0)
    num_valid = tl.minimum(avail_cont, GAMMA)
    use_suffix = (best_len >= MIN_MATCH) & (num_valid >= MIN_VALID)
    tl.store(used_suffix_ptr + b, use_suffix.to(tl.int8))

    j = tl.arange(0, GAMMA_PO2).to(tl.int64)
    g_mask = j < GAMMA
    bonus_tok = tl.load(draft_tokens_ptr + b * draft_stride)

    if use_suffix:
        s_mask = g_mask & (j < num_valid)
        s_tok = tl.load(
            ring_row + ((best_pos + j) & RING_MASK), mask=s_mask, other=0
        ).to(tl.int64)
        out_tok = tl.where(j < num_valid, s_tok, bonus_tok)
        tl.store(draft_tokens_ptr + b * draft_stride + 1 + j, out_tok, mask=g_mask)
    elif GAMMA > DRAFT_GAMMA:
        # Wide verify window with narrower neural draft: pad trailing slots
        # [DRAFT_GAMMA..GAMMA) with the bonus token so no stale drafts leak.
        pad_mask = g_mask & (j >= DRAFT_GAMMA)
        tl.store(draft_tokens_ptr + b * draft_stride + 1 + j, bonus_tok, mask=pad_mask)

    if HAS_SELECTOR:
        k_offs = tl.arange(0, TOP_K_PO2).to(tl.int64)
        k_mask = k_offs < TOP_K
        q_one_hot = tl.where(k_offs == 0, 1.0, 0.0)
        for s in range(GAMMA):
            is_override = use_suffix | (s >= DRAFT_GAMMA)
            if is_override:
                tok = tl.load(draft_tokens_ptr + b * draft_stride + 1 + s)
                c_base = cand_ids_ptr + b * cand_stride_0 + s * cand_stride_1
                q_base = q_rows_ptr + b * q_stride_0 + s * q_stride_1
                tl.store(c_base + k_offs, tok, mask=k_mask)
                tl.store(q_base + k_offs, q_one_hot, mask=k_mask)


class DFlashSuffixCascade:
    """Per-worker GPU suffix matcher cascading ahead of `DFlashWorkerV2`."""

    def __init__(
        self,
        *,
        max_num_reqs: int,
        block_size: int,
        draft_block_size: int,
        min_match: int,
        min_valid: int = 4,
        max_depth: int = 64,
        ring_len: int = 4096,
        device: torch.device,
    ) -> None:
        if min_match < 1:
            raise ValueError(f"min_match={min_match} must be >= 1")
        if min_valid < 1:
            raise ValueError(f"min_valid={min_valid} must be >= 1")
        if block_size < 2 or draft_block_size < 2 or draft_block_size > block_size:
            raise ValueError(
                f"Expected 2 <= draft_block_size ({draft_block_size}) "
                f"<= block_size ({block_size})"
            )
        if ring_len <= 0 or (ring_len & (ring_len - 1)) != 0:
            raise ValueError(f"ring_len={ring_len} must be a positive power of two")

        self.max_num_reqs = int(max_num_reqs)
        self.block_size = int(block_size)
        self.draft_block_size = int(draft_block_size)
        self.gamma = self.block_size - 1
        self.draft_gamma = self.draft_block_size - 1
        self.min_match = int(min_match)
        self.min_valid = int(min_valid)
        self.max_depth = int(max_depth)
        self.ring_len = int(ring_len)
        self.device = device

        # GPU-resident token ring per request pool slot (~16 KB per slot at 4096).
        self.ring = torch.zeros(
            (self.max_num_reqs, self.ring_len), dtype=torch.int32, device=device
        )
        self.ring_len_buf = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int32, device=device
        )
        self.used_suffix = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int8, device=device
        )

    def record_prefill(
        self,
        *,
        input_ids: torch.Tensor,
        next_token_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
        extend_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        append_next_mask: Optional[torch.Tensor] = None,
    ) -> None:
        bs = int(req_pool_indices.shape[0])
        if bs == 0:
            return
        if append_next_mask is None:
            append_next_mask = torch.ones((bs,), dtype=torch.int8, device=self.device)
        extend_starts = torch.cumsum(extend_lens, dim=0) - extend_lens
        _ring_append_prefill_kernel[(bs,)](
            input_ids,
            next_token_ids,
            append_next_mask,
            req_pool_indices,
            extend_starts,
            extend_lens,
            prefix_lens,
            self.ring,
            self.ring_len_buf,
            RING_LEN=self.ring_len,
            RING_MASK=self.ring_len - 1,
            BLOCK=256,
            num_warps=4,
        )

    def record_verify(
        self,
        *,
        accept_tokens: torch.Tensor,
        accept_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        bs = int(req_pool_indices.shape[0])
        if bs == 0:
            return
        tokens_2d = accept_tokens.view(bs, -1)
        _ring_append_verify_kernel[(bs,)](
            tokens_2d,
            tokens_2d.stride(0),
            accept_lens,
            req_pool_indices,
            self.ring,
            self.ring_len_buf,
            RING_LEN=self.ring_len,
            RING_MASK=self.ring_len - 1,
            BLOCK_PO2=max(1, triton.next_power_of_2(tokens_2d.shape[1])),
            num_warps=1,
        )

    def apply(
        self,
        *,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
        selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Merge suffix proposals into `draft_tokens` (`[B, block_size]`) and
        return `used_suffix[:B]` (`int8`, 1 where suffix overrode DFlash)."""
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return self.used_suffix[:0]
        has_selector = selector_sample is not None
        if has_selector:
            cand_ids, q_rows = selector_sample
            top_k = int(cand_ids.shape[2])
            c_s0, c_s1 = cand_ids.stride(0), cand_ids.stride(1)
            q_s0, q_s1 = q_rows.stride(0), q_rows.stride(1)
        else:
            cand_ids = draft_tokens
            q_rows = draft_tokens
            top_k = 1
            c_s0 = c_s1 = q_s0 = q_s1 = 0

        _suffix_cascade_dflash_kernel[(bs,)](
            self.ring,
            self.ring_len_buf,
            req_pool_indices,
            draft_tokens,
            draft_tokens.stride(0),
            self.used_suffix,
            cand_ids,
            c_s0,
            c_s1,
            q_rows,
            q_s0,
            q_s1,
            MIN_MATCH=self.min_match,
            MIN_VALID=self.min_valid,
            MAX_DEPTH=self.max_depth,
            DEPTH_PO2=max(1, triton.next_power_of_2(self.max_depth)),
            RING_LEN=self.ring_len,
            RING_MASK=self.ring_len - 1,
            GAMMA=self.gamma,
            GAMMA_PO2=max(1, triton.next_power_of_2(self.gamma)),
            DRAFT_GAMMA=self.draft_gamma,
            HAS_SELECTOR=has_selector,
            TOP_K=top_k,
            TOP_K_PO2=max(1, triton.next_power_of_2(top_k)),
            num_warps=2,
        )
        return self.used_suffix[:bs]
