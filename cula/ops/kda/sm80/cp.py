# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 intracard-CP prefill prototype.

Same affine decomposition as the SM90 CP driver:

    S_{i+1} = S_i @ M_i + B_i        (VK layout, rows = V)

Two extra K2 launches produce the segment pre-scan terms without a new kernel:
  * B_i: K2 with initial_state = 0, final_state = b_seg
  * M_i: K2 with v = 0, initial_state = I, final_state = m_seg
The carry chain is folded with fp32 torch matmuls per segment, then K2 runs
every segment in parallel with initial_state = carries.

Correctness-first: this reuses the existing K2 kernel for all three passes.
Production should fuse the B/M chains into one pre_scan kernel (as SM90 does).
"""

from __future__ import annotations

import torch

from cula.ops.kda.sm80.fwd import (
    CHUNK,
    D,
    _PrefillProblem,
    _get_or_alloc_workspaces,
    _get_or_build_varlen_metadata,
)
from cula.ops.kda.sm80.k1 import launch_k1
from cula.ops.kda.sm80.k2 import launch_k2
from cula.ops.kda.sm90._common import _stream_key

_SCRATCH_CACHE: dict = {}
_SCRATCH_CACHE_MAXSIZE = 16


def _get_scratch(name: str, shape: tuple, dtype, device) -> torch.Tensor:
    key = (name, shape, dtype, _stream_key(device))
    cached = _SCRATCH_CACHE.get(key)
    if cached is None:
        if len(_SCRATCH_CACHE) >= _SCRATCH_CACHE_MAXSIZE:
            _SCRATCH_CACHE.pop(next(iter(_SCRATCH_CACHE)))
        cached = torch.empty(shape, dtype=dtype, device=device)
        _SCRATCH_CACHE[key] = cached
    return cached


def _get_zeros(shape: tuple, dtype, device) -> torch.Tensor:
    key = ("zeros", shape, dtype, _stream_key(device))
    cached = _SCRATCH_CACHE.get(key)
    if cached is None:
        if len(_SCRATCH_CACHE) >= _SCRATCH_CACHE_MAXSIZE:
            _SCRATCH_CACHE.pop(next(iter(_SCRATCH_CACHE)))
        cached = torch.zeros(shape, dtype=dtype, device=device)
        _SCRATCH_CACHE[key] = cached
    return cached


def _get_eye(n: int, H: int, device) -> torch.Tensor:
    key = ("eye", n, H, _stream_key(device))
    cached = _SCRATCH_CACHE.get(key)
    if cached is None:
        if len(_SCRATCH_CACHE) >= _SCRATCH_CACHE_MAXSIZE:
            _SCRATCH_CACHE.pop(next(iter(_SCRATCH_CACHE)))
        eye = torch.eye(D, dtype=torch.float32, device=device).expand(n, H, D, D)
        cached = eye.contiguous()
        _SCRATCH_CACHE[key] = cached
    return cached


def _run_cp(
    plan,
    q,
    k,
    v,
    g,
    beta,
    *,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    _problem: _PrefillProblem,
    initial_state=None,
    final_state=None,
    cu_seqlens=None,
    state_transposed=False,
) -> None:
    if not _problem.is_varlen and _problem.T % CHUNK != 0:
        _run_padded_dense(
            plan,
            q,
            k,
            v,
            g,
            beta,
            scale,
            out,
            A_log,
            dt_bias,
            lower_bound,
            initial_state,
            final_state,
            state_transposed,
        )
        return
    _run_pipeline(
        plan,
        q,
        k,
        v,
        g,
        beta,
        scale,
        out,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        final_state,
        cu_seqlens,
        state_transposed,
    )


def _run_padded_dense(
    plan,
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    initial_state,
    final_state,
    state_transposed,
) -> None:
    B, T, H, _ = q.shape
    pad_t = ((T + CHUNK - 1) // CHUNK) * CHUNK - T

    def _pad(x: torch.Tensor, fill: float) -> torch.Tensor:
        spec = (0, 0, 0, pad_t) if x.ndim == 3 else (0, 0, 0, 0, 0, pad_t)
        return torch.nn.functional.pad(x, spec, value=fill)

    pq = _pad(q, 0.0)
    pk = _pad(k, 0.0)
    pv = _pad(v, 0.0)
    pg = _pad(g, -1e6)
    pbeta = _pad(beta, -80.0)
    pout = out.new_empty((B, T + pad_t, H, D))
    _run_pipeline(
        plan,
        pq,
        pk,
        pv,
        pg,
        pbeta,
        scale,
        pout,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        final_state,
        None,
        state_transposed,
    )
    out.copy_(pout[:, :T])


def _run_pipeline(
    plan,
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    initial_state,
    final_state,
    cu_seqlens,
    state_transposed: bool,
) -> None:
    B, T, H, _ = q.shape
    device = q.device

    if cu_seqlens is None:
        T_total = B * T
        tile_starts = tile_actual_lens = None
        is_varlen_padded = False
    else:
        varlen_meta = _get_or_build_varlen_metadata(cu_seqlens)
        T_total = T
        is_varlen_padded = varlen_meta.needs_padding
        tile_starts = varlen_meta.tile_starts if is_varlen_padded else None
        tile_actual_lens = varlen_meta.tile_actual_lens if is_varlen_padded else None

    n_seg = plan.n_seg_total
    seg_cu_tiles = torch.tensor(plan.seg_cu, dtype=torch.int32, device=device)
    total_tiles = plan.total_tiles

    n_qk = total_tiles * H * CHUNK * D
    n_cc = total_tiles * H * CHUNK * CHUNK
    ws_qd, ws_kd, ws_kr, ws_gt, ws_inv, ws_mqk, ws_beta = _get_or_alloc_workspaces(
        n_qk, n_cc, total_tiles * H * D, total_tiles * CHUNK * H, device, beta.dtype
    )
    launch_k1(
        q,
        k,
        g,
        A_log,
        dt_bias,
        beta.reshape(-1),
        scale,
        lower_bound,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        ws_beta,
        tile_starts=tile_starts,
        tile_actual_lens=tile_actual_lens,
        total_tiles=total_tiles,
        is_varlen=is_varlen_padded,
    )

    v_flat = v.view(1, T_total, H, D) if B > 1 else v
    out_flat = out.view(1, T_total, H, D) if B > 1 else out
    scratch_out = _get_scratch("cp_out", out.shape, out.dtype, device)

    b_seg = _get_scratch("b_seg", (n_seg, H, D, D), torch.float32, device)
    m_seg = _get_scratch("m_seg", (n_seg, H, D, D), torch.float32, device)

    # B_seg: segment final state from a zero start.
    launch_k2(
        v_flat,
        ws_beta,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        scratch_out,
        seg_cu_tiles,
        initial_state=None,
        final_state=b_seg,
        state_transposed=False,
        v_tile_starts=tile_starts,
        v_tile_actual_lens=tile_actual_lens,
    )
    # M_seg: homogeneous transition from identity with v = 0.
    zeros_v = _get_zeros((1, T_total, H, D), v.dtype, device)
    eye = _get_eye(n_seg, H, device)
    launch_k2(
        zeros_v,
        ws_beta,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        scratch_out,
        seg_cu_tiles,
        initial_state=eye,
        final_state=m_seg,
        state_transposed=False,
        v_tile_starts=tile_starts,
        v_tile_actual_lens=tile_actual_lens,
    )

    carries = _get_scratch("carries", (n_seg, H, D, D), torch.float32, device)
    for s_idx, (first, n) in enumerate(plan.per_seq):
        if initial_state is not None:
            state = initial_state[s_idx].float()
            if state_transposed:
                state = state.transpose(-1, -2)
            state = state.contiguous()
        else:
            state = torch.zeros(H, D, D, dtype=torch.float32, device=device)
        for seg in range(first, first + n):
            carries[seg].copy_(state)
            if seg < first + n - 1:
                state = torch.matmul(state, m_seg[seg]) + b_seg[seg]

    seg_final = (
        _get_scratch("seg_final", (n_seg, H, D, D), torch.float32, device)
        if final_state is not None
        else None
    )
    launch_k2(
        v_flat,
        ws_beta,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        out_flat,
        seg_cu_tiles,
        initial_state=carries,
        final_state=seg_final,
        state_transposed=False,
        v_tile_starts=tile_starts,
        v_tile_actual_lens=tile_actual_lens,
    )

    if final_state is not None:
        last_idx = torch.tensor(
            [first + n - 1 for first, n in plan.per_seq],
            dtype=torch.long,
            device=device,
        )
        selected = seg_final.index_select(0, last_idx)
        if state_transposed:
            final_state.copy_(selected.transpose(-1, -2))
        else:
            final_state.copy_(selected)
