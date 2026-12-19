# SM80 KDA prefill: chunk-parallel scan (intracard CP) design

Status: design + correctness-first prototype on branch `sm80-kda-c2`.
Scope: forward-only prefill, CHUNK=16, D=128, SM80 family (tested RTX 3060 sm_86).

## Problem

SM80 K2 (`cula/ops/kda/sm80/k2.py`) launches one 128-thread CTA per
`(sequence, head)` (`grid=(N, H, 1)`) and walks the sequence's chunks
sequentially. For B=1, H=2 there are only 2 CTAs on 108 SMs, so long-context
(T=16384, 1024 chunks) is latency-bound at ~0.29x FLA. Intracard CP splits
each sequence into `S` tile segments so K2 launches `(S * N_seq, H)` CTAs.

## Recurrence and parallel decomposition

Per chunk `i` (with K1's `ws_inv`, `ws_mqk`, `ws_gt`, `ws_kd`, `ws_kr`,
`ws_beta`), K2's state update is affine in the state `S` (VK layout
`[V, K]`, rows are V):

```
U_pre   = sigmoid(beta) * (v_i - kd_i @ S_i)
U_post  = INV_i @ U_pre
S_{i+1} = S_i * gt_i + kr_i^T @ U_post
        := S_i @ A_i + B_i
```

`A_i` (the homogeneous transition) is per-channel safe-gate decay
`diag(gt_i)` plus the rank-CHUNK delta-rule correction; `B_i` is the
V-driven update. Composition over a segment `[p, q)` is affine:

```
S_q = S_p @ M_seg + B_seg,   M_seg = A_{q-1} ... A_p,   B_seg = state from S_p = 0
```

So a segment's `B_seg` is just K2 run with `initial_state = 0`, and `M_seg` is
the same kernel run with `v = 0, initial_state = I` (the homogeneity /
duality trick SM90 `cp/pre_scan.py` uses). No new math is needed for the
safe-gate or per-channel decay.

Pipeline (same shape as SM90 `cula/ops/kda/sm90/cp/`):

1. **K1** once over all tiles (unchanged).
2. **Pre-scan (parallel over segments)**: compute `B_seg, M_seg` per segment.
3. **Merge (sequential over segments per sequence)**: carry chain
   `carry_{i+1} = carry_i @ M_i + B_i`, `carry_0 = initial_state`.
4. **Segment-K2 (parallel over segments)**: existing K2 with
   `initial_state = carries`, `cu_seqlens_tiles = seg_cu`, `out` real output,
   `final_state` per segment; select last segment per sequence for `final_state`.

### Prototype implementation

`cula/ops/kda/sm80/cp.py` (`_run_cp`) reuses existing K1/K2 kernels only, no
new CuTeDSL kernel:

- `B_seg`: `launch_k2(initial_state=None, final_state=b_seg, out=scratch_out)`
  on `grid=(n_seg, H)`.
- `M_seg`: `launch_k2(v=zeros, initial_state=I, final_state=m_seg, ...)`.
- Merge: fp32 `torch.matmul(state, m_seg[seg]) + b_seg[seg]` per segment
  (per-sequence Python loop; `n_seg` is small).
- Final: `launch_k2(initial_state=carries, out=out, final_state=seg_final)`.

Varlen is handled with `_get_or_build_varlen_metadata` / `tile_starts` /
`tile_actual_lens` exactly as the serial path; dense `T % 16 != 0` uses a
padded dense pass like SM90 `cp/driver.py`. `use_intracard_cp` is now routed
to this runner on SM80 in `cula/kda/flashkda.py` (previously FORCE raised and
AUTO was forced OFF). Planning still lives in `sm90/cp/plan.py`
(`plan_auto` with `RERUN_RATIO = 3`, `AUTO_MIN_SEG_TILES = 32`).

Cost: 3 K2-equivalent passes (B, M, final) vs 1 serial K2, matching the
SM90 `RERUN_RATIO = 3`. For T=16384 the critical path drops from 1024 serial
chunks to `32 chunks * 3 passes = 96` chunk times at ~16x more CTAs, so wall
time should scale far better than the 0.29x baseline.

## Memory / layout

- Per-tile workspaces `ws_qd/kd/kr/gt/inv/mqk/ws_beta`: unchanged compact
  tile layout `[tile, H, ...]`, same arena as serial.
- CP scratch (fp32, cached per shape/stream):
  `b_seg`, `m_seg`, `carries`, optional `seg_final`: `[S, H, D, D]`
  = `S * H * 64 KiB`. For S=16, H=16 that is 16 MiB per tensor.
- `eye` identity `[S, H, D, D]` cached once per `(S, H)`.
- `zeros_v` `[1, T_total, H, D]` bf16 cached for the M pass.
- `scratch_out` bf16 output-shaped buffer for the two pre-scan passes.
- State layout is VK `[V, K]` (same as K2 `final_state`); merge multiplies on
  the right (`state @ M`), no transpose convention needed.

Production can shrink this: a fused pre-scan kernel would compute `B_seg` and
`M_seg` in one pass per segment (SM90 keeps `S` in smem and `M` in fp32
registers), remove `scratch_out` writes, and reduce pre-scan from 2x to ~1x
K2 work.

## CTA grid

- K1: `(total_tiles, H)` unchanged.
- Pre-scan (prototype): two K2 launches, `grid=(S, H, 1)`, 128 threads.
- Merge (production kernel): `grid=(D/BR, n_seqs, H)` with BR=64, 128 threads,
  SMEM-resident carry, TF32 `mma.m16n8k8` (SM90 merge already uses SM80-legal
  instructions but transposed `M_seg` convention and needs an orientation
  adjustment if reused instead of torch merge).
- Segment-K2: existing K2, `grid=(n_seg, H, 1)`, `cu_seqlens_tiles=seg_cu`,
  optional longest-first `seq_order` (not yet wired in prototype).

## Risks / limits

- **Prototype merge uses torch matmuls**: per-segment launches (one per segment
  minus one per sequence) and fp32 cuBLAS; fine for correctness and small S,
  not final perf. Needs a device merge kernel (SM80 TF32 path) for minimal
  launch overhead.
- **State precision**: K2 stores state as bf16 in smem and fp32 in gmem;
  `M_seg` derived from bf16-state K2 can drift slightly on long chains. Tests
  show max abs error ~3e-4 (output) and ~3e-3 (state) at T=1024, well inside
  tolerances. SM90 pre-scan keeps M in fp32 registers for this reason.
- **Prototype pre-scan duplicates full K2 output math** into `scratch_out`; a
  fused pre-scan kernel should skip `qd @ state`, `mqk @ U_post`, and output
  stores for the M chain (`v=0`).
- **Prototype performance**: on RTX 3060 (28 SMs), T=4096, H=2, the prototype
  is ~4.5 ms vs 1.28 ms serial K2 (3 K2-equivalent passes + per-segment torch
  merge launches + scratch output writes outweigh the 256→96 chunk critical
  path at this size). The decomposition is verified correct; closing the gap
  needs the fused pre-scan kernel, device merge, and A100 benchmark/planner
  calibration.
- **Planner thresholds are H100-tuned**; SM80 should recalibrate
  `AUTO_MIN_SEG_TILES` / `RERUN_RATIO` (3 passes currently, ~2 with fused
  pre-scan) before enabling AUTO by default.
- Varlen padded path assumes `total_tiles` matches `plan.total_tiles` (same as
  SM90 driver); aligned varlen uses packed token indices directly.
- `state_transposed=True` is handled by transposing `initial_state` in / out
  in the driver; not exercised by the public wrapper (passes False).

## Effort

- Prototype done (reuse K2 for B/M, torch merge): small, ~200 lines Python,
  no kernel changes, validated on dense/varlen/unaligned T=1024+.
- Production: port SM90 `cp/pre_scan.py` to SM80 (replace TMA/mbarrier with
  cp.async, single warp group; compute S and M and store both transposed
  consistently), adjust SM90 TF32 merge orientation or write SM80 merge, add
  `seq_order` longest-first for segment-K2, calibrate planner on A100. Est.
  ~1-2 days + benchmark pass.
