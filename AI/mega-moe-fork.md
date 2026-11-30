# Mega MoE: upstream files and fork files

The fork (vllm-project/DeepGEMM) keeps every Mega MoE file that upstream (deepseek-ai/DeepGEMM) has equal to
upstream, except for four kinds of hunks, and puts everything else in separate files. An upstream sync can then
copy upstream's files and re-apply the allowed hunks.

## The exactness rule

These files match upstream's `main`, except for the allowed hunks below:

- `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh`
- `deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh`
- `deep_gemm/include/deep_gemm/layout/mega_moe_inference.cuh`
- `deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh`
- `csrc/jit_kernels/heuristics/mega_moe.hpp`, `csrc/jit_kernels/heuristics/mega_moe_inference.hpp`
- `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp`, `csrc/jit_kernels/impls/sm100_bf16_mega_moe_inference.hpp`
- `csrc/apis/mega_moe_inference.hpp`
- `deep_gemm/mega_moe/{__init__,inference,compat,symmetric_buffer,utils}.py`
- `tests/test_mega_moe_inference.py`

Allowed hunks:

1. Activation math and its plumbing: `activation_alpha` / `activation_beta` (SwiGLU
   `gate * sigmoid(alpha * gate) * (up + beta)`), `swiglustep` (the gate clamp after SiLU) and `situ` (FP8 kernel).
2. The translation of upstream's pybind11 host code to the PyTorch stable ABI (`torch::stable::Tensor`,
   `STABLE_TORCH_LIBRARY_*`): the size functions return a layout `int[]` and `_slice_symm_buffer_for_mega_moe_inference`
   slices it, where upstream returns a slicing closure (`deep_gemm/_C.py` turns the list back into a closure).
3. One bug fix in the BF16 kernel: `kNumReusableSmemBytes = offsetof(SharedStorage, task_infos)`. Upstream's
   `dispatch_barriers` offset lets the final combine overwrite the task infos, which the non-epilogue warps may
   still read.
4. One dispatch rule in `heuristics/mega_moe_inference.hpp`: an FP8 token of at most 8 KiB is pulled in one chunk, as
   before upstream's inference rework. Upstream's two chunks for 6-8 KiB tokens slow top-8 FP8 dispatch as ranks
   grow (hidden 7168, intermediate 2048: 1.16x at 16 ranks, 1.2x at 32).

Check: `git diff <upstream main> HEAD -- <files above>` shows only these hunks.

## Fork-only files

| File | What it adds |
| --- | --- |
| `impls/sm100_bf16_mega_moe_ext.cuh`, `csrc/jit_kernels/impls/sm100_bf16_mega_moe_ext.hpp`, `csrc/apis/bf16_mega_moe_ext.hpp` | `sm100_bf16_mega_moe_ext`: upstream's BF16 kernel plus barrier-free dispatch (the last SM to count an expert publishes its count), direct coalesced combine stores, the post-expert norm and TRT-LLM weights. Op `bf16_mega_moe_ext(..., weight_layout)`, behind every legacy `bf16_mega_moe` call |
| `layout/mega_moe_ext.cuh` | `layout::inference::ext::MegaMoEExtBuffer`: upstream's `MegaMoEBuffer` plus the post-expert norm partials; `get_symm_buffer_ext_bytes_for_bf16_mega_moe` is its extra size |
| `impls/sm100_nvfp4_mega_moe.cuh`, `layout/nvfp4_mega_moe.cuh`, `csrc/jit_kernels/{impls,heuristics}/*nvfp4_mega_moe.hpp`, `csrc/apis/nvfp4_mega_moe.hpp`, `deep_gemm/mega_moe/nvfp4.py` | The NVFP4 kernel behind both `nvfp4_mega_moe` (`NVFP4SymmBuffer`) and `fp4_fp4_mega_moe` (`FP4SymmBuffer`): packed E2M1 with per-16 E4M3 scales, MXFP8 or BF16 shared experts (from the buffer, or from the caller's `x_bf16`), per-expert gate/up L1 alphas, per-expert L2 input scales folded in by the kernel, per-token input scales, the post-expert norm, TRT-LLM weights; for the FP4 x FP4 API only, dev's B300 EP4 decode tile (`get_block_m_for_fp4_fp4_mega_moe`). See [NVFP4 MegaMoE](nvfp4-mega-moe.md) |
| `deep_gemm/include/deep_gemm/ptx/nvfp4.cuh`, `deep_gemm/utils/nvfp4.py` | NVFP4 PTX helpers of the NVFP4 kernel, and NVFP4 quantization utilities for callers and tests |
| `scheduler/mega_moe/decode_shaped.cuh` | `DecodeShapedMegaMoEScheduler`: upstream's scheduler with the NVFP4 kernel's decode-shaped L1 rule (small tiles without ring reuse claim every L1 task before L2 tasks) |
| `epilogue/post_expert_norm.cuh` | The post-expert norm, shared by the BF16 and NVFP4 fork kernels: GEMM2's squared-norm partials per 128 columns, the combine's per-slot scale `rsqrt(mean((x * gamma) ^ 2) + eps) * topk_weight`, and `gamma` on the reduced sum |
| `layout/trtllm_weights.cuh`, `csrc/jit_kernels/impls/trtllm_weights.hpp`, `deep_gemm/mega_moe/trtllm.py` | The TRT-LLM MoE weight layouts, shared by the BF16 and NVFP4 fork kernels: B-tile (and NVFP4 scale) loads that undo TRT's row shuffles, the `[up; gate]` order, and the L1 output channel mapping; the host tensor maps; `weight_layout` validation |
| `impls/sm90_fp8_fp4_mega_moe.cuh`, `layout/mega_moe.cuh`, `scheduler/mega_moe.cuh`, `csrc/jit_kernels/impls/sm90_fp8_fp4_mega_moe.hpp` | The SM90 kernel on the layout from before upstream's inference rework, frozen (kept byte-identical) |
| `csrc/jit_kernels/heuristics/mega_moe_sm90.hpp`, `csrc/apis/sm90_mega_moe.hpp`, `deep_gemm/mega_moe/sm90.py` | SM90 heuristics, sizing, slicing and launch (ops `*_sm90_mega_moe`), and the SM90 weight transforms. `apis/sm90_mega_moe.hpp` includes the heuristics before the frozen launcher, which expects them |
| `deep_gemm/mega/__init__.py`, `deep_gemm/mega/nvfp4.py` | The pre-`mega_moe` package names, re-exporting the legacy names |
| `deep_gemm/mega_moe/ext.py`, the Mega MoE part of `deep_gemm/_C.py` | The legacy names and their dispatch (below) |
| `tests/test_mega_moe_ext.py` | dev's test (emulated reference, sweeps, routing variants, SM90, post-norm) through the legacy names |
| `tests/test_mega_moe_block_config.py`, `tests/bench_mega_moe_cudagraph.py` | The tile choices of the legacy `get_block_m_for_mega_moe` (FP4 x FP4's B300 decode tile, buffer alignment), and a CUDA-graph benchmark of `fp8_fp4_mega_moe` / `fp4_fp4_mega_moe` |
| `tests/test_mega_moe_share_base.py` | One symmetric allocation shared by every SM100 kernel, as vLLM does |
| `tests/test_mega_moe_api_compat.py` | The legacy names' signatures (as on dev) and dispatch rules, on the CPU |
| `tests/test_nvfp4_mega_moe.py`, `tests/test_fp4_fp4_mega_moe.py`, `tests/diff_nvfp4_mega_moe_vs_dev.py` (also `--graph-replays` signal checks), `tests/test_bf16_mega_moe_trtllm.py`, `tests/test_mega_moe_transform.py` | The fork kernels' tests |

## Names and dispatch

- `*_inference` names (`get_symm_buffer_for_mega_moe_inference`, `fp8_fp4_mega_moe_inference`,
  `bf16_mega_moe_inference`, ...) are upstream's API plus `activation_alpha` / `activation_beta`. SM100 only.
- The legacy names (`SymmBuffer`, `get_symm_buffer_for_mega_moe`, `get_block_m_for_mega_moe`,
  `transform_weights_for_mega_moe`, `fp8_fp4_mega_moe`, `bf16_mega_moe`, `fp4_fp4_mega_moe`, and `_C`'s
  `get_symm_buffer_size_for_mega_moe` / `get_token_alignment_for_mega_moe`) keep the signatures vLLM calls, and pick:
  - SM90: the SM90 kernel and its layout;
  - `mma_type='fp4xfp4'`: the NVFP4 kernel (`SymmBuffer` returns an `FP4SymmBuffer`);
  - `bf16_mega_moe`: the fork BF16 kernel, with or without its features. Without the barrier-free dispatch, upstream's
    BF16 kernel is up to 1.1x slower at small batches on 32 ranks. The BF16 buffer of the legacy names has room for the
    norm partials;
  - otherwise (FP8 on SM100) upstream's kernels.
- `nvfp4_mega_moe` / `NVFP4SymmBuffer` / `get_block_m_for_nvfp4_mega_moe` are fork-only names.

Every SM100 buffer starts with `layout::inference::Workspace`, whose signals are zero again when a kernel exits, so
buffers of different kernels can alias one allocation (`base=`) when they run one after another.

## Resyncing with upstream

1. Copy upstream's versions of the files under "The exactness rule" and re-apply the four kinds of hunks.
2. Port upstream's kernel changes to the fork kernels where they apply: `sm100_bf16_mega_moe_ext` follows upstream's
   BF16 kernel, `sm100_nvfp4_mega_moe` its FP8 kernel's protocol, and `DecodeShapedMegaMoEScheduler`
   re-implements upstream's `get_next_task()` and `mainloop()`.
3. Keep the SM90 files byte-identical.
4. Run `tests/test_mega_moe_api_compat.py`, `tests/test_mega_moe_ext.py`, `tests/test_mega_moe_share_base.py`, the
   fork kernels' tests, and the perf comparison against the previous `dev`.
