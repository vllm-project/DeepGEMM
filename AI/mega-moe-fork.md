# Mega MoE: upstream files and fork files

The fork (vllm-project/DeepGEMM) keeps every Mega MoE file that upstream (deepseek-ai/DeepGEMM) has equal to
upstream, except for five kinds of hunks, and puts everything else in separate files. An upstream sync can then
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
5. An optional `num_tokens_for_block_m` on `fp8_fp4_mega_moe_inference` and `bf16_mega_moe_inference`: the
   count that picks the tiles (`get_mega_moe_inference_config`), asserted within `[0, num_max_tokens_per_rank]`,
   while the kernel still runs `y.size(0)` rows. Without it, the tiles follow `y.size(0)` as upstream's do. A rank
   receives the tokens of every rank, so with uneven token counts (data-parallel attention, a light or empty rank)
   callers pass one value on all ranks, such as the mean tokens per rank. Files: `apis/mega_moe_inference.hpp` (with
   the stable-ABI `int?` registration through `to_optional_int`), both `impls/sm100_*_mega_moe_inference.hpp`,
   `mega_moe/inference.py`, and `--block-m-hint` in `tests/test_mega_moe_inference.py` (it also checks that a launch
   keyed on the rank's own tokens is bit-identical). Upstream deepseek-ai/DeepGEMM#541 adds the same argument;
   drop this hunk once upstream has it.

Check: `git diff <upstream main> HEAD -- <files above>` shows only these hunks.

## Fork-only files

| File | What it adds |
| --- | --- |
| `impls/sm100_bf16_mega_moe_ext.cuh`, `csrc/jit_kernels/impls/sm100_bf16_mega_moe_ext.hpp`, `csrc/apis/bf16_mega_moe_ext.hpp` | `sm100_bf16_mega_moe_ext`: upstream's BF16 kernel plus barrier-free dispatch (the last SM to count an expert publishes its count), direct coalesced combine stores, the post-expert norm and TRT-LLM weights. Op `bf16_mega_moe_ext(..., weight_layout)`, behind every legacy `bf16_mega_moe` call |
| `impls/sm100_fp8_fp4_mega_moe_ext.cuh`, `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_ext.hpp`, `csrc/jit_kernels/heuristics/fp8_fp4_mega_moe_ext.hpp`, `csrc/apis/fp8_fp4_mega_moe_ext.hpp` | The SM100 FP8/FP4 extension for ReLU², per-expert output RMSNorm, BF16 shared experts and MXFP4 ReLU² TRT-LLM weights behind the legacy API |
| `layout/mega_moe_ext.cuh` | `MegaMoEExtBuffer`: upstream's `MegaMoEBuffer` with optional post-expert norm partials and a BF16 shared L2 buffer on the FP8/FP4 extension |
| `impls/sm100_nvfp4_mega_moe.cuh`, `layout/nvfp4_mega_moe.cuh`, `csrc/jit_kernels/{impls,heuristics}/*nvfp4_mega_moe.hpp`, `csrc/apis/nvfp4_mega_moe.hpp`, `deep_gemm/mega_moe/nvfp4.py` | The NVFP4 kernel behind both `nvfp4_mega_moe` (`NVFP4SymmBuffer`) and `fp4_fp4_mega_moe` (`FP4SymmBuffer`): packed E2M1 with per-16 E4M3 scales, MXFP8 or BF16 shared experts (from the buffer, or from the caller's `x_bf16`), per-expert gate/up L1 alphas, per-expert L2 input scales folded in by the kernel, per-token input scales, the post-expert norm, TRT-LLM weights; for the FP4 x FP4 API only, dev's B300 EP4 decode tile (`get_block_m_for_fp4_fp4_mega_moe`). See [NVFP4 MegaMoE](nvfp4-mega-moe.md) |
| `deep_gemm/include/deep_gemm/ptx/nvfp4.cuh`, `deep_gemm/utils/nvfp4.py` | NVFP4 PTX helpers of the NVFP4 kernel, and NVFP4 quantization utilities for callers and tests |
| `scheduler/mega_moe/decode_shaped.cuh` | `DecodeShapedMegaMoEScheduler`: upstream's scheduler with the NVFP4 kernel's decode-shaped L1 rule (small tiles without ring reuse claim every L1 task before L2 tasks) |
| `epilogue/post_expert_norm.cuh` | Shared partial reduction and RMS-scale calculation. BF16 and NVFP4 square `x * gamma`. The FP8/FP4 extension and SM90 square the unscaled output and use a per-expert gain |
| `layout/trtllm_weights.cuh`, `csrc/jit_kernels/impls/trtllm_weights.hpp`, `deep_gemm/mega_moe/trtllm.py` | The TRT-LLM MoE weight layouts, shared by the BF16, NVFP4 and FP8/FP4 fork kernels: B-tile (and NVFP4 scale) loads that undo TRT's row shuffles, the `[up; gate]` order, and the L1 output channel mapping; the host tensor maps; `weight_layout` validation |
| `impls/sm90_fp8_fp4_mega_moe.cuh`, `layout/mega_moe.cuh`, `scheduler/mega_moe.cuh`, `csrc/jit_kernels/impls/sm90_fp8_fp4_mega_moe.hpp` | The SM90 kernel and ring scheduler, with compact FP32 scale rows for FP8 activations. SM90 supports `relu2` and per-expert output norm for FP4 routed experts without shared experts. |
| `csrc/jit_kernels/heuristics/mega_moe_sm90.hpp`, `csrc/apis/sm90_mega_moe.hpp`, `deep_gemm/mega_moe/sm90.py` | SM90 heuristics, sizing, slicing and launch (ops `*_sm90_mega_moe`), and the SM90 weight transforms. `apis/sm90_mega_moe.hpp` includes the heuristics before the launcher, which expects them |
| `deep_gemm/mega/__init__.py`, `deep_gemm/mega/nvfp4.py` | The pre-`mega_moe` package names, re-exporting the legacy names |
| `deep_gemm/mega_moe/ext.py`, the Mega MoE part of `deep_gemm/_C.py` | The legacy names and their dispatch (below) |
| `tests/test_mega_moe_ext.py` | The legacy names against a PyTorch reference, including the fork FP8/FP4 and BF16 extensions |
| `tests/test_nvfp4_mega_moe.py` | Both APIs of the NVFP4 kernel against a PyTorch reference, laid out as `test_mega_moe_inference.py` |

## Names and dispatch

- `*_inference` names (`get_symm_buffer_for_mega_moe_inference`, `fp8_fp4_mega_moe_inference`,
  `bf16_mega_moe_inference`, ...) are upstream's API plus `activation_alpha` / `activation_beta` (and
  `num_tokens_for_block_m`, hunk 5). SM100 only.
- The legacy names (`SymmBuffer`, `get_symm_buffer_for_mega_moe`, `get_block_m_for_mega_moe`,
  `transform_weights_for_mega_moe`, `fp8_fp4_mega_moe`, `bf16_mega_moe`, `fp4_fp4_mega_moe`, and `_C`'s
  `get_symm_buffer_size_for_mega_moe` / `get_token_alignment_for_mega_moe`) keep the signatures vLLM calls, and pick:
  - SM90: the SM90 kernel and its layout, also for `relu2` and per-expert output RMSNorm;
  - `mma_type='fp4xfp4'`: the NVFP4 kernel (`SymmBuffer` returns an `FP4SymmBuffer`);
  - `bf16_mega_moe`: the fork BF16 kernel, with or without its features. Without the barrier-free dispatch, upstream's
    BF16 kernel is up to 1.1x slower at small batches on 32 ranks. The BF16 buffer of the legacy names has room for the
    norm partials;
  - SM100 FP8/FP4 with `relu2` or per-expert output RMSNorm: the fork FP8/FP4 kernel;
  - otherwise (FP8 on SM100) upstream's kernels.
- `nvfp4_mega_moe` / `NVFP4SymmBuffer` / `get_block_m_for_nvfp4_mega_moe` are fork-only names.
- Every launch name (`fp8_fp4_mega_moe`, `bf16_mega_moe`, `fp4_fp4_mega_moe`, `nvfp4_mega_moe` and the `*_inference`
  names) takes `num_tokens_for_block_m` on SM90 and on every SM100 kernel. It keys the whole kernel config (BLOCK_M
  and, on the NVFP4 kernel, the launch variants); the kernel still runs this rank's rows. A caller that passes it lays
  out the shared expert's input SFs with the `get_block_m_*` of the same value on SM100. SM90 shared activation SF
  rows are consecutive tokens, independent of BLOCK_M.

Every SM100 buffer starts with `layout::inference::Workspace`, whose signals are zero again when a kernel exits, so
buffers of different kernels can alias one allocation (`base=`) when they run one after another.

### SM90 activation scale layout

Both `fp8xfp4` and `fp8xfp8` use FP32 activation scales per 128 channels. The routed L1/L2 views have shapes
`[num_ring_tokens, hidden / 128]` and `[num_ring_tokens, intermediate_hidden / 128]`, with strides
`[1, num_ring_tokens]`. Their allocation is one SF row per ring token, reduced from sixteen rows per token.
The input `x_sf` remains K-major, and the FP4/FP8 weight transforms and scale layouts are unchanged.

Shared L1/L2 activation scales use the same consecutive-token layout, with the row capacity rounded up to 128
once for the entire buffer. Callers must rebuild the extension and allocate fresh symmetric buffers. Fill the
shared input using `buffer.shared_l1_acts_sf[:num_tokens].copy_(buffer.x_sf[:num_tokens])`; do not use the SM100
UTCCP transpose or insert padding between M tiles. External input-preparation kernels must select this compact
layout for SM90. The layout change covers ping-pong, cooperative and FP8 tokens-on-M task-group execution.

The TMA activation-scale box contains BLOCK_M words. Shared-memory stages retain 128-byte address alignment;
for BLOCK_M=16, the allocated stage has 32 words while the transaction barrier expects only the 16 transferred
words. This alignment does not add padding to the global activation-scale buffers.

## Resyncing with upstream

1. Copy upstream's versions of the files under "The exactness rule" and re-apply the five kinds of hunks.
2. Port upstream's kernel changes to the fork kernels where they apply: `sm100_bf16_mega_moe_ext` follows upstream's
   BF16 kernel, `sm100_fp8_fp4_mega_moe_ext` follows upstream's FP8/FP4 kernel,
   `sm100_nvfp4_mega_moe` follows its protocol, and `DecodeShapedMegaMoEScheduler`
   re-implements upstream's `get_next_task()` and `mainloop()`.
3. Preserve the fork's SM90 layout and scheduler, including its compact activation SF contract, when syncing SM100 files.
4. Run `tests/test_mega_moe_inference.py`, `tests/test_mega_moe_ext.py`, `tests/test_nvfp4_mega_moe.py`, and the
   perf comparison against the previous `dev`.

Preserve the `kHasShared` compile-time guard around the FP8/FP4 extension's and SM90's shared-slot mask. A routed-only launch
can use top-k 32, so it must compile without shifting a 32-bit mask by 32 bits.

## FP8/FP4 regression commands

The default invocation covers the legacy SwiGLU path. On Blackwell, the following commands also exercise the fork
kernel. Each extension case checks the PyTorch reference and CUDA graph replay with changing expert IDs.

```bash
run=(uv run --no-project .venv/bin/python tests/test_mega_moe_ext.py)
small=(--num-processes 2 --num-experts 16 --num-topk 4 --hidden 512 \
       --intermediate-hidden 256 --num-max-tokens-per-rank 128 --num-tokens 37)
"${run[@]}" "${small[@]}" --mma-type fp8xfp4
for mma in fp8xfp4 fp8xfp8; do
    for norm in 0 1; do
        for shared in fp8 bf16; do
            "${run[@]}" "${small[@]}" --mma-type "$mma" --activation relu2 \
                --shared-dtype "$shared" --post-expert-norm "$norm"
        done
    done
done
"${run[@]}" "${small[@]}" --mma-type fp8xfp4 --activation relu2 \
    --shared-dtype bf16 --post-expert-norm 1 --empty-rank 0
"${run[@]}" "${small[@]}" --mma-type fp8xfp8 --num-shared-experts 0 --post-expert-norm 1
"${run[@]}" --num-processes 4 --num-experts 32 --num-topk 6 --hidden 4096 \
    --intermediate-hidden 4096 --num-max-tokens-per-rank 2048 --num-tokens 2048 \
    --mma-type fp8xfp4 --activation relu2 --shared-dtype bf16 --post-expert-norm 1 --hot-routing
"${run[@]}" --num-processes 8 --num-experts 256 --num-topk 8 --hidden 8192 \
    --intermediate-hidden 1024 --num-max-tokens-per-rank 256 --num-tokens 37 \
    --mma-type fp8xfp4 --activation relu2 --shared-dtype bf16 --post-expert-norm 1
for shared in "--shared-dtype bf16" "--shared-dtype fp8" "--num-shared-experts 0"; do
    "${run[@]}" "${small[@]}" --mma-type fp8xfp4 --activation relu2 $shared \
        --post-expert-norm 1 --weight-layout trtllm
done
"${run[@]}" --num-processes 8 --num-experts 256 --num-topk 8 --hidden 8192 \
    --intermediate-hidden 1024 --num-max-tokens-per-rank 256 --num-tokens 37 \
    --mma-type fp8xfp4 --activation relu2 --shared-dtype bf16 --post-expert-norm 1 --weight-layout trtllm
```

On Hopper (SM90), the routed-only FP4 `relu2` and per-expert output norm paths (ping-pong, `BLOCK_M=128` prefetch,
non-ping-pong with `> 64` local experts, 2-chunk combine for `hidden > 4096`, and 2-rank top-k=32 with masked slots):

```bash
for act in relu2 swiglu; do
    "${run[@]}" "${small[@]}" --mma-type fp8xfp4 --num-shared-experts 0 \
        --activation "$act" --post-expert-norm 1
done
"${run[@]}" "${small[@]}" --mma-type fp8xfp4 --num-shared-experts 0 --activation relu2 --post-expert-norm 0
"${run[@]}" --num-processes 2 --num-experts 16 --num-topk 4 --hidden 512 --intermediate-hidden 512 \
    --num-max-tokens-per-rank 256 --num-tokens 220 --mma-type fp8xfp4 --num-shared-experts 0 \
    --activation relu2 --post-expert-norm 1
"${run[@]}" --num-processes 1 --num-experts 128 --num-topk 8 --hidden 512 --intermediate-hidden 256 \
    --num-max-tokens-per-rank 256 --num-tokens 200 --mma-type fp8xfp4 --num-shared-experts 0 \
    --activation relu2 --post-expert-norm 1 --masked-ratio 0.2
"${run[@]}" --num-processes 1 --num-experts 8 --num-topk 4 --hidden 6144 --intermediate-hidden 512 \
    --num-max-tokens-per-rank 128 --num-tokens 37 --mma-type fp8xfp4 --num-shared-experts 0 \
    --activation relu2 --post-expert-norm 1
"${run[@]}" --num-processes 2 --num-experts 32 --num-topk 32 --hidden 512 --intermediate-hidden 256 \
    --num-max-tokens-per-rank 128 --num-tokens 37 --mma-type fp8xfp4 --num-shared-experts 0 \
    --activation relu2 --post-expert-norm 1 --masked-ratio 0.2
```

`tests/test_mega_moe_ext.py` and `tests/test_nvfp4_mega_moe.py` pass the mean tokens per rank as
`num_tokens_for_block_m` by default (`--block-m-hint 0` turns it off) and check that a launch keyed on the rank's own
tokens gives a bit-identical output. With an empty rank, `--check-block-m-hint` requires the hint to change some rank's
BLOCK_M and replays the hinted launch in a CUDA graph. Only FP8/MXFP8 shared input SFs make a kernel that ignores the
hint fail the test; elsewhere, run with `DG_PRINT_CONFIGS=1` and check that every rank prints a config line with
`num_tokens=` the mean (64 below; 768 and 3072 for the NVFP4 shapes, where 3072 also flips the empty rank's launch from
`decode_shaped=1` to `decode_shaped=0`):

```bash
hint=(--num-processes 2 --num-experts 16 --num-topk 4 --hidden 512 --intermediate-hidden 256 \
      --num-max-tokens-per-rank 128 --num-tokens 128 --empty-rank 0 --check-block-m-hint)
"${run[@]}" "${hint[@]}" --mma-type fp8xfp4
"${run[@]}" "${hint[@]}" --mma-type fp8xfp4 --activation relu2 --shared-dtype fp8 --post-expert-norm 1
"${run[@]}" "${hint[@]}" --mma-type bf16xbf16
uv run --no-project .venv/bin/python tests/test_nvfp4_mega_moe.py --num-processes 4 --num-max-tokens-per-rank 1024 \
    --num-tokens 1024 --empty-rank 0 --check-block-m-hint --hidden 6144 --intermediate-hidden 3072 \
    --num-experts 128 --num-topk 4 --num-shared-experts 1
uv run --no-project .venv/bin/python tests/test_nvfp4_mega_moe.py --num-processes 4 --num-max-tokens-per-rank 4096 \
    --num-tokens 4096 --empty-rank 0 --check-block-m-hint --hidden 6144 --intermediate-hidden 3072 \
    --num-experts 128 --num-topk 4 --num-shared-experts 1
```
