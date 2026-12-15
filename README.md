# DeepGEMM

DeepGEMM is a unified, high-performance tensor core kernel library that brings together the key computation primitives of modern large language models — GEMMs (FP8, FP4, BF16), fused MoE with overlapped communication (Mega MoE), MQA scoring for the lightning indexer, HyperConnection (HC), and more — into a single, cohesive CUDA codebase. All kernels are compiled at runtime through DeepJIT, requiring no CUDA compilation during installation.

DeepGEMM leverages some concepts from [CUTLASS](https://github.com/nvidia/cutlass) and [CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute), but avoids heavy reliance on their templates or algebras. The library is designed for simplicity, with only a limited number of core kernel functions, making it a clean and accessible resource for learning NVIDIA GPU kernel optimization techniques.

Despite its lightweight design, DeepGEMM's performance matches or exceeds expert-tuned libraries across various matrix shapes.

## News

- 2026.11.26: Mega MoE fused RMSNorm & low-latency optimizations, GEMM FP8 stochastic rounding & bias support, experimental fused kernels and more.
    - Please see [#525](https://github.com/deepseek-ai/DeepGEMM/pull/525) for more details.
- 2026.09.30
  - DeepGEMM Ascend is available! Check [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/) for more details
  - Add more optimizations, including locality domain features, check [#462](https://github.com/deepseek-ai/DeepGEMM/pull/462) for more details
- 2026.09.10: Sparse Indexer, Mega Gate, Mega mHC, DeepJIT, MoE and Indexer optimizations and more.
    - Please see [#432](https://github.com/deepseek-ai/DeepGEMM/pull/432) for more details.
- 2026.04.16: Mega MoE, FP8xFP4 GEMM, FP4 Indexer, PDL, faster JIT compilation and more.
    - Please see [#304](https://github.com/deepseek-ai/DeepGEMM/pull/304) for more details.
    - For Mega MoE benchmarks, refer to [#316](https://github.com/deepseek-ai/DeepGEMM/pull/316).
- 2025.09.28: DeepGEMM now supports scoring kernels (weighted ReLU MQA logits) for the lightning indexer for DeepSeek v3.2.
    - Please see [#200](https://github.com/deepseek-ai/DeepGEMM/pull/200) for more details.
- 2025.07.20: DeepGEMM now supports both SM90/SM100, and has a full refactor with a low-CPU-overhead JIT CPP module.
    - As NVCC 12.9 will automatically do the FFMA interleaving, all post optimizations will be no longer supported.
    - Please see [#112](https://github.com/deepseek-ai/DeepGEMM/pull/112) for more details.
- 2025.05.14: DeepGEMM now offers weight gradient kernels for dense and MoE backward! See [#95](https://github.com/deepseek-ai/DeepGEMM/pull/95) for details.
- 2025.04.18: DeepGEMM now achieves up to **1550 TFLOPS** on H800! See [#74](https://github.com/deepseek-ai/DeepGEMM/pull/74), [#78](https://github.com/deepseek-ai/DeepGEMM/pull/78), [#81](https://github.com/deepseek-ai/DeepGEMM/pull/81), [#86](https://github.com/deepseek-ai/DeepGEMM/pull/86) and [340d988](https://github.com/deepseek-ai/DeepGEMM/commit/340d9880f4a418d943d34260d20a79f41f4c0526) for details.

## Quick start

### Requirements

- NVIDIA SM90 or SM100 architecture GPU
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- CUDA Toolkit 12.9 or higher
- PyTorch 2.14 or higher to build; PyTorch 2.11 or higher at runtime (stable ABI)
- CUTLASS 4.0 or higher (could be cloned by Git submodule)

### Development

```bash
# Submodule must be cloned
git clone --recursive git@github.com:deepseek-ai/DeepGEMM.git
cd DeepGEMM

# Link some essential includes and build the C++ extension
cat develop.sh
./develop.sh
```

### Installation

```bash
cat install.sh
./install.sh
```

Then, import `deep_gemm` in your Python project, and enjoy!

## Interfaces

#### Notices

This library provides optimized GEMM kernels for NVIDIA GPUs with a naming convention: `D = C + A @ B`. The input shape layout is NT (non-transposed A, transposed B). While the SM90 implementation supports only the NT memory layout (row-major, col-major), the SM100 implementation supports all memory layouts (NT, TN, NN, TT). For example, `fp8_gemm_nt` will do a `D = C + A @ B.T`

For both architectures, the LHS scaling factor is required to have a TMA-aligned and transposed layout. And the data format for the scaling factor of SM90 and SM100 is different:

- SM90 requires scaling factors in FP32 format.
- SM100 requires scaling factors in packed [UE8M0](https://docs.nvidia.com/cuda/parallel-thread-execution/#alternate-floating-point-data-formats) format, which packs 4 UE8M0 into a single `torch.int`.

Please note that operations like input transposition or FP8 casting must be handled separately by the user, please implement or fuse them into prior kernels independently. While the library provides some simple PyTorch utility functions, these may result in slower performance, but our primary focus is on optimizing the GEMM kernels themselves.

#### Normal dense GEMMs (non-grouped)

To perform a basic non-grouped FP8 GEMM, call the `fp8_gemm_{nt, nn, tn, tt}` function. For more details, please refer to the function documentation.

On SM100, dense BF16 and FP8/FP4 GEMMs accept a contiguous `[1, N]` bias through `c`: `D = A @ B.T + bias`, including when `M = 1`. Bias must match the BF16/FP32 output's dtype and device, and its memory must not overlap D. Bias cannot be combined with `alpha` (including 1), an explicit `epilogue` (including `Identity`), or FP8 output quantization. Other full `[M, N]` C inputs retain normal accumulation, including in-place `C = D` when `M = 1`.

#### Grouped GEMMs (contiguous layout)

Unlike traditional grouped GEMMs in CUTLASS, DeepGEMM groups only the M-axis, while N and K must remain fixed. This design is tailored for scenarios where experts in an MoE model share the same shape. For training forward passes or inference prefilling, where each expert may process a varying number of tokens, we concatenate these tokens into a single tensor, referred to as the "contiguous" layout. Note that each expert segment must be aligned to the GEMM M block size (`get_mk_alignment_for_contiguous_layout()`).  For more information, please refer to the `m_grouped_fp8_gemm_{nt, nn}_contiguous` function documentation.

We also provide a K-axis-grouped API for MoE weight backward (with M and N must remain fixed), please refer to `k_grouped_fp8_gemm_tn_contiguous` for more information.

#### Grouped GEMMs (masked layout)

During the inference decoding phase, when CUDA graph is enabled and the CPU is unaware of the number of tokens each expert receives, we support masked grouped GEMMs. By providing a mask tensor, the kernel computes only the valid portions.

Use `m_grouped_fp8_gemm_nt_masked` for this purpose and consult the relevant documentation. An example usage is to use the output of low-latency kernels from [DeepEP](https://github.com/deepseek-ai/DeepEP) as input.

#### V3.2 MQA kernels for the indexer

The kernel family has two versions, non-paged (for prefilling) and paged (for decoding).
Take the non-paged version `fp8_fp4_mqa_logits` as an example. Its main inputs are:

- `q`, a `(q_data, q_sf)` tuple; SM100 accepts MXFP4/MXFP8 data with packed UE8M0 scales
- `kv`, a `(kv_data, kv_sf)` tuple with shape `[seq_len_kv, head_dim]` logically
- `weights`, tensor with shape `[seq_len, num_heads]`; FP32 weights reduce in FP32, and SM100 also accepts BF16 weights, which reduce in BF16
- `cu_seq_len_k_start` and `cu_seq_len_k_end`, int tensor with shape `[seq_len]`
- `max_seqlen_k`, the maximum valid KV span of any query row
- `logits_dtype`, the output dtype, `torch.float32` (default) or `torch.bfloat16`; BF16 weights require `torch.bfloat16`

The output is compressed to `[seq_len, max_seqlen_k]`; row `i` stores its valid KV span starting at column zero.
For each token `i` in `q`, it will iterate all tokens `j` from `[cu_seq_len_k_start[i], cu_seq_len_k_end[i])`,
and calculate the corresponding compressed logit as:

```python
kv_j = kv[0][j, :] * kv[1][j].unsqueeze(1)  # [head_dim]
out_ij = q[i, :, :] @ kv_j  # [num_heads]
out_ij = out_ij.relu() * weights[i, :]  # [num_heads]
out_ij = out_ij.sum()  # Scalar
```

For more details and the paged version `fp8_fp4_paged_mqa_logits`, please refer to `tests/test_attention.py`.

#### Mega MoE inference

Mega MoE fuses and overlaps EP dispatch, linear 1 and linear 2, an activation, and EP combine into a single mega-kernel, overlapping NVLink communication and tensor core computation. It requires multi-process launch with symmetric memory. FP8 inputs with FP8/FP4 weights: `x` and each weight are `(data, sf)` tuples; the caller allocates `y` (BF16, or FP32 on SM100, optionally with a fused RMSNorm via `rms_weights` / `rms_eps`). The `_inference` names are upstream's SM100 API. The legacy names (`SymmBuffer`, `get_symm_buffer_for_mega_moe`, `get_block_m_for_mega_moe`, `transform_weights_for_mega_moe`, `fp8_fp4_mega_moe`, `bf16_mega_moe`, `fp4_fp4_mega_moe`) take the same arguments plus the fork's: they also run SM90, FP4 x FP4 (`mma_type='fp4xfp4'`), and BF16 with the post-expert norm or TRT-LLM weights (`post_expert_norm_gamma`, `weight_layout='trtllm'`). See [Mega MoE: upstream files and fork files](AI/mega-moe-fork.md).

```python
buffer = deep_gemm.get_symm_buffer_for_mega_moe_inference(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type='fp8xfp4',  # Or 'fp8xfp8'
)
l1, l2 = deep_gemm.transform_weights_for_mega_moe_inference(l1_weights, l2_weights)

buffer.x[:num_tokens].copy_(x[0])
buffer.x_sf[:num_tokens].copy_(x[1])
buffer.topk_idx[:num_tokens].copy_(topk_idx)
buffer.topk_weights[:num_tokens].copy_(topk_weights)

# Run the fused mega MoE kernel
y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
deep_gemm.fp8_fp4_mega_moe_inference(
    y, l1, l2, buffer,
    activation_alpha=1.0,
    activation_beta=0.0,
)
```

The fused SwiGLU computes `gate * sigmoid(activation_alpha * gate) * (up + activation_beta)`.

For the FP8/FP4 Mega MoE kernel path, set `activation='situ'` to select SiTU.
In that mode, `activation_alpha` is the gate tanh scale, so the gate branch is
`activation_alpha * tanh(gate / activation_alpha) * sigmoid(gate)`. A positive
`activation_beta` is the linear/up tanh scale and changes the up branch to
`activation_beta * tanh(up / activation_beta)`; the default `0.0` leaves the up
branch unchanged, matching an unset `situ_linear_beta` in FlashInfer.
`activation_alpha` must be positive, and `activation_clamp` applies only to
SwiGLU.

On SM100, the legacy `fp8_fp4_mega_moe` API selects the fork extension when the
buffer is allocated with `activation='relu2'` or `with_post_expert_norm=True`.
`FP8_FP4_MEGA_MOE_ACTIVATIONS` lists supported activations for this SM100 API.
An extension buffer continues to select the extension on launches that omit the norm scales.
For ReLU² the L1 weights have `intermediate_hidden` rows without gate/up
interleaving. Both widths must be multiples of 256 and
`intermediate_hidden <= 8192`. Use the same activation for the buffer, weight
transform and launch.

With `with_post_expert_norm=True`, pass `post_expert_norm_scales` (contiguous,
16-byte-aligned FP32 `[num_local_experts + has_shared, hidden]`) and a finite,
positive `post_expert_norm_eps` to the launch. Each route is RMS-normalized
before the weighted sum and uses its own post-RMS scale. Unlike
`post_expert_norm_gamma` on BF16 and NVFP4, the scale is excluded from the
squared norm. The optional final row scales the whole shared expert output.

For BF16 shared experts with ReLU², set `shared_dtype=torch.bfloat16` on the
buffer, pass the two BF16 shared weights directly, and supply the contiguous,
16-byte-aligned BF16 input as `x_bf16`. Its address must stay stable during
CUDA graph replay.

On SM90, `fp8_fp4_mega_moe` takes FP4 or FP8 routed weights (`mma_type='fp8xfp4'` or `'fp8xfp8'`) with `swiglu` or `swiglustep` only.
Its recipe is `(1, 1, 128)`, the default there: `buffer.x_sf` holds one FP32 scale `amax / 448` per 128 channels, as the bits of each word.
FP8 routed and shared weights take `float32` 128x128 block scales, `[E, N / 128, K / 128]`, through `transform_weights_for_mega_moe`.
`transform_weights_for_mega_moe` also re-encodes the weights and SF for SM90, first raises FP4 groups more than 11 exponents below their row maximum (re-rounding their codes), then asserts that the SF exponents of each FP4 weight row span at most 11; 32-element groups with all-zero codes are exempt (without the weights, only 128-channel blocks whose 4 exponents are all 0), and rows with a maximum exponent below 7 (such as zero padding) get a zero scale.

For SM90 FP8 prefill with zero or one shared expert, pass `mma_type='fp8xfp8', split_stages=True` to
`get_symm_buffer_for_mega_moe` on all ranks. At `BLOCK_M=128` the first kernel handles dispatch, routed FC1
and the shared expert. The second runs routed FC2 and combine. This costs one extra launch and a local
pool for all routed FP8 intermediates and FP32 scales, including per-expert padding. The buffer allocates
the pool once, even when smaller tiles use the original single kernel. The flag defaults to `False`.
Use the same `num_tokens_for_block_m` on all ranks when their token counts differ.

Without a shared expert, both stages use 128×256×128 tiles when `hidden` is divisible by 512,
`intermediate_hidden` is divisible by 256, and there are at most 64 ranks.
One FC1 tile then produces a full 128-channel scale group after SwiGLU. For `hidden=4096`,
each dispatch warp pulls a full row and can publish up to eight rows together when the ring has room.
Other supported two-stage configurations use 128×128 tiles.

For the full example with multi-process setup and benchmarking, please refer to `tests/test_mega_moe_inference.py` (the `_inference` names); `tests/test_mega_moe_ext.py` checks the legacy names against a PyTorch reference.

For native NVFP4 routed experts with fused MXFP8 or BF16 shared experts, use
`NVFP4SymmBuffer(...)` and `deep_gemm.nvfp4_mega_moe`; `deep_gemm.fp4_fp4_mega_moe` runs the same kernel with
per-expert gate/up and down-projection input scales, the post-expert norm and TRT-LLM weights.
Set `shared_dtype=torch.bfloat16` on the buffer for BF16 shared experts.
See [NVFP4 MegaMoE](AI/nvfp4-mega-moe.md) for scale layouts, global scales,
and the correctness test of both APIs in `tests/test_nvfp4_mega_moe.py`.

#### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the maximum SM count to use
- `deep_gemm.set_tc_util` / `get_tc_util`: set/get an approximated tensor core utilization ratio
- `deep_gemm.set_pdl` / `get_pdl`: enable/disable Programmatic Dependent Launch (PDL)
- `deep_gemm.use_deterministic_algorithms`: enable/disable deterministic algorithms
- `deep_gemm.set_mk_alignment_for_contiguous_layout` / `get_mk_alignment_for_contiguous_layout`: set/get the group-level M/K alignment for contiguous layout
- `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout`: get the theoretical minimum M/K alignment
- `deep_gemm.set_ignore_compile_dims`: configure dimensions to ignore during JIT compilation
- `deep_gemm.set_block_size_multiple_of`: constrain block sizes to be multiples of a given value
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the required layout
- `deep_gemm.get_tma_aligned_size`: get the required TMA alignment size
- `deep_gemm.get_mn_major_tma_aligned_tensor`: get a MN-major TMA-aligned tensor
- `deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor`: get a MN-major TMA-aligned tensor (with packing FP32 into UE8M0)
- `deep_gemm.get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor`: K-grouped GEMM packing kernel

The library also provides some environment variables, which may be useful:

Each `DG_JIT_*` variable falls back to the corresponding global `DJ_JIT_*` variable when unset.

- General
    - `DG_JIT_DEBUG`: `0` or `1`, enable JIT debugging features, including compiler command and PTXAS output, load-time reporting, line info, and PTX/SASS dumps; `0` by default
    - `DG_PRINT_CONFIGS`: `0` or `1`, print selected configs for each shape, `0` by default
- JIT cache
    - `DG_JIT_CACHE_DIR`: string, cache directory (or a `:`-separated list of directories) for compiled kernels; lookup searches all paths front-to-back (first hit wins) and a cache miss compiles into the first path, `$HOME/.dj` by default
- Compiler selection
    - `DG_JIT_NVCC_COMPILER`: string, NVCC compiler path; otherwise CUDA is found through `CUDA_HOME`, `CUDA_PATH`, `which nvcc`, then `/usr/local/cuda`
    - `DG_JIT_CPP_STANDARD`: integer, C++ standard version, `20` by default
- Compiler output
    - `DG_JIT_PRINT_COMPILER_COMMAND`: `0` or `1`, print compilation commands, `0` by default
    - `DG_JIT_PTXAS_VERBOSE`: `0` or `1`, show detailed PTXAS output, `0` by default
    - `DG_JIT_CHECK_NO_SPILLS`: `0` or `1`, assert no register spills in compiled kernels, `0` by default
    - `DG_JIT_CHECK_NO_LOCAL_MEMORY`: `0` or `1`, assert no local memory usage in compiled kernels, `0` by default
    - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print kernel load time, `0` by default
- Debug and profiling
    - `DG_JIT_WITH_LINEINFO`: `0` or `1`, embed source line info for profiling tools, `0` by default
    - `DG_JIT_DUMP_ASM`: `0` or `1`, dump both PTX and SASS, `0` by default
    - `DG_JIT_DUMP_PTX`: `0` or `1`, dump PTX output, `0` by default
    - `DG_JIT_DUMP_SASS`: `0` or `1`, dump SASS output, `0` by default
    - `DG_COMM_KERNEL_DEBUG`: `0` or `1`, zero symmetric buffer before each Mega MoE call for debugging, `0` by default
    - `DG_USE_NVIDIA_TOOLS`: `0` or `1`, skip internal profiling when running under external NVIDIA tools, `0` by default
- Build options
    - `DG_SKIP_CUDA_BUILD`: `0` or `1`, skip CUDA extension build during installation, `0` by default
    - `DG_FORCE_BUILD`: `0` or `1`, force local build instead of downloading pre-built wheels, `0` by default

For additional examples and details, please refer to [the test code](tests) or review the corresponding Python documentation.

## Acknowledgement

DeepGEMM is inspired by the [CUTLASS](https://github.com/nvidia/cutlass) project. Thanks and respect to the developers!

## License

This code repository is released under [the MIT License](LICENSE).

## Citation

```bibtex
@misc{deepgemm2025,
      title={DeepGEMM: clean and efficient BLAS kernel library on GPU}, 
      author={Chenggang Zhao and Zhean Xu and Liang Zhao and Jiashi Li and Chenhao Xu and Anyi Xu and Shengyu Liu and Kexing Zhou and Kuai Yu},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/DeepGEMM}},
}
```

### Stepfun routed-expert activation

`bf16_mega_moe`, `fp8_fp4_mega_moe`, and `nvfp4_mega_moe` accept
`activation='swiglustep'` for `min(silu(gate), limit) * clamp(up, -limit, limit)`.
Use `activation_clamp=7`, `activation_alpha=1`, `activation_beta=0`, and
`num_shared_experts=0`. Shared experts are computed separately by the caller.
The default `swiglu` behavior is unchanged.
