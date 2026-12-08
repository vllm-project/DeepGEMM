# NVFP4 MegaMoE with MXFP8 or BF16 shared experts

`deep_gemm.nvfp4_mega_moe` runs dispatch, routed gate/up GEMM, SwiGLU,
activation quantization, down GEMM, shared experts, and combine in one persistent
SM100/SM103 kernel. Its implementation and launcher are separate from the
MXFP8 and SiTU implementations:

- `deep_gemm/include/deep_gemm/impls/sm100_nvfp4_mega_moe.cuh`
- `csrc/jit_kernels/impls/sm100_nvfp4_mega_moe.hpp`

The host API, buffer layout, tuning heuristics, PTX helper, Python buffer/API,
and quantization utilities also live in dedicated NVFP4 files. The existing
MegaMoE API, heuristics, layout, Python module, and math/PTX helpers remain
unchanged from upstream. Integration only adds native registration and Python
exports, so upstream rebases do not have to merge NVFP4 branches into those files
(see [Mega MoE: upstream files and fork files](mega-moe-fork.md)).

The same kernel also runs `deep_gemm.fp4_fp4_mega_moe` (see [FP4 x FP4 API](#fp4-x-fp4-api)), with
the fork-only headers it shares with the fork BF16 kernel:

- `deep_gemm/include/deep_gemm/scheduler/mega_moe/decode_shaped.cuh`: upstream's scheduler with the
  decode-shaped L1 rule below
- `deep_gemm/include/deep_gemm/epilogue/post_expert_norm.cuh`: the post-expert norm
- `deep_gemm/include/deep_gemm/layout/trtllm_weights.cuh` and `csrc/jit_kernels/impls/trtllm_weights.hpp`:
  TRT-LLM weights

Routed GEMMs use native `tcgen05.mma.kind::mxf4nvf4.block_scale.block16`:
packed E2M1 operands and E4M3 block scales. Shared GEMMs use MXFP8 E4M3 operands
and UE8M0 scales per 32 elements by default. `shared_dtype=torch.bfloat16`
selects native BF16 shared GEMMs with BF16 input, weights, and intermediate
activations, without shared-expert FP8 quantization. Output is BF16. Shared
experts use their own input, so they do not inherit routed-input FP4 error.

## Preparation and API

`deep_gemm.nvfp4_mega_moe` calls its own native `_C.nvfp4_mega_moe` entry
point, with a fixed per-16 NVFP4 recipe and SwiGLU activation. It does not
route through `fp8_fp4_mega_moe`. The existing FP8/FP4 API retains its per-32
recipe and original arguments; NVFP4 global scales and BF16 shared weights
are specific to the new entry point.

Create `deep_gemm.NVFP4SymmBuffer(..., num_shared_experts=1)` and populate:

```python
buffer = deep_gemm.NVFP4SymmBuffer(
    group, num_experts, max_tokens_per_rank, topk, hidden, intermediate_hidden,
    num_shared_experts=1,
    shared_dtype=torch.bfloat16,  # torch.float8_e4m3fn selects MXFP8 (the default)
)
```

| View | Logical contents | Dtype and shape |
| --- | --- | --- |
| `x` | Routed input, two E2M1 values per byte, low nibble first | int8 `[capacity, H/2]` |
| `x_sf` | Four E4M3 block-scale bytes per int32 | int32 `[capacity, H/64]`, row major |
| `shared_l1_acts` | Independently quantized MXFP8 input | float8_e4m3fn `[capacity, H]` |
| `shared_l1_acts_sf` | Per-32 UE8M0 input scales | int32, MN major with padded UTCCP rows |
| `topk_idx` | Global expert indices; `-1` masks a route | int64 `[capacity, topk]` |
| `topk_weights` | Routing weights | float32 `[capacity, topk]` |

For BF16 shared experts, pass `shared_dtype=torch.bfloat16` to `NVFP4SymmBuffer`.
`shared_l1_acts` and `shared_l2_acts` then have dtype BF16 and logical shapes
`[capacity, H]` and `[capacity, I*num_shared_experts]`; their SF views are
`None`. Copy the original BF16 input into `shared_l1_acts`. Pass BF16 weight
tensors directly to `transform_weights_for_mega_moe` and `nvfp4_mega_moe`
(not `(weight, scale)` pairs). Do not quantize shared weights or intermediate
activations. MXFP8 remains the default and its API is unchanged.

Only the first `M` input and routing rows are consumed. Capacity is rounded up
by `NVFP4SymmBuffer`; `M` comes from the output tensor. Shared SF row packing depends
on `get_block_m_for_nvfp4_mega_moe(...)`. For logical row `r`, with `i = r % block_m`,
the physical row is
`(r // block_m) * align(block_m, 128) + (i // 128) * 128 + (i % 32) * 4 + (i % 128) // 32`.
Repack shared input SF if the selected block M changes. With `num_tokens_for_block_m` (for example the mean tokens
per rank under data-parallel attention), the kernel config follows that count instead of `M`, so the packing must
use `get_block_m_for_nvfp4_mega_moe` of the same value.

Routed weights are pairs `(packed_values, packed_scales)` with logical shapes
`[local_experts, 2*I, H]` and `[local_experts, H, I]`. Values have half the
logical final dimension. Scales have final dimension `K/64` and MN-major
strides `(N*K/64, 1, N)`. Shared weights are the corresponding 2D MXFP8 pairs,
with shared intermediate width `I * num_shared_experts` and scale width `K/128`.
Call `transform_weights_for_mega_moe(w1, w2)` on each pair of weight tensors;
it interleaves gate/up and packs SF rows for UTCCP.

```python
routed_w1, routed_w2 = deep_gemm.transform_weights_for_mega_moe(w1, w2)
shared_w1, shared_w2 = deep_gemm.transform_weights_for_mega_moe(sw1, sw2)
deep_gemm.nvfp4_mega_moe(
    y, routed_w1, routed_w2, buffer,
    shared_l1_weights=shared_w1,
    shared_l2_weights=shared_w2,
    activation_clamp=7.0, activation_alpha=1.702, activation_beta=1.0,
    l1_alpha=l1_global_products, l2_alpha=l2_global_products,
    l2_activation_scale=mid_global_scale,
)
```

NVFP4 dequantization is `E2M1_value * E4M3_block_scale * global_scale`.
The optional `l1_alpha` and `l2_alpha` are contiguous CUDA float32 vectors,
one entry per local expert, containing activation-global × weight-global
dequantization scales for each GEMM. They multiply FP32 accumulators before
BF16 rounding. `l2_activation_scale` controls the fused intermediate quantizer
and must also be included in `l2_alpha`. All default to one. Input global
scaling must be consistent across ranks when using per-expert L1 products.

`per_token_cast_to_nvfp4` and `cast_back_from_nvfp4` are PyTorch reference
helpers in `deep_gemm.utils.nvfp4` for preparation and testing.
The block quantizer rounds E4M3 scales
to nearest, clamps them to `[2^-9, 448]`, and rounds/saturates E2M1 values.
Global scales should be calibrated to avoid block-scale underflow/saturation.

SwiGLU is `gate * sigmoid(alpha * gate) * (up + beta)`, with the existing
MegaMoE BF16 rounding and clamp semantics. Unlike the MXFP8 and BF16 MegaMoE
paths, the routed intermediate is quantized without routing weights: combine
multiplies each routed BF16 L2 output by its top-k weight on the source rank and
accumulates in FP32, and the shared output enters combine with unit weight. The
per-16 E4M3 block scale is per token, so the weight placement does not change
block-relative error, but an unweighted intermediate keeps `l2_activation_scale`
calibrated on the down-projection input and avoids E4M3 scale saturation when
weights exceed one (for example, a routed scaling factor folded into them).
This is a layer kernel; it does not compute routing scores or load model
checkpoints. NVFP4 SiTU is not implemented.

## Verification

`tests/test_nvfp4_mega_moe.py` checks `nvfp4_mega_moe` (`--mma-type nvfp4`) and `fp4_fp4_mega_moe`
(`--mma-type fp4xfp4`) against a PyTorch reference, laid out as upstream's `tests/test_mega_moe_inference.py`. The
reference decodes the FP4/FP8 operands, runs FP32 GEMMs, and reproduces the BF16 roundings, the L2 input
requantization, the activation, the routing, the post-expert norm and the shared expert. Each rank's experts run on
every rank's tokens. The test checks expert counts, finite outputs, bit-identical relaunches, TRT-LLM weights
bitwise against native ones, and a relative L2 error below 5e-3 (2e-2 for every row). Multi-node runs require a
common NVLink fabric domain and an extension built for the allocated machines.

```bash
# MiniMax M3 shapes, MXFP8 shared expert, per-expert alphas and an L2 activation scale
PYTHONPATH=. python tests/test_nvfp4_mega_moe.py --num-processes 4 --num-max-tokens-per-rank 1024 \
  --hidden 6144 --intermediate-hidden 3072 --num-experts 128 --num-topk 4 --num-shared-experts 1 \
  --activation-alpha 1.702 --activation-beta 1 --activation-clamp 7 --alphas 1 --l2-input-scales 1
# FP4 x FP4 with per-expert scales, the post-expert norm and TRT-LLM weights (needs FlashInfer)
PYTHONPATH=. python tests/test_nvfp4_mega_moe.py --num-processes 4 --mma-type fp4xfp4 --num-max-tokens-per-rank 1024 \
  --alphas 1 --l2-input-scales 1 --post-expert-norm 1 --weight-layout trtllm
```

## Tuning

`DG_NVFP4_MOE_BLOCK_M` and `DG_NVFP4_MOE_BLOCK_K` override tile selection for
tuning. Supported M tiles are 16, 32, 64, 128, 192, 240; K is 128 or 256.
They affect NVFP4 only, and the M override is reflected by the shared-SF
layout query.

The BF16 shared specialization uses half the routed K tile per pipeline stage,
so BF16 storage does not reduce the number of routed pipeline stages. Shared
GEMMs still cover the complete K dimension. For A/B experiments,
`DG_NVFP4_MOE_SHARED_FULL_K=1` restores the larger shared K tile and storage
footprint; it does not change arithmetic precision or the layer operation.

Each launch also selects three kernel variants. None changes the output bits:

- Compact dispatch: only the SMs that own input tokens take part in the
  barrier-free count exchange (`max(1, ceil(num_tokens / tokens_per_SM))` of
  them; SM 0 always joins, so empty launches still publish zero counts). Once
  every SM owns tokens it is the full exchange. Used at every token count.
- Batched scale-factor pulls: each token's scale factors are pulled in one
  remote round trip. Used for decode-shaped launches, and for larger launches
  when `intermediate_hidden` is at most 2048, where the token pulls stay on the
  critical path. With longer L1 GEMMs, the pulls are hidden and batching costs
  about 1%.
- Decode-shaped: when the expected tokens per expert plus one standard
  deviation fit in one M block, routed weight tiles are loaded evict-first
  because each is read once. Tiles of at most 64 rows also claim all L1 tasks
  before L2 tasks. With more M blocks per expert, an expert's blocks reuse the
  weight tiles from L2, so this variant stays off.

`DG_NVFP4_MOE_COMPACT_DISPATCH`, `DG_NVFP4_MOE_BATCHED_SF_PULLS`, and
`DG_NVFP4_MOE_DECODE_SHAPED` set to 0 or 1 override these choices for tuning.
`DG_PRINT_CONFIGS=1` prints the selection.

## FP4 x FP4 API

`deep_gemm.fp4_fp4_mega_moe` is the second API of this kernel, for checkpoints with per-projection global scales
(e.g. modelopt NVFP4) and Muse Spark. Its buffer is `deep_gemm.SymmBuffer(..., mma_type='fp4xfp4')`, an
`FP4SymmBuffer` (`x` as packed `uint8`, `x_sf` with 4 E4M3 per `int`, `topk_idx`, `topk_weights`); it has room for
the post-expert norm partials, and fits inside the `bf16xbf16` buffer of the same shape (`base=`). Compared with
`nvfp4_mega_moe`, it takes:

- `l1_alphas`: FP32 `(num_local_experts, 2)` gate and up scales, multiplied before BF16 rounding and the activation
  (`nvfp4_mega_moe`'s `(num_local_experts, )` `l1_alpha` scales both)
- `a2_scales`: FP32 `(num_local_experts, )` down-projection input scales (modelopt's `input_scale`): the
  intermediate quantization divides by them and the kernel folds them into the L2 alpha (`nvfp4_mega_moe` takes one
  `l2_activation_scale`, already folded into `l2_alpha` by the caller)
- BF16 shared experts with `x_bf16`, the caller's BF16 input (instead of a copy into the buffer)
- `post_expert_norm_gamma` / `post_expert_norm_eps`: every routed expert's output is RMS-normalized before the top-k
  weighted reduction (no shared experts)
- `weight_layout='trtllm'`: TRT-LLM's shuffled `[up; gate]` weights and block-swizzled scales (hidden sizes
  divisible by 256, the post-expert norm, no shared experts); bitwise equal to the same weights in the native layout
- SwiGLU with `activation_clamp` only (`activation_alpha = 1`, `activation_beta = 0`)

The routed top-k weight is applied in FP32 in the combine, as for `nvfp4_mega_moe`. Before the merge, FP4 x FP4 ran
its own kernel, which applied it in the L2 epilogue, before BF16 rounding (outputs differ by up to about 3e-3
relative L2). That kernel also produced wrong outputs with a BF16 shared expert from about 512 tokens per rank.
`tests/test_nvfp4_mega_moe.py --mma-type fp4xfp4` checks this API against the reference.

