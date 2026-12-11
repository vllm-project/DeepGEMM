#pragma once

#include <cuda_bf16.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/ptx/math.cuh>

// Fork-only post-expert norm: shared `gamma` (BF16, NVFP4) or per-expert gain (FP8/FP4); both use `reduce_sum_sq` and `get_scale`.
//
// BF16 and NVFP4 use a shared `gamma` inside the RMS and on the reduced output:
//   y = gamma * sum_k(topk_weight_k * x_k * rsqrt(mean((x_k * gamma) ^ 2) + eps))
// `gamma` (FP32, `kHidden`) is applied before the RMS, so a zero-centered gain must already have its center added.
//   - GEMM2's epilogue writes one FP32 squared-norm partial per 128 output columns of each row next to the row
//     (`get_partial_sum_sq` and `store_partial`); the rows' readiness release publishes them with the rows
//   - the combine sums a row's partials (`reduce_sum_sq`), scales the row (`get_scale`) and applies `gamma` once to
//     the reduced FP32 sum (`apply_gamma`)
// FP8/FP4 writes partials of the unscaled row and applies a separate gain to each expert's output.
namespace deep_gemm::epilogue::post_expert_norm {

template <uint32_t kHidden>
static constexpr uint32_t kNumPartials = kHidden / 128;

#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)

// The squared norm of `x * gamma` over the 128 columns of one row a half warp owns, 8 BF16 values (`packed`) per lane;
// `gamma` points at the lane's first column. The result is valid in every lane of the half warp
CUTLASS_DEVICE float get_partial_sum_sq(const float4& packed, const float* gamma) {
    const auto* bf16_values = reinterpret_cast<const nv_bfloat162*>(&packed);
    float partial = 0.0f;
    #pragma unroll
    for (uint32_t q = 0; q < 4; ++ q) {
        const auto v = ptx::cvt_bf16x2_to_fp32x2(bf16_values[q]);
        const auto g = __ldg(reinterpret_cast<const float2*>(gamma + q * 2));
        const float x = v.x * g.x;
        const float y = v.y * g.y;
        partial += x * x + y * y;
    }
    const auto active = __activemask();
    #pragma unroll
    for (uint32_t offset = 8; offset > 0; offset >>= 1)
        partial += __shfl_xor_sync(active, partial, offset, 16);
    return partial;
}

// GEMM2 epilogue: the partial of columns `[n_idx, n_idx + 128)` of a row, into slot `topk_idx` of token `token_idx`
// of `norm_buffer` on rank `dst_rank_idx`; the half warp's `packed` values and `gamma` are as in `get_partial_sum_sq`
template <typename norm_buffer_t, typename sym_buffer_t>
CUTLASS_DEVICE void store_partial(const float4& packed, const float* gamma,
                                  const norm_buffer_t& norm_buffer,
                                  const uint32_t& topk_idx, const uint32_t& token_idx, const uint32_t& n_idx,
                                  const sym_buffer_t& sym_buffer, const uint32_t& dst_rank_idx,
                                  const uint32_t& lane_idx) {
    const float partial = get_partial_sum_sq(packed, gamma);
    if (lane_idx % 16 == 0) {
        auto* dst = norm_buffer.get_rank_buffer(topk_idx)
            .get_data_buffer(token_idx).template get_base_ptr<float>() + n_idx / 128;
        *sym_buffer.map(dst, dst_rank_idx) = partial;
    }
}

// Combine: the sum of a row's `kNumPartials` partials, valid in every lane of the warp
// NOTES: peers write the partials during the kernel, so they are read with coherent loads, after the rows' readiness
// acquire (and a warp sync) orders them
template <uint32_t kHidden>
CUTLASS_DEVICE float reduce_sum_sq(const float* partials, const uint32_t& lane_idx) {
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint32_t tile_idx = lane_idx; tile_idx < kNumPartials<kHidden>; tile_idx += 32)
        sum_sq += partials[tile_idx];
    return math::warp_reduce_sum<32>(sum_sq);
}

// Combine: the scale of a routed row, `rsqrt(sum_sq / kHidden + eps) * topk_weight`
template <uint32_t kHidden>
CUTLASS_DEVICE float get_scale(const float& sum_sq, const float& eps, const float& topk_weight) {
    return rsqrtf(sum_sq / static_cast<float>(kHidden) + eps) * topk_weight;
}

// Combine: lane `i < kNumTopk` gets slot `i`'s scale (`get_scale` with its `topk_weight`), other lanes keep their
// `topk_weight`. Slots outside `slot_mask` (a warp-uniform mask) are not read. Every slot's partial loads are issued
// before the warp reductions, so their latencies overlap
template <uint32_t kHidden, uint32_t kNumTopk, typename norm_buffer_t>
CUTLASS_DEVICE float get_slot_scales(const norm_buffer_t& norm_buffer, const uint32_t& token_idx,
                                     const uint32_t& slot_mask, const float& topk_weight, const float& eps,
                                     const uint32_t& lane_idx) {
    constexpr uint32_t kNumPartialsPerLane = math::constexpr_ceil_div(kNumPartials<kHidden>, 32u);
    float sum_sq[kNumTopk];
    #pragma unroll
    for (uint32_t i = 0; i < kNumTopk; ++ i) {
        const auto partials = norm_buffer.get_rank_buffer(i).get_data_buffer(token_idx).template get_base_ptr<float>();
        sum_sq[i] = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < kNumPartialsPerLane; ++ j) {
            const uint32_t tile_idx = j * 32 + lane_idx;
            if (((slot_mask >> i) & 1) and tile_idx < kNumPartials<kHidden>)
                sum_sq[i] += partials[tile_idx];
        }
    }
    float scale = topk_weight;
    #pragma unroll
    for (uint32_t i = 0; i < kNumTopk; ++ i) {
        const float slot_sum_sq = math::warp_reduce_sum<32>(sum_sq[i]);
        if (lane_idx == i)
            scale = get_scale<kHidden>(slot_sum_sq, eps, topk_weight);
    }
    return scale;
}

#if (__CUDA_ARCH__ >= 1000) or defined(__CLION_IDE__)
// Combine: `gamma` is shared by all slots, so it multiplies the reduced FP32 sum of two columns once
CUTLASS_DEVICE float2 apply_gamma(const float2& value, const float* gamma) {
    return __fmul2_rn(value, __ldg(reinterpret_cast<const float2*>(gamma)));
}
#endif

#endif

} // namespace deep_gemm::epilogue::post_expert_norm
