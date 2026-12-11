#pragma once

#include <deep_gemm/common/math.cuh>

namespace deep_gemm::math {

template <bool kFastMath>
CUTLASS_DEVICE float2 situ_sigmoid_f32x2(const float2& values) {
    const auto exponentials = make_float2(
        kFastMath ? __expf(-values.x) : expf(-values.x),
        kFastMath ? __expf(-values.y) : expf(-values.y));
#if defined(__CUDA_ARCH__) and __CUDA_ARCH__ >= 1000
    const auto denominators = __fadd2_rn({1.0f, 1.0f}, exponentials);
#else
    const auto denominators = make_float2(1.0f + exponentials.x, 1.0f + exponentials.y);
#endif
    if constexpr (kFastMath) {
        return {math::fast_rcp(denominators.x), math::fast_rcp(denominators.y)};
    } else {
        return {1.0f / denominators.x, 1.0f / denominators.y};
    }
}

template <bool kFastMath>
CUTLASS_DEVICE float2 situ_tanh_f32x2(const float2& values) {
    // Match FlashInfer: tanh(x) = 2 * sigmoid(2 * x) - 1.
#if defined(__CUDA_ARCH__) and __CUDA_ARCH__ >= 1000
    const auto sigmoid = situ_sigmoid_f32x2<kFastMath>(
        __fmul2_rn(values, {2.0f, 2.0f}));
    return __fadd2_rn(__fmul2_rn(sigmoid, {2.0f, 2.0f}), {-1.0f, -1.0f});
#else
    const auto sigmoid = situ_sigmoid_f32x2<kFastMath>({2.0f * values.x, 2.0f * values.y});
    return {2.0f * sigmoid.x - 1.0f, 2.0f * sigmoid.y - 1.0f};
#endif
}

} // namespace deep_gemm::math
