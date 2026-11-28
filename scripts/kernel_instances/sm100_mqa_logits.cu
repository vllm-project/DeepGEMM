#include <deep_gemm/impls/sm100_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_mqa_logits<
        32, 128,
        false,
        4, 384, 128,
        3, 3, 3,
        148,
        128, 384,
        cutlass::float_e4m3_t, cutlass::bfloat16_t, nv_bfloat16
    >);
};
