#include <deep_gemm/impls/sm120_fp4_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp4_mqa_logits<
        32, 128, true,
        4, 128, 2, 5,
        170, 128, 256, float
    >);
};
