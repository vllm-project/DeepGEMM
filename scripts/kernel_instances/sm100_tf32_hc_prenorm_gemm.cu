#include <deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_tf32_hc_prenorm_gemm_impl<
        24, 20480,
        64, 32, 64,
        4,
        128,
        12,
        128, 128,
        nv_bfloat16
    >);
};
