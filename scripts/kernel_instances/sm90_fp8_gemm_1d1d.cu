#include <deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d1d_impl<
        0, 4096, 4096,
        1,
        128, 128, 128,
        128, 128,
        5,
        128, 256,
        2, true,
        132, GemmType::Normal,
        float
    >);
};
