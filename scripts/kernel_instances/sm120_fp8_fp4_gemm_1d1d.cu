#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        0, 4096, 4096,
        128, 128,
        1,
        128, 64, 128,
        128, 128,
        128,
        3,
        128, 256,
        170,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        false,
        false,
        false,
        true,
        false,
        128,
        1
    >);
};
