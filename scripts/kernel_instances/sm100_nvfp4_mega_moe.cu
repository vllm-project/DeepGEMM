#include <deep_gemm/impls/sm100_nvfp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_nvfp4_mega_moe_impl<
        1024,
        4096, 2048,
        256, 0,
        8,
        32, 128, 128,
        16,
        128, 128,
        8192,
        8192,
        8,
        2048,
        128, 128, 256,
        148, 8,
        0x1.4p+3f,
        false,
        0x1p+0f,
        0x0p+0f,
        true,
        cutlass::float_e2m1_t, cutlass::float_e4m3_t,
        128,
        true,
        true,
        true,
        false
    >);
};
