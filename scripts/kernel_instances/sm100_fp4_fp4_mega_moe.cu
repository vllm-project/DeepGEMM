#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp4_fp4_mega_moe_impl<
        1024,
        4096, 2048,
        256, 0,
        8,
        32, 128, 256,
        16,
        128, 128,
        8192,
        8192,
        8,
        2048, 2,
        128, 128, 256,
        148, 8,
        0x1.4p+3f,
        true,
        false,
        false
    >);
};
