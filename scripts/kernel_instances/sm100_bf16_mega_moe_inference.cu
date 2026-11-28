#include <deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_moe_inference_impl<
        1024,
        4096, 2048,
        256, 0,
        8,
        32, 128, 64,
        16,
        8192,
        6,
        4096, 1,
        128, 128, 256,
        148, 8,
        0x1.4p+3f,
        false,
        0x1p+0f,
        0x0p+0f,
        true,
        false,
        false
    >);
};
