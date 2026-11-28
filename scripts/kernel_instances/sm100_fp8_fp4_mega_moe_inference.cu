#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<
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
        4096, 1,
        128, 128, 256,
        148, 8,
        0x1.4p+3f,
        false,
        0x1p+0f,
        0x0p+0f,
        false,
        true,
        false,
        cutlass::detail::float_e2m1_unpacksmem_t, nv_bfloat16
    >);
};
