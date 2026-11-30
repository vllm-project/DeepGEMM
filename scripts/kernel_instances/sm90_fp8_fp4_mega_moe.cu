#define DG_NO_DEVICE_PRINTF
#define DG_DEVICE_ASSERT(cond) do { if (not (cond)) { asm("trap;"); __builtin_unreachable(); } } while (0)
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_mega_moe_impl<
        1920,
        4096, 2048,
        288, 0,
        8,
        32, 128, 128,
        32,
        128,
        11520,
        184320,
        9,
        4096,
        128, 128, 256,
        132, 8,
        0x1.4p+3f,
        false,
        0x1p+0f,
        0x0p+0f,
        true,
        true,
        true
    >);
};
