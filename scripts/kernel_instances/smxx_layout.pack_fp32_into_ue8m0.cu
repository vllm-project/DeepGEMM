#include <deep_gemm/impls/smxx_layout.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&pack_fp32_into_ue8m0<
        1, 512, 128, 16, true, false
    >);
};
