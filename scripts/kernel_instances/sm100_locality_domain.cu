#include <deep_gemm/impls/sm100_locality_domain.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&locality_domain_probe_chase<32, 8, 4096>);
};
