#pragma once

#include <algorithm>
#include <format>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../heuristics/sm120.hpp"

#include "sm120_epilogue.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

class SM120FP8FP4Gemm1D1DRuntime final {
public:
    struct Args {
        GemmDesc gemm_desc;
        GemmConfig gemm_config;
        deep_jit::cuda::LaunchOptions options;
        // TODO: move into descriptor
        EpilogueInput epilogue;
        int stride_c_m = 0;

        int gran_k_a, gran_k_b;
        bool is_fp4;
        bool b_is_fp4;
        bool a_is_fp4;
        bool k_grouped_constant_stride;
        int stride_cd_m;
        int stride_cd_n;
        int stride_cd_batch;
        int shape_cd_m = 0;

        void* gmem_d;
        void* gmem_c;
        void* gmem_a_ptr;
        void* gmem_b_ptr;
        void* gmem_workspace;
        void* grouped_layout;
        void* tensor_map_buffer;
        CUtensorMap tensor_map_a;
        CUtensorMap tensor_map_b;
        CUtensorMap tensor_map_sfa;
        CUtensorMap tensor_map_sfb;
        CUtensorMap tensor_map_cd;
        bool skip_padding = false;
    };

    static void compile_and_launch(const std::string& tag, const Args& args) {
        // NOTES: unlike SM100, the SM120 kernel picks its MMA shape from the `kIsFP4`/`kBIsFP4`/
        //        `kAIsFP4` flags rather than from operand dtype strings, so the operand dtypes
        //        are not part of the template argument list.
        const auto kernel = jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        {}, {}, {},
        {}, {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        128, // kKAlignment
        {}
    >);
}};
)",
        get_compiled_dim(args.gemm_desc.m, 'm', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.n, 'n', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.k, 'k', args.gemm_desc.compiled_dims),
        args.gran_k_a, args.gran_k_b,
        args.gemm_desc.num_groups,
        args.gemm_config.layout.block_m, args.gemm_config.layout.block_n, args.gemm_config.layout.block_k,
        args.gemm_config.storage_config.swizzle_a_mode, args.gemm_config.storage_config.swizzle_b_mode,
        args.gemm_config.storage_config.swizzle_cd_mode,
        args.gemm_config.pipeline_config.num_stages,
        args.gemm_config.launch_config.num_tma_threads, args.gemm_config.launch_config.num_math_threads,
        args.gemm_config.launch_config.num_sms,
        to_string(args.gemm_desc.gemm_type), args.gemm_desc.with_accumulation,
        to_string(args.gemm_desc.cd_dtype),
        args.epilogue.type,
        args.is_fp4 ? "true" : "false",
        args.b_is_fp4 ? "true" : "false",
        args.a_is_fp4 ? "true" : "false",
        (args.gemm_desc.major_b == cute::UMMA::Major::K) ? "true" : "false",
        args.k_grouped_constant_stride ? "true" : "false",
        args.gemm_config.storage_config.store_block_m,
        args.gemm_config.split_k_factor,
        args.skip_padding ? "true" : "false"));

        // Launch
        // NOTES: `epilogue_type_t` is instantiated stateless (it adds no members over
        //        `EpilogueOperatorArgs`), so `args.epilogue.args` marshals as the runtime
        //        epilogue argument, the same way the SM100 launchers pass it.
        jit->launch(
            kernel, args.options,
            args.gmem_d, args.gmem_c,
            args.gmem_a_ptr, args.gmem_b_ptr,
            args.grouped_layout,
            args.tensor_map_buffer,
            args.gmem_workspace,
            args.gemm_desc.m, args.gemm_desc.n, args.gemm_desc.k,
            args.stride_cd_m, args.stride_cd_n, args.stride_cd_batch,
            args.shape_cd_m != 0 ? args.shape_cd_m : args.gemm_desc.m,
            args.epilogue.args, args.stride_c_m,
            args.tensor_map_a, args.tensor_map_b,
            args.tensor_map_sfa, args.tensor_map_sfb,
            args.tensor_map_cd
        );
    }
};

class SM120SplitKReduceRuntime final {
public:
    struct Args {
        GemmDesc gemm_desc;
        GemmConfig gemm_config;
        deep_jit::cuda::LaunchOptions options;
        int stride_cd_m;
        int stride_cd_n;
        std::optional<std::string> epilogue_type;
        void* gmem_d;
        void* workspace;
        void* gmem_c;
        int stride_c_m, stride_c_n;
    };

    static void compile_and_launch(const std::string& tag, const Args& args) {
        const auto kernel = jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm120_split_k_reduce.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm120_split_k_reduce_impl<{}, {}, {}>);
}};
)",
        to_string(args.gemm_desc.cd_dtype),
        args.gemm_config.split_k_factor,
        get_default_epilogue_type(args.epilogue_type)));

        // Launch
        jit->launch(
            kernel, args.options,
            args.gmem_d, args.workspace,
            args.gemm_desc.m, args.gemm_desc.n,
            args.stride_cd_m, args.stride_cd_n,
            args.gmem_c, args.stride_c_m, args.stride_c_n,
            false, 0.0f
        );
    }
};

static void sm120_split_k_reduce(const torch::stable::Tensor& workspace, const torch::stable::Tensor& d,
                                  const int& m, const int& n, const int& split_k,
                                  const int stride_cd_m, const int stride_cd_n,
                                  const bool with_accumulation,
                                  const std::optional<std::string>& epilogue_type = std::nullopt) {
    const int total = m * n;
    const int threads = 256;
    const int blocks = ceil_div(total, threads);

    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = 0, .num_groups = 1,
        .a_dtype = torch::headeronly::ScalarType::Float, .b_dtype = torch::headeronly::ScalarType::Float,
        .cd_dtype = d.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = with_accumulation,
        .num_sms = blocks,
        .tc_util = 100, .compiled_dims = ""
    };
    const auto config = GemmConfig {
        .split_k_factor = split_k
    };

    // The old `kWithAccumulation` template flag (accumulate onto D in place) is now a
    // runtime C operand: gmem_c = D with D's own strides reproduces it exactly.
    SM120SplitKReduceRuntime::compile_and_launch("sm120_split_k_reduce", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = 0,
            .grid_dim = dim3(blocks, 1, 1),
            .block_dim = dim3(threads, 1, 1),
            .cluster_dim = dim3(1, 1, 1),
        },
        .stride_cd_m = stride_cd_m,
        .stride_cd_n = stride_cd_n,
        .epilogue_type = epilogue_type,
        .gmem_d = d.mutable_data_ptr(),
        .workspace = workspace.mutable_data_ptr(),
        .gmem_c = with_accumulation ? d.mutable_data_ptr() : nullptr,
        .stride_c_m = with_accumulation ? stride_cd_m : 0,
        .stride_c_n = with_accumulation ? stride_cd_n : 0,
    });
}

static void sm120_fp8_fp4_gemm_1d1d(const torch::stable::Tensor& a, const torch::stable::Tensor& sfa,
                                    const torch::stable::Tensor& b, const torch::stable::Tensor& sfb,
                                    const std::optional<torch::stable::Tensor>& c,
                                    const torch::stable::Tensor& d,
                                    const int& m, const int& n, const int& k,
                                    const int& gran_k_a, const int& gran_k_b,
                                    const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                    const std::string& compiled_dims,
                                    const std::optional<std::string>& epilogue_type = std::nullopt,
                                    const bool swap_ab = false) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);

    const bool a_dt_fp4 = (a.scalar_type() == kPackedFP4);
    const bool b_dt_fp4 = (b.scalar_type() == kPackedFP4);
    const bool is_fp4 = a_dt_fp4 && b_dt_fp4;       // symmetric FP4xFP4 (k64)
    const bool b_is_fp4 = (!a_dt_fp4) && b_dt_fp4;  // FP8_A x FP4_B (k32 mixed)
    const bool a_is_fp4 = a_dt_fp4 && (!b_dt_fp4);  // FP4_A x FP8_B (k32 mixed, swapAB)

    auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = k, .num_groups = 1,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims,
        .max_gran_k = std::max(gran_k_a, gran_k_b),
        .cd_n_contiguous = !swap_ab  // strided-store epilogue (AB-swap output is transposed)
    };

    auto config = get_best_config<SM120ArchSpec>(desc);
    config.split_k_factor = SM120ArchSpec::get_split_k_factor(desc, config.layout);

    const auto& cd = d;
    const bool fp4_unpacked = !is_fp4;
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), 1,
                                              config.storage_config.swizzle_a_mode, 0, false, fp4_unpacked);
    // Mixed FP8xFP4: B uses 16U4_ALIGN16B (fp4_unpacked_smem=true) for .b4x16_p64 padded format
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), 1,
                                              config.storage_config.swizzle_b_mode, 0, false,
                                              b_is_fp4 ? true : fp4_unpacked);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k,
                                                 config.layout.block_m, gran_k_a, 1, 0);
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k,
                                                 config.layout.block_n, gran_k_b, 1, 0);
    const int d_n = static_cast<int>(d.size(-1));
    const int d_stride = static_cast<int>(d.stride(-2));
    const int cd_store_m = config.storage_config.store_block_m > 0
        ? config.storage_config.store_block_m : config.layout.block_m;
    const auto tensor_map_cd = make_tma_cd_desc(d, m, d_n,
                                                cd_store_m, config.layout.block_n,
                                                d_stride, 1,
                                                config.storage_config.swizzle_cd_mode);

    const int split_k = config.split_k_factor;
    torch::stable::Tensor workspace;
    if (split_k > 1)
        workspace = torch::stable::new_empty(d, {split_k, m, n}, torch::headeronly::ScalarType::Float);

    // Compile and launch
    SM120FP8FP4Gemm1D1DRuntime::compile_and_launch("sm120_fp8_fp4_gemm_1d1d", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .epilogue = make_epilogue_input(m, n, epilogue_type),
        .gran_k_a = gran_k_a,
        .gran_k_b = gran_k_b,
        .is_fp4 = is_fp4,
        .b_is_fp4 = b_is_fp4,
        .a_is_fp4 = a_is_fp4,
        .k_grouped_constant_stride = false,
        .stride_cd_m = swap_ab ? static_cast<int>(d.stride(-1)) : d_stride,
        .stride_cd_n = swap_ab ? static_cast<int>(d.stride(-2)) : 0,
        .stride_cd_batch = 0,
        .gmem_d = d.mutable_data_ptr(),
        .gmem_c = c.has_value() ? cd.mutable_data_ptr() : nullptr,
        .gmem_a_ptr = nullptr,
        .gmem_b_ptr = nullptr,
        .gmem_workspace = split_k > 1 ? workspace.mutable_data_ptr() : nullptr,
        .grouped_layout = nullptr,
        .tensor_map_buffer = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb,
        .tensor_map_cd = tensor_map_cd,
    });

    if (split_k > 1) {
        const int reduce_stride_m = swap_ab ? static_cast<int>(d.stride(-1)) : d_stride;
        const int reduce_stride_n = swap_ab ? static_cast<int>(d.stride(-2)) : 1;
        sm120_split_k_reduce(workspace, d, m, n, split_k, reduce_stride_m, reduce_stride_n, c.has_value(), epilogue_type);
    }
}

static void sm120_k_grouped_fp8_fp4_gemm_1d1d(const torch::stable::Tensor& a, const torch::stable::Tensor& sfa,
                                               const torch::stable::Tensor& b, const torch::stable::Tensor& sfb,
                                               const std::optional<torch::stable::Tensor>& c,
                                               const torch::stable::Tensor& d,
                                               const int& m, const int& n,
                                               const std::vector<int>& ks, const torch::stable::Tensor& ks_tensor,
                                               const torch::stable::Tensor& tensor_map_buffer,
                                               const int& gran_k_a, const int& gran_k_b,
                                               const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                               const std::string& compiled_dims,
                                               const bool k_grouped_constant_stride = false,
                                               const int outer_stride_k_override = 0) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(c.has_value());

    const bool a_dt_fp4 = (a.scalar_type() == kPackedFP4);
    const bool b_dt_fp4 = (b.scalar_type() == kPackedFP4);
    const bool is_fp4 = a_dt_fp4 && b_dt_fp4;       // symmetric FP4xFP4 (k64)
    const bool b_is_fp4 = (!a_dt_fp4) && b_dt_fp4;  // FP8_A x FP4_B (k32 mixed)
    const bool a_is_fp4 = a_dt_fp4 && (!b_dt_fp4);  // FP4_A x FP8_B (k32 mixed, swapAB)
    const auto num_groups = static_cast<int>(ks.size());
    int first_k = 0, sum_k = 0, max_k = 0;
    int sum_sf_k_a = 0, sum_sf_k_b = 0;
    for (int i = 0; i < num_groups; ++i) {
        if (first_k == 0 and ks[i] != 0)
            first_k = ks[i];
        sum_k += ks[i];
        sum_sf_k_a += ceil_div(ks[i], gran_k_a * 4);
        sum_sf_k_b += ceil_div(ks[i], gran_k_b * 4);
        max_k = std::max(max_k, ks[i]);
        DG_HOST_ASSERT(ks[i] % 64 == 0);
    }

    const auto desc = GemmDesc {
        .gemm_type = GemmType::KGroupedContiguous,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = sum_k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims,
        .max_gran_k = std::max(gran_k_a, gran_k_b),
        .expected_m = m, .expected_n = n, .expected_k = max_k, .expected_num_groups = num_groups
    };
    auto config = get_best_config<SM120ArchSpec>(desc);
    // The vendored kernel's TMA-store epilogue writes full BLOCK_M tiles with no
    // boundary fallback; for m % BLOCK_M != 0 a group's tail tile would spill into the
    // next group's slab (D is one flat 2D descriptor, so TMA can only clamp at the
    // outermost M dim). Force the group-bounded scalar store path for such shapes.
    if (m % config.layout.block_m != 0)
        config.storage_config.swizzle_cd_mode = 0;

    const auto& cd = d;
    const bool fp4_unpacked = !is_fp4;
    const int effective_stride = (outer_stride_k_override > 0) ? outer_stride_k_override : first_k;
    const int outer_stride_k_a = is_fp4 ? (effective_stride / 2) : effective_stride;
    const int outer_stride_k_b = (is_fp4 || b_is_fp4) ? (effective_stride / 2) : effective_stride;
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, first_k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k, outer_stride_k_a, 1,
                                              config.storage_config.swizzle_a_mode, 0, false, fp4_unpacked);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, first_k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k, outer_stride_k_b, 1,
                                              config.storage_config.swizzle_b_mode, 0, false,
                                              b_is_fp4 ? true : fp4_unpacked);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, sum_sf_k_a * gran_k_a * 4,
                                                 config.layout.block_m, gran_k_a, 1, 0);
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, sum_sf_k_b * gran_k_b * 4,
                                                 config.layout.block_n, gran_k_b, 1, 0);
    const int cd_store_m = config.storage_config.store_block_m > 0
        ? config.storage_config.store_block_m : config.layout.block_m;
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                cd_store_m, config.layout.block_n,
                                                n, num_groups,
                                                config.storage_config.swizzle_cd_mode);

    // Compile and launch
    SM120FP8FP4Gemm1D1DRuntime::compile_and_launch("sm120_k_grouped_fp8_fp4_gemm_1d1d", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .gran_k_a = gran_k_a,
        .gran_k_b = gran_k_b,
        .is_fp4 = is_fp4,
        .b_is_fp4 = b_is_fp4,
        .a_is_fp4 = a_is_fp4,
        .k_grouped_constant_stride = k_grouped_constant_stride,
        .stride_cd_m = n,
        .stride_cd_n = 0,
        .stride_cd_batch = 0,
        .gmem_d = d.mutable_data_ptr(),
        .gmem_c = cd.mutable_data_ptr(),
        .gmem_a_ptr = a.mutable_data_ptr(),
        .gmem_b_ptr = b.mutable_data_ptr(),
        .gmem_workspace = nullptr,
        .grouped_layout = ks_tensor.mutable_data_ptr(),
        .tensor_map_buffer = tensor_map_buffer.mutable_data_ptr(),
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb,
        .tensor_map_cd = tensor_map_cd,
    });
}

static void sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d(const torch::stable::Tensor& a, const torch::stable::Tensor& sfa,
                                                         const torch::stable::Tensor& b, const torch::stable::Tensor& sfb,
                                                         const torch::stable::Tensor& d,
                                                         const torch::stable::Tensor& grouped_layout,
                                                         const int& num_groups, const int& m, const int& n, const int& k,
                                                         const int& gran_k_a, const int& gran_k_b,
                                                         const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                                         const std::string& compiled_dims,
                                                         const bool& use_psum_layout,
                                                         const std::optional<int>& expected_m_for_psum_layout,
                                                         const bool ensure_zero_padding) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);

    const auto gemm_type = use_psum_layout ?
        GemmType::MGroupedContiguousWithPsumLayout : GemmType::MGroupedContiguous;

    if (expected_m_for_psum_layout)
        DG_HOST_ASSERT(use_psum_layout);

    const bool a_dt_fp4 = (a.scalar_type() == kPackedFP4);
    const bool b_dt_fp4 = (b.scalar_type() == kPackedFP4);
    const bool is_fp4 = a_dt_fp4 && b_dt_fp4;       // symmetric FP4xFP4 (k64)
    const bool b_is_fp4 = (!a_dt_fp4) && b_dt_fp4;  // FP8_A x FP4_B (k32 mixed)
    const bool a_is_fp4 = a_dt_fp4 && (!b_dt_fp4);  // FP4_A x FP8_B (k32 mixed, swapAB)

    const auto desc = GemmDesc {
        .gemm_type = gemm_type,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = false,
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims,
        .max_gran_k = std::max(gran_k_a, gran_k_b),
        .expected_m = expected_m_for_psum_layout.value_or(m),
        .expected_n = n, .expected_k = k,
        .expected_num_groups = expected_m_for_psum_layout.has_value() ? num_groups : 1
    };
    const auto config = get_best_config<SM120ArchSpec>(desc);

    const bool fp4_unpacked = !is_fp4;
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), 1,
                                              config.storage_config.swizzle_a_mode, 0, false, fp4_unpacked);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), num_groups,
                                              config.storage_config.swizzle_b_mode, 0, false,
                                              b_is_fp4 ? true : fp4_unpacked);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k,
                                                 config.layout.block_m, gran_k_a, 1, 0);
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k,
                                                 config.layout.block_n, gran_k_b, num_groups, 0);
    const int cd_store_m = config.storage_config.store_block_m > 0
        ? config.storage_config.store_block_m : config.layout.block_m;
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                cd_store_m, config.layout.block_n,
                                                static_cast<int>(d.stride(-2)), 1,
                                                config.storage_config.swizzle_cd_mode);

    // Compile and launch
    SM120FP8FP4Gemm1D1DRuntime::compile_and_launch("sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .gran_k_a = gran_k_a,
        .gran_k_b = gran_k_b,
        .is_fp4 = is_fp4,
        .b_is_fp4 = b_is_fp4,
        .a_is_fp4 = a_is_fp4,
        .k_grouped_constant_stride = false,
        .stride_cd_m = static_cast<int>(d.stride(-2)),
        .stride_cd_n = 0,
        .stride_cd_batch = 0,
        .gmem_d = d.mutable_data_ptr(),
        .gmem_c = nullptr,
        .gmem_a_ptr = nullptr,
        .gmem_b_ptr = nullptr,
        .gmem_workspace = nullptr,
        .grouped_layout = grouped_layout.mutable_data_ptr(),
        .tensor_map_buffer = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb,
        .tensor_map_cd = tensor_map_cd,
        .skip_padding = !ensure_zero_padding && b_is_fp4 && !use_psum_layout,
    });
}

static void sm120_m_grouped_fp8_fp4_gemm_masked_1d1d(const torch::stable::Tensor& a, const torch::stable::Tensor& sfa,
                                                     const torch::stable::Tensor& b, const torch::stable::Tensor& sfb,
                                                     const torch::stable::Tensor& d,
                                                     const torch::stable::Tensor& masked_m,
                                                     const int& num_groups, const int& m, const int& n, const int& k,
                                                     const int& expected_m,
                                                     const int& gran_k_a, const int& gran_k_b,
                                                     const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                                     const std::string& compiled_dims) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);

    const bool a_dt_fp4 = (a.scalar_type() == kPackedFP4);
    const bool b_dt_fp4 = (b.scalar_type() == kPackedFP4);
    const bool is_fp4 = a_dt_fp4 && b_dt_fp4;       // symmetric FP4xFP4 (k64)
    const bool b_is_fp4 = (!a_dt_fp4) && b_dt_fp4;  // FP8_A x FP4_B (k32 mixed)
    const bool a_is_fp4 = a_dt_fp4 && (!b_dt_fp4);  // FP4_A x FP8_B (k32 mixed, swapAB)

    const auto desc = GemmDesc {
        .gemm_type = GemmType::MGroupedMasked,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = false,
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims,
        .max_gran_k = std::max(gran_k_a, gran_k_b),
        .expected_m = expected_m, .expected_n = n, .expected_k = k, .expected_num_groups = num_groups
    };
    auto config = get_best_config<SM120ArchSpec>(desc);
    // The vendored kernel's TMA-store epilogue writes full BLOCK_M tiles with no
    // masked-boundary fallback; for m % BLOCK_M != 0 a boundary tile would spill into
    // the next group's rows (groups are interior to the flat M dim, so TMA cannot
    // clamp them). Force the masked-aware scalar store path for such shapes.
    if (m % config.layout.block_m != 0)
        config.storage_config.swizzle_cd_mode = 0;

    const bool fp4_unpacked = !is_fp4;
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), num_groups,
                                              config.storage_config.swizzle_a_mode, 0, false, fp4_unpacked);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), num_groups,
                                              config.storage_config.swizzle_b_mode, 0, false,
                                              b_is_fp4 ? true : fp4_unpacked);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k,
                                                 config.layout.block_m, gran_k_a, num_groups, 0);
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k,
                                                 config.layout.block_n, gran_k_b, num_groups, 0);
    const int cd_store_m = config.storage_config.store_block_m > 0
        ? config.storage_config.store_block_m : config.layout.block_m;
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                cd_store_m, config.layout.block_n,
                                                static_cast<int>(d.stride(-2)), num_groups,
                                                config.storage_config.swizzle_cd_mode);

    // Compile and launch
    SM120FP8FP4Gemm1D1DRuntime::compile_and_launch("sm120_m_grouped_fp8_fp4_gemm_masked_1d1d", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .gran_k_a = gran_k_a,
        .gran_k_b = gran_k_b,
        .is_fp4 = is_fp4,
        .b_is_fp4 = b_is_fp4,
        .a_is_fp4 = a_is_fp4,
        .k_grouped_constant_stride = false,
        .stride_cd_m = n,
        .stride_cd_n = 0,
        .stride_cd_batch = 0,
        .gmem_d = d.mutable_data_ptr(),
        .gmem_c = nullptr,
        .gmem_a_ptr = nullptr,
        .gmem_b_ptr = nullptr,
        .gmem_workspace = nullptr,
        .grouped_layout = masked_m.mutable_data_ptr(),
        .tensor_map_buffer = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb,
        .tensor_map_cd = tensor_map_cd,
    });
}

static void sm120_fp8_fp4_bmm(const torch::stable::Tensor& a, const torch::stable::Tensor& sfa,
                              const torch::stable::Tensor& b, const torch::stable::Tensor& sfb,
                              const std::optional<torch::stable::Tensor>& c,
                              const torch::stable::Tensor& d,
                              const int& batch_size, const int& m, const int& n, const int& k,
                              const int& gran_k_a, const int& gran_k_b,
                              const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                              const std::string& compiled_dims,
                              const bool swap_ab = false) {
    // Requires K-major operands; callers .contiguous() (MN-major scalar path is ~3x slower).
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);

    const bool a_dt_fp4 = (a.scalar_type() == kPackedFP4);
    const bool b_dt_fp4 = (b.scalar_type() == kPackedFP4);
    const bool is_fp4 = a_dt_fp4 && b_dt_fp4;       // symmetric FP4xFP4 (k64)
    const bool b_is_fp4 = (!a_dt_fp4) && b_dt_fp4;  // FP8_A x FP4_B (k32 mixed)
    const bool a_is_fp4 = a_dt_fp4 && (!b_dt_fp4);  // FP4_A x FP8_B (k32 mixed, swapAB)

    const auto desc = GemmDesc {
        .gemm_type = GemmType::Batched,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = k, .num_groups = batch_size,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims,
        .max_gran_k = std::max(gran_k_a, gran_k_b),
        .cd_n_contiguous = !swap_ab  // strided-store epilogue (AB-swap output is transposed)
    };
    const auto config = get_best_config<SM120ArchSpec>(desc);

    const auto& cd = d;
    const bool fp4_unpacked = !is_fp4;
    const auto tensor_map_a = make_tma_3d_desc(a, k, m, batch_size,
                                               config.layout.block_k, config.storage_config.load_block_m, 1,
                                               a.stride(1), a.stride(0),
                                               config.storage_config.swizzle_a_mode, 0, false, fp4_unpacked);
    const auto tensor_map_b = make_tma_3d_desc(b, k, n, batch_size,
                                               config.layout.block_k, config.storage_config.load_block_n, 1,
                                               b.stride(1), b.stride(0),
                                               config.storage_config.swizzle_b_mode, 0, false,
                                               b_is_fp4 ? true : fp4_unpacked);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k,
                                                 config.layout.block_m, gran_k_a, batch_size, 0);
    const auto tensor_map_sfb = make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k,
                                                 config.layout.block_n, gran_k_b, batch_size, 0);
    const int cd_store_m = config.storage_config.store_block_m > 0
        ? config.storage_config.store_block_m : config.layout.block_m;
    const auto tensor_map_cd = make_tma_3d_desc(d, n, m, batch_size,
                                                config.layout.block_n, cd_store_m, 1,
                                                d.stride(1), d.stride(0),
                                                config.storage_config.swizzle_cd_mode);

    // Compile and launch
    SM120FP8FP4Gemm1D1DRuntime::compile_and_launch("sm120_fp8_fp4_bmm", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .gran_k_a = gran_k_a,
        .gran_k_b = gran_k_b,
        .is_fp4 = is_fp4,
        .b_is_fp4 = b_is_fp4,
        .a_is_fp4 = a_is_fp4,
        .k_grouped_constant_stride = false,
        .stride_cd_m = swap_ab ? static_cast<int>(d.stride(-1)) : static_cast<int>(d.stride(1)),
        .stride_cd_n = swap_ab ? static_cast<int>(d.stride(1)) : 0,
        .stride_cd_batch = static_cast<int>(d.stride(0)),
        .gmem_d = d.mutable_data_ptr(),
        .gmem_c = c.has_value() ? cd.mutable_data_ptr() : nullptr,
        .gmem_a_ptr = nullptr,
        .gmem_b_ptr = nullptr,
        .gmem_workspace = nullptr,
        .grouped_layout = nullptr,
        .tensor_map_buffer = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_sfa = tensor_map_sfa,
        .tensor_map_sfb = tensor_map_sfb,
        .tensor_map_cd = tensor_map_cd,
    });
}

} // namespace deep_gemm
