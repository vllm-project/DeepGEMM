#pragma once

#include <format>
#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

namespace sm90_mega_moe_detail {

DJ_DECL_LAZY_DL_FUNCTION(::deep_jit::cuda::driver::get_cuda_handle, cuOccupancyMaxActiveClusters);

static void require_two_resident_ctas(const std::shared_ptr<deep_jit::cuda::Kernel>& kernel,
                                      const int grid_ctas, const int threads, const int smem_bytes) {
    const auto device = torch::stable::accelerator::getCurrentDeviceIndex();
    static thread_local std::weak_ptr<deep_jit::cuda::Kernel> checked_kernel;
    static thread_local int checked_device = -1;
    if (checked_device == device && checked_kernel.lock() == kernel)
        return;

    using deep_jit::cuda::driver::lazy_cuFuncSetAttribute;
    const auto function = kernel->kernel_handle;
    DJ_CUDA_DRIVER_CHECK(lazy_cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes));
    DJ_CUDA_DRIVER_CHECK(lazy_cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));

    CUlaunchAttribute cluster{};
    cluster.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    cluster.value.clusterDim.x = 2;
    cluster.value.clusterDim.y = 1;
    cluster.value.clusterDim.z = 1;
    CUlaunchConfig config{};
    config.gridDimX = grid_ctas;
    config.gridDimY = config.gridDimZ = 1;
    config.blockDimX = threads;
    config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = smem_bytes;
    config.hStream = deep_jit::cuda::get_current_cuda_stream(device);
    config.attrs = &cluster;
    config.numAttrs = 1;
    int resident_clusters = 0;
    DJ_CUDA_DRIVER_CHECK(lazy_cuOccupancyMaxActiveClusters(&resident_clusters, function, &config));
    if (resident_clusters < grid_ctas / 2)
        DG_HOST_UNREACHABLE(std::format("SM90 MegaMoE needs {} resident clusters and CUDA reports {}",
                                       grid_ctas / 2, resident_clusters));
    checked_device = device;
    checked_kernel = kernel;
}

}  // namespace sm90_mega_moe_detail

static void sm90_fp8_fp4_mega_moe(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_acts, const torch::stable::Tensor& l1_acts_sf,
    const torch::stable::Tensor& l2_acts, const torch::stable::Tensor& l2_acts_sf,
    const torch::stable::Tensor& shared_l1_acts, const torch::stable::Tensor& shared_l1_acts_sf,
    const torch::stable::Tensor& shared_l2_acts, const torch::stable::Tensor& shared_l2_acts_sf,
    const torch::stable::Tensor& l1_weights, const torch::stable::Tensor& l2_weights,
    const torch::stable::Tensor& l1_weights_sf, const torch::stable::Tensor& l2_weights_sf,
    const torch::stable::Tensor& shared_l1_weights, const torch::stable::Tensor& shared_l2_weights,
    const torch::stable::Tensor& shared_l1_weights_sf, const torch::stable::Tensor& shared_l2_weights_sf,
    const std::optional<torch::stable::Tensor> cumulative_local_expert_recv_stats,
    const std::optional<torch::stable::Tensor>& replica_catalog,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_tokens_for_block_m, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& clamp_after_silu,
    const float& activation_alpha,
    const float& activation_beta,
    const bool& fast_math,
    const bool& routed_fp8,
    const bool& sm90_register_weights,
    const std::optional<torch::stable::Tensor>& sm90_bulk_weights,
    const std::optional<torch::stable::Tensor>& sm90_bulk_directory,
    const bool& sm90_bulk_sw128,
    const bool& sm90_bulk_sw128_rs,
    const bool& sm90_bulk_carry_packet
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Heuristics
    auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens_for_block_m, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4, num_shared_experts, routed_fp8);
    const auto num_sms = get_num_sms_for_mega_moe();
    // Research-only: 40 physical slots/rank (36 original + 4 replicas).
    const bool experimental_320 = (num_experts == 320 or num_experts == 352 or num_experts == 416) and
        deep_jit::get_env<int>("DG_SM90_MOE_320_EXPERIMENT") == 1;
    const bool two_resident = routed_fp8 && num_sms == 132 && num_ranks == 8 &&
        (num_experts == 288 || experimental_320) && num_shared_experts == 1 && num_topk == 8 &&
        hidden == 4096 && intermediate_hidden == 2048 && config.block_m == 16 &&
        config.block_n == 128 && config.block_k == 128 && config.num_bytes_per_pull == 4096 &&
        deep_jit::get_env<int>("DG_SM90_MOE_M16_TWO_RESIDENT") == 1;
    if (sm90_bulk_carry_packet)
        DG_HOST_ASSERT(sm90_bulk_sw128 and sm90_bulk_weights.has_value() and not sm90_bulk_directory.has_value() and
                       not sm90_register_weights and num_experts == 352 and experimental_320 and
                       (config.block_m != 16 or two_resident));
    DG_HOST_ASSERT((not sm90_register_weights and not sm90_bulk_weights.has_value()) or two_resident or sm90_bulk_sw128);
    if (sm90_bulk_sw128) {
        DG_HOST_ASSERT(routed_fp8 and num_sms == 132 and num_ranks == 8 and (num_experts == 288 or (num_experts == 352 and experimental_320)) and
                       num_shared_experts == 1 and num_topk == 8 and hidden == 4096 and intermediate_hidden == 2048 and
                       config.block_n == 128 and config.block_k == 128 and
                       (config.block_m == 16 or config.block_m == 32 or config.block_m == 64 or config.block_m == 128));
    }
    if (sm90_bulk_weights.has_value()) {
        constexpr int64_t kTileBytes = 128 * 128;
        const int64_t raw_bytes = int64_t{num_experts_per_rank + num_shared_experts} *
                                  hidden * intermediate_hidden * 3;
        const auto& payload = sm90_bulk_weights.value();
        DG_HOST_ASSERT(payload.device() == y.device() and payload.dim() == 1 and payload.is_contiguous() and
                       payload.scalar_type() == torch::headeronly::ScalarType::Byte and
                       reinterpret_cast<uintptr_t>(payload.data_ptr()) % 16 == 0 and
                       payload.numel() > 0 and payload.numel() % 16 == 0);
        if (sm90_bulk_directory.has_value()) {
            const auto& directory = sm90_bulk_directory.value();
            DG_HOST_ASSERT(directory.device() == y.device() and directory.dim() == 1 and directory.is_contiguous() and
                           directory.scalar_type() == torch::headeronly::ScalarType::Int and
                           directory.numel() == raw_bytes / kTileBytes + 1 and payload.numel() <= raw_bytes);
        } else {
            DG_HOST_ASSERT(payload.numel() == raw_bytes);
        }
        if (sm90_bulk_sw128) {
            const auto base = reinterpret_cast<uintptr_t>(payload.const_data_ptr());
            int64_t offset = 0;
            for (const auto* weight : {&l1_weights, &l2_weights, &shared_l1_weights, &shared_l2_weights}) {
                DG_HOST_ASSERT(weight->device() == payload.device() and weight->is_contiguous() and
                               reinterpret_cast<uintptr_t>(weight->const_data_ptr()) == base + offset);
                offset += weight->numel();
            }
            DG_HOST_ASSERT(offset == payload.numel());
        }
    }
    if (two_resident) {
        config.num_epilogue_threads = 128;
        config.pingpong = false;
        constexpr int kHalfSharedMemory = 113 * 1024;
        const auto [stages, smem_bytes] = get_sm90_pipeline_config_for_mega_moe(
            kHalfSharedMemory, num_experts,
            config.block_m, config.block_n, config.block_k, config.num_bytes_per_pull,
            config.store_block_m_l1, config.store_block_m_l2, config.sf_block_m, config.sf_block_n,
            config.num_dispatch_threads / 32, config.num_epilogue_threads / 32,
            true, true, config.pingpong);
        DG_HOST_ASSERT(stages == 4 && smem_bytes == 100352);
        config.num_stages = stages;
        config.smem_size = smem_bytes;
    }
    const int grid_ctas = two_resident ? 2 * num_sms : num_sms;
    const int block_threads = config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads;
    std::string resident_defines;
    if (two_resident) {
        resident_defines = "\n#define DG_SM90_MOE_M16_TWO_RESIDENT 1";
        if (deep_jit::get_env<int>("DG_SM90_MOE_M16_COMPACT_PREFIX") == 1)
            resident_defines += "\n#define DG_SM90_MOE_M16_COMPACT_PREFIX 1";
        if (sm90_register_weights)
            resident_defines += "\n#define DG_SM90_MOE_REGISTER_WEIGHTS 1";
    }
    const bool sw128_rs_active = (sm90_bulk_sw128_rs or sm90_bulk_carry_packet) and two_resident;
    if (sm90_bulk_weights.has_value()) {
        const int bulk_mode = sm90_bulk_sw128 ? (sw128_rs_active ? 4 : 3) :
                                               (sm90_bulk_directory.has_value() ? 2 : 1);
        resident_defines += std::format("\n#define DG_SM90_MOE_BULK_REGISTER_WEIGHTS {}", bulk_mode);
    }
    if (sm90_bulk_sw128 and not sw128_rs_active) {
        const bool normal_from_m32 = config.block_m >= 32 and
            deep_jit::get_env<int>("DG_SM90_MOE_SW128_BULK_EVICT_NORMAL_FROM_M32") == 1;
        if (normal_from_m32 or deep_jit::get_env<int>("DG_SM90_MOE_SW128_BULK_EVICT_NORMAL") == 1)
            resident_defines += "\n#define DG_SM90_MOE_SW128_BULK_EVICT_NORMAL 1";
    }

    const int m64_early_weight = deep_jit::get_env<int>("DG_SM90_MOE_M64_EARLY_WEIGHT");
    DG_HOST_ASSERT(m64_early_weight == 0 or m64_early_weight == 1);
    if (m64_early_weight == 1 and config.block_m == 64 and sm90_bulk_sw128 and
        num_experts == 352 and experimental_320 and routed_fp8 and num_ranks == 8 and
        num_shared_experts == 1 and num_topk == 8 and hidden == 4096 and
        intermediate_hidden == 2048 and num_sms == 132)
        resident_defines += "\n#define DG_SM90_MOE_M64_EARLY_WEIGHT 1";

    const int native_promotion = deep_jit::get_env<int>("DG_SM90_MOE_M16_NATIVE_PROMOTION");
    DG_HOST_ASSERT(native_promotion >= 0 and native_promotion <= 3);
    const bool native_geometry = routed_fp8 and config.block_m == 16 and hidden == 4096 and
        intermediate_hidden == 2048 and num_ranks == 8 and (num_experts == 288 or experimental_320) and
        num_shared_experts == 1 and num_topk == 8 and num_sms == 132;
    const CUtensorMapL2promotion weight_promotion = native_geometry and native_promotion != 0 ?
        (native_promotion == 1 ? CU_TENSOR_MAP_L2_PROMOTION_NONE :
         native_promotion == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B) :
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B;

    const int native_cache = deep_jit::get_env<int>("DG_SM90_MOE_M16_NATIVE_CACHE");
    DG_HOST_ASSERT(native_cache >= 0 and native_cache <= 3);
    if (native_geometry and native_cache != 0)
        resident_defines += std::format("\n#define DG_SM90_MOE_M16_NATIVE_CACHE {}", native_cache);
    // Isolated experiment: all EP8 ranks must use this planner together and
    // each local rank must have at most 16 tokens. Caller owns scratch setup.
    const int planner320 = deep_jit::get_env<int>("DG_SM90_MOE_416_PLANNER");
    DG_HOST_ASSERT(planner320 == 0 or planner320 == 1);
    const int commopt416 = deep_jit::get_env<int>("DG_SM90_MOE_416_COMMOPT");
    DG_HOST_ASSERT(commopt416 >= 0 and commopt416 <= 3);
    const int optional_plan = deep_jit::get_env<int>("DG_SM90_MOE_352_OPTIONAL_PLAN");
    DG_HOST_ASSERT(optional_plan == 0 or optional_plan == 1);
    if (optional_plan == 1)
        DG_HOST_ASSERT(num_experts == 352 and sm90_bulk_sw128 and commopt416 == 2);
    const bool plan_enabled = planner320 == 1 and (num_experts == 352 or num_experts == 416) and
        experimental_320 and native_geometry and two_resident and
        (optional_plan == 0 or replica_catalog.has_value());
    if (plan_enabled)
        resident_defines += "\n#define DG_SM90_MOE_416_PLANNER 1";
    if (commopt416 and plan_enabled) {
        if (commopt416 == 2)
            DG_HOST_ASSERT(replica_catalog.has_value());
        resident_defines += std::format("\n#define DG_SM90_MOE_416_COMMOPT {}", commopt416);
    }

    // Both packed variants use the original COMMOPT=2 explicit catalog.
    const int byte_plane = sm90_bulk_carry_packet ? 1 : deep_jit::get_env<int>("DG_SM90_MOE_M16_BYTE_PLANE");
    const int uniform_descriptor = deep_jit::get_env<int>("DG_SM90_MOE_M16_RS_UNIFORM_DESCRIPTOR");
    const int carry_tree = sm90_bulk_carry_packet ? 1 : deep_jit::get_env<int>("DG_SM90_MOE_BYTE_PLANE_CARRY_TREE");
    const int k_pair_overlap = deep_jit::get_env<int>("DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP");
    DG_HOST_ASSERT(byte_plane == 0 or byte_plane == 1);
    DG_HOST_ASSERT(uniform_descriptor == 0 or uniform_descriptor == 1);
    DG_HOST_ASSERT(uniform_descriptor == 0 or byte_plane == 1);
    DG_HOST_ASSERT(not sm90_bulk_carry_packet or uniform_descriptor == 0);
    DG_HOST_ASSERT(carry_tree == 0 or carry_tree == 1);
    DG_HOST_ASSERT(carry_tree == 0 or byte_plane == 1);
    DG_HOST_ASSERT(k_pair_overlap >= 0 and k_pair_overlap <= 2);
    // The process-wide selector applies only to M16 launches.
    if (config.block_m == 16 and k_pair_overlap != 0)
        DG_HOST_ASSERT(sw128_rs_active and byte_plane == 1 and carry_tree == 1);
    if (byte_plane == 1 and sw128_rs_active) {
        DG_HOST_ASSERT(native_geometry and num_experts == 352 and
                       num_max_tokens_per_rank == 9600 and num_ring_tokens == 11520 and
                       num_sf_ring_tokens == 184320 and config.num_stages == 4 and
                       optional_plan == 1 and commopt416 == 2 and
                       native_cache == 1 and deep_jit::get_env<int>("DG_SM90_MOE_M16_COMPACT_PREFIX") == 1);
        // With the per-call format, the M16 fallback also decodes the same payload.
        // Its encoded physical IDs come from the caller, with no planner catalog.
        DG_HOST_ASSERT(sm90_bulk_carry_packet or plan_enabled);
        DG_HOST_ASSERT(not plan_enabled or num_tokens <= 16);
        resident_defines += "\n#define DG_SM90_MOE_M16_BYTE_PLANE 1";
        if (uniform_descriptor == 1)
            resident_defines += "\n#define DG_SM90_MOE_M16_RS_UNIFORM_DESCRIPTOR 1";
        if (carry_tree == 1)
            resident_defines += "\n#define DG_SM90_MOE_BYTE_PLANE_CARRY_TREE 1";
        if (k_pair_overlap != 0)
            resident_defines += std::format("\n#define DG_SM90_MOE_M16_BYTE_PLANE_K_OVERLAP {}", k_pair_overlap);
    }

    const int m128_transpose = deep_jit::get_env<int>("DG_SM90_MOE_M128_TRANSPOSE");
    DG_HOST_ASSERT(m128_transpose >= 0 and m128_transpose <= 2);
    const int m32_byte_plane = sm90_bulk_carry_packet ? 1 : deep_jit::get_env<int>("DG_SM90_MOE_M32_BYTE_PLANE");
    DG_HOST_ASSERT(m32_byte_plane == 0 or m32_byte_plane == 1);
    if (m32_byte_plane == 1 and config.block_m == 32) {
        DG_HOST_ASSERT(sm90_bulk_sw128 and not sw128_rs_active and experimental_320 and routed_fp8 and
                       num_experts == 352 and num_ranks == 8 and num_topk == 8 and num_shared_experts == 1 and
                       hidden == 4096 and intermediate_hidden == 2048 and num_sms == 132 and config.pingpong and
                       config.block_n == 128 and config.block_k == 128 and config.store_block_m_l2 == 32 and
                       config.num_stages == 9 and config.num_bytes_per_pull == 4096 and
                       num_max_tokens_per_rank == 9600 and num_ring_tokens == 11520 and num_sf_ring_tokens == 184320);
        resident_defines += "\n#define DG_SM90_MOE_M32_BYTE_PLANE 1\n#define DG_SM90_MOE_BYTE_PLANE_CARRY_TREE 1";
    }
    const int m64_byte_plane_setting = deep_jit::get_env<int>("DG_SM90_MOE_M64_BYTE_PLANE");
    DG_HOST_ASSERT(m64_byte_plane_setting >= 0 and m64_byte_plane_setting <= 2);
    const int m64_byte_plane = sm90_bulk_carry_packet and m64_byte_plane_setting == 0 ? 1 : m64_byte_plane_setting;
    if (m64_byte_plane != 0 and config.block_m == 64) {
        DG_HOST_ASSERT(sm90_bulk_sw128 and not sw128_rs_active and experimental_320 and routed_fp8 and
                       num_experts == 352 and num_ranks == 8 and num_topk == 8 and num_shared_experts == 1 and
                       hidden == 4096 and intermediate_hidden == 2048 and num_sms == 132 and config.pingpong and
                       config.block_n == 128 and config.block_k == 128 and config.store_block_m_l2 == 32 and
                       config.num_stages == 7 and config.num_bytes_per_pull == 4096 and
                       num_max_tokens_per_rank == 9600 and num_ring_tokens == 11520 and num_sf_ring_tokens == 184320);
        resident_defines += std::format("\n#define DG_SM90_MOE_M64_BYTE_PLANE {}\n#define DG_SM90_MOE_BYTE_PLANE_CARRY_TREE 1",
                                        m64_byte_plane);
    }
    const int m128_packet_pipeline = sm90_bulk_carry_packet ? 1 : deep_jit::get_env<int>("DG_SM90_MOE_M128_PACKET_B_PIPELINE");
    DG_HOST_ASSERT(m128_packet_pipeline == 0 or m128_packet_pipeline == 1);
    const bool use_m128_packet_pipeline = m128_packet_pipeline == 1 and config.block_m == 128;
    if (use_m128_packet_pipeline) {
        DG_HOST_ASSERT(m128_transpose == 0 and sm90_bulk_sw128 and not sw128_rs_active and experimental_320 and
                       routed_fp8 and num_experts == 352 and num_ranks == 8 and num_topk == 8 and num_shared_experts == 1 and
                       hidden == 4096 and intermediate_hidden == 2048 and num_sms == 132 and not config.pingpong and
                       config.block_n == 128 and config.block_k == 128 and config.num_stages == 5 and config.smem_size == 199680 and
                       num_max_tokens_per_rank == 9600 and num_ring_tokens == 11520 and num_sf_ring_tokens == 184320);
        resident_defines += "\n#define DG_SM90_MOE_M128_PACKET_B_PIPELINE 1\n#define DG_SM90_MOE_BYTE_PLANE_CARRY_TREE 1";
    }
    if (m128_transpose != 0 and config.block_m == 128) {
        DG_HOST_ASSERT(sm90_bulk_sw128 and not sw128_rs_active and experimental_320 and
                       routed_fp8 and num_experts == 352 and num_ranks == 8 and
                       num_topk == 8 and num_shared_experts == 1 and
                       hidden == 4096 and intermediate_hidden == 2048 and num_sms == 132 and
                       config.num_stages == 5 and num_max_tokens_per_rank == 9600 and
                       num_ring_tokens == 11520 and num_sf_ring_tokens == 184320);
        resident_defines += std::format("\n#define DG_SM90_MOE_M128_TRANSPOSE {}", m128_transpose);
        if (m128_transpose == 2)
            resident_defines += "\n#define DG_SM90_MOE_BYTE_PLANE_CARRY_TREE 1";
    }

    // Make tensormap
    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    const auto acts_desc = [&](const torch::stable::Tensor& t, const int& shape_k, const int& shape_m,
                               const int& block_k, const int& block_m, const int& swizzle_mode) {
        return make_tma_2d_desc(t, shape_k, shape_m, block_k, block_m, static_cast<int>(t.stride(-2)), swizzle_mode);
    };
    const auto sf_desc = [&](const torch::stable::Tensor& sf, const int& shape_mn, const int& shape_k,
                             const int& block_mn, const int& num_groups) {
        // FP32 activation and FP8 weight SF hold one scale per 128 K, int32 weight SF one packed word per 128 K
        const bool is_fp32 = sf.scalar_type() == torch::headeronly::ScalarType::Float;
        return make_tma_sf_desc(cute::UMMA::Major::MN, sf, shape_mn, shape_k, block_mn, is_fp32 ? kGranK * 4 : kGranK, num_groups, 0, 0, false,
                                sf_smem_outer_dim, static_cast<int>(sf.stride(-1)));
    };
    // Weight SF: one word per row, `block_n` per box, or with `routed_fp8` one 128x128 block scale per 128 rows, 4 per box
    const auto weights_sf_desc = [&](const torch::stable::Tensor& sf, const int& shape_n, const int& shape_k, const int& num_groups) {
        if (routed_fp8)
            return sf_desc(sf, shape_n / 128, shape_k, layout::kNumBlockSFWords, num_groups);
        return sf_desc(sf, shape_n, shape_k, config.block_n, num_groups);
    };
    // Packed FP4 weights are loaded as raw bytes, 64 per 128-element K block, FP8 routed weights like the shared weights
    const auto routed_weights_desc = [&](const torch::stable::Tensor& w) {
        if (routed_fp8)
            return make_tma_weights_3d_desc(w, config.block_k, config.load_block_n, config.swizzle_weights_mode, weight_promotion);
        return make_tma_weights_3d_desc(torch::stable::view(w, torch::headeronly::ScalarType::Float8_e4m3fn),
                                        config.block_k / 2, config.load_block_n, config.swizzle_weights_mode);
    };
    // L1 output and L2 activations are the same tensor, the post-SwiGLU output and its swizzling are half as wide
    const auto tensor_map_l1_acts = acts_desc(l1_acts, hidden, config.num_ring_tokens, config.block_k, config.load_block_m, config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = sf_desc(l1_acts_sf, config.num_sf_ring_tokens, hidden, config.sf_block_m, 1);
    const auto tensor_map_l1_weights = sm90_bulk_sw128 ? CUtensorMap{} : routed_weights_desc(l1_weights);
    const auto tensor_map_l1_weights_sf = weights_sf_desc(l1_weights_sf, intermediate_hidden * 2, hidden, num_experts_per_rank);
    const auto tensor_map_l1_output = acts_desc(l2_acts, intermediate_hidden, config.num_ring_tokens, config.block_n / 2, config.block_m, config.swizzle_acts_mode / 2);
    const auto tensor_map_l2_acts = acts_desc(l2_acts, intermediate_hidden, config.num_ring_tokens, config.block_k, config.load_block_m, config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = sf_desc(l2_acts_sf, config.num_sf_ring_tokens, intermediate_hidden, config.sf_block_m, 1);
    const auto tensor_map_l2_weights = sm90_bulk_sw128 ? CUtensorMap{} : routed_weights_desc(l2_weights);
    const auto tensor_map_l2_weights_sf = weights_sf_desc(l2_weights_sf, hidden, intermediate_hidden, num_experts_per_rank);

    // Without shared experts, the routed tensormaps stand in
    // FP8 shared weights use the 128B swizzling of the tokens
    const bool with_shared = num_shared_experts > 0;
    const auto tensor_map_shared_l1_acts = with_shared ? acts_desc(
        shared_l1_acts, hidden, num_max_tokens_per_rank, config.block_k, config.load_block_m, config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = with_shared ? sf_desc(
        shared_l1_acts_sf, static_cast<int>(shared_l1_acts_sf.size(0)), hidden, config.sf_block_m, 1) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = with_shared and not sm90_bulk_sw128 ? make_tma_weights_2d_desc(
        shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_acts_mode, weight_promotion) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = with_shared ? weights_sf_desc(
        shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, 1) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = with_shared ? acts_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, config.block_n / 2, config.block_m, config.swizzle_acts_mode / 2) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = with_shared ? acts_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, config.block_k, config.load_block_m, config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = with_shared ? sf_desc(
        shared_l2_acts_sf, static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden, config.sf_block_m, 1) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = with_shared and not sm90_bulk_sw128 ? make_tma_weights_2d_desc(
        shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_acts_mode, weight_promotion) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = with_shared ? weights_sf_desc(
        shared_l2_weights_sf, hidden, shared_intermediate_hidden, 1) : tensor_map_l2_weights_sf;

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->mutable_data_ptr<int>();

    const int requested_fanout = deep_jit::get_env<int>("DG_SM90_MOE_PREFILL_DIRECT_FANOUT");
    const bool supports_fanout = routed_fp8 and config.block_m == 128 and config.num_bytes_per_pull == 4096 and
        num_sms == 132 and num_ranks == 8 and (num_experts == 288 or experimental_320) and num_shared_experts == 1 and num_topk == 8 and
        hidden == 4096 and intermediate_hidden == 2048 and num_max_tokens_per_rank <= 9600;
    const auto fanout_mode = requested_fanout == 6 and num_max_tokens_per_rank < 4096 ? 4 : requested_fanout;
    const auto fanout_define = supports_fanout and ((fanout_mode >= 1 and fanout_mode <= 4) or fanout_mode == 6) ?
        std::format("\n#define DG_SM90_MOE_PREFILL_DIRECT_FANOUT {}", fanout_mode) : std::string{};
    // config.block_m uses the collective shape hint, like the existing fanout
    // gate. A rank's local token count must not select a different kernel.
    const bool enable_combine_owner = supports_fanout and (fanout_mode == 4 or fanout_mode == 6) and
        config.block_n == 128 and config.block_k == 128 and num_max_tokens_per_rank == 9600 and
        deep_jit::get_env<int>("DG_SM90_MOE_COMBINE_OWNER") == 1;
    const int final_return_codec = config.block_m == 128 ?
        deep_jit::get_env<int>("DG_SM90_MOE_M128_FINAL_RETURN_CODEC") : 0;
    DG_HOST_ASSERT(final_return_codec == 0 or final_return_codec == 1);
    if (final_return_codec)
        DG_HOST_ASSERT(enable_combine_owner and fanout_mode == 6 and num_experts == 352 and sm90_bulk_sw128 and
                       not sm90_bulk_carry_packet and not use_m128_packet_pipeline and m128_transpose == 0 and
                       config.num_stages == 5 and config.smem_size == 199680);
    std::string combine_owner_define;
    if (enable_combine_owner) {
        combine_owner_define = "\n#define DG_SM90_MOE_COMBINE_OWNER 1";
        if (deep_jit::get_env<int>("DG_SM90_MOE_COMBINE_OWNER_LEAVE_LOCAL") == 1)
            combine_owner_define += "\n#define DG_SM90_MOE_COMBINE_OWNER_LEAVE_LOCAL 1";
        if (deep_jit::get_env<int>("DG_SM90_MOE_COMBINE_OWNER_LOW_FLOOR") == 1)
            combine_owner_define += "\n#define DG_SM90_MOE_COMBINE_OWNER_LOW_FLOOR 1";
        if (final_return_codec)
            combine_owner_define += "\n#define DG_SM90_MOE_M128_FINAL_RETURN_CODEC 1";
    }
    const int short_acts_mode = deep_jit::get_env<int>("DG_SM90_MOE_SHORT_M128_ACTIVATIONS");
    DG_HOST_ASSERT(short_acts_mode == 0 or short_acts_mode == 1);
    const bool short_activations = enable_combine_owner and short_acts_mode == 1;
    if (short_activations)
        combine_owner_define += "\n#define DG_SM90_MOE_SHORT_M128_ACTIVATIONS 1";


    const int pull_batch = deep_jit::get_env<int>("DG_SM90_MOE_PULL_BATCH");
    DG_HOST_ASSERT(pull_batch == 0 or pull_batch == 1);
    // M128 uses the validated fanout/owner transport. This composition
    // selects the independent 2 KiB single-row path only for native M64.
    const auto pull_batch_define = pull_batch == 1 and config.block_m == 64 and
        routed_fp8 and hidden == 4096 and config.num_bytes_per_pull == 4096 and
        num_ranks == 8 and (num_experts == 288 or experimental_320) and num_shared_experts == 1 and
        num_topk == 8 and intermediate_hidden == 2048 and num_sms == 132 ?
        std::string("\n#define DG_SM90_MOE_PULL_BATCH 1") : std::string{};

    const int m64_pull_variant = deep_jit::get_env<int>("DG_SM90_MOE_M64_PULL_VARIANT");
    DG_HOST_ASSERT(m64_pull_variant >= 0 and m64_pull_variant <= 4);
    if (m64_pull_variant != 0 and pull_batch == 1 and config.block_m == 64 and sm90_bulk_sw128 and
        num_experts == 352 and experimental_320 and routed_fp8 and config.num_bytes_per_pull == 4096 and
        num_sms == 132 and num_ranks == 8 and num_shared_experts == 1 and num_topk == 8 and
        hidden == 4096 and intermediate_hidden == 2048 and num_max_tokens_per_rank == 9600)
        resident_defines += std::format("\n#define DG_SM90_MOE_M64_PULL_VARIANT {}", m64_pull_variant);

    // Compile
    const auto kernel = jit->compile("sm90_fp8_fp4_mega_moe", std::format(R"({}{}{}{}
#define DG_NO_DEVICE_PRINTF
// __builtin_unreachable tells ptxas the trap never returns, avoiding spills
#define DG_DEVICE_ASSERT(cond) do {{ if (not (cond)) {{ asm("trap;"); __builtin_unreachable(); }} }} while (0)
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}
    >);
}};
)", resident_defines, fanout_define, combine_owner_define, pull_batch_define, num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m_l2,
        config.sf_block_m,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        grid_ctas, num_ranks,
        to_string(activation_clamp),
        clamp_after_silu ? "true" : "false",
        to_string(activation_alpha),
        to_string(activation_beta),
        fast_math ? "true" : "false",
        config.pingpong ? "true" : "false",
        routed_fp8 ? "true" : "false"));

    // Each EP peer uses the same collective tile hint and opt-in. If a
    // configured device cannot host the grid, fail before its launch.
    const int launch_smem_bytes = config.smem_size + (use_m128_packet_pipeline ? 32768 : 0);
    if (two_resident or use_m128_packet_pipeline)
        sm90_mega_moe_detail::require_two_resident_ctas(kernel, grid_ctas, block_threads, launch_smem_bytes);
    const auto launch = [&](const auto&... short_acts) {
    jit->launch(
        kernel, {
            .num_smem_bytes = launch_smem_bytes,
            .grid_dim = dim3(grid_ctas, 1, 1),
            .block_dim = dim3(block_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
            .cooperative = two_resident,
            .enable_pdl = two_resident ? std::optional<bool>{false} : std::nullopt,
        },
        y.mutable_data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        replica_catalog.has_value() ? replica_catalog->mutable_data_ptr<int>() : nullptr,
        num_tokens,
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        tensor_map_l1_acts,
        tensor_map_l1_acts_sf,
        tensor_map_l1_weights,
        tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts,
        tensor_map_l2_acts_sf,
        tensor_map_l2_weights,
        tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts,
        tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights,
        tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts,
        tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights,
        tensor_map_shared_l2_weights_sf,
        short_acts...);
    };
    const auto launch_with_short = [&](const auto&... short_acts) {
        if (sm90_bulk_weights.has_value()) {
            launch(short_acts..., sm90_bulk_weights->const_data_ptr<uint8_t>(),
                   sm90_bulk_directory.has_value() ? sm90_bulk_directory->const_data_ptr<int32_t>() : nullptr,
                   static_cast<uint32_t>(sm90_bulk_weights->numel()));
        } else {
            launch(short_acts...);
        }
    };
    if (short_activations) {
        const auto short_acts_desc = [&](const torch::stable::Tensor& tensor, int shape_k, int shape_m) {
            return acts_desc(tensor, shape_k, shape_m, config.block_k, 64, config.swizzle_acts_mode);
        };
        launch_with_short(short_acts_desc(l1_acts, hidden, config.num_ring_tokens),
               short_acts_desc(l2_acts, intermediate_hidden, config.num_ring_tokens),
               short_acts_desc(shared_l1_acts, hidden, num_max_tokens_per_rank),
               short_acts_desc(shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank));
    } else {
        launch_with_short();
    }
}

} // namespace deep_gemm
