#pragma once

#include <format>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../../utils/torch_compat.hpp"

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/nvfp4_mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/nvfp4_mega_moe.hpp"
#include "runtime_utils.hpp"
#include "trtllm_weights.hpp"

namespace deep_gemm {

// The NVFP4 kernel of both `nvfp4_mega_moe` and `fp4_fp4_mega_moe` (see `AI/mega-moe-fork.md`)
// NOTES: `shared_l1_acts` is the buffer's shared input view, or a caller-provided BF16 tensor with at least
// `num_tokens` rows; `l1_alpha` holds `l1_alpha_stride` floats per local expert (the gate's first, the up's last)
template <bool use_trtllm_weights>
static void sm100_nvfp4_mega_moe(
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
    const float* l1_alpha, const int& l1_alpha_stride,
    const float* l2_alpha,
    const float& l2_activation_scale, const float* l2_activation_scales,
    const bool& use_x_scales,
    const float* post_expert_norm_gamma, const float& post_expert_norm_eps,
    const bool& is_fp4_fp4_api
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const bool shared_bf16 = num_shared_experts > 0 and shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16;
    // BF16 shared tasks use half the logical K per stage, keeping the routed
    // pipeline's byte footprint and stage count identical to MXFP8 shared tasks.
    const bool shared_full_k = deep_jit::get_env<int>("DG_NVFP4_MOE_SHARED_FULL_K") != 0;

    // Heuristics: the tiles and launch variants follow `num_tokens_for_block_m`, the kernel runs `num_tokens` rows
    const auto config = get_nvfp4_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens_for_block_m, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        shared_bf16 and shared_full_k, is_fp4_fp4_api);
    const int shared_block_k = config.block_k / (shared_bf16 and not shared_full_k ? 2 : 1);
    if constexpr (use_trtllm_weights) {
        // The shuffled TMA boxes and the L1 output packing use exactly 128 rows
        DG_HOST_ASSERT(num_shared_experts == 0);
        DG_HOST_ASSERT(config.block_n == 128 and config.load_block_n == 128 and config.sf_block_n == 128 and
                       config.block_k % 64 == 0 and config.block_k <= 256 and
                       "Unsupported tile configuration for TRT-LLM NVFP4 weight layout");
    }

    // Make tensormap
    constexpr int kGranK = 16;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.block_k / 2, 0, false, false);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_sf_ring_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights,
                                                        hidden, num_experts_per_rank * intermediate_hidden * 2,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l1_weights.stride(-2)),
                                                        config.block_k / 2, 0, false, false);
    const auto tensor_map_l1_weights_sf = use_trtllm_weights ? trtllm::make_trtllm_fp4_sf_tma_desc(
        l1_weights_sf, true, num_experts_per_rank * intermediate_hidden * 2 / 128,
        hidden / 64, sf_smem_outer_dim, config.block_n / 128) : make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           intermediate_hidden * 2, hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim);
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output has 64 logical FP4 values per tile: a 32-byte swizzle.
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden, config.num_ring_tokens,
                                                       config.block_n / 2, config.store_block_m,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       32, 0, false, false);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.block_k / 2, 0, false, false);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_sf_ring_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l2_weights = use_trtllm_weights ? trtllm::make_trtllm_fp4_l2_tma_desc(
        torch::stable::view(l2_weights, torch::headeronly::ScalarType::Byte),
        intermediate_hidden / 2, num_experts_per_rank * hidden, config.block_k / 2) : make_tma_2d_desc(l2_weights,
                                                        intermediate_hidden, num_experts_per_rank * hidden,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l2_weights.stride(-2)),
                                                        config.block_k / 2, 0, false, false);
    const auto tensor_map_l2_weights_sf = use_trtllm_weights ? trtllm::make_trtllm_fp4_sf_tma_desc(
        l2_weights_sf, false, num_experts_per_rank * hidden / 128,
        intermediate_hidden / 64, sf_smem_outer_dim, config.block_n / 128) : make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                        sf_smem_outer_dim);

    // NOTES: a caller's BF16 input may hold fewer rows than the token-aligned buffer, so its maps keep its real row
    // count and TMA zero-fills the last partial block
    const int num_shared_l1_rows = num_shared_experts > 0 ? static_cast<int>(shared_l1_acts.size(0)) : 0;
    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_acts,
        hidden, num_shared_l1_rows,
        shared_block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 and not shared_bf16 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, 32,
        1, 0, 0, false,
        config.block_k / 128) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_weights,
        hidden, shared_intermediate_hidden * 2,
        shared_block_k, config.load_block_n,
        static_cast<int>(shared_l1_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 and not shared_bf16 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf,
        shared_intermediate_hidden * 2, hidden,
        config.block_n, 32,
        1, 0, 0, false,
        config.block_k / 128) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode / (shared_bf16 ? 1 : 2)) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        shared_block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 and not shared_bf16 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, 32,
        1, 0, 0, false,
        config.block_k / 128) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_weights,
        shared_intermediate_hidden, hidden,
        shared_block_k, config.load_block_n,
        static_cast<int>(shared_l2_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 and not shared_bf16 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, 32,
        1, 0, 0, false,
        config.block_k / 128) : tensor_map_l2_weights_sf;

    // Partial activation maps follow the `BlockPhase` order (L1, L2, shared L1, shared L2); full blocks keep the maps above
    auto partial_act_maps = layout::inference::MegaMoEPartialActMaps();
    constexpr auto kRowStep = static_cast<int>(layout::inference::MegaMoEPartialActMaps::kRowStep);
    for (int row_idx = 1; row_idx * kRowStep < config.load_block_m; ++ row_idx) {
        const int num_rows = row_idx * kRowStep;
        partial_act_maps.maps[0][row_idx - 1] = make_tma_2d_desc(
            l1_acts, hidden, config.num_ring_tokens,
            config.block_k, num_rows,
            static_cast<int>(l1_acts.stride(-2)),
            config.block_k / 2, 0, false, false);
        partial_act_maps.maps[1][row_idx - 1] = make_tma_2d_desc(
            l2_acts, intermediate_hidden, config.num_ring_tokens,
            config.block_k, num_rows,
            static_cast<int>(l2_acts.stride(-2)),
            config.block_k / 2, 0, false, false);
        if (num_shared_experts > 0) {
            partial_act_maps.maps[2][row_idx - 1] = make_tma_2d_desc(
                shared_l1_acts, hidden, num_shared_l1_rows,
                shared_block_k, num_rows,
                static_cast<int>(shared_l1_acts.stride(-2)),
                config.swizzle_acts_mode);
            partial_act_maps.maps[3][row_idx - 1] = make_tma_2d_desc(
                shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank,
                shared_block_k, num_rows,
                static_cast<int>(shared_l2_acts.stride(-2)),
                config.swizzle_acts_mode);
        }
    }

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->mutable_data_ptr<int>();

    const auto num_sms = runtime->get_num_sms();

    // Compile
    const auto kernel = jit->compile("sm100_nvfp4_mega_moe", std::format(R"(
#include <deep_gemm/impls/sm100_nvfp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_nvfp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {},
        {}, {},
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
        {}, {}, {},
        {}, {}, {}, {}, {},
        {}, {}, {}
    >);
}};
)", num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        clamp_after_silu ? "true" : "false",
        to_string(activation_alpha),
        to_string(activation_beta),
        fast_math ? "true" : "false",
        to_string(l1_weights.scalar_type(), false),
        shared_bf16 ? "cutlass::bfloat16_t" : "cutlass::float_e4m3_t",
        shared_block_k,
        use_x_scales ? "true" : "false",
        config.compact_dispatch ? "true" : "false",
        config.batched_sf_pulls ? "true" : "false",
        config.decode_shaped ? "true" : "false",
        post_expert_norm_gamma != nullptr ? "true" : "false",
        use_trtllm_weights ? "true" : "false",
        is_fp4_fp4_api and num_shared_experts > 0 ? "true" : "false"));

    // Launch
    jit->launch(
        kernel, {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
        },
        y.mutable_data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        l1_alpha, static_cast<uint32_t>(l1_alpha_stride),
        l2_alpha,
        l2_activation_scale, l2_activation_scales,
        post_expert_norm_gamma, post_expert_norm_eps,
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
        partial_act_maps);
}

} // namespace deep_gemm
