#pragma once

#include <format>
#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe_inference.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static void sm100_fp8_fp4_mega_moe_inference(
    const torch::stable::Tensor& y,
    const torch::stable::Tensor& l1_acts, const torch::stable::Tensor& l1_acts_sf,
    const torch::stable::Tensor& l2_acts, const torch::stable::Tensor& l2_acts_sf,
    const torch::stable::Tensor& shared_l1_acts, const torch::stable::Tensor& shared_l1_acts_sf,
    const torch::stable::Tensor& shared_l2_acts, const torch::stable::Tensor& shared_l2_acts_sf,
    const torch::stable::Tensor& l1_weights, const torch::stable::Tensor& l2_weights,
    const torch::stable::Tensor& l1_weights_sf, const torch::stable::Tensor& l2_weights_sf,
    const torch::stable::Tensor& shared_l1_weights, const torch::stable::Tensor& shared_l2_weights,
    const torch::stable::Tensor& shared_l1_weights_sf, const torch::stable::Tensor& shared_l2_weights_sf,
    const torch::stable::Tensor& sm_locality_domains,
    const std::optional<torch::stable::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_tokens_for_block_m, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& activation,
    const float& activation_clamp,
    const float& activation_alpha, const float& activation_beta,
    const bool& fast_math,
    const std::optional<torch::stable::Tensor>& rms_weights,
    const float& rms_eps,
    const std::optional<torch::stable::Tensor>& split_route_cfg,
    const int& max_splits
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Activation: SwiGLU, SwiGLU-step (the clamp after SiLU) or SiTU (no clamp)
    const bool use_situ = activation == "situ";
    const bool clamp_after_silu = activation == "swiglustep";
    DG_HOST_ASSERT(use_situ or clamp_after_silu or activation == "swiglu");
    const auto kernel_activation_clamp = use_situ ? std::numeric_limits<float>::infinity() : activation_clamp;
    DG_HOST_ASSERT(not use_situ or (activation_alpha > 0 and activation_beta >= 0));

    // Heuristics: the tiles follow `num_tokens_for_block_m`, the kernel runs `num_tokens` rows
    const auto config = get_mega_moe_inference_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens_for_block_m, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4, max_splits);

    // Make tensormap
    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    const auto tensor_map_l1_acts = make_tma_2d_desc(
        l1_acts,
        hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l1_acts.stride(-2)),
        config.swizzle_acts_mode
    );
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_acts_sf,
        config.num_sf_ring_tokens, hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1))
    );
    const auto tensor_map_l1_weights = make_tma_weights_3d_desc(l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_weights_sf,
        intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1))
    );
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output has half the N width (`BLOCK_N / 2` per input tile),
    // so the swizzle mode is also halved (128 -> 64).
    const auto tensor_map_l1_output = make_tma_2d_desc(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2
    );
    const auto tensor_map_l2_acts = make_tma_2d_desc(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode
    );
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_acts_sf,
        config.num_sf_ring_tokens, intermediate_hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1))
    );
    const auto tensor_map_l2_weights = make_tma_weights_3d_desc(l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_weights_sf,
        hidden, intermediate_hidden,
        config.block_n, kGranK,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1))
    );

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc(shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf,
        shared_intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc(shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    // Activation tensors follow the BlockPhase order; preserve full maps above.
    const torch::stable::Tensor* act_tensors[] = {&l1_acts, &l2_acts, &shared_l1_acts, &shared_l2_acts};
    auto partial_act_maps = layout::inference::MegaMoEPartialActMaps();
    constexpr auto kRowStep = layout::inference::MegaMoEPartialActMaps::kRowStep;
    for (int phase_idx = 0; phase_idx < (num_shared_experts > 0 ? 4 : 2); ++ phase_idx) {
        const auto& tensor = *act_tensors[phase_idx];
        for (int row_idx = 1; row_idx * kRowStep < config.load_block_m; ++ row_idx) {
            partial_act_maps.maps[phase_idx][row_idx - 1] = make_tma_2d_desc(
                tensor, static_cast<int>(tensor.size(1)), static_cast<int>(tensor.size(0)),
                config.block_k, row_idx * kRowStep, static_cast<int>(tensor.stride(0)), config.swizzle_acts_mode);
        }
    }

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->mutable_data_ptr<int>();

    const auto num_sms = get_num_sms_for_mega_moe_inference();
    if (max_splits > 0)
        DG_HOST_ASSERT(ceil_div<int64_t>(int64_t(num_max_tokens_per_rank) * num_topk,
                                         num_sms * config.num_dispatch_threads) <= 4);

    // Compile
    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe_inference", std::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<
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
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {}, {},
        {}, {}{}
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
        config.num_bytes_per_pull, config.num_pull_tokens,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(kernel_activation_clamp),
        clamp_after_silu ? "true" : "false",
        to_string(activation_alpha),
        to_string(activation_beta),
        use_situ ? "true" : "false",
        fast_math ? "true" : "false",
        rms_weights.has_value() ? "true" : "false",
        to_string(l1_weights.scalar_type()),
        y.scalar_type() == torch::headeronly::ScalarType::Float ? "float" : "nv_bfloat16",
        max_splits > 0 ? std::format(", {}", max_splits) : ""));

    // Launch
    const deep_jit::CUDA::LaunchOptions options{
        .num_smem_bytes = config.smem_size,
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
        .cluster_dim = dim3(2, 1, 1),
    };
    const auto launch = [&](const auto&... args) {
        if (max_splits > 0) {
            const layout::inference::SplitDispatchArgs split{
                cumulative_local_expert_recv_stats_ptr, static_cast<const uint32_t*>(split_route_cfg->const_data_ptr())};
            jit->launch(kernel, options, y.mutable_data_ptr(), split, args...);
        } else {
            jit->launch(kernel, options, y.mutable_data_ptr(), cumulative_local_expert_recv_stats_ptr, args...);
        }
    };
    launch(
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
        partial_act_maps,
        sm_locality_domains.mutable_data_ptr<uint8_t>(),
        rms_weights.has_value() ? rms_weights->const_data_ptr() : nullptr,
        rms_eps);
}

} // namespace deep_gemm
