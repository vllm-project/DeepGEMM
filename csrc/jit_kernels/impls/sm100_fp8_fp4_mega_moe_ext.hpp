#pragma once

#include <format>
#include <torch/csrc/stable/ops.h>
#include "../../utils/torch_compat.hpp"

#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/fp8_fp4_mega_moe_ext.hpp"
#include "runtime_utils.hpp"
#include "trtllm_weights.hpp"

namespace deep_gemm::fp8_fp4_ext {

static void sm100_fp8_fp4_mega_moe_ext(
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
    const bool& gated_activation,
    const void* post_expert_norm_scales,
    const float& post_expert_norm_eps,
    const bool& use_trtllm_weights, const bool& overlap
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const int l1_n_factor = gated_activation ? 2 : 1;
    // BF16 shared experts (ReLU^2): `shared_l1_acts` is the caller's BF16 `x`, the shared L2 activations are BF16,
    // and no shared SF is used
    const bool shared_bf16 = num_shared_experts > 0 and shared_l1_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16;
    DG_HOST_ASSERT(not shared_bf16 or (not gated_activation and shared_l2_weights.scalar_type() == torch::headeronly::ScalarType::BFloat16));

    // Activation: SwiGLU, SwiGLU-step (the clamp after SiLU), SiTU (no clamp), or non-gated ReLU^2
    const bool use_situ = activation == "situ";
    const bool clamp_after_silu = activation == "swiglustep";
    DG_HOST_ASSERT(use_situ or clamp_after_silu or activation == "swiglu" or activation == "relu2");
    const auto kernel_activation_clamp = use_situ ? std::numeric_limits<float>::infinity() : activation_clamp;
    DG_HOST_ASSERT(not use_situ or (activation_alpha > 0 and activation_beta >= 0));

    const bool clamped_relu2 = not gated_activation and std::isfinite(activation_clamp);
    const bool skewed_routing = clamped_relu2 and num_experts == 512 and num_shared_experts == 0 and
        not rms_weights.has_value() and post_expert_norm_scales == nullptr and
        (num_ranks == 1 or std::get<1>(mega_moe::get_pull_config(hidden)) > 1);

    // Heuristics: the tiles follow `num_tokens_for_block_m`, the kernel runs `num_tokens` rows
    const auto config = get_mega_moe_inference_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens_for_block_m, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4, gated_activation, skewed_routing);
    // L1 output tiles: gated activations halve `block_n`, and the swizzle with it (128B -> 64B)
    const int l1_out_block_n = config.block_n / l1_n_factor;
    const int l1_out_swizzle_mode = config.swizzle_acts_mode / l1_n_factor;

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
    DG_HOST_ASSERT(not use_trtllm_weights or (config.block_k == 128 and config.block_n == 128 and
                                              config.load_block_n == 128 and config.swizzle_weights_mode == 128));
    // TRT-LLM SFs: one 128-word box per 128 rows and 128 K, the native UTCCP order once the 32-row shuffle is undone
    const auto make_trtllm_sf_desc = [&](const torch::stable::Tensor& sf, const int& n, const int& k) {
        return trtllm::make_trtllm_fp4_sf_tma_desc(sf, false, num_experts_per_rank * n / 128, k / 128, 1, 1);
    };
    const auto tensor_map_l1_weights = use_trtllm_weights ?
        trtllm::make_trtllm_mxfp4_unpacked_tma_desc(l1_weights, config.block_k, config.load_block_n) :
        make_tma_weights_3d_desc(l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = use_trtllm_weights ? make_trtllm_sf_desc(l1_weights_sf, intermediate_hidden, hidden) : make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_weights_sf,
        intermediate_hidden * l1_n_factor, hidden,
        config.block_n, kGranK,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1))
    );
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    const auto tensor_map_l1_output = make_tma_2d_desc(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        l1_out_block_n, config.store_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        l1_out_swizzle_mode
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
    const auto tensor_map_l2_weights = use_trtllm_weights ?
        trtllm::make_trtllm_mxfp4_unpacked_tma_desc(l2_weights, config.block_k, config.load_block_n) :
        make_tma_weights_3d_desc(l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l2_weights_sf = use_trtllm_weights ? make_trtllm_sf_desc(l2_weights_sf, hidden, intermediate_hidden) : make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_weights_sf,
        hidden, intermediate_hidden,
        config.block_n, kGranK,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1))
    );

    // NOTES: without shared experts, or for the SF of BF16 shared experts, the routed maps keep the kernel params valid
    const bool fp8_shared = num_shared_experts > 0 and not shared_bf16;
    auto tensor_map_shared_l1_acts = fp8_shared ? make_tma_2d_desc(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = fp8_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    auto tensor_map_shared_l1_weights = fp8_shared ?
        make_tma_weights_2d_desc(shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = fp8_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l1_weights_sf,
        shared_intermediate_hidden * l1_n_factor, hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    auto tensor_map_shared_l1_output = fp8_shared ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        l1_out_block_n, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        l1_out_swizzle_mode) : tensor_map_l1_output;
    auto tensor_map_shared_l2_acts = fp8_shared ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = fp8_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    auto tensor_map_shared_l2_weights = fp8_shared ?
        make_tma_weights_2d_desc(shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = fp8_shared ? make_tma_sf_desc(
        cute::UMMA::Major::MN, shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, kGranK,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    // BF16 shared experts: the same 128B swizzle atoms hold `block_k / 2` elements on K, and the L1 output (256 B per
    // row and N block) is stored as two 64-column boxes
    const int shared_bf16_block_k = config.block_k / 2;
    if (shared_bf16) {
        // Rows past `num_tokens` are zero-filled; with no tokens, any valid BF16 map does (no shared tasks run)
        tensor_map_shared_l1_acts = num_tokens > 0 ? make_tma_2d_desc(
            shared_l1_acts,
            hidden, num_tokens,
            shared_bf16_block_k, config.load_block_m,
            static_cast<int>(shared_l1_acts.stride(-2)),
            config.swizzle_acts_mode) : make_tma_2d_desc(
            shared_l2_acts,
            shared_intermediate_hidden, num_max_tokens_per_rank,
            shared_bf16_block_k, config.load_block_m,
            static_cast<int>(shared_l2_acts.stride(-2)),
            config.swizzle_acts_mode);
        tensor_map_shared_l1_weights = make_tma_weights_2d_desc(
            shared_l1_weights, shared_bf16_block_k, config.load_block_n, config.swizzle_weights_mode);
        tensor_map_shared_l1_output = make_tma_2d_desc(
            shared_l2_acts,
            shared_intermediate_hidden, num_max_tokens_per_rank,
            shared_bf16_block_k, config.store_block_m,
            static_cast<int>(shared_l2_acts.stride(-2)),
            config.swizzle_acts_mode);
        tensor_map_shared_l2_acts = make_tma_2d_desc(
            shared_l2_acts,
            shared_intermediate_hidden, num_max_tokens_per_rank,
            shared_bf16_block_k, config.load_block_m,
            static_cast<int>(shared_l2_acts.stride(-2)),
            config.swizzle_acts_mode);
        tensor_map_shared_l2_weights = make_tma_weights_2d_desc(
            shared_l2_weights, shared_bf16_block_k, config.load_block_n, config.swizzle_weights_mode);
    }

    // Activation tensors follow the BlockPhase order; preserve full maps above.
    const torch::stable::Tensor* act_tensors[] = {&l1_acts, &l2_acts, &shared_l1_acts, &shared_l2_acts};
    auto partial_act_maps = layout::inference::MegaMoEPartialActMaps();
    constexpr auto kRowStep = layout::inference::MegaMoEPartialActMaps::kRowStep;
    for (int phase_idx = 0; phase_idx < (num_shared_experts > 0 ? 4 : 2); ++ phase_idx) {
        const bool is_shared_bf16_phase = shared_bf16 and phase_idx >= 2;
        const int phase_block_k = is_shared_bf16_phase ? shared_bf16_block_k : config.block_k;
        const bool empty_bf16_l1 = is_shared_bf16_phase and phase_idx == 2 and num_tokens == 0;
        const auto& tensor = empty_bf16_l1 ? shared_l2_acts : *act_tensors[phase_idx];
        const int tensor_rows = (is_shared_bf16_phase and phase_idx == 2 and num_tokens > 0) ?
            num_tokens : static_cast<int>(tensor.size(0));
        for (int row_idx = 1; row_idx * kRowStep < config.load_block_m; ++ row_idx) {
            partial_act_maps.maps[phase_idx][row_idx - 1] = make_tma_2d_desc(
                tensor, static_cast<int>(tensor.size(1)), tensor_rows,
                phase_block_k, row_idx * kRowStep, static_cast<int>(tensor.stride(0)), config.swizzle_acts_mode);
        }
    }

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->mutable_data_ptr<int>();

    const auto device_sms = get_num_sms_for_mega_moe_inference();
    // Leave a third of the clusters for the concurrent mixer.
    const int kOverlapSMs = device_sms / 12 * 4;
    // Keep the original buffer layout. A smaller grid can change the number of live ring slots.
    const bool reduced_grid = overlap and clamped_relu2 and num_ranks > 1 and device_sms > kOverlapSMs and
        (skewed_routing or config.block_m == 16) and num_ring_tokens >= layout::inference::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const auto num_sms = reduced_grid ? device_sms - kOverlapSMs : device_sms;

    // Two rows per warp leave room for the block table without changing the shared memory budget.
    const int num_routes = num_tokens * num_topk;
    const int max_blocks = std::min(num_routes, num_experts + num_routes / config.block_m);
    const int dispatch_warps = config.num_dispatch_threads / 32;
    const int table_words = dispatch_warps * std::max(0, config.num_pull_tokens - 2) * config.num_bytes_per_pull / sizeof(uint32_t);
    const bool local_dispatch = num_ranks == 1 and skewed_routing and
        max_blocks <= num_ring_tokens / config.block_m and num_experts + dispatch_warps + 1 + max_blocks <= table_words;

    // Keep the original specialization and warp control flow for all other activations.
    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe_ext", std::format(R"({}
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_ext.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::fp8_fp4_ext::sm100_fp8_fp4_mega_moe_ext_impl<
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
        {}, {},
        {}, {}, {},
        {}{}
    >);
}};
)", clamped_relu2 ? "#define DG_CLAMPED_RELU2" : "",
        num_max_tokens_per_rank,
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
        gated_activation ? "true" : "false",
        post_expert_norm_scales != nullptr ? "true" : "false",
        to_string(l1_weights.scalar_type()),
        y.scalar_type() == torch::headeronly::ScalarType::Float ? "float" : "nv_bfloat16",
        shared_bf16 ? "cutlass::bfloat16_t" : "cutlass::float_e4m3_t",
        use_trtllm_weights ? "true" : "false",
        clamped_relu2 ? std::format(", {}, {}", local_dispatch, reduced_grid) : ""));

    // Launch
    jit->launch(
        kernel, {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
            .cooperative = clamped_relu2,
        },
        y.mutable_data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        num_tokens,
        post_expert_norm_scales, post_expert_norm_eps,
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

} // namespace deep_gemm::fp8_fp4_ext
