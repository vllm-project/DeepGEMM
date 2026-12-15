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
    const MegaMoEActivation& activation = MegaMoEActivation::kSwiGLU,
    const std::optional<std::pair<torch::stable::Tensor, torch::stable::Tensor>>& nvfp4_global_scales = std::nullopt,
    const std::optional<std::tuple<torch::stable::Tensor, torch::stable::Tensor>>& split_workspace = std::nullopt
) {
    const bool routed_nvfp4 = nvfp4_global_scales.has_value();
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = routed_nvfp4 ? 0 : static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Heuristics
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens_for_block_m, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        routed_nvfp4 ? MmaKind::BF16 : MmaKind::MXFP8FP4, num_shared_experts, routed_fp8, routed_nvfp4, num_tokens);

    // Only the routed FC1 output crosses the kernel boundary. Smaller tiles keep the fused ring.
    const bool split = split_workspace.has_value() and config.block_m == 128;
    // Each wide cluster spans 512 columns. The 64 FC1 dispatch threads need
    // one thread per rank at the NVLink barrier. Shared tasks use the N128 layout.
    const bool wide = split and num_shared_experts == 0 and num_ranks <= 64 and
                      hidden % 512 == 0 and intermediate_hidden % 256 == 0;
    const auto& intermediate = split ? std::get<0>(*split_workspace) : l2_acts;
    const auto& intermediate_sf = split ? std::get<1>(*split_workspace) : l2_acts_sf;
    const int intermediate_rows = split ? static_cast<int>(intermediate.size(0)) : config.num_ring_tokens;
    const int intermediate_sf_rows = split ? intermediate_rows : config.num_sf_ring_tokens;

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
    // Weight SF: one word per row, `block_n` per box, or with `routed_fp8` one 128x128 block scale per 128 rows, 4 per box,
    // or with `routed_nvfp4` the contiguous 2 words per row of each K block, `2 * block_n` per box (in boxes of at most 256)
    const auto weights_sf_desc = [&](const torch::stable::Tensor& sf, const int& shape_n, const int& shape_k, const int& num_groups) {
        if (routed_fp8)
            return sf_desc(sf, shape_n / 128, shape_k, layout::kNumBlockSFWords, num_groups);
        if (routed_nvfp4)
            return make_tma_2d_desc(sf, 2 * shape_n, num_groups * shape_k / config.block_k, 2 * config.block_n / ceil_div(2 * config.block_n, 256), 1,
                                    2 * shape_n, 0);
        return sf_desc(sf, shape_n, shape_k, config.block_n, num_groups);
    };
    // Packed FP4 weights are loaded as raw bytes, 64 per 128-element K block, FP8 routed weights like the shared weights
    const auto routed_weights_desc = [&](const torch::stable::Tensor& w) {
        if (routed_fp8)
            return make_tma_weights_3d_desc(w, config.block_k, wide ? 256 : config.load_block_n, config.swizzle_weights_mode);
        return make_tma_weights_3d_desc(torch::stable::view(w, torch::headeronly::ScalarType::Float8_e4m3fn),
                                        config.block_k / 2, config.load_block_n, config.swizzle_weights_mode);
    };
    // L1 output and L2 activations share storage. SwiGLU halves the width, leaving 128 FP8 channels for N256.
    // NVFP4 at BLOCK_N 192 stores the 32 channels of each 64-row tile
    // BF16 tokens have no SF, the token tensormaps stand in
    const auto tensor_map_l1_acts = acts_desc(l1_acts, hidden, config.num_ring_tokens, config.block_k, config.load_block_m, config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = routed_nvfp4 ? tensor_map_l1_acts : sf_desc(l1_acts_sf, config.num_sf_ring_tokens, hidden, config.sf_block_m, 1);
    const auto tensor_map_l1_weights = routed_weights_desc(l1_weights);
    const auto tensor_map_l1_weights_sf = weights_sf_desc(l1_weights_sf, intermediate_hidden * 2, hidden, num_experts_per_rank);
    const int l1_store_block_n = wide ? 128 : (routed_nvfp4 and config.block_n == 192 ? 32 : config.block_n / 2);
    const int l1_store_swizzle = wide ? 128 : (routed_nvfp4 ? 2 * l1_store_block_n : config.swizzle_acts_mode / 2);
    const auto tensor_map_l1_output = acts_desc(intermediate, intermediate_hidden, intermediate_rows, l1_store_block_n,
                                                routed_nvfp4 ? config.load_block_m : config.block_m,
                                                l1_store_swizzle);
    const auto tensor_map_l2_acts = acts_desc(intermediate, intermediate_hidden, intermediate_rows, config.block_k, config.load_block_m, config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = routed_nvfp4 ? tensor_map_l2_acts : sf_desc(intermediate_sf, intermediate_sf_rows, intermediate_hidden, config.sf_block_m, 1);
    const auto tensor_map_l2_weights = routed_weights_desc(l2_weights);
    const auto tensor_map_l2_weights_sf = weights_sf_desc(l2_weights_sf, hidden, intermediate_hidden, num_experts_per_rank);

    // Without shared experts, the routed tensormaps stand in
    // FP8 shared weights use the 128B swizzling of the tokens
    const bool with_shared = num_shared_experts > 0;
    const auto tensor_map_shared_l1_acts = with_shared ? acts_desc(
        shared_l1_acts, hidden, num_max_tokens_per_rank, config.block_k, config.load_block_m, config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = with_shared ? sf_desc(
        shared_l1_acts_sf, static_cast<int>(shared_l1_acts_sf.size(0)), hidden, config.sf_block_m, 1) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = with_shared ? make_tma_weights_2d_desc(
        shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_acts_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = with_shared ? weights_sf_desc(
        shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, 1) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = with_shared ? acts_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, config.block_n / 2, config.block_m, config.swizzle_acts_mode / 2) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = with_shared ? acts_desc(
        shared_l2_acts, shared_intermediate_hidden, num_max_tokens_per_rank, config.block_k, config.load_block_m, config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = with_shared ? sf_desc(
        shared_l2_acts_sf, static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden, config.sf_block_m, 1) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = with_shared ? make_tma_weights_2d_desc(
        shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_acts_mode) : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = with_shared ? weights_sf_desc(
        shared_l2_weights_sf, hidden, shared_intermediate_hidden, 1) : tensor_map_l2_weights_sf;

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->mutable_data_ptr<int>();

    const auto num_sms = get_num_sms_for_mega_moe();

    const auto launch = [&](const auto& kernel, int threads, int smem, auto... extra) {
        jit->launch(kernel, {
            .num_smem_bytes = smem,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
        },
            y.mutable_data_ptr(), cumulative_local_expert_recv_stats_ptr, num_tokens,
            layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
            tensor_map_l1_acts, tensor_map_l1_acts_sf, tensor_map_l1_weights, tensor_map_l1_weights_sf, tensor_map_l1_output,
            tensor_map_l2_acts, tensor_map_l2_acts_sf, tensor_map_l2_weights, tensor_map_l2_weights_sf,
            tensor_map_shared_l1_acts, tensor_map_shared_l1_acts_sf, tensor_map_shared_l1_weights, tensor_map_shared_l1_weights_sf,
            tensor_map_shared_l1_output, tensor_map_shared_l2_acts, tensor_map_shared_l2_acts_sf,
            tensor_map_shared_l2_weights, tensor_map_shared_l2_weights_sf, extra...);
    };

    if (split) {
        // Each dispatch warp gets a private pull buffer. Two warps can fit
        // whole 4 KiB rows in the same 8 KiB as four 2 KiB buffers.
        int pull_bytes = config.num_bytes_per_pull;
        while (pull_bytes > 2048)
            pull_bytes /= 2;
        const int fc1_pull_bytes = wide and hidden == 4096 ? hidden : pull_bytes;
        const auto compile_phase = [&](sched::BlockPhase phase) {
            return jit->compile("sm90_fp8_fp4_mega_moe_two_stage", std::format(R"(
#define DG_NO_DEVICE_PRINTF
#define DG_DEVICE_ASSERT(cond) do {{ if (not (cond)) {{ asm("trap;"); __builtin_unreachable(); }} }} while (0)
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe_two_stage.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_mega_moe_two_stage_impl<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, static_cast<sched::BlockPhase>({}), {}, {}>);
}}
)", num_max_tokens_per_rank, hidden, intermediate_hidden, num_experts, num_shared_experts, num_topk,
                config.num_ring_tokens, config.num_sf_ring_tokens,
                phase == sched::BlockPhase::Linear1 ? fc1_pull_bytes : pull_bytes, num_sms, num_ranks,
                to_string(activation_clamp), clamp_after_silu ? "true" : "false", to_string(activation_alpha),
                to_string(activation_beta), fast_math ? "true" : "false", static_cast<int>(phase), intermediate_rows, wide ? 256 : 128));
        };
        // Compile both before touching the workspace. The same stream orders the two launches.
        const auto first = compile_phase(sched::BlockPhase::Linear1);
        const auto second = compile_phase(sched::BlockPhase::Linear2);
        auto* sf = intermediate_sf.mutable_data_ptr<float>();
        launch(first, wide ? 384 : 512, SM90ArchSpec::smem_capacity, sf);
        launch(second, 512, SM90ArchSpec::smem_capacity, sf);
        return;
    }

    // Compile
    const auto kernel = jit->compile("sm90_fp8_fp4_mega_moe", std::format(R"(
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
        {},
        {},
        {}
    >);
}};
)", num_max_tokens_per_rank,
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
        num_sms, num_ranks,
        activation == MegaMoEActivation::kSiTU ? "MegaMoEActivation::kSiTU" : "MegaMoEActivation::kSwiGLU",
        to_string(activation_clamp),
        clamp_after_silu ? "true" : "false",
        to_string(activation_alpha),
        to_string(activation_beta),
        fast_math ? "true" : "false",
        config.pingpong ? "true" : "false",
        routed_fp8 ? "true" : "false",
        routed_nvfp4 ? "true" : "false"));

    launch(kernel, config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads,
           config.smem_size,
           routed_nvfp4 ? nvfp4_global_scales->first.const_data_ptr<float>() : nullptr,
           routed_nvfp4 ? nvfp4_global_scales->second.const_data_ptr<float>() : nullptr);
}

} // namespace deep_gemm
