#pragma once

#include "mega_moe_inference.hpp"

namespace deep_gemm::fp8_fp4_ext {

struct FP8FP4MegaMoEExtConfig: MegaMoEInferenceConfig {
    bool batched_sf_pulls, decode_shaped;

    friend std::ostream& operator << (std::ostream& os, const FP8FP4MegaMoEExtConfig& config) {
        os << static_cast<const MegaMoEInferenceConfig&>(config)
           << " [batched_sf_pulls=" << config.batched_sf_pulls
           << ", decode_shaped=" << config.decode_shaped << "]";
        return os;
    }
};

static std::pair<bool, bool> get_launch_variants_for_fp8_fp4_mega_moe_ext(
    const int& num_ranks, const int& num_experts, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& block_m, const int& num_pull_tokens) {
    // When one M block covers an expert (expected + 1 sigma), batch multi-iteration single-token SF pulls
    // (`hidden > 4096`, i.e. > 32 uint32s per token) into one NVLink round trip. Keep decode-shaped evict-first
    // weight loads and L1-first scheduling on small tiles (`block_m <= 64`), where L2 retains reused activations.
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + std::sqrt(num_expected_tokens);
    const bool single_block_m = num_covered_tokens <= block_m;
    const bool batched_sf_pulls = single_block_m and num_pull_tokens == 1 and hidden > 4096;
    const bool decode_shaped = single_block_m and block_m <= 64;
    return {batched_sf_pulls, decode_shaped};
}

static std::pair<int, int> get_pipeline_config_for_mega_moe_inference(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& num_pull_tokens, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind, const bool gated_activation) {
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes(mma_kind);

    // Always multicast on A
    const int load_block_m = block_m / 2;

    // Dispatch region
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = align(
        num_dispatch_warps * (num_bytes_per_pull * num_pull_tokens), kSmemAlignment);
    const int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;

    // C/D output region: max of L1 output staging and L2 BF16 staging.
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int l1_out_block_n = gated_activation ? block_n / 2 : block_n;
    const int smem_cd_l1_sf = num_epilogue_warpgroups * store_block_m *
        static_cast<int>(gated_activation ? sizeof(uint16_t) : sizeof(uint32_t));
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m *
        l1_out_block_n * kNumTMAStoreStages * num_mma_elem_bytes + smem_cd_l1_sf;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m * block_n * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    // Schedule task payloads
    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<true>));

    // Barriers (stage-independent): dispatch + tensor memory full/empty + combine (2 per epilogue warp)
    // + schedule task publish full/empty barriers.
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;

    // Amax warp-pair reduction buffer for SwiGLU's cross-warp amax exchange.
    const int smem_amax_reduction = is_mma_with_sf(mma_kind) ?
        store_block_m * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;

    // Tensor memory pointer
    const int smem_tmem_ptr = 4;

    // SF is aligned to UTCCP 128-element granularity
    const int smem_sfa_per_stage = is_mma_with_sf(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;

    // Per-stage: A tile + B tile + optional SF tiles + full/empty barriers.
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    // Fixed total
    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction + smem_barriers +
        smem_task_info + smem_tmem_ptr;

    // Select maximum number of stages
    const int num_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(num_stages >= 2);

    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

static FP8FP4MegaMoEExtConfig get_mega_moe_inference_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& num_sf_ring_tokens,
    const MmaKind& mma_kind, const bool gated_activation) {

    // Block config
    const auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe_inference(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind);
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = is_mma_with_sf(mma_kind) ?
        SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4) : std::pair(0, 0);
    // NOTES: FP8 activations, FP8 weights, and FP4 weights unpacked to 8-bit in smem all use 128B swizzle
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 32;

    // Thread layout
    const int num_dispatch_threads = 128;
    const int num_non_epilogue_threads = 128;

    // Dispatch config
    auto [num_bytes_per_pull, num_pull_tokens] = mega_moe::get_pull_config(
        hidden * get_num_mma_elem_bytes(mma_kind));
    // Fork: as before the inference rework, pull an FP8 token of at most 8 KiB in one chunk. Upstream's two chunks
    // for 6-8 KiB tokens slow top-8 dispatch as ranks grow (hidden 7168, intermediate 2048: 1.16x at 16 ranks, 1.2x at 32)
    if (mma_kind == MmaKind::MXFP8FP4 and num_pull_tokens == 1 and hidden <= 8192)
        num_bytes_per_pull = hidden;

    // Pipeline
    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe_inference(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull, num_pull_tokens, store_block_m,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        mma_kind, gated_activation);

    const auto [batched_sf_pulls, decode_shaped] = get_launch_variants_for_fp8_fp4_mega_moe_ext(
        num_ranks, num_experts, num_tokens, num_topk, hidden, block_m, num_pull_tokens);

    const auto config = FP8FP4MegaMoEExtConfig{
        MegaMoEInferenceConfig(
            block_m, block_n, block_k,
            load_block_m, load_block_n, store_block_m,
            sf_block_m, sf_block_n,
            num_ring_tokens, is_mma_with_sf(mma_kind) ? num_sf_ring_tokens : 0,
            swizzle_acts_mode, swizzle_weights_mode,
            num_stages, smem_size,
            num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
            num_bytes_per_pull, num_pull_tokens
        ),
        batched_sf_pulls, decode_shaped
    };

    // Print configs for the first time
    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        const auto key = std::format(
            "MegaMoEInferenceConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens, num_topk);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}

} // namespace deep_gemm::fp8_fp4_ext
