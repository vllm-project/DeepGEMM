#pragma once

// Reuse the SM90 PTX helpers in the single-launch implementation.
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh>

namespace deep_gemm {

// Both phases run on the same stream and share routing metadata. Linear1 pulls tokens into
// the dispatch ring, finishes any shared expert, and writes the routed activations and scales
// by logical pool row. Linear2 reads those rows, sends results to their owners, combines the
// top-k slots and resets the workspace. Its first four warps replace dispatch with senders.
template <
    uint32_t kNumMaxTokensPerRank, uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts, uint32_t kNumTopk,
    uint32_t kNumRingTokens, uint32_t kNumSFRingTokens, uint32_t kNumBytesPerPull,
    uint32_t kNumSMs, uint32_t kNumRanks, float kActivationClamp, bool kClampAfterSilu,
    float kActivationAlpha, float kActivationBeta, bool kFastMath,
    sched::BlockPhase kOnlyPhase, uint32_t kSplitRows>
CUTLASS_GLOBAL __launch_bounds__(512, 1) void sm90_fp8_fp4_mega_moe_two_stage_impl(
    void* y, int* cumulative_local_expert_recv_stats, const uint32_t num_tokens,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    float* split_sf) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr bool kFirst = kOnlyPhase == sched::BlockPhase::Linear1;
    constexpr bool kSecond = kOnlyPhase == sched::BlockPhase::Linear2;
    static_assert(kFirst || kSecond);
    static_assert(kNumSharedExperts <= 1 && kNumExperts % kNumRanks == 0);
    constexpr bool kHasShared = kNumSharedExperts == 1;
    constexpr uint32_t BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 128, SF_BLOCK_M = 128;
    constexpr uint32_t kNumKBlocksPerStage = 2, kNumStages = 3;
    constexpr uint32_t kNumDispatchThreads = 128, kNumNonMathThreads = 128, kNumMathThreads = 256;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32, kNumMathWarps = kNumMathThreads / 32;
    constexpr uint32_t kNumTokensPerWarp = 32 / kNumTopk, kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M;
    constexpr uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank);
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2, L2_SHAPE_N = kHidden;
    constexpr uint32_t L1_SHAPE_K = kHidden, L2_SHAPE_K = kIntermediateHidden;
    using task_info_t = sched::TaskInfo<kHasShared>;
    const uint32_t cta_rank_in_cluster = cute::block_rank_in_cluster();
    const bool is_leader_cta = cta_rank_in_cluster == 0;
    const uint32_t sm_idx = blockIdx.x, thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync(), lane_idx = ptx::get_lane_idx();
    const auto prefetch = [](const auto&... maps) { (cute::prefetch_tma_descriptor(&maps), ...); };
    if (warp_idx == 0) {
        if constexpr (kFirst)
            prefetch(tensor_map_l1_acts, tensor_map_l1_acts_sf, tensor_map_l1_weights, tensor_map_l1_weights_sf, tensor_map_l1_output);
        else
            prefetch(tensor_map_l2_acts, tensor_map_l2_acts_sf, tensor_map_l2_weights, tensor_map_l2_weights_sf);
        if constexpr (kFirst && kHasShared) {
            prefetch(tensor_map_shared_l1_acts, tensor_map_shared_l1_acts_sf, tensor_map_shared_l1_weights, tensor_map_shared_l1_weights_sf,
                     tensor_map_shared_l1_output, tensor_map_shared_l2_acts, tensor_map_shared_l2_acts_sf,
                     tensor_map_shared_l2_weights, tensor_map_shared_l2_weights_sf);
        }
    }
    const auto buffer = layout::MegaMoEBuffer(sym_buffer.get_base_ptr(), kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts, kNumMaxTokensPerRank, kNumTopk, kNumRingTokens, kNumSFRingTokens, true, kNumSharedExperts);
    const auto workspace = buffer.workspace;
    const auto transform_sf_token_idx = [](uint32_t idx) { return (idx % 32) * 4 + idx / 32; };
    // Each math warpgroup owns 64 token rows against all 128 FP8 weight rows.
    using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
    using fp8_t = cutlass::float_e4m3_t;
    static_assert(WGMMA::M * 2 == BLOCK_M && WGMMA::N == BLOCK_N);
    constexpr uint32_t kNumWGMMAsPerTile = BLOCK_K / WGMMA::K;
    constexpr uint32_t kSwizzle = 128, kNumBankGroupBytes = 16;
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t kNumL2StoreRowBytes = WGMMA::M * sizeof(nv_bfloat16);
    constexpr uint32_t kNumScheduleStages = 2, kNumAmaxSlots = 2;
    constexpr uint32_t kNumInputSlots = kNumKBlocksPerStage * kNumStages;
    constexpr bool kHasPartialKStage = ((kFirst ? kHidden : kIntermediateHidden) / BLOCK_K) % 2 ||
                                       (kFirst && kHasShared && (L2_SHAPE_K / BLOCK_K) % 2);
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    struct SendMeta { uint32_t base_row, valid_m, n_block, done; };
    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kFirst ? kNumExperts : 1];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kFirst ? kNumDispatchWarps : 1][kFirst ? kNumBytesPerPull : 1];
        union alignas(kSharedMemoryAlignment) {
            fp8_t l1[BLOCK_M * L1_OUT_BLOCK_N];
            nv_bfloat16 l2[kNumMathWarps * 8 * WGMMA::M];
            nv_bfloat16 send[kSecond ? 4 : 1][kSecond ? 16 * BLOCK_N : 1];
        } smem_d;
        alignas(kSharedMemoryAlignment) fp8_t smem_a[kNumInputSlots][BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) fp8_t smem_b[kNumInputSlots][BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumInputSlots][SF_BLOCK_M];
        alignas(128) uint32_t smem_sfb[kNumInputSlots][layout::kNumBlockSFStageWords];
        float peer_amax[kFirst ? kNumAmaxSlots : 1][kFirst ? BLOCK_M : 1];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kFirst ? kNumDispatchWarps : 1];
        Barrier full_barriers[kNumStages], empty_barriers[kNumStages];
        Barrier peer_amax_full_barriers[kFirst ? kNumAmaxSlots : 1];
        Barrier combine_barriers[kSecond ? kNumMathWarps * 2 : 1];
        Barrier task_info_full_barriers[kNumScheduleStages], task_info_empty_barriers[kNumScheduleStages];
        SendMeta send_meta[kSecond ? 4 : 1];
        Barrier send_full[kSecond ? 4 : 1], send_empty[kSecond ? 4 : 1], send_drained;
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, peer_amax);
    static_assert(kFirst || kNumReusableSmemBytes >= 196608);
    static_assert(offsetof(SharedStorage, smem_sfb) % 128 == 0 && sizeof(SharedStorage::smem_sfb[0]) % 128 == 0);
    static_assert(sizeof(SharedStorage) <= 232448);
    if (threadIdx.x == 0) {
        uint32_t num_dynamic_smem_bytes;
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(num_dynamic_smem_bytes));
        DG_DEVICE_ASSERT(sizeof(SharedStorage) <= num_dynamic_smem_bytes);
    }
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);
    if (kFirst && warp_idx == 0) {
        constexpr uint32_t kNumExpertCountUint4 = math::constexpr_ceil_div<uint32_t>(kNumExperts * sizeof(uint32_t), sizeof(uint4));
        for (uint32_t i = lane_idx; i < kNumExpertCountUint4; i += 32)
            ptx::st_shared(reinterpret_cast<uint4*>(smem.expert_token_count) + i, 0u, 0u, 0u, 0u);
    } else if (kFirst && warp_idx == 1) {
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            smem.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        if (cute::elect_one_sync()) {
            for (uint32_t i = 0; i < kNumStages; ++i) {
                smem.full_barriers[i].init(2);  // Separate activation and weight TMA warps.
                smem.empty_barriers[i].init(kNumMathWarps);
            }
            if constexpr (kFirst) {
                for (uint32_t i = 0; i < kNumAmaxSlots; ++i)
                    smem.peer_amax_full_barriers[i].init(1);
            } else {
                for (uint32_t i = 0; i < kNumMathWarps * 2; ++i)
                    smem.combine_barriers[i].init(1);
            }
            for (uint32_t i = 0; i < kNumScheduleStages; ++i) {
                smem.task_info_full_barriers[i].init(1);
                smem.task_info_empty_barriers[i].init(2 * kNumMathThreads);
            }
            if constexpr (kSecond) {
                for (uint32_t ch = 0; ch < 4; ++ch) {
                    smem.send_full[ch].init(2);
                    smem.send_empty[ch].init(1);
                }
                smem.send_drained.init(4);
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    cute::cluster_sync();
    cudaGridDependencySynchronize();

    auto scheduler = sched::MegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K, L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K, kNumExpertsPerRank, kNumSMs, kNumRanks, kNumRingBlocks, 1,
        kNumSharedExperts, false, false, sched::kNumSM90TaskGroupMBlocks>(workspace,
            smem.task_info_full_barriers, smem.task_info_empty_barriers, smem.task_infos);
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        k_block_idx += kNumKBlocksPerStage;
        stage_idx = stage_idx + 1 == kNumStages ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };
    constexpr uint32_t kDispatchBarrierIdx = 0, kDispatchWithMathBarrierIdx = 1, kMathFullBarrierIdx = 2;
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1, kAfterWorkspaceCleanBarrierTag = 2;
    constexpr uint32_t kNumDispatchRegisters = kFirst ? 72 : 64;
    constexpr uint32_t kNumNonMathRegisters = 48, kNumMathRegisters = 192;
    static_assert(kNumDispatchRegisters * kNumDispatchThreads + kNumNonMathRegisters * kNumNonMathThreads +
                  kNumMathRegisters * kNumMathThreads <= 64512);
    constexpr uint32_t kDispatchGridSyncIndex = 0, kMathGridSyncIndex = 1;
    const auto load_weights = [&](const task_info_t& task_info, const uint32_t& k_block_idx, const uint32_t& slot_idx) {
        const auto tensor_map_b_ptr = kSecond ? &tensor_map_l2_weights :
            !task_info.is_shared() ? &tensor_map_l1_weights :
            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights : &tensor_map_shared_l2_weights;
        const auto tensor_map_sfb_ptr = kSecond ? &tensor_map_l2_weights_sf :
            !task_info.is_shared() ? &tensor_map_l1_weights_sf :
            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf : &tensor_map_shared_l2_weights_sf;
        const auto num_k_blocks = task_info.shape_k / BLOCK_K;
        const auto n_block_idx = task_info.n_cluster_idx * 2 + cta_rank_in_cluster;
        const uint32_t half_n = task_info.shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
        const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;
        tma::copy_nd<BLOCK_K, BLOCK_N, kSwizzle, fp8_t, 4>(
            tensor_map_b_ptr, &smem.full_barriers[stage_idx], smem.smem_b[slot_idx], 1,
            k_block_idx * BLOCK_K, half_n_idx, half_idx, expert_idx);
        // Each un-swizzled scale box covers four adjacent 128-row weight blocks.
        constexpr uint32_t kNumSFBBoxWords = layout::kNumBlockSFWords;
        tma::copy<kNumSFBBoxWords, 1, 0>(
            tensor_map_sfb_ptr, &smem.full_barriers[stage_idx], smem.smem_sfb[slot_idx],
            n_block_idx & ~(kNumSFBBoxWords - 1), expert_idx * num_k_blocks + k_block_idx);
        return BLOCK_N * BLOCK_K + kNumSFBBoxWords * static_cast<uint32_t>(sizeof(uint32_t));
    };
    const auto produce = [&](uint32_t blocks, const auto& load) {
        for (uint32_t k = 0; k < blocks; advance_pipeline(k)) {
            smem.empty_barriers[stage_idx].wait(phase ^ 1);
            if (cute::elect_one_sync()) {
                uint32_t bytes = 0;
                #pragma unroll
                for (uint32_t chunk = 0; chunk < kNumKBlocksPerStage; ++chunk) {
                    if constexpr (kHasPartialKStage)
                        if (k + chunk >= blocks) break;
                    bytes += load(k + chunk, stage_idx * kNumKBlocksPerStage + chunk);
                }
                smem.full_barriers[stage_idx].arrive_and_expect_tx(bytes);
            }
            __syncwarp();
        }
    };
    if (kSecond && warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        const uint32_t ch = warp_idx;
        uint32_t recv_phase = 0;
        while (true) {
            smem.send_full[ch].wait(recv_phase);
            const auto meta = smem.send_meta[ch];
            if (meta.done) break;

            // Copy the entire channel into registers before giving its SMEM back.
            // [group][c][row][column]: groups map to original rows 0..7 and 16..23.
            float4 packed[2][2][2];
            #pragma unroll
            for (uint32_t g = 0; g < 2; ++g)
                #pragma unroll
                for (uint32_t c = 0; c < 2; ++c)
                    #pragma unroll
                    for (uint32_t i = 0; i < 2; ++i) {
                        const uint32_t row = i * 4 + lane_idx / 8;
                        const auto bytes = reinterpret_cast<const uint8_t*>(smem.smem_d.send[ch]);
                        packed[g][c][i] = ptx::ld_shared(reinterpret_cast<const float4*>(bytes +
                            (g * 2 + c) * 1024 + row * 128 + ((lane_idx % 8) ^ row) * 16));
                    }
            __syncwarp();
            if (lane_idx == 0) smem.send_empty[ch].arrive();
            float4* dst_ptr = nullptr;
            // base_row already includes r*8; valid_m is relative to ch*32.
            const uint32_t source_row = (lane_idx / 8) * 16 + lane_idx % 8;
            const uint32_t r_offset = meta.base_row % 16;
            if (lane_idx < 16 && source_row + r_offset < meta.valid_m) {
                const auto [rank, token, topk] = *workspace.get_token_src_metadata_ptr(meta.base_row + source_row);
                const auto dst = buffer.combine_token_buffer.get_rank_buffer(topk).get_data_buffer(token);
                dst_ptr = sym_buffer.map(math::advance_ptr<float4>(dst.get_base_ptr(),
                    meta.n_block * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16))), rank);
            }
            #pragma unroll
            for (uint32_t g = 0; g < 2; ++g)
                #pragma unroll
                for (uint32_t i = 0; i < 2; ++i) {
                    const uint32_t row = i * 4 + lane_idx / 8;
                    // The two 128-byte column ranges share the same row pointer.
                    const auto dst = reinterpret_cast<float4*>(__shfl_sync(0xffffffff,
                        reinterpret_cast<uint64_t>(dst_ptr), g * 8 + row));
                    if (dst != nullptr) {
                        dst[lane_idx % 8] = packed[g][0][i];
                        dst[8 + lane_idx % 8] = packed[g][1][i];
                    }
                }
            recv_phase ^= 1;
        }
        __threadfence_system();
        __syncwarp();
        if (lane_idx == 0) smem.send_drained.arrive();
    } else if (kFirst && warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        const auto sync_dispatch = [] { ordered_ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); };
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens; i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                if (i + lane_idx / kNumTopk < num_tokens && lane_idx < kNumActivateLanes) {
                    const int expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0) process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };
        read_topk_idx([&](uint32_t, int expert) { atomicAdd_block(smem.expert_token_count + expert, 1); });
        sync_dispatch();
        #pragma unroll
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem.expert_token_count[i]);
            smem.expert_token_count[i] = static_cast<uint32_t>(
                ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
        }
        sync_dispatch();
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(smem.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
        });
        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, sync_dispatch);
        if (sm_idx == 0) {
            // Clear the peers' combine readiness, and push this launch's grid index + 1 (never zero) to every peer
            if (thread_idx < kNumRanks) {
                *workspace.get_combine_ready_grid_idx_ptr(thread_idx) = 0;
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
            }
            __syncwarp();
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx) =
                    static_cast<uint32_t>(expert_status);
                ordered_ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        sync_dispatch();

        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx, sync_dispatch, false, true);

        ptx::fence_proxy_async_global();

        scheduler.fetch_expert_recv_count();

        // Shared FC1 reads only local inputs. Routed A still waits for l1_full_count.
        if constexpr (!kHasShared)
            ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);
        uint32_t pull_mbarrier_phase = 0;
        auto* pull_buffer = smem.dispatch_send_buffer[warp_idx];
        const auto pull_mbarrier = &smem.dispatch_barriers[warp_idx];
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        cute::array<uint32_t, kNumRanksPerLane> stored_rank_count{};
        uint32_t expert_start_idx = 0, expert_end_idx = 0, expert_pool_block_offset = 0;
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++current_expert_idx >= kNumExpertsPerRank) break;

                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= kNumExpertsPerRank) break;
            if (old_expert_idx != current_expert_idx) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
                    const uint32_t j = i * 32 + lane_idx;
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            auto remaining = stored_rank_count;
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                    remaining[i] -= cute::min(remaining[i], length);
            }
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(ring_block_idx);
                constexpr uint32_t kRingSlotPollSleepNs = 8000;
                while (ptx::ld_volatile(empty_ptr) < l1_empty_count_target)
                    asm volatile("nanosleep.u32 %0;" :: "r"(kRingSlotPollSleepNs));
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                ptx::fence_proxy_async_global();
            }
            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                asm volatile("" ::: "memory");
                ptx::tma_store_1d(math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull), pull_buffer, kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++i) {
                    ptx::tma_load_1d(pull_buffer, math::advance_ptr(src_base_ptr, i * kNumBytesPerPull), pull_mbarrier, kNumBytesPerPull);
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                    if (i + 1 < kNumChunks) issue_and_wait_pull_store(i);
                }
            }
            __syncwarp();
            const auto weight = *sym_buffer.map(buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                                                current_rank_in_expert_idx);
            constexpr uint32_t kNumSFUint32 = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32) local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;

                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {current_rank_in_expert_idx, src_token_idx, src_token_topk_idx % kNumTopk};

                issue_and_wait_pull_store(kNumChunks - 1);
                const bool is_last_token = (token_idx == expert_end_idx - 1);
                ordered_ptx::red_add_rel(workspace.get_l1_full_count_ptr(ring_block_idx), is_last_token ? BLOCK_M - token_idx_in_block : 1u);
            }
            __syncwarp();
        }
    } else if (warp_idx == kNumDispatchWarps) {
        // Activation TMA warp. Shared FC2 can run in FC1 and consumes its readiness counter.
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto tensor_map_a_ptr = kSecond ? &tensor_map_l2_acts :
                !task_info.is_shared() ? &tensor_map_l1_acts :
                task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts : &tensor_map_shared_l2_acts;
            const auto tensor_map_sfa_ptr = kSecond ? &tensor_map_l2_acts_sf :
                !task_info.is_shared() ? &tensor_map_l1_acts_sf :
                task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf : &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = task_info.shape_k / BLOCK_K;
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = (kSecond || task_info.is_shared()) ? pool_block_idx : ring_block_idx;
            if (kFirst && task_info.block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                ptx::fence_proxy_async_global();
            } else if (kFirst && kHasShared && task_info.block_phase == sched::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                ptx::fence_proxy_async_global();
            }
            produce(num_k_blocks, [&](uint32_t k, uint32_t slot) {
                tma::copy<BLOCK_K, BLOCK_M, kSwizzle, fp8_t>(tensor_map_a_ptr, &smem.full_barriers[stage_idx],
                    smem.smem_a[slot], k * BLOCK_K, block_idx * BLOCK_M);
                tma::copy<SF_BLOCK_M, 1, 0>(tensor_map_sfa_ptr, &smem.full_barriers[stage_idx],
                    smem.smem_sfa[slot], block_idx * SF_BLOCK_M, k);
                return sizeof(SharedStorage::smem_a[0]) + sizeof(SharedStorage::smem_sfa[0]);
            });
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
        task_info_t task;
        while (scheduler.get_next_task(task))
            produce(task.shape_k / BLOCK_K, [&](uint32_t k, uint32_t slot) { return load_weights(task, k, slot); });
    } else if (warp_idx == kNumDispatchWarps + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
    } else if (warp_idx == kNumDispatchWarps + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonMathRegisters>();
        if (is_leader_cta) {
            // Shared L1 overlaps dispatch. Shared L2 finishes in FC1.
            const auto sched_lane_idx = ptx::get_lane_idx();
            constexpr uint32_t shape_n = kFirst ? L1_SHAPE_N : L2_SHAPE_N;
            constexpr uint32_t shape_k = kFirst ? L1_SHAPE_K : L2_SHAPE_K;
            if constexpr (kFirst && kHasShared)
                scheduler.template shared_mainloop<sched::BlockPhase::SharedLinear1, L1_SHAPE_N, L1_SHAPE_K>(
                    num_tokens, sched_lane_idx, workspace.get_shared_l1_task_count_ptr());
            scheduler.fetch_expert_recv_count();
            const auto* count = kFirst ? workspace.get_l1_task_count_ptr() : workspace.get_l2_task_count_ptr();
            for (;;) {
                uint32_t m_block, n_cluster;
                scheduler.wait_empty_sched_stage();
                if (!scheduler.template get_next_routed_task_idx<shape_n / BLOCK_N / 2>(count, m_block, n_cluster)) break;
                scheduler.publish_task(scheduler.create_task(kOnlyPhase, m_block, n_cluster, shape_n, shape_k), sched_lane_idx);
            }
            if constexpr (kFirst && kHasShared)
                scheduler.template shared_mainloop<sched::BlockPhase::SharedLinear2, L2_SHAPE_N, L2_SHAPE_K>(
                    num_tokens, sched_lane_idx, workspace.get_shared_l2_task_count_ptr());
            scheduler.task_info_empty_barriers[scheduler.sched_stage_idx].wait(scheduler.get_sched_phase() ^ 1);
            scheduler.publish_task(task_info_t{}, sched_lane_idx);
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
        const auto math_thread_idx = thread_idx - (kNumDispatchThreads + kNumNonMathThreads);
        const auto math_warp_idx = __shfl_sync(0xffffffff, math_thread_idx / 32, 0);
        const auto math_wg_idx = math_warp_idx / 4;
        const auto warp_idx_in_wg = math_warp_idx % 4;
        const auto sync_epilogue = [&]() { ordered_ptx::sync_aligned(kNumMathThreads, kMathFullBarrierIdx); };
        const uint32_t quad_idx = lane_idx % 4;
        const auto pin = [](uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; };
        const uint32_t token_idx = math_wg_idx * WGMMA::M + warp_idx_in_wg * 16 + lane_idx / 4;
        const uint32_t sfa_smem_addr = pin(static_cast<uint32_t>(__cvta_generic_to_shared(
            smem.smem_sfa[0] + transform_sf_token_idx(token_idx))));
        constexpr int layout_type = static_cast<int>(mma::sm90::to_gmma_layout_type<cute::UMMA::Major::K, kSwizzle, fp8_t>());
        auto token_desc = mma::sm90::make_smem_desc(smem.smem_a[0] + math_wg_idx * WGMMA::M * BLOCK_K, layout_type);
        auto weight_desc = mma::sm90::make_smem_desc(smem.smem_b[0], layout_type);
        const uint32_t token_desc_lo = __shfl_sync(0xffffffff, token_desc.reg32_[0], 0);
        const uint32_t weight_desc_lo = __shfl_sync(0xffffffff, weight_desc.reg32_[0], 0);
        if constexpr (kFirst && !kHasShared)
            ordered_ptx::sync_unaligned(kNumDispatchThreads + kNumMathThreads, kDispatchWithMathBarrierIdx);
        uint32_t num_linear1_tasks = 0;
        bool l1_store_pending = false;
        bool pending_l1_shared = false;
        uint32_t pending_l1_block = 0;
        const auto finish_l1_store = [&](bool need_global_visible) {
            if (l1_store_pending && math_thread_idx == 0) {
                if (pending_l1_shared || need_global_visible) {
                    ptx::tma_store_wait<0>();
                    if (pending_l1_shared)
                        ordered_ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pending_l1_block), 1u);
                } else {
                    cute::tma_store_wait<0>();  // The next tile may reuse the TMA source in shared memory.
                }
            }
            l1_store_pending = false;
        };
        uint32_t send_phase = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const bool is_linear1 = kFirst && (!kHasShared || task_info.block_phase != sched::BlockPhase::SharedLinear2);
            const bool is_shared = task_info.is_shared();
            const uint32_t num_k_blocks = task_info.shape_k / BLOCK_K;
            if (kFirst && !is_linear1 && l1_store_pending) {
                finish_l1_store(true);
                sync_epilogue();
            }
            float final_accum[WGMMA::kNumAccum] = {};
            uint32_t next_full_ready = 1;
            const auto mainloop = [&]() {
                float accum[WGMMA::kNumAccum];
                const uint32_t sfb_task_addr = pin(static_cast<uint32_t>(__cvta_generic_to_shared(smem.smem_sfb[0])) +
                    ((task_info.n_cluster_idx * 2 + cta_rank_in_cluster) & (is_linear1 ? 2u : 3u)) * static_cast<uint32_t>(sizeof(uint32_t)));
                const uint32_t sfb_up_offset = pin(is_linear1 ? static_cast<uint32_t>(sizeof(uint32_t)) : 0u);
                // A warpgroup without valid tokens only keeps the pipeline going, its accumulators stay zero
                if (math_wg_idx * WGMMA::M >= task_info.valid_m) {
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        smem.full_barriers[stage_idx].wait(phase);
                        if (lane_idx == 0) smem.empty_barriers[stage_idx].arrive();
                        __syncwarp();
                    }
                    return;
                }
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    if (not next_full_ready)
                        smem.full_barriers[stage_idx].wait(phase);

                    // Share stage synchronization, but scale/promote every K128 independently.
                    #pragma unroll
                    for (uint32_t chunk = 0; chunk < kNumKBlocksPerStage; ++chunk) {
                        if constexpr (kHasPartialKStage) {
                            if (k_block_idx + chunk >= num_k_blocks) break;
                        }
                        const uint32_t slot_idx = stage_idx * kNumKBlocksPerStage + chunk;
                        const uint32_t sfb_stage_addr = sfb_task_addr + slot_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_sfb[0]));
                        const float weight_scales[2] = {__uint_as_float(ptx::ld_shared_u32(sfb_stage_addr)), __uint_as_float(ptx::ld_shared_u32(sfb_stage_addr + sfb_up_offset))};
                        const uint32_t token_base_lo = token_desc_lo + slot_idx * (sizeof(SharedStorage::smem_a[0]) / 16);
                        const uint32_t weight_base_lo = weight_desc_lo + slot_idx * (sizeof(SharedStorage::smem_b[0]) / 16);
                        #pragma unroll
                        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumWGMMAsPerTile; ++k) {
                            token_desc.reg32_[0] = token_base_lo + k * WGMMA::K / 16;
                            weight_desc.reg32_[0] = weight_base_lo + k * WGMMA::K / 16;
                            WGMMA::wgmma(token_desc, weight_desc, accum, k > 0);
                        }
                        ptx::warpgroup_commit_batch();
                        const uint32_t sfa_stage_addr = sfa_smem_addr + slot_idx * static_cast<uint32_t>(sizeof(SharedStorage::smem_sfa[0]));
                        const float token_scales[2] = {__uint_as_float(ptx::ld_shared_u32(sfa_stage_addr)),
                                                       __uint_as_float(ptx::ld_shared_u32(sfa_stage_addr + 32 * static_cast<uint32_t>(sizeof(uint32_t))))};
                        const float scales[2][2] = {{weight_scales[0] * token_scales[0], weight_scales[1] * token_scales[0]},
                                                    {weight_scales[0] * token_scales[1], weight_scales[1] * token_scales[1]}};
                        if (chunk + 1 == kNumKBlocksPerStage || (kHasPartialKStage && k_block_idx + chunk + 1 == num_k_blocks)) {
                            const uint32_t next_stage_idx = (stage_idx + 1) % kNumStages;
                            next_full_ready = smem.full_barriers[next_stage_idx].test_wait(phase ^ (next_stage_idx == 0));
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_wait<0>();

                        // Accumulator `i * 4 + j` is channel `8 * i + 2 * quad_idx + j % 2` of token `j / 2`, and the 8-row gate/up interleave
                        // makes odd `i` the up channels
                        #pragma unroll
                        for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                            #pragma unroll
                            for (uint32_t j = 0; j < 4; ++j)
                                final_accum[i * 4 + j] = __fmaf_rn(accum[i * 4 + j], scales[j / 2][i % 2], final_accum[i * 4 + j]);
                        }
                    }

                    ordered_ptx::fence_view_async_shared();
                    __syncwarp();
                    if (lane_idx == 0) smem.empty_barriers[stage_idx].arrive();
                    __syncwarp();
                }
            };
            smem.full_barriers[stage_idx].wait(phase);
            scheduler.release_task_info();
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            // Routed A is ready now, so dispatch has also published both row weights.
            // Keep them in registers during the K loop and consume them in SwiGLU.
            float topk_weights[2] = {1.f, 1.f};
            if (kFirst && !is_shared) {
                const auto weights = buffer.l1_topk_weights_buffer.get_base_ptr<float>() + ring_m_idx + token_idx;
                topk_weights[0] = weights[0];
                topk_weights[1] = weights[8];
            }
            mainloop();
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + cta_rank_in_cluster;
            if (is_linear1) {
                const auto apply_swiglu = [&](const float2& gate_accum, const float2& up_accum, const float2& weights) {
                    auto bf16_gate = __float22bfloat162_rn(gate_accum);
                    auto bf16_up = __float22bfloat162_rn(up_accum);

                    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                        if constexpr (not kClampAfterSilu)
                            bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                        bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                        bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                    }
                    const auto gate = __bfloat1622float2(bf16_gate);
                    const auto up = __bfloat1622float2(bf16_up);
                    const auto activate = [](float g, float u, float w) {
                        const float x = -g * kActivationAlpha;
                        const float denom = 1.f + (kFastMath ? __expf(x) : expf(x));
                        float silu = kFastMath ? g * math::fast_rcp(denom) : g / denom;
                        if constexpr (kClampAfterSilu) silu = fminf(silu, kActivationClamp);
                        if constexpr (kActivationBeta != 0.f) u += kActivationBeta;
                        return silu * u * w;
                    };
                    return float2{activate(gate.x, up.x, weights.x), activate(gate.y, up.y, weights.y)};
                };

                // Refine both the FP8 scale and its reciprocal with an FMA.
                const auto get_sf = [](const float& amax) {
                    const float a = fmaxf(amax, 1e-4f), q = a * (1.0f / 448.0f);
                    return __fmaf_rn(__fmaf_rn(-q, 448.0f, a), 1.0f / 448.0f, q);
                };
                const auto get_sf_inv = [](const float& sf) {
                    const float r = math::fast_rcp(sf);
                    return __fmaf_rn(__fmaf_rn(-sf, r, 1.0f), r, r);
                };
                const auto amax_slot_idx = num_linear1_tasks % kNumAmaxSlots;
                const auto amax_slot_phase = (num_linear1_tasks / kNumAmaxSlots) & 1;
                auto& peer_amax_full_barrier = smem.peer_amax_full_barriers[amax_slot_idx];
                const auto peer_cta_idx = cta_rank_in_cluster ^ 1;
                constexpr uint32_t kNumThreadChannelPairs = WGMMA::kNumAccum / 8;
                float2 activations[2][kNumThreadChannelPairs];
                float amax[2];
                #pragma unroll
                for (uint32_t r = 0; r < 2; ++r) {
                    const float weight = topk_weights[r];
                    amax[r] = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumThreadChannelPairs; ++i) {
                        activations[r][i] = apply_swiglu({final_accum[i * 8 + r * 2 + 0], final_accum[i * 8 + r * 2 + 1]},
                                                         {final_accum[i * 8 + r * 2 + 4], final_accum[i * 8 + r * 2 + 5]},
                                                         {weight, weight});
                        amax[r] = fmaxf(amax[r], fmaxf(fabsf(activations[r][i].x), fabsf(activations[r][i].y)));
                    }

                    amax[r] = math::warp_reduce<4, false>(amax[r], math::ReduceMax<float>());
                }

                // Every warp sends the amax of its 16 tokens to the peer CTA, whose barrier takes all of them
                ptx::fence_acq_rel_cluster();
                if (math_thread_idx == 0)
                    peer_amax_full_barrier.arrive_and_expect_tx(BLOCK_M * sizeof(float), peer_cta_idx);
                if (quad_idx < 2) {
                    ptx::st_async_cluster_u32(smem.peer_amax[amax_slot_idx] + token_idx + quad_idx * 8,
                                              __float_as_uint(quad_idx == 0 ? amax[0] : amax[1]), peer_cta_idx, peer_amax_full_barrier);
                }
                peer_amax_full_barrier.wait(amax_slot_phase);
                ++num_linear1_tasks;
                finish_l1_store(false);
                sync_epilogue();

                float sf[2];
                const auto peer_amax = smem.peer_amax[amax_slot_idx];
                #pragma unroll
                for (uint32_t r = 0; r < 2; ++r) {
                    sf[r] = get_sf(fmaxf(amax[r], ptx::ld_shared(peer_amax + token_idx + r * 8)));
                    const float sf_inv = get_sf_inv(sf[r]);

                    // 64B swizzling: 16-byte chunk `c` of token row `t` is at `c ^ ((t / 2) % 4)`, with `(t / 2) % 4 = lane_idx / 8` here
                    const auto smem_row = reinterpret_cast<uint8_t*>(smem.smem_d.l1) + (token_idx + r * 8) * L1_OUT_BLOCK_N + quad_idx * 2;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumThreadChannelPairs; ++i) {
                        const auto fp8x2 = __nv_fp8x2_e4m3(make_float2(activations[r][i].x * sf_inv, activations[r][i].y * sf_inv));
                        *reinterpret_cast<uint16_t*>(smem_row + ((i / 2) ^ (lane_idx / 8)) * kNumBankGroupBytes + (i % 2) * 8) = fp8x2.__x;
                    }
                }
                if (is_leader_cta and quad_idx < 2) {
                    const auto sf_ptr = is_shared ?
                        buffer.shared_l2_sf_buffer.get_base_ptr<uint32_t>() + task_info.n_cluster_idx * kNumSharedSFTokens :
                        reinterpret_cast<uint32_t*>(split_sf) + task_info.n_cluster_idx * kSplitRows;
                    sf_ptr[pool_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx + quad_idx * 8)] = __float_as_uint(quad_idx == 0 ? sf[0] : sf[1]);
                }
                ordered_ptx::fence_view_async_shared();
                sync_epilogue();
                if (math_thread_idx == 0) {
                    const auto tensor_map_l1_output_ptr = is_shared ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                    cute::SM90_TMA_STORE_2D::copy(tensor_map_l1_output_ptr, smem.smem_d.l1, n_block_idx * L1_OUT_BLOCK_N, m_idx);
                    cute::tma_store_arrive();
                    if (!is_shared)
                        ordered_ptx::red_add_rel(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                }
                l1_store_pending = true;
                pending_l1_shared = is_shared;
                pending_l1_block = pool_block_idx;
                __syncwarp();
                continue;
            }
            // Both FC2 destinations stage one 8-row by 64-channel BF16 fragment per warp.
            const auto stage_bf16 = [&](uint8_t* dst, uint32_t r, uint32_t c) {
                #pragma unroll
                for (uint32_t i = 0; i < 8; i += 4) {
                    auto* v = final_accum + (c * 8 + i) * 4 + r * 2;
                    ptx::SM90_U32x4_STSM_N<uint32_t>::copy(
                        math::cast_into_bf16_and_pack(v[0], v[1]), math::cast_into_bf16_and_pack(v[4], v[5]),
                        math::cast_into_bf16_and_pack(v[8], v[9]), math::cast_into_bf16_and_pack(v[12], v[13]),
                        dst + (lane_idx % 8) * 128 + ((i + lane_idx / 8) ^ (lane_idx % 8)) * 16);
                }
            };
            if constexpr (kSecond) {
                const uint32_t ch = math_warp_idx / 2;
                if (ch * 32 >= valid_m) {
                    __syncwarp();
                    continue;
                }
                #pragma unroll
                for (uint32_t r = 0; r < 2; ++r) {
                    smem.send_empty[ch].wait(send_phase ^ 1);
                    const auto warp_smem_d = reinterpret_cast<uint8_t*>(smem.smem_d.send[ch]) +
                                             (math_warp_idx & 1) * 2048;
                    #pragma unroll
                    for (uint32_t c = 0; c < 2; ++c)
                        stage_bf16(warp_smem_d + c * 1024, r, c);
                    if ((math_warp_idx & 1) == 0 && lane_idx == 0)
                        smem.send_meta[ch] = {m_idx + ch * 32 + r * 8, valid_m - ch * 32, n_block_idx, 0};
                    __syncwarp();
                    if (lane_idx == 0) smem.send_full[ch].arrive();
                    send_phase ^= 1;
                    __syncwarp();
                }
                __syncwarp();
                continue;
            } else if constexpr (kHasShared) {
                // Shared FC2 writes its BF16 contribution into the local extra combine slot.
                constexpr uint32_t kNumWarpStoreBytes = 8 * kNumL2StoreRowBytes;
                DG_STATIC_ASSERT(kNumMathWarps * kNumWarpStoreBytes <= sizeof(SharedStorage::smem_d.l2), "Invalid L2 store staging size");
                const auto warp_smem_d = reinterpret_cast<uint8_t*>(smem.smem_d.l2) + math_warp_idx * kNumWarpStoreBytes;
                const uint32_t first_token_idx = token_idx - lane_idx / 4;
                float4* dst_ptr = nullptr;
                if (lane_idx < 16 and first_token_idx + lane_idx < valid_m) {
                    const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(kNumTopk)
                        .get_data_buffer(m_idx + first_token_idx + lane_idx);
                    dst_ptr = math::advance_ptr<float4>(dst_token.get_base_ptr(),
                        n_block_idx * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)));
                }
                if (first_token_idx < valid_m) {
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++r) {
                        #pragma unroll
                        for (uint32_t c = 0; c < WGMMA::kNumAccum / 32; ++c) {
                            stage_bf16(warp_smem_d, r, c);
                            __syncwarp();

                            // 8 lanes write 128 bytes of one token row
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; i += 4) {
                                const uint32_t row = i + lane_idx / 8;
                                const auto packed = ptx::ld_shared(reinterpret_cast<const float4*>(
                                    warp_smem_d + row * kNumL2StoreRowBytes + ((lane_idx % 8) ^ row) * kNumBankGroupBytes));
                                const auto row_dst_ptr = reinterpret_cast<float4*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(dst_ptr), r * 8 + row));
                                if (row_dst_ptr != nullptr)
                                    row_dst_ptr[c * 8 + lane_idx % 8] = packed;
                            }
                            __syncwarp();
                        }
                    }
                }
                __syncwarp();
            }
        }
        if constexpr (kFirst) {
            finish_l1_store(true);
            // The per-tile read wait recycles smem. Drain the stores before handing the full pool to FC2.
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        } else {
            const uint32_t ch = math_warp_idx / 2;
            smem.send_empty[ch].wait(send_phase ^ 1);
            if ((math_warp_idx & 1) == 0 && lane_idx == 0) smem.send_meta[ch].done = 1u;
            __syncwarp();
            if (lane_idx == 0) smem.send_full[ch].arrive();
            smem.send_drained.wait(0);
            sync_epilogue();
            // Reuse shared memory from the start up to `peer_amax`
            constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
            constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
            constexpr uint32_t kNumChunkSlots = 3;
            constexpr uint32_t kNumMaxRegistersForBuffer = 128;
            constexpr uint32_t kNumChunks =
                kNumChunkSlots * kNumMathWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
            constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
            constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
            constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
            DG_STATIC_ASSERT(kNumChunkSlots * kNumMathWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
            DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
            DG_STATIC_ASSERT(kNumTopk + (kHasShared ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
            const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
                return math::advance_ptr<uint4>(smem_buffer, (math_warp_idx + i * kNumMathWarps) * kNumChunkBytes);
            });
            const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (math_warp_idx + kNumMathWarps * 2) * kNumChunkBytes);

            auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
                return &smem.combine_barriers[i + math_warp_idx * 2];
            });
            uint32_t combine_phase = 0;
            uint32_t load_stage_idx = 0;

            const bool notify_peer = sm_idx == 0 && math_thread_idx < kNumRanks;
            const uint64_t peer_grid_idx = notify_peer ? *workspace.get_peer_grid_idx_ptr(math_thread_idx) : 0;
            comm::grid_sync<kNumSMs, kMathGridSyncIndex>(workspace, sm_idx, math_thread_idx, sync_epilogue);
            if (notify_peer)
                ptx::st_rel_sys(sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), math_thread_idx), peer_grid_idx);
            ordered_ptx::fence_view_async_shared();
            const auto grid_idx = *workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx);
            for (uint32_t token_chunk_idx = math_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumMathWarps) {
                const uint32_t token_idx = token_chunk_idx / kNumChunks;
                const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

                const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                    (kHasShared and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
                const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

                const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
                const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                    is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                                 [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                ptx::fence_proxy_async_global();
                const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;
                uint32_t mask = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask) {
                        // Shared slot goes first, then routed slots in top-k order
                        uint32_t slot_idx = __ffs(mask) - 1;
                        if constexpr (kHasShared)
                            if (mask >> kNumTopk) slot_idx = kNumTopk;
                        mask ^= 1u << slot_idx;
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        __syncwarp();
                        return true;
                    }
                    return false;
                };

                bool do_reduce = move_mask_and_load(load_stage_idx);
                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                while (do_reduce) {
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                            ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                    }
                    ordered_ptx::fence_view_async_shared();
                    __syncwarp();
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
                    if (j == 0) {
                        ptx::tma_store_wait<0>();
                        __syncwarp();
                    }
                    ptx::st_shared(combine_store_buffer + j * 32 + lane_idx, casted.x, casted.y, casted.z, casted.w);
                }
                __syncwarp();
                if (cute::elect_one_sync()) {
                    ordered_ptx::fence_view_async_shared();
                    ptx::tma_store_1d(
                        math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                        combine_store_buffer, kNumChunkBytes);
                    cute::tma_store_arrive();
                }
                __syncwarp();
            }
            cute::tma_store_wait<0>();
            // All local FC2 tasks have finished at the math grid barrier above. Reset the
            // per-launch dispatch metadata before any peer is allowed to start dispatch again.
            const uint32_t idx = sm_idx * kNumMathThreads + math_thread_idx;
            constexpr uint32_t stride = kNumSMs * kNumMathThreads;
            for (uint32_t i = idx; i < kNumExperts; i += stride) {
                workspace.get_expert_send_count_ptr()[i] = 0;
                workspace.get_expert_recv_count_ptr()[i] = 0;
            }
            for (uint32_t i = idx; i < kNumExpertsPerRank; i += stride) {
                const auto count = static_cast<int>(*workspace.get_expert_recv_count_sum_ptr(i));
                if (cumulative_local_expert_recv_stats != nullptr)
                    ptx::red_add(cumulative_local_expert_recv_stats + i, count);
                *workspace.get_expert_recv_count_sum_ptr(i) = 0;
            }
            for (uint32_t i = idx; i < kNumRingBlocks; i += stride) {
                *workspace.get_l1_full_count_ptr(i) = 0;
                *workspace.get_l1_empty_count_ptr(i) = 0;
            }
            if constexpr (kHasShared) {
                for (uint32_t i = idx; i < workspace.num_shared_l2_pool_blocks; i += stride)
                    *workspace.get_shared_l2_full_count_ptr(i) = 0;
                if (idx == 0) {
                    *workspace.get_shared_l1_task_count_ptr() = 0;
                    *workspace.get_shared_l2_task_count_ptr() = 0;
                }
            }
            if (idx == 0)
                *workspace.get_l1_task_count_ptr() = *workspace.get_l2_task_count_ptr() = 0;
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumMathThreads, kMathGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, math_thread_idx, sync_epilogue, true, false);
        }
    }

    // The peer CTA may still access the shared memory
    cute::cluster_sync();
#else
    DG_DEVICE_ASSERT(false && "This kernel requires SM90a");
#endif
}

} // namespace deep_gemm
