#pragma once

#include <deep_gemm/scheduler/mega_moe/inference.cuh>

// Fork-only scheduling for `sm100_nvfp4_mega_moe` (see `AI/mega-moe-fork.md`): upstream's `MegaMoEScheduler` with
// one decode-shaped rule. When each local expert receives about one M block (`kDecodeShaped`) and tiles are small
// (`BLOCK_M <= 64`), and the ring has a slot for every pool block, a scheduler keeps claiming L1 tasks until none is
// left, then only L2 tasks: no L1 task then waits for an L2 consumer, and the L2 tasks at the tail are short and nearly
// all ready. With larger tiles the L1 epilogue is as long as its mainloop, and upstream's L1/L2 interleaving balances
// the two. Without `kDecodeShaped`, this scheduler is upstream's.
namespace deep_gemm::mega_moe::inference {

#if defined(__CUDACC__) or defined(__CLION_IDE__)

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks, uint32_t kNumLocalityDomains,
          uint32_t kNumSharedExperts = 0,
          bool kDecodeShaped = false>
struct DecodeShapedMegaMoEScheduler: MegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K,
                                                      L1_SHAPE_N, L1_SHAPE_K, L2_SHAPE_N, L2_SHAPE_K,
                                                      kNumExpertsPerRank, kNumSMs, kNumRanks,
                                                      kNumRingBlocks, kNumLocalityDomains, kNumSharedExperts> {
    using Base = MegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K,
                                  L1_SHAPE_N, L1_SHAPE_K, L2_SHAPE_N, L2_SHAPE_K,
                                  kNumExpertsPerRank, kNumSMs, kNumRanks,
                                  kNumRingBlocks, kNumLocalityDomains, kNumSharedExperts>;
    using typename Base::task_info_t;
    using Base::Base;
    static constexpr uint32_t kNumL1Clusters = L1_SHAPE_N / BLOCK_N / 2;
    static constexpr uint32_t kNumL2Clusters = L2_SHAPE_N / BLOCK_N / 2;

    // The consumer side (`get_next_task(task_info_t&)`) is upstream's
    using Base::get_next_task;

    // Upstream's `MegaMoEScheduler::get_next_task()`, with the decode-shaped L1 wave rule
    CUTLASS_DEVICE task_info_t get_next_task() {
        uint32_t m_block_idx, n_cluster_idx;
        while (true) {
            if (this->num_sched_l1_waves != Base::kNumSchedL1WavesDone and this->num_sched_l1_waves) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                // NOTES: decode-shaped small tiles without ring reuse keep claiming L1 tasks until none is left
                if constexpr (kDecodeShaped and BLOCK_M <= 64) {
                    if (this->num_total_m_blocks > kNumRingBlocks)
                        -- this->num_sched_l1_waves;
                } else {
                    -- this->num_sched_l1_waves;
                }

                // No more L1 tasks
                if (not this->template get_next_task_idx<kNumL1Clusters>(
                        this->workspace.get_l1_task_count_ptr(), this->num_total_m_blocks, m_block_idx, n_cluster_idx)) {
                    this->num_sched_l1_waves = Base::kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return this->create_task(BlockPhase::Linear1, m_block_idx, n_cluster_idx, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                if (not this->template get_next_task_idx<kNumL2Clusters>(
                        this->workspace.get_l2_task_count_ptr(), this->num_total_m_blocks, m_block_idx, n_cluster_idx))
                    break;

                // The next task should be L1
                if (this->num_sched_l1_waves != Base::kNumSchedL1WavesDone)
                    this->num_sched_l1_waves = 1;

                // Create task
                auto task_info = this->create_task(BlockPhase::Linear2, m_block_idx, n_cluster_idx, L2_SHAPE_N, L2_SHAPE_K);

                // Wait until all required L1 tasks are fetched from all scheduling queues
                const auto num_required_l1_tasks = (task_info.pool_block_idx + 1) * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i)
                    while (ptx::ld_volatile(this->workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {}
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    // Upstream's `MegaMoEScheduler::mainloop`, calling the `get_next_task()` above
    CUTLASS_DEVICE void mainloop(const uint32_t& num_tokens, const uint8_t* sm_locality_domains) {
        const auto lane_idx = ptx::get_lane_idx();
        this->sm_locality_domain_idx = kNumLocalityDomains == 1 ? 0u : sm_locality_domains[ptx::get_sm_idx()];

        // Shared L2 tasks go before the routed tasks if one wave fits the dispatch gap, else at the tail
        constexpr uint32_t kNumSharedL2Clusters = Base::SHARED_L2_SHAPE_N / BLOCK_N / 2;
        const bool is_shared_l2_early = math::ceil_div(num_tokens, BLOCK_M) * kNumSharedL2Clusters <= kNumSMs / 2;
        if constexpr (Base::kHasShared) {
            // Shared expert L1 tasks do not depend on dispatch.
            this->template shared_mainloop<BlockPhase::SharedLinear1, Base::SHARED_L1_SHAPE_N, Base::SHARED_L1_SHAPE_K>(
                num_tokens, lane_idx, this->workspace.get_shared_l1_task_count_ptr());
            if (is_shared_l2_early)
                this->template shared_mainloop<BlockPhase::SharedLinear2, Base::SHARED_L2_SHAPE_N, Base::SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, this->workspace.get_shared_l2_task_count_ptr());
        }

        // Wait dispatch's results
        this->fetch_expert_recv_count();

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            this->task_info_empty_barriers[this->sched_stage_idx].wait(this->sched_phase ^ 1);
            task_info = get_next_task();
            if (task_info.is_valid()) this->publish_task(task_info, lane_idx);
        } while (task_info.is_valid());

        if constexpr (Base::kHasShared) {
            if (not is_shared_l2_early)
                this->template shared_mainloop<BlockPhase::SharedLinear2, Base::SHARED_L2_SHAPE_N, Base::SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, this->workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel.
        this->publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
        this->task_info_empty_barriers[this->sched_stage_idx].wait(this->sched_phase ^ 1);
    }
};

#endif

} // namespace deep_gemm::mega_moe::inference
