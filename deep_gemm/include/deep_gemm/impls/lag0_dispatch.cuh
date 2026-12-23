#pragma once

#include <cstdint>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::lag0 {

// Balance the two hosts after subtracting this edge from their tile loads.
// Break ties towards the first host, then fit the token quota to the chosen tiles.
CUTLASS_DEVICE int left_tiles(int tiles, int delta) {
    const int next = (tiles + delta + 1) >> 1;
    return next < 0 ? 0 : (next > tiles ? tiles : next);
}

CUTLASS_DEVICE int left_quota(int n, int block_m, int a, int b, int delta) {
    const int lo = n > block_m * b ? n - block_m * b : 0;
    const int hi = n < block_m * a ? n : block_m * a;
    const int q = (n + block_m * delta + 1) >> 1;
    return q < lo ? lo : (q > hi ? hi : q);
}

// Differencing consecutive prefixes apportions exactly q tokens, first across
// sources and then across the CTAs on each source, including empty intervals.
CUTLASS_DEVICE uint32_t quota_prefix(uint32_t prefix, uint32_t q, uint32_t n) {
    return n ? static_cast<uint32_t>(uint64_t(prefix) * q / n) : 0;
}

template <uint32_t kNumLogicalExperts, uint32_t kMaxSplits, uint32_t kNumExpertsPerRank,
          uint32_t kNumRanks, uint32_t kNumSMs, uint32_t kBlockM, uint32_t kNumTopk,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumDispatchThreads>
struct Dispatch {
    using Workspace = layout::inference::Workspace;
    using Peers = layout::SymBuffer<kNumRanks>;

    // See pack_split_route_cfg. Two 9-bit physical IDs precede the one-based split index.
    static constexpr uint32_t kPhysBits = 9, kPhysMask = 511, kSplitShift = 18;
    static constexpr uint32_t kSplitBits = 5, kNoSplit = 31;
    static constexpr uint32_t kRankBits = 4, kRankMask = 15;
    static constexpr uint32_t kNumExperts = kNumLogicalExperts + kMaxSplits;
    static constexpr uint32_t kStride = kNumSMs * kNumDispatchThreads;
    static constexpr uint32_t kIters = math::constexpr_ceil_div(kNumMaxTokensPerRank * kNumTopk, kStride);
    static constexpr uint64_t kArrival = 1ull << 32;
    static_assert(kIters <= 4 && kMaxSplits <= 16 && kSplitBits * kIters <= 32);
    static_assert(kMaxSplits > 0 && kMaxSplits <= kNumLogicalExperts && kNumExperts <= kPhysMask);
    static_assert(kNumRanks >= 2 && kNumRanks <= (1u << kRankBits) && kNumExpertsPerRank <= 64);
    static_assert(kNumSMs > 1 && kNumSMs % 2 == 0 && kNumTopk <= 31 && kNumTopk <= kNumLogicalExperts);
    static_assert(math::constexpr_ceil_div(kNumRanks * kNumMaxTokensPerRank, kBlockM) <= UINT16_MAX);

    CUTLASS_DEVICE static int wait_count(const uint64_t* ptr, uint32_t arrivals) {
        uint64_t value;
        while (uint32_t((value = ptx::ld_volatile(ptr)) >> 32) != arrivals)
            __nanosleep(32);
        return int(uint32_t(value));
    }

    CUTLASS_DEVICE static void publish(const Workspace& ws, const Peers& peers, uint32_t phys, uint64_t status) {
        const auto rank = phys / kNumExpertsPerRank, slot = phys % kNumExpertsPerRank;
        ptx::st_relaxed_sys(peers.map(ws.get_expert_recv_count_ptr(peers.rank_idx, slot), rank), status);
        ptx::red_add_relaxed_sys(peers.map(ws.get_expert_recv_count_sum_ptr(slot), rank), status);
    }

    // One lane per rank holds a load, one lane per split holds an edge in logical order.
    CUTLASS_DEVICE static void solve(const uint32_t* pairs, const Workspace& ws, const Peers& peers,
                                     uint64_t* bg, uint64_t* src, uint64_t* qc, uint64_t* ready) {
        const auto lane = ptx::get_lane_idx();
        const auto singles = pairs + kMaxSplits;
        int background = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++ i) {
            if ((singles[i] >> lane) & 1) {
                const auto ptr = ws.get_expert_recv_count_sum_ptr(i * 32 + lane);
                background += math::ceil_div(wait_count(ptr, kNumRanks), int(kBlockM));
            }
        }
        background = __reduce_add_sync(0xffffffff, background);
        if (lane < kNumRanks)
            ptx::st_relaxed_sys(peers.map(bg + peers.rank_idx, lane), kArrival | background);

        int load = lane < kNumRanks ? wait_count(bg + lane, 1) : 0;
        const uint32_t pair = lane < kMaxSplits ? pairs[lane] : 0;
        const bool valid = lane < kMaxSplits && (pair >> kPhysBits) != kPhysMask;
        int n = 0, prefix = 0, my_count = 0;
        if (valid) {
            #pragma unroll 1
            for (uint32_t r = 0; r < kNumRanks; ++ r) {
                const int count = wait_count(src + lane * kNumRanks + r, 1);
                n += count;
                if (r < peers.rank_idx)
                    prefix += count;
                if (r == peers.rank_idx)
                    my_count = count;
            }
        }

        const uint32_t u = (pair & kPhysMask) / kNumExpertsPerRank;
        const uint32_t v = valid ? (pair >> kPhysBits) / kNumExpertsPerRank : 0;
        const uint32_t h = math::ceil_div(n, int(kBlockM));
        uint32_t a = math::ceil_div(n, 2 * int(kBlockM)), b = math::ceil_div(n - 1, 2 * int(kBlockM));
        int delta = 0;
        constexpr bool kPowerOfTwo = (kMaxSplits & (kMaxSplits - 1)) == 0;
        const uint32_t packed_edge = u | (v << kRankBits) | (h << (2 * kRankBits));
        uint32_t k = 0;

        // Seed with an even token split, then rebalance in two ordered sweeps.
        #pragma unroll 1
        for (uint32_t step = 0; step < 3 * kMaxSplits; ++ step) {
            if constexpr (kPowerOfTwo)
                k = step & (kMaxSplits - 1);
            const uint32_t edge = __shfl_sync(0xffffffff, packed_edge, k);
            const uint32_t x = edge & kRankMask, y = (edge >> kRankBits) & kRankMask;
            const int tiles = edge >> (2 * kRankBits);
            const uint32_t old = __shfl_sync(0xffffffff, a | (b << 16), k);
            const int left = old & UINT16_MAX, right = old >> 16;
            int dx = left, dy = right;
            if (step >= kMaxSplits) {
                const int lx = __shfl_sync(0xffffffff, load, x);
                const int ly = __shfl_sync(0xffffffff, load, y);
                const int diff = (ly - right) - (lx - left);
                const int next = left_tiles(tiles, diff);
                dx = next - left;
                dy = tiles - next - right;
                if (lane == k) {
                    a = next;
                    b = tiles - next;
                    delta = diff;
                }
            }
            load += (lane == x ? dx : 0) + (lane == y ? dy : 0);
            if constexpr (!kPowerOfTwo)
                k = k + 1 == kMaxSplits ? 0 : k + 1;
        }
        if (lane < kMaxSplits) {
            const int q = left_quota(n, kBlockM, a, b, delta);
            const auto qs = quota_prefix(prefix + my_count, q, n) - quota_prefix(prefix, q, n);

            // A padded pair owns one hole. Publish its zero count as well.
            publish(ws, peers, pair & kPhysMask, kArrival | qs);
            if (valid)
                publish(ws, peers, pair >> kPhysBits, kArrival | (my_count - qs));
            qc[lane] = qs | (uint64_t(my_count) << 32);
        }
        __syncwarp();
        if (lane == 0)
            ptx::st_rel(ready, 1);
    }

    CUTLASS_DEVICE static void scatter(const Workspace& ws, const Peers& peers, int64_t* ids,
                                       uint32_t j, uint32_t phys, uint32_t slot) {
        const auto ptr = ws.get_src_token_topk_idx_ptr(phys % kNumExpertsPerRank, peers.rank_idx, slot);
        ptx::st_relaxed_sys(peers.map(ptr, phys / kNumExpertsPerRank), j + 1);
        ids[j] = phys;
    }

    CUTLASS_DEVICE static void run(const uint32_t* routes, const Workspace& ws, const Peers& peers,
                                   uint32_t* counts, int64_t* ids, uint32_t num_tokens, uint32_t barrier_idx) {
        const auto t = threadIdx.x;
        const auto first = blockIdx.x * kNumDispatchThreads + t;
        const bool solver = blockIdx.x == 0 && t < 32;
        const auto pairs = routes + kNumLogicalExperts;

        // The unused send-count suffix holds background loads, source counts,
        // packed source quota/count pairs and a single release/acquire flag.
        auto bg = ws.get_expert_send_count_ptr() + kNumExperts;
        auto src = bg + kNumRanks;
        auto qc = src + kMaxSplits * kNumRanks;
        auto ready = qc + kMaxSplits;
        auto ranges = counts + kNumLogicalExperts;
        auto split_offsets = ranges + 2 * kMaxSplits;

        uint32_t logical[kIters];
        #pragma unroll
        for (uint32_t i = 0; i < kIters; ++ i) {
            const auto j = first + i * kStride;
            uint32_t e = kNumLogicalExperts;
            if (j < num_tokens * kNumTopk) {
                const int64_t raw = ids[j];
                if (uint64_t(raw) < kNumLogicalExperts) {
                    e = uint32_t(raw);
                    atomicAdd_block(counts + e, 1);
                } else if (raw != -1) {
                    ids[j] = -1;
                }
            }
            logical[i] = e;
        }
        ptx::sync_unaligned(kNumDispatchThreads, barrier_idx);

        // Last CTA publishes each singleton to its owner or multicasts the
        // source count to every solver. Idle sources participate too.
        #pragma unroll 1
        for (uint32_t e = t; e < kNumLogicalExperts; e += kNumDispatchThreads) {
            const uint32_t local = counts[e];
            const uint64_t add = kArrival | local;
            const auto old = ptx::atomic_add(ws.get_expert_send_count_ptr(e), add);
            counts[e] = uint32_t(old);
            const auto route = routes[e];
            const auto status = kArrival | uint32_t(old + add);
            if (route >> kSplitShift) {
                const auto k = (route >> kSplitShift) - 1;
                ranges[2 * k] = uint32_t(old);
                ranges[2 * k + 1] = local;
                if (old >> 32 == kNumSMs - 1) {
                    #pragma unroll 1
                    for (uint32_t r = 0; r < kNumRanks; ++ r)
                        ptx::st_relaxed_sys(peers.map(src + k * kNumRanks + peers.rank_idx, r), status);
                }
            } else if (old >> 32 == kNumSMs - 1) {
                publish(ws, peers, route & kPhysMask, status);
            }
        }
        ptx::sync_unaligned(kNumDispatchThreads, barrier_idx);

        // Delay only the solver warp's scatter. Other warps finish singles now.
        uint32_t split_packed = ~0u;
        if (solver) {
            solve(pairs, ws, peers, bg, src, qc, ready);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < kIters; ++ i) {
                const auto j = first + i * kStride;
                uint32_t k = kNoSplit;
                if (logical[i] < kNumLogicalExperts) {
                    const auto e = logical[i], route = routes[e];
                    if (route >> kSplitShift)
                        k = (route >> kSplitShift) - 1;
                    else
                        scatter(ws, peers, ids, j, route & kPhysMask, atomicAdd_block(counts + e, 1));
                }
                split_packed = (split_packed & ~(kNoSplit << (kSplitBits * i))) | (k << (kSplitBits * i));
            }
        }
        if (t == 0) {
            while (!ptx::ld_volatile(ready))
                __nanosleep(64);
            ptx::ld_acq_gpu(ready);
        }
        ptx::sync_unaligned(kNumDispatchThreads, barrier_idx);

        if (t < kMaxSplits) {
            const uint32_t start = ranges[2 * t], local = ranges[2 * t + 1];
            const auto packed = qc[t];
            const uint32_t qs = uint32_t(packed), cs = uint32_t(packed >> 32);
            const auto f0 = quota_prefix(start, qs, cs);
            const auto f1 = quota_prefix(start + local, qs, cs);
            auto out = split_offsets + 4 * t;
            out[0] = f0;
            out[1] = start - f0;
            out[2] = f1 - f0;
            // out[3] is the atomic ordinal, zeroed by st_shared_bulk.
        }
        ptx::sync_unaligned(kNumDispatchThreads, barrier_idx);

        #pragma unroll
        for (uint32_t i = 0; i < kIters; ++ i) {
            const auto j = first + i * kStride;
            uint32_t k = (split_packed >> (kSplitBits * i)) & kNoSplit;
            if (solver && logical[i] < kNumLogicalExperts) {
                const auto e = logical[i], route = routes[e];
                if (!(route >> kSplitShift)) {
                    scatter(ws, peers, ids, j, route & kPhysMask, atomicAdd_block(counts + e, 1));
                    continue;
                }
                k = (route >> kSplitShift) - 1;
            }
            if (k < kMaxSplits) {
                auto offsets = split_offsets + 4 * k;
                const auto idx = atomicAdd_block(offsets + 3, 1);
                // Keep ptxas from widening the immutable reads over the live ordinal.
                const uint32_t q_sm = static_cast<const volatile uint32_t*>(offsets)[2];
                const uint32_t p1_sm = ranges[2 * k + 1] - q_sm;
                // Alternate the first destination across CTAs.
                const bool odd = blockIdx.x & 1;
                const bool left = odd ? idx >= p1_sm : idx < q_sm;
                const uint32_t pair = pairs[k];
                const uint32_t phys = left ? pair & kPhysMask : pair >> kPhysBits;
                const uint32_t slot = left ? offsets[0] + (odd ? idx - p1_sm : idx)
                                           : offsets[1] + (odd ? idx : idx - q_sm);
                scatter(ws, peers, ids, j, phys, slot);
            }
        }
    }
};

} // namespace deep_gemm::lag0
