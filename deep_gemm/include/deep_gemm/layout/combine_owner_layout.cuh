#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define DG_COMBINE_OWNER_HOST_DEVICE __host__ __device__
#else
#define DG_COMBINE_OWNER_HOST_DEVICE
#endif

namespace deep_gemm::layout {

// GLM-5.3-Flash SM90 M128, using the existing nine-slot BF16 mailbox.
class CombineOwnerLayout {
public:
    static constexpr uint32_t kNumRanks = 8;
    static constexpr uint32_t kHidden = 4096;
    static constexpr uint32_t kNumSlots = 9;
    static constexpr uint32_t kSharedSlot = kNumSlots - 1;
    static constexpr uint32_t kCapacity = 9600;
    static constexpr uint32_t kRowBytes = kHidden * sizeof(uint16_t);
    static constexpr uint32_t kHotMinRows = 4096;
    static constexpr uint32_t kFallbackHotMinRows = 2800;
    static constexpr uint32_t kNumBanks = 2;
    static constexpr uint32_t kBankRows = (kCapacity + 6) / 7;
    static constexpr uint32_t kBankStart = kCapacity - kNumBanks * kBankRows;

    struct RankInput {
        uint32_t padded_rows;
        bool has_routed_rows;
        bool supports_ownership;
    };

    struct Location {
        uint32_t rank = kNumRanks;
        uint32_t row = 0;

        DG_COMBINE_OWNER_HOST_DEVICE constexpr bool valid() const {
            return rank < kNumRanks;
        }
    };

    enum class Status : uint8_t {
        Enabled,
        UnsupportedRank,
        InputExceedsCapacity,
        NoHotSource,
        TooManyHotSources,
        ColdRowsTouchBanks,
    };

    // Inputs are the same immutable snapshot of all eight rank headers on every
    // participant. The active bit admits a rank, never an individual token.
    template <bool kLeaveLocal = false, bool kTryLowFloor = false>
    DG_COMBINE_OWNER_HOST_DEVICE static constexpr CombineOwnerLayout build(
            const RankInput (&inputs)[kNumRanks]) {
        CombineOwnerLayout layout;
        bool supported = true;
        bool has_default_hot_source = false;
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (uint32_t rank = 0; rank < kNumRanks; ++rank) {
            if (inputs[rank].padded_rows > kCapacity) {
                layout.status_ = Status::InputExceedsCapacity;
                return layout;
            }
            layout.padded_rows_[rank] = static_cast<uint16_t>(inputs[rank].padded_rows);
            supported &= inputs[rank].supports_ownership;
            if constexpr (kTryLowFloor)
                has_default_hot_source |= inputs[rank].has_routed_rows && inputs[rank].padded_rows >= kHotMinRows;
        }
        if (!supported) {
            layout.status_ = Status::UnsupportedRank;
            return layout;
        }

        // Keep the original source set whenever it has any active hot rank.
        const uint32_t min_hot_rows = kTryLowFloor && !has_default_hot_source ? kFallbackHotMinRows : kHotMinRows;
        uint32_t num_hot = 0;
        uint32_t num_cold = 0;
        bool cold_fits = true;
        uint32_t hot_rows = 0;
        uint32_t busiest_cold_rank = kNumRanks;
        uint32_t busiest_cold_rows = 0;
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (uint32_t rank = 0; rank < kNumRanks; ++rank) {
            if (inputs[rank].padded_rows >= min_hot_rows && inputs[rank].has_routed_rows) {
                if (num_hot == kNumBanks) {
                    layout.status_ = Status::TooManyHotSources;
                    return layout;
                }
                if (num_hot == 0)
                    layout.hot_ranks_[0] = static_cast<uint8_t>(rank);
                else
                    layout.hot_ranks_[1] = static_cast<uint8_t>(rank);
                ++num_hot;
                if constexpr (kLeaveLocal)
                    hot_rows += inputs[rank].padded_rows;
            } else {
                cold_fits &= inputs[rank].padded_rows <= kBankStart;
                layout.cold_by_index_ |= rank << (3u * num_cold);
                layout.cold_index_by_rank_ ^= (kNoColdIndex ^ num_cold) << (3u * rank);
                ++num_cold;
                if constexpr (kLeaveLocal) {
                    if (inputs[rank].has_routed_rows && inputs[rank].padded_rows > busiest_cold_rows) {
                        busiest_cold_rank = rank;
                        busiest_cold_rows = inputs[rank].padded_rows;
                    }
                }
            }
        }
        if (num_hot == 0) {
            layout.status_ = Status::NoHotSource;
        } else if (!cold_fits) {
            layout.status_ = Status::ColdRowsTouchBanks;
        } else {
            layout.status_ = Status::Enabled;
            // Leave that rank's stripe at the hot source when its own load
            // already reaches the typical added hot allotment.
            if constexpr (kLeaveLocal) {
                if (busiest_cold_rank < kNumRanks && busiest_cold_rows * (num_cold + 1u) >= hot_rows)
                    layout.cold_index_by_rank_ |= leave_local_bit(busiest_cold_rank);
            }
        }
        return layout;
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr Status status() const { return status_; }
    DG_COMBINE_OWNER_HOST_DEVICE constexpr bool enabled() const { return status_ == Status::Enabled; }

    // Every nominated padded row moves, including rows with only a shared leaf.
    // Each origin must wait for every mapped final before reusing input metadata.
    template <bool kLeaveLocal = false>
    DG_COMBINE_OWNER_HOST_DEVICE constexpr Location location_from_source(
            uint32_t source_rank, uint32_t source_row) const {
        if (!valid_source(source_rank, source_row))
            return {};
        if (!enabled())
            return {source_rank, source_row};

        const uint32_t bank = hot_bank(source_rank);
        if (bank == kNumBanks)
            return {source_rank, source_row};

        const bool two_hot = has_two_hot_sources();
        const uint32_t ordinal = two_hot ? source_row / 7u : source_row / 8u;
        const uint32_t residue = source_row - ordinal * (two_hot ? 7u : 8u);
        if (residue == 0)
            return {source_rank, source_row};

        const uint32_t cold_count = two_hot ? 6u : 7u;
        uint32_t cold_index = residue - 1u + bank;
        if (cold_index >= cold_count)
            cold_index -= cold_count;
        const uint32_t owner_rank = (cold_by_index_ >> (3u * cold_index)) & 7u;
        if constexpr (kLeaveLocal) {
            if (leaves_local(owner_rank))
                return {source_rank, source_row};
        }
        return {owner_rank, kBankStart + bank * kBankRows + ordinal};
    }

    // Holes in either alias bank, in a hot rank's sparse native rows, or
    // beyond a rank's padded count return an invalid location.
    template <bool kLeaveLocal = false>
    DG_COMBINE_OWNER_HOST_DEVICE constexpr Location source_from_location(
            uint32_t owner_rank, uint32_t owner_row) const {
        if (owner_rank >= kNumRanks || owner_row >= kCapacity)
            return {};
        if (!enabled())
            return valid_source(owner_rank, owner_row) ? Location{owner_rank, owner_row} : Location{};

        const bool two_hot = has_two_hot_sources();
        const uint32_t cold_index = (cold_index_by_rank_ >> (3u * owner_rank)) & 7u;
        if (cold_index == kNoColdIndex) {
            if constexpr (kLeaveLocal) {
                const auto location = location_from_source<true>(owner_rank, owner_row);
                return location.rank == owner_rank ? location : Location{};
            }
            const bool stays_local = two_hot ? (owner_row % 7u == 0) : (owner_row % 8u == 0);
            return owner_row < padded_rows_[owner_rank] && stays_local ?
                Location{owner_rank, owner_row} : Location{};
        }
        if (owner_row < kBankStart)
            return owner_row < padded_rows_[owner_rank] ? Location{owner_rank, owner_row} : Location{};
        if constexpr (kLeaveLocal) {
            if (leaves_local(owner_rank))
                return {};
        }

        const uint32_t bank = owner_row >= kBankStart + kBankRows ? 1u : 0u;
        const uint32_t source_rank = hot_ranks_[bank];
        if (source_rank >= kNumRanks)
            return {};
        const uint32_t ordinal = owner_row - kBankStart - bank * kBankRows;
        const uint32_t cold_count = two_hot ? 6u : 7u;
        const uint32_t rotated_index = cold_index < bank ? cold_index + cold_count : cold_index;
        const uint32_t source_row = ordinal * (cold_count + 1u) + rotated_index - bank + 1u;
        return valid_source(source_rank, source_row) ? Location{source_rank, source_row} : Location{};
    }

    // Cold owners enumerate first-bank and then second-bank tasks without
    // scanning unused high rows. A hot rank has no remote combine tasks.
    template <bool kLeaveLocal = false>
    DG_COMBINE_OWNER_HOST_DEVICE constexpr uint32_t remote_task_count(uint32_t owner_rank) const {
        if (!enabled() || owner_rank >= kNumRanks)
            return 0;
        const uint32_t cold_index = (cold_index_by_rank_ >> (3u * owner_rank)) & 7u;
        if (cold_index == kNoColdIndex)
            return 0;
        if constexpr (kLeaveLocal) {
            if (leaves_local(owner_rank))
                return 0;
        }
        return remote_bank_rows(cold_index, 0) + remote_bank_rows(cold_index, 1);
    }

    template <bool kLeaveLocal = false>
    DG_COMBINE_OWNER_HOST_DEVICE constexpr Location remote_source(uint32_t owner_rank, uint32_t task) const {
        if (!enabled() || owner_rank >= kNumRanks)
            return {};
        const uint32_t cold_index = (cold_index_by_rank_ >> (3u * owner_rank)) & 7u;
        if (cold_index == kNoColdIndex)
            return {};
        if constexpr (kLeaveLocal) {
            if (leaves_local(owner_rank))
                return {};
        }
        const uint32_t first_bank_rows = remote_bank_rows(cold_index, 0);
        if (task < first_bank_rows)
            return source_from_location<kLeaveLocal>(owner_rank, kBankStart + task);
        task -= first_bank_rows;
        return task < remote_bank_rows(cold_index, 1) ?
            source_from_location<kLeaveLocal>(owner_rank, kBankStart + kBankRows + task) : Location{};
    }

    // Precondition: slot and row are within the native mailbox.
    DG_COMBINE_OWNER_HOST_DEVICE static constexpr uint64_t mailbox_byte_offset(uint32_t slot, uint32_t row) {
        return (static_cast<uint64_t>(slot) * kCapacity + row) * kRowBytes;
    }

private:
    DG_COMBINE_OWNER_HOST_DEVICE constexpr CombineOwnerLayout() {}
    static constexpr uint32_t kNoColdIndex = 7;

    DG_COMBINE_OWNER_HOST_DEVICE static constexpr uint32_t leave_local_bit(uint32_t rank) {
        return 1u << (3u * kNumRanks + rank);
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr bool leaves_local(uint32_t owner_rank) const {
        return (cold_index_by_rank_ & leave_local_bit(owner_rank)) != 0;
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr bool valid_source(uint32_t rank, uint32_t row) const {
        return status_ != Status::InputExceedsCapacity && rank < kNumRanks && row < padded_rows_[rank];
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr uint32_t hot_bank(uint32_t rank) const {
        if (rank == hot_ranks_[0])
            return 0;
        return rank == hot_ranks_[1] ? 1u : kNumBanks;
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr bool has_two_hot_sources() const {
        return hot_ranks_[1] < kNumRanks;
    }

    DG_COMBINE_OWNER_HOST_DEVICE constexpr uint32_t remote_bank_rows(uint32_t cold_index, uint32_t bank) const {
        const uint32_t source_rank = hot_ranks_[bank];
        if (source_rank >= kNumRanks)
            return 0;
        const bool two_hot = has_two_hot_sources();
        const uint32_t cold_count = two_hot ? 6u : 7u;
        const uint32_t rotated_index = cold_index < bank ? cold_index + cold_count : cold_index;
        const uint32_t first_row = rotated_index - bank + 1u;
        // Each admitted source has at least kHotMinRows, so its first row on
        // every cold rank precedes the padded end of that source.
        const uint32_t remaining = padded_rows_[source_rank] - first_row - 1u;
        return 1u + (two_hot ? remaining / 7u : remaining / 8u);
    }

    uint16_t padded_rows_[kNumRanks] = {};
    uint8_t hot_ranks_[kNumBanks] = {kNumRanks, kNumRanks};
    Status status_ = Status::NoHotSource;
    uint32_t cold_by_index_ = 0;
    // Three bits per rank for cold indices, plus one leave-local bit per rank.
    uint32_t cold_index_by_rank_ = (1u << (3u * kNumRanks)) - 1u;
};

}  // namespace deep_gemm::layout

#undef DG_COMBINE_OWNER_HOST_DEVICE
