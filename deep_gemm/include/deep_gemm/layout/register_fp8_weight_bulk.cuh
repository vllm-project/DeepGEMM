#pragma once

#include <cstdint>

#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::layout {

static constexpr uint32_t kBulkWeightTileBytes = 128 * 128;
static constexpr uint32_t kBulkWeightPackets = 16;
static constexpr uint32_t kBulkDensePacketBytes = 896;
static constexpr uint32_t kBulkMaskBase = kBulkWeightPackets * kBulkDensePacketBytes;
static constexpr uint32_t kBulkPrefixBase = kBulkMaskBase + kBulkWeightPackets * 16;
static constexpr uint32_t kBulkOffsetBase = kBulkPrefixBase + kBulkWeightPackets * 4;
static constexpr uint32_t kBulkTailBase = kBulkOffsetBase + kBulkWeightPackets * 2;

CUTLASS_DEVICE uint32_t bulk_weight_byte_selector(uint32_t mask) {
    uint32_t selector = 0;
    uint32_t picked = 0;
    #pragma unroll
    for (uint32_t byte = 0; byte < 4; ++byte) {
        const uint32_t source = (mask >> byte) & 1u ? picked++ : 4u;
        selector |= source << (byte * 4);
    }
    return selector;
}

CUTLASS_DEVICE void unpack_raw_bulk_weight_pair(const uint8_t* packet, uint32_t lane,
                                                uint32_t (&words)[2][4]) {
    const auto first = reinterpret_cast<const uint4*>(packet)[lane * 2];
    const auto second = reinterpret_cast<const uint4*>(packet)[lane * 2 + 1];
    words[0][0] = first.x;
    words[0][1] = first.y;
    words[0][2] = first.z;
    words[0][3] = first.w;
    words[1][0] = second.x;
    words[1][1] = second.y;
    words[1][2] = second.z;
    words[1][3] = second.w;
}

#ifdef DG_SM90_MOE_BYTE_PLANE_CARRY_TREE
template <uint32_t PickFirst>
CUTLASS_DEVICE uint32_t pick_carrier_bits(uint32_t first, uint32_t second) {
    uint32_t result;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;"
        : "=r"(result) : "n"(PickFirst), "r"(first), "r"(second));
    return result;
}

CUTLASS_DEVICE uint32_t rebuild_carry_word(const uint32_t (&words)[2][4]) {
    // A parent mask discards all bits outside each branch's assigned range.
    // Bit 6 remains unspecified here and is restored from the exponent plane.
    const uint32_t pair01 = pick_carrier_bits<0x01010101u>(words[0][0] >> 6, words[0][1] >> 5);
    const uint32_t pair23 = pick_carrier_bits<0x04040404u>(words[0][2] >> 4, words[0][3] >> 3);
    const uint32_t pair45 = pick_carrier_bits<0x10101010u>(words[1][0] >> 2, words[1][1] >> 1);
    const uint32_t lo = pick_carrier_bits<0x03030303u>(pair01, pair23);
    const uint32_t hi = pick_carrier_bits<0x30303030u>(pair45, words[1][2] << 1);
    return pick_carrier_bits<0x0f0f0f0fu>(lo, hi);
}
#endif

// One lane owns four K bytes in two rows, at K offsets 0/16/32/48.
CUTLASS_DEVICE void unpack_sw128_register_pair(const uint8_t* tile, uint32_t tile_row, uint32_t pair,
                                               uint32_t warp, uint32_t lane, uint32_t (&words)[2][4]) {
#if defined(DG_SM90_MOE_M16_BYTE_PLANE) || defined(DG_SM90_MOE_M32_BYTE_PLANE) || \
    defined(DG_SM90_MOE_M64_BYTE_PLANE) || defined(DG_SM90_MOE_M128_PACKET_B_PIPELINE) || \
    (defined(DG_SM90_MOE_M128_TRANSPOSE) && DG_SM90_MOE_M128_TRANSPOSE == 2)
    // Experimental matrix-major kept-seven packet; only valid with the
    // corresponding prepacked weights, never with ordinary SW128 weights.
    const uint32_t packet=(tile_row*2+pair)*4+warp;
    const uint32_t matrix=lane/8, within=lane%8;
    const uint32_t row0=packet*8+matrix, row1=row0+4;
    const auto addr0=static_cast<uint32_t>(__cvta_generic_to_shared(tile+row0*128+(within^(row0&7))*16));
    const auto addr1=static_cast<uint32_t>(__cvta_generic_to_shared(tile+row1*128+(within^(row1&7))*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(words[0][0]),"=r"(words[0][1]),"=r"(words[0][2]),"=r"(words[0][3]) : "r"(addr0) : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(words[1][0]),"=r"(words[1][1]),"=r"(words[1][2]),"=r"(words[1][3]) : "r"(addr1) : "memory");
    const uint32_t flags=words[1][3];
#ifdef DG_SM90_MOE_BYTE_PLANE_CARRY_TREE
    const uint32_t missing = rebuild_carry_word(words);
#else
    const uint32_t missing=((words[0][0]>>6)&0x01010101u)|((words[0][1]>>5)&0x02020202u)|
        ((words[0][2]>>4)&0x04040404u)|((words[0][3]>>3)&0x08080808u)|
        ((words[1][0]>>2)&0x10101010u)|((words[1][1]>>1)&0x20202020u)|
        ((words[1][2]<<1)&0x80808080u);
#endif
    words[1][3]=missing;
    #pragma unroll
    for (uint32_t i=0;i<8;++i) {
        const uint32_t expanded=i<=6 ? flags<<(6-i) : flags>>(i-6);
        uint32_t restored;
        asm("lop3.b32 %0, %1, 0x40404040, %2, 0x74;" : "=r"(restored) : "r"(words[i/4][i%4]), "r"(expanded));
        words[i/4][i%4]=restored;
    }
#else
    constexpr uint32_t kRowWords = 128 / sizeof(uint32_t);
    const uint32_t octave = lane / 4;
    const uint32_t row = tile_row * 64 + warp * 16 + octave;
    const auto* lane_base = reinterpret_cast<const uint32_t*>(tile) + row * kRowWords + lane % 4;
    // Both rows differ by eight, so their SW128 vector XOR is identical.
    const uint32_t k = ((pair * 4) ^ octave) * 4;
    constexpr uint32_t kSecondRowWords = 8 * kRowWords;
    words[0][0] = lane_base[k];
    words[0][1] = lane_base[kSecondRowWords + k];
    words[0][2] = lane_base[k ^ 4];
    words[0][3] = lane_base[kSecondRowWords + (k ^ 4)];
    words[1][0] = lane_base[k ^ 8];
    words[1][1] = lane_base[kSecondRowWords + (k ^ 8)];
    words[1][2] = lane_base[k ^ 12];
    words[1][3] = lane_base[kSecondRowWords + (k ^ 12)];
#endif
}

#ifdef DG_SM90_MOE_M128_PACKET_B_PIPELINE
CUTLASS_DEVICE void decode_sw128_weight_half(const uint8_t* packet, uint8_t* weight, uint32_t half, uint32_t lane) {
    const uint32_t matrix = lane / 8;
    #pragma unroll 1
    for (uint32_t warp = 0; warp < 4; ++warp) {
        const uint32_t row = half * 64 + warp * 16 + lane % 8 + (matrix % 2) * 8;
        #pragma unroll
        for (uint32_t pair = 0; pair < 2; ++pair) {
            uint32_t fragment[2][4];
            unpack_sw128_register_pair(packet, half, pair, warp, lane, fragment);
            #pragma unroll
            for (uint32_t group = 0; group < 2; ++group) {
                const uint32_t column = pair * 4 + group * 2 + matrix / 2;
                const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(
                    weight + row * 128 + (column ^ (row & 7)) * 16));
                const auto& words = fragment[group];
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                             :: "r"(address), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]) : "memory");
            }
        }
    }
}
#endif

CUTLASS_DEVICE uint32_t restore_sparse_bulk_fp8(uint32_t word, uint32_t bits) {
    const uint32_t expanded = (bits & 15u) * 0x08102040u;
    uint32_t result;
    asm("lop3.b32 %0, %1, 0x40404040, %2, 0x74;"
        : "=r"(result) : "r"(word), "r"(expanded));
    return result;
}

CUTLASS_DEVICE uint32_t read_sparse_bulk_high(const uint8_t* tile, uint32_t packet, uint32_t lane,
                                              const uint32_t* selectors) {
    const uint32_t group = packet * 4 + lane / 8;
    const uint32_t position = (lane % 8) * 4;
    const uint32_t mask = reinterpret_cast<const uint32_t*>(tile + kBulkMaskBase)[group];
    const uint32_t prefix = tile[kBulkPrefixBase + group];
    const uint32_t base = reinterpret_cast<const uint16_t*>(tile + kBulkOffsetBase)[packet];
    const uint32_t offset = base + prefix + __popc(mask & ((1u << position) - 1));
    const auto* words = reinterpret_cast<const uint32_t*>(tile) + offset / 4;
    const uint32_t inside = __funnelshift_r(words[0], words[1], 8 * (offset % 4));
    return __byte_perm(inside, 0, selectors[(mask >> position) & 15u]);
}

CUTLASS_DEVICE void unpack_sparse_bulk_weight_pair(const uint8_t* tile, uint32_t packet, uint32_t lane,
                                                   const uint32_t* selectors, uint32_t (&words)[2][4]) {
    const auto* dense = tile + packet * kBulkDensePacketBytes;
    const uint32_t high = read_sparse_bulk_high(tile, packet, lane, selectors);
    const uint4 first = reinterpret_cast<const uint4*>(dense)[lane];
    const uint2 second = reinterpret_cast<const uint2*>(dense + 512)[lane];
    const auto seventh = reinterpret_cast<const uint32_t*>(dense + 768)[lane];
    const uint32_t missing = ((first.x >> 6) & 0x01010101u) | ((first.y >> 5) & 0x02020202u) |
        ((first.z >> 4) & 0x04040404u) | ((first.w >> 3) & 0x08080808u) |
        ((second.x >> 2) & 0x10101010u) | ((second.y >> 1) & 0x20202020u) |
        ((seventh << 1) & 0x80808080u);
    words[0][0] = restore_sparse_bulk_fp8(first.x, high);
    words[0][1] = restore_sparse_bulk_fp8(first.y, high >> 4);
    words[0][2] = restore_sparse_bulk_fp8(first.z, high >> 8);
    words[0][3] = restore_sparse_bulk_fp8(first.w, high >> 12);
    words[1][0] = restore_sparse_bulk_fp8(second.x, high >> 16);
    words[1][1] = restore_sparse_bulk_fp8(second.y, high >> 20);
    words[1][2] = restore_sparse_bulk_fp8(seventh, high >> 24);
    words[1][3] = restore_sparse_bulk_fp8(missing, high >> 28);
}

} // namespace deep_gemm::layout
