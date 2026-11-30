#pragma once

#include <cstdint>

#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::layout {

CUTLASS_DEVICE uint32_t register_weight_high_bits(uint32_t bits) {
    const uint32_t expanded = (bits & 15u) * 0x08102040u;
    return ~expanded & 0x40404040u;
}

// Each warp packet holds two K32 fragments per lane. Seven dense words
// carry a missing word and one separate plane restores their exponent bits.
CUTLASS_DEVICE void unpack_register_weight_pair(const uint8_t* packet, uint32_t lane,
                                                uint32_t (&words)[2][4]) {
    const uint4 first = reinterpret_cast<const uint4*>(packet)[lane];
    const uint2 next = reinterpret_cast<const uint2*>(packet + 512)[lane];
    const auto seventh = reinterpret_cast<const uint32_t*>(packet + 768)[lane];
    const auto high = reinterpret_cast<const uint32_t*>(packet + 896)[lane];
    const uint32_t missing = ((first.x >> 6) & 0x01010101u) | ((first.y >> 5) & 0x02020202u) |
        ((first.z >> 4) & 0x04040404u) | ((first.w >> 3) & 0x08080808u) |
        ((next.x >> 2) & 0x10101010u) | ((next.y >> 1) & 0x20202020u) |
        ((seventh << 1) & 0x80808080u);
    words[0][0] = (first.x & 0xbfbfbfbfu) | register_weight_high_bits(high);
    words[0][1] = (first.y & 0xbfbfbfbfu) | register_weight_high_bits(high >> 4);
    words[0][2] = (first.z & 0xbfbfbfbfu) | register_weight_high_bits(high >> 8);
    words[0][3] = (first.w & 0xbfbfbfbfu) | register_weight_high_bits(high >> 12);
    words[1][0] = (next.x & 0xbfbfbfbfu) | register_weight_high_bits(high >> 16);
    words[1][1] = (next.y & 0xbfbfbfbfu) | register_weight_high_bits(high >> 20);
    words[1][2] = (seventh & 0xbfbfbfbfu) | register_weight_high_bits(high >> 24);
    words[1][3] = missing | register_weight_high_bits(high >> 28);
}

} // namespace deep_gemm::layout
