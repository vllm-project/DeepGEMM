#pragma once

namespace deep_gemm::layout::bf16_final_return {

constexpr uint32_t kGroups = 16;
constexpr uint32_t kRawGroupBytes = 512;
constexpr uint32_t kPackedGroupBytes = 384;
constexpr uint32_t kGroupSaving = kRawGroupBytes - kPackedGroupBytes;
constexpr uint32_t kRawRowBytes = kGroups * kRawGroupBytes;
constexpr uint32_t kValidGroups = (1u << kGroups) - 1;

CUTLASS_DEVICE uint32_t wire_bytes(uint32_t groups) {
    return kRawRowBytes - kGroupSaving * __popc(groups);
}

CUTLASS_DEVICE bool eligible(uint4 words) {
    constexpr uint32_t kExponentHigh = 0x78007800u;
    constexpr uint32_t kRequiredHigh = 0x38003800u;
    const uint32_t different = (words.x ^ kRequiredHigh) | (words.y ^ kRequiredHigh) |
                               (words.z ^ kRequiredHigh) | (words.w ^ kRequiredHigh);
    return (different & kExponentHigh) == 0;
}

CUTLASS_DEVICE uint32_t sign_mantissa(uint32_t word) {
    return (word & 0x007f007fu) | ((word & 0x80008000u) >> 8);
}

CUTLASS_DEVICE uint32_t merge_sign_mantissa(uint32_t a, uint32_t b) {
    uint32_t packed;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(packed)
        : "r"(sign_mantissa(a)), "r"(sign_mantissa(b)));
    return packed;
}

CUTLASS_DEVICE uint32_t exponent_pair(uint32_t word) {
    return ((word >> 7) & 0x0fu) | ((word >> 19) & 0xf0u);
}

CUTLASS_DEVICE void store_group(uint8_t* destination, uint4 words, uint32_t lane, bool packed) {
    if (packed) {
        auto* planes = reinterpret_cast<uint32_t*>(destination);
        planes[lane] = merge_sign_mantissa(words.x, words.y);
        planes[32 + lane] = merge_sign_mantissa(words.z, words.w);
        planes[64 + lane] = exponent_pair(words.x) | (exponent_pair(words.y) << 8) |
                            (exponent_pair(words.z) << 16) | (exponent_pair(words.w) << 24);
    } else {
        ptx::st_shared(reinterpret_cast<uint4*>(destination) + lane,
                       words.x, words.y, words.z, words.w);
    }
}

CUTLASS_DEVICE uint32_t restore_pair(uint32_t low, uint32_t exponent) {
    return 0x38003800u | (low & 0x7fu) | ((low & 0x80u) << 8) |
           ((low & 0x7f00u) << 8) | ((low & 0x8000u) << 16) |
           ((exponent & 0x0fu) << 7) | ((exponent & 0xf0u) << 19);
}

CUTLASS_DEVICE uint4 load_group(const uint8_t* source, uint32_t lane, bool packed) {
    if (packed) {
        const auto* planes = reinterpret_cast<const uint32_t*>(source);
        const uint32_t low = planes[lane], high = planes[32 + lane], exp = planes[64 + lane];
        return {restore_pair(low, exp), restore_pair(low >> 16, exp >> 8),
                restore_pair(high, exp >> 16), restore_pair(high >> 16, exp >> 24)};
    }
    return reinterpret_cast<const uint4*>(source)[lane];
}

CUTLASS_DEVICE void expand(const uint8_t* source, uint4* output, uint32_t groups, uint32_t lane) {
    #pragma unroll 1
    for (uint32_t group = 0; group < kGroups; ++group) {
        const bool packed = (groups & (1u << group)) != 0;
        const auto words = load_group(source, lane, packed);
        ptx::st_shared(output + group * 32 + lane, words.x, words.y, words.z, words.w);
        source += packed ? kPackedGroupBytes : kRawGroupBytes;
    }
}

}  // namespace deep_gemm::layout::bf16_final_return
