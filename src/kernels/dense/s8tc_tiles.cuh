#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace engram::kernels::dense::detail {

inline constexpr int k_q8_done_max_tiles = 1024;
inline constexpr std::size_t k_q8_partial_floats = std::size_t{262144};

struct alignas(16) S8tcTileQ4_0 {
    uint2 ql[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ4_0) == 288);

struct alignas(16) S8tcTileQ5_0 {
    uint2 ql[32];
    uint16_t qh[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ5_0) == 352);

struct alignas(16) S8tcTileQ8_0 {
    uint4 q[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ8_0) == 544);

struct alignas(16) S8tcTileQ3_K {
    uint32_t ql[32];
    uint16_t qh[32];
    __half2 sc[16];
};
static_assert(sizeof(S8tcTileQ3_K) == 256);
static_assert(s8tc_tile_bytes(weights::DenseFormat::q3_k) == sizeof(S8tcTileQ3_K));

struct alignas(16) S8tcTileQ4_K {
    uint2 ql[32];
    __half2 dm[16];
};
static_assert(sizeof(S8tcTileQ4_K) == 320);

struct alignas(16) S8tcTileQ5_K {
    uint2 ql[32];
    uint16_t qh[32];
    __half2 dm[16];
};
static_assert(sizeof(S8tcTileQ5_K) == 384);

struct alignas(16) S8tcTileQ6_K {
    uint2 ql[32];
    uint32_t qh[32];
    __half2 sc[16];
};
static_assert(sizeof(S8tcTileQ6_K) == 448);

struct alignas(16) S8tcTileIQ4_NL {
    uint2 ql[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileIQ4_NL) == 288);

struct alignas(16) S8tcTileIQ4_XS {
    uint2 ql[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ4_XS) == 320);

struct alignas(16) S8tcTileIQ3_XXS {
    uint32_t ql[32];
    uint16_t signs[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ3_XXS) == 256);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq3_xxs) == sizeof(S8tcTileIQ3_XXS));

struct alignas(16) S8tcTileIQ3_S {
    uint32_t ql[32];
    uint16_t signs[32];
    uint8_t qh[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ3_S) == 288);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq3_s) == sizeof(S8tcTileIQ3_S));

struct alignas(16) S8tcTileQ2_0 {
    uint32_t ql[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ2_0) == 160);
static_assert(s8tc_tile_bytes(weights::DenseFormat::q2_0) == sizeof(S8tcTileQ2_0));

struct alignas(16) S8tcTileQ2_K {
    uint32_t ql[32];
    __half2 dm[16];
    uint16_t sc[16];
};
static_assert(sizeof(S8tcTileQ2_K) == 224);
static_assert(s8tc_tile_bytes(weights::DenseFormat::q2_k) == sizeof(S8tcTileQ2_K));

// meta: f16 d | 4-bit scale per 16 columns << 16 | negative-delta bit per 8 columns << 24.
struct alignas(16) S8tcTileIQ1 {
    uint32_t ql[32];
    uint32_t meta[16];
};
static_assert(sizeof(S8tcTileIQ1) == 192);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq1_s) == sizeof(S8tcTileIQ1));
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq1_m) == sizeof(S8tcTileIQ1));

// meta: f16 d | 4-bit scale per 16 columns << 16 | 2 high grid-index bits per 8 columns << 24.
struct alignas(16) S8tcTileIQ2 {
    uint32_t idx[16];
    uint16_t signs[32];
    uint32_t meta[16];
};
static_assert(sizeof(S8tcTileIQ2) == 192);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq2_xxs) == sizeof(S8tcTileIQ2));
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq2_xs) == sizeof(S8tcTileIQ2));
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq2_s) == sizeof(S8tcTileIQ2));

__host__ __device__ constexpr bool is_s8tc_iq1(weights::DenseFormat f) noexcept {
    return f == weights::DenseFormat::iq1_s || f == weights::DenseFormat::iq1_m;
}

__host__ __device__ constexpr bool is_s8tc_iq2(weights::DenseFormat f) noexcept {
    return f == weights::DenseFormat::iq2_xxs || f == weights::DenseFormat::iq2_xs ||
           f == weights::DenseFormat::iq2_s;
}

__host__ __device__ constexpr bool s8tc_uses_grid(weights::DenseFormat f) noexcept {
    return is_s8tc_iq2(f) || f == weights::DenseFormat::iq3_xxs || f == weights::DenseFormat::iq3_s;
}

__host__ __device__ constexpr bool s8tc_scales_per_16(weights::DenseFormat f) noexcept {
    return f == weights::DenseFormat::q3_k || f == weights::DenseFormat::q6_k ||
           f == weights::DenseFormat::iq1_m || f == weights::DenseFormat::iq2_xs ||
           f == weights::DenseFormat::iq2_s;
}

template <weights::DenseFormat Fmt>
__host__ __device__ constexpr std::size_t s8tc_tile_bytes_ct() noexcept {
    if constexpr (Fmt == weights::DenseFormat::q4_0) return sizeof(S8tcTileQ4_0);
    else if constexpr (Fmt == weights::DenseFormat::q5_0) return sizeof(S8tcTileQ5_0);
    else if constexpr (Fmt == weights::DenseFormat::q8_0) return sizeof(S8tcTileQ8_0);
    else if constexpr (Fmt == weights::DenseFormat::q3_k) return sizeof(S8tcTileQ3_K);
    else if constexpr (Fmt == weights::DenseFormat::q4_k) return sizeof(S8tcTileQ4_K);
    else if constexpr (Fmt == weights::DenseFormat::q5_k) return sizeof(S8tcTileQ5_K);
    else if constexpr (Fmt == weights::DenseFormat::q6_k) return sizeof(S8tcTileQ6_K);
    else if constexpr (Fmt == weights::DenseFormat::iq4_nl) return sizeof(S8tcTileIQ4_NL);
    else if constexpr (Fmt == weights::DenseFormat::iq4_xs) return sizeof(S8tcTileIQ4_XS);
    else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) return sizeof(S8tcTileIQ3_XXS);
    else if constexpr (Fmt == weights::DenseFormat::iq3_s) return sizeof(S8tcTileIQ3_S);
    else if constexpr (Fmt == weights::DenseFormat::q2_0) return sizeof(S8tcTileQ2_0);
    else if constexpr (Fmt == weights::DenseFormat::q2_k) return sizeof(S8tcTileQ2_K);
    else if constexpr (is_s8tc_iq1(Fmt)) return sizeof(S8tcTileIQ1);
    else if constexpr (is_s8tc_iq2(Fmt)) return sizeof(S8tcTileIQ2);
    else return 0;
}

__device__ __forceinline__ uint32_t negate_by_nib4(uint32_t mag4, uint32_t nib4) {
    const uint32_t neg = (nib4 * 0x00204081u) & 0x01010101u;
    return (mag4 ^ (neg * 0xFFu)) + neg;
}

template <weights::DenseFormat Fmt>
inline constexpr int k_s8tc_grid_words = (Fmt == weights::DenseFormat::iq3_xxs)   ? 256
                                         : (Fmt == weights::DenseFormat::iq3_s)   ? 512
                                         : (Fmt == weights::DenseFormat::iq2_xxs) ? 512
                                         : (Fmt == weights::DenseFormat::iq2_xs)  ? 1024
                                         : (Fmt == weights::DenseFormat::iq2_s)   ? 2048
                                                                                  : 0;

template <weights::DenseFormat Fmt>
struct S8tcGridGlobal {
    __device__ __forceinline__ uint32_t operator()(uint32_t word) const {
        using F = weights::DenseFormat;
        if constexpr (Fmt == F::iq3_xxs) return __ldg(iq_dev::k_iq3xxs_grid + word);
        else if constexpr (Fmt == F::iq3_s) return __ldg(iq_dev::k_iq3s_grid + word);
        else if constexpr (Fmt == F::iq2_xxs) return load64(iq_dev::k_iq2xxs_grid, word);
        else if constexpr (Fmt == F::iq2_xs) return load64(iq_dev::k_iq2xs_grid, word);
        else if constexpr (Fmt == F::iq2_s) return load64(iq_dev::k_iq2s_grid, word);
        else return 0u;
    }

private:
    __device__ __forceinline__ static uint32_t load64(const uint64_t* grid, uint32_t word) {
        return __ldg(reinterpret_cast<const uint32_t*>(grid) + word);
    }
};

struct S8tcGridShared {
    const uint32_t* words;
    __device__ __forceinline__ uint32_t operator()(uint32_t word) const { return words[word]; }
};

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void stage_s8tc_grid(uint32_t* s_grid, int tid, int n_threads) {
    const S8tcGridGlobal<Fmt> src{};
    for (int i = tid; i < k_s8tc_grid_words<Fmt>; i += n_threads) {
        s_grid[i] = src(static_cast<uint32_t>(i));
    }
}

template <class Grid = S8tcGridGlobal<weights::DenseFormat::iq3_xxs>>
__device__ __forceinline__ void unpack_iq3_xxs_4(uint32_t ql, uint16_t sg, uint32_t& a0,
                                                 uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                                 const Grid& grid = {}) {
    a0 = negate_by_nib4(grid(ql & 0xFFu), sg & 0x0Fu);
    a2 = negate_by_nib4(grid((ql >> 8) & 0xFFu), (sg >> 4) & 0x0Fu);
    a1 = negate_by_nib4(grid((ql >> 16) & 0xFFu), (sg >> 8) & 0x0Fu);
    a3 = negate_by_nib4(grid(ql >> 24), (sg >> 12) & 0x0Fu);
}

template <class Grid = S8tcGridGlobal<weights::DenseFormat::iq3_s>>
__device__ __forceinline__ void unpack_iq3_s_4(uint32_t ql, uint16_t sg, uint8_t qh, uint32_t& a0,
                                               uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                               const Grid& grid = {}) {
    const uint32_t h = static_cast<uint32_t>(qh);
    a0 = negate_by_nib4(grid((ql & 0xFFu) | ((h & 1u) << 8)), sg & 0x0Fu);
    a2 = negate_by_nib4(grid(((ql >> 8) & 0xFFu) | (((h >> 1) & 1u) << 8)),
                         (sg >> 4) & 0x0Fu);
    a1 = negate_by_nib4(grid(((ql >> 16) & 0xFFu) | (((h >> 2) & 1u) << 8)),
                         (sg >> 8) & 0x0Fu);
    a3 = negate_by_nib4(grid((ql >> 24) | (((h >> 3) & 1u) << 8)),
                         (sg >> 12) & 0x0Fu);
}

__device__ __forceinline__ void unpack_codes2_4(uint32_t ql, uint32_t& a0, uint32_t& a1,
                                                uint32_t& a2, uint32_t& a3) {
    a0 = (ql >> 0) & 0x03030303u;
    a2 = (ql >> 2) & 0x03030303u;
    a1 = (ql >> 4) & 0x03030303u;
    a3 = (ql >> 6) & 0x03030303u;
}

__device__ __forceinline__ void unpack_q2_0_4(uint32_t ql, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                              uint32_t& a3) {
    unpack_codes2_4(ql, a0, a1, a2, a3);
    a0 = (a0 + 0x7F7F7F7Fu) ^ 0x80808080u;
    a1 = (a1 + 0x7F7F7F7Fu) ^ 0x80808080u;
    a2 = (a2 + 0x7F7F7F7Fu) ^ 0x80808080u;
    a3 = (a3 + 0x7F7F7F7Fu) ^ 0x80808080u;
}

// scale * code fits six bits per byte; the 4-bit min rides in the top bits of bytes 0 and 1.
__device__ __forceinline__ uint32_t q2k_tag_word(uint32_t code, uint32_t scale_min) {
    return (code * (scale_min & 0x0Fu)) | ((scale_min & 0x30u) << 2) | ((scale_min & 0xC0u) << 8);
}

__device__ __forceinline__ uint32_t q2k_mag(uint32_t word) { return word & 0x3F3F3F3Fu; }

__device__ __forceinline__ uint32_t q2k_min(uint32_t word) {
    return ((word >> 6) & 3u) | ((word >> 12) & 0x0Cu);
}

__device__ __forceinline__ void unpack_q2_k_4(uint32_t ql, uint32_t sc0, uint32_t sc1, uint32_t& a0,
                                              uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    unpack_codes2_4(ql, a0, a1, a2, a3);
    a0 = q2k_tag_word(a0, sc0 & 0xFFu);
    a2 = q2k_tag_word(a2, sc0 >> 8);
    a1 = q2k_tag_word(a1, sc1 & 0xFFu);
    a3 = q2k_tag_word(a3, sc1 >> 8);
}

__device__ __forceinline__ void unpack_iq_meta_scales(uint32_t meta, float& lo16, float& hi16) {
    const float d = quant_f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu)) * 0.125f;
    lo16 = d * static_cast<float>(((meta >> 15) & 0x1Eu) | 1u);
    hi16 = d * static_cast<float>(((meta >> 19) & 0x1Eu) | 1u);
}

__device__ __forceinline__ uint32_t iq1_word(uint32_t code, uint32_t neg_delta) {
    return ((code << 3) + (neg_delta ? 0x77777777u : 0x79797979u)) ^ 0x80808080u;
}

__device__ __forceinline__ void unpack_iq1_4(uint32_t ql, uint32_t m0, uint32_t m1, int gth,
                                             uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                             uint32_t& a3) {
    const int g = 24 + (gth >> 1);
    unpack_codes2_4(ql, a0, a1, a2, a3);
    a0 = iq1_word(a0, (m0 >> g) & 1u);
    a2 = iq1_word(a2, (m0 >> (g + 2)) & 1u);
    a1 = iq1_word(a1, (m1 >> g) & 1u);
    a3 = iq1_word(a3, (m1 >> (g + 2)) & 1u);
}

template <weights::DenseFormat Fmt, class Grid = S8tcGridGlobal<Fmt>>
__device__ __forceinline__ void unpack_iq2_4(uint32_t idx, uint32_t sg, uint32_t m0, uint32_t m1,
                                             int gth, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                             uint32_t& a3, const Grid& grid = {}) {
    static_assert(is_s8tc_iq2(Fmt));
    const uint32_t half = static_cast<uint32_t>(gth & 1);
    uint32_t i0 = idx & 0xFFu;
    uint32_t i2 = (idx >> 8) & 0xFFu;
    uint32_t i1 = (idx >> 16) & 0xFFu;
    uint32_t i3 = idx >> 24;
    if constexpr (Fmt != weights::DenseFormat::iq2_xxs) {
        const int g = (gth >> 1) * 2;
        i0 |= (m0 >> (16 + g)) & 0x300u;
        i2 |= (m0 >> (20 + g)) & 0x300u;
        i1 |= (m1 >> (16 + g)) & 0x300u;
        i3 |= (m1 >> (20 + g)) & 0x300u;
    }
    a0 = negate_by_nib4(grid(2u * i0 + half), sg & 0x0Fu);
    a2 = negate_by_nib4(grid(2u * i2 + half), (sg >> 4) & 0x0Fu);
    a1 = negate_by_nib4(grid(2u * i1 + half), (sg >> 8) & 0x0Fu);
    a3 = negate_by_nib4(grid(2u * i3 + half), (sg >> 12) & 0x0Fu);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void decode_s8tc_word4(uint32_t word, float dw, float dm, bool hi16,
                                                  float (&out)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Fmt == weights::DenseFormat::q2_k) {
            const float mag = static_cast<float>((q2k_mag(word) >> (j * 8)) & 0xFFu);
            out[j] = fmaf(dw, mag, -dm * static_cast<float>(q2k_min(word)));
        } else if constexpr (s8tc_scales_per_16(Fmt)) {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = (hi16 ? dm : dw) * static_cast<float>(b);
        } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                             Fmt == weights::DenseFormat::q5_k) {
            const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
            out[j] = fmaf(dw, static_cast<float>(b), -dm);
        } else {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = dw * static_cast<float>(b);
        }
    }
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ void unpack_s8tc_tile(const void* __restrict__ tile_ptr, int lane,
                                                 int gid, uint64_t wpol, uint32_t& a0, uint32_t& a1,
                                                 uint32_t& a2, uint32_t& a3, float& dw0, float& dm0,
                                                 float& dw1, float& dm1) {
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const S8tcTileQ4_0*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.x >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a2 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.x >> 4) & 0x0F0F0F0Fu), 0x08080808));
        a1 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.y >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a3 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.y >> 4) & 0x0F0F0F0Fu), 0x08080808));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const S8tcTileQ5_0*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u)), 0x10101010));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u)), 0x10101010));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u)), 0x10101010));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u)), 0x10101010));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const S8tcTileQ8_0*>(tile_ptr);
        const uint4 q = l2::ld_stream<Evict>(&t->q[lane], wpol);
        a0 = q.x;
        a1 = q.y;
        a2 = q.z;
        a3 = q.w;
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const auto* t = static_cast<const S8tcTileQ3_K*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((((ql >> 0) & 0x03030303u) | ((q32 << 2) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a2 = ((((ql >> 2) & 0x03030303u) | ((q32 << 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a1 = ((((ql >> 4) & 0x03030303u) | ((q32 >> 0) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a3 = ((((ql >> 6) & 0x03030303u) | ((q32 >> 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        const float2 f0 = __half22float2(__ldg(&t->sc[gid]));
        const float2 f1 = __half22float2(__ldg(&t->sc[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const S8tcTileQ4_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = (ql.x >> 0) & 0x0F0F0F0Fu;
        a2 = (ql.x >> 4) & 0x0F0F0F0Fu;
        a1 = (ql.y >> 0) & 0x0F0F0F0Fu;
        a3 = (ql.y >> 4) & 0x0F0F0F0Fu;
        const float2 f0 = __half22float2(__ldg(&t->dm[gid]));
        const float2 f1 = __half22float2(__ldg(&t->dm[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const S8tcTileQ5_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        const float2 f0 = __half22float2(__ldg(&t->dm[gid]));
        const float2 f1 = __half22float2(__ldg(&t->dm[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const S8tcTileQ6_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh = __ldg(&t->qh[lane]);
        a0 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)),
                    0x20202020));
        a2 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)),
                    0x20202020));
        a1 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)),
                    0x20202020));
        a3 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)),
                    0x20202020));
        const float2 f0 = __half22float2(__ldg(&t->sc[gid]));
        const float2 f1 = __half22float2(__ldg(&t->sc[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const S8tcTileIQ4_NL*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const S8tcTileIQ4_XS*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        const auto* t = static_cast<const S8tcTileIQ3_XXS*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint16_t sg = __ldg(&t->signs[lane]);
        unpack_iq3_xxs_4(ql, sg, a0, a1, a2, a3);
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        const auto* t = static_cast<const S8tcTileIQ3_S*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint16_t sg = __ldg(&t->signs[lane]);
        const uint8_t qh = __ldg(&t->qh[lane]);
        unpack_iq3_s_4(ql, sg, qh, a0, a1, a2, a3);
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q2_0) {
        const auto* t = static_cast<const S8tcTileQ2_0*>(tile_ptr);
        unpack_q2_0_4(l2::ld_stream_u32<Evict>(&t->ql[lane], wpol), a0, a1, a2, a3);
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q2_k) {
        const auto* t = static_cast<const S8tcTileQ2_K*>(tile_ptr);
        unpack_q2_k_4(l2::ld_stream_u32<Evict>(&t->ql[lane], wpol), __ldg(&t->sc[gid]),
                      __ldg(&t->sc[gid + 8]), a0, a1, a2, a3);
        const float2 f0 = __half22float2(__ldg(&t->dm[gid]));
        const float2 f1 = __half22float2(__ldg(&t->dm[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (is_s8tc_iq1(Fmt)) {
        const auto* t = static_cast<const S8tcTileIQ1*>(tile_ptr);
        const uint32_t m0 = __ldg(&t->meta[gid]);
        const uint32_t m1 = __ldg(&t->meta[gid + 8]);
        unpack_iq1_4(l2::ld_stream_u32<Evict>(&t->ql[lane], wpol), m0, m1, lane & 3, a0, a1, a2, a3);
        unpack_iq_meta_scales(m0, dw0, dm0);
        unpack_iq_meta_scales(m1, dw1, dm1);
    } else if constexpr (is_s8tc_iq2(Fmt)) {
        const auto* t = static_cast<const S8tcTileIQ2*>(tile_ptr);
        const uint32_t m0 = __ldg(&t->meta[gid]);
        const uint32_t m1 = __ldg(&t->meta[gid + 8]);
        unpack_iq2_4<Fmt>(l2::ld_stream_u32<Evict>(&t->idx[lane >> 1], wpol),
                          static_cast<uint32_t>(__ldg(&t->signs[lane])), m0, m1, lane & 3, a0, a1,
                          a2, a3);
        unpack_iq_meta_scales(m0, dw0, dm0);
        unpack_iq_meta_scales(m1, dw1, dm1);
    }
}

__device__ __forceinline__ void store_dense_bf16(uint16_t* dst, std::size_t off, float v,
                                                 DenseEpilogue epi) {
    if (epi.kind == DenseEpilogueKind::add_residual) {
        dst[off] = f32_to_bf16_bits(bf16_bits_to_f32(dst[off]) + v);
    } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
        dst[off] = f32_to_bf16_bits(squared_relu_tanh_act(v, epi.act_clamp));
    } else {
        dst[off] = f32_to_bf16_bits(v);
    }
}

void s8tc_dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream);

void s8tc_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           Stream stream);

void s8tc_dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales,
                            Stream stream);

void s8tc_gemv_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                  void* out_bf16, float* out_f32, int sms, bool use_pdl, bool use_l2, Stream stream,
                  float* split_partial = nullptr, uint32_t* split_done = nullptr,
                  DenseEpilogue epi = {});

void s8tc_tiled_gemm_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        void* out_bf16, const gpu::Facts& facts, bool use_pdl, bool use_l2,
                        Stream stream, DenseEpilogue epi = {});

void s8tc_gated_mix_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                       const __nv_bfloat16* xn, float* split_partial, uint32_t* split_done,
                       uint16_t* out_bf16, int32_t* q8_qs_out, float2* q8_ds_out,
                       const GatedMixSpec& spec, int sms, bool use_pdl, bool use_l2, Stream stream);

void s8tc_silu_q8_fused(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                        float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                        const SiluQ8Spec& spec, int sms, bool use_pdl, bool use_l2, Stream stream);

void s8tc_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                    const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                    float2* q8_ds_out, bool emit_q8, int sms, bool use_pdl, bool use_l2,
                    Stream stream);

}  // namespace engram::kernels::dense::detail
