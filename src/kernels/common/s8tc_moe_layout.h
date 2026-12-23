#pragma once

#include "kernels/common/expert_types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef __CUDACC__
#define ENGRAM_S8TC_HD __host__ __device__ __forceinline__
#else
#define ENGRAM_S8TC_HD inline
#endif

namespace engram::kernels {

inline constexpr int k_moe_s8tc_tile_rows = 16;
inline constexpr int k_moe_s8tc_tile_cols = 256;
inline constexpr int k_moe_s8tc_max_cols = 8192;
inline constexpr std::size_t k_moe_s8tc_block_iq4_xs_bytes = 136;
inline constexpr std::size_t k_moe_s8tc_block_q4_k_bytes = 144;
inline constexpr std::size_t k_moe_s8tc_block_q2_k_bytes = 84;
inline constexpr std::size_t k_moe_s8tc_block_q3_k_bytes = 110;
inline constexpr std::size_t k_moe_s8tc_block_q2_0_bytes = 72;
inline constexpr std::size_t k_moe_s8tc_block_iq2_xxs_bytes = 66;
inline constexpr std::size_t k_moe_s8tc_block_iq2_xs_bytes = 74;
inline constexpr std::size_t k_moe_s8tc_block_iq3_xxs_bytes = 98;
inline constexpr int k_moe_s8tc_nongated_rows = 64;

struct alignas(8) S8tcU32x2 {
    uint32_t x;
    uint32_t y;
};
static_assert(sizeof(S8tcU32x2) == 8 && alignof(S8tcU32x2) == 8);
static_assert(std::is_trivially_copyable_v<S8tcU32x2>);

struct alignas(16) S8tcU32x4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};
static_assert(sizeof(S8tcU32x4) == 16 && alignof(S8tcU32x4) == 16);
static_assert(std::is_trivially_copyable_v<S8tcU32x4>);

// MMA m16n8k32 operand-A lane-coalesced 16x256 super-tile: lane = gid*4 + gth,
// ql[g][lane] packs sub-blocks (2*g, 2*g+1) as {sub0_row0, sub0_row1, sub1_row0, sub1_row1}
// for 16-byte coalesced LDG.E.128 (512 B/warp per load).
struct alignas(16) MoeS8tcTileIQ4_XS {
    S8tcU32x4 ql[4][32];
    S8tcU32x2 hdr[16];
};
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * k_moe_s8tc_block_iq4_xs_bytes);
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 2176u);
static_assert(alignof(MoeS8tcTileIQ4_XS) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ4_XS>);

struct alignas(16) MoeS8tcTileQ4_K {
    S8tcU32x4 ql[4][32];
    S8tcU32x4 hdr[16];
};
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * k_moe_s8tc_block_q4_k_bytes);
static_assert(sizeof(MoeS8tcTileQ4_K) == 2304u);
static_assert(alignof(MoeS8tcTileQ4_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ4_K>);

struct alignas(16) MoeS8tcTileQ2_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 sc[16];
    uint32_t dm[16];
};
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * k_moe_s8tc_block_q2_k_bytes);
static_assert(sizeof(MoeS8tcTileQ2_K) == 1344u);
static_assert(alignof(MoeS8tcTileQ2_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ2_K>);

struct alignas(16) MoeS8tcTileQ3_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 hm[32];
    uint32_t sc[16][3];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * k_moe_s8tc_block_q3_k_bytes);
static_assert(sizeof(MoeS8tcTileQ3_K) == 1760u);
static_assert(alignof(MoeS8tcTileQ3_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ3_K>);

struct alignas(16) MoeS8tcTileQ2_0 {
    S8tcU32x4 qs[2][32];
    uint16_t d[16][4];
};
static_assert(sizeof(MoeS8tcTileQ2_0) == 16u * k_moe_s8tc_block_q2_0_bytes);
static_assert(sizeof(MoeS8tcTileQ2_0) == 1152u);
static_assert(alignof(MoeS8tcTileQ2_0) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ2_0>);

// sg: sign planes, bit j of byte b = weight b of sub-block j. Odd lanes keep 7 of 8 signs, so
// their top byte carries the sub-block scales (iq2_xxs, iq3_xxs) or grid index bit 8 (iq2_xs).
struct alignas(16) MoeS8tcTileIQ2_XXS {
    S8tcU32x4 sg[32];
    S8tcU32x4 qs[2][16];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileIQ2_XXS) == 16u * k_moe_s8tc_block_iq2_xxs_bytes);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ2_XXS>);

struct alignas(16) MoeS8tcTileIQ2_XS {
    S8tcU32x4 sg[32];
    S8tcU32x4 qs[2][16];
    S8tcU32x2 sc[16];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileIQ2_XS) == 16u * k_moe_s8tc_block_iq2_xs_bytes);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ2_XS>);

struct alignas(16) MoeS8tcTileIQ3_XXS {
    S8tcU32x4 sg[32];
    S8tcU32x4 qs[2][32];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileIQ3_XXS) == 16u * k_moe_s8tc_block_iq3_xxs_bytes);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ3_XXS>);

ENGRAM_S8TC_HD constexpr bool is_iq_grid_s8tc(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq2_xxs || fmt == ExpertFormat::iq2_xs ||
           fmt == ExpertFormat::iq3_xxs;
}

ENGRAM_S8TC_HD S8tcU32x2 moe_s8tc_ql_sub(const S8tcU32x4 (&ql)[4][32], int sub, int lane) noexcept {
    const S8tcU32x4 v = ql[sub >> 1][lane];
    return (sub & 1) ? S8tcU32x2{v.z, v.w} : S8tcU32x2{v.x, v.y};
}

ENGRAM_S8TC_HD constexpr bool supports_moe_s8tc(ExpertFormat fmt, int rows, int cols) noexcept {
    return (fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
            fmt == ExpertFormat::q2_k || fmt == ExpertFormat::q3_k ||
            fmt == ExpertFormat::q2_0 || is_iq_grid_s8tc(fmt)) &&
           rows > 0 && cols > 0 && cols <= k_moe_s8tc_max_cols &&
           (rows % k_moe_s8tc_tile_rows) == 0 && (cols % k_moe_s8tc_tile_cols) == 0;
}

ENGRAM_S8TC_HD constexpr bool supports_moe_s8tc_gate_up(ExpertFormat fmt, GateUpLayout gate_up,
                                                        int inter, int hidden) noexcept {
    if (inter <= 0) return false;
    if (gate_up == GateUpLayout::nongated) {
        return (inter % k_moe_s8tc_nongated_rows) == 0 && supports_moe_s8tc(fmt, inter, hidden);
    }
    if (gate_up == GateUpLayout::split && (inter % k_moe_s8tc_tile_rows) != 0) return false;
    return supports_moe_s8tc(fmt, 2 * inter, hidden);
}

ENGRAM_S8TC_HD constexpr std::size_t moe_s8tc_block_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return k_moe_s8tc_block_iq4_xs_bytes;
    if (fmt == ExpertFormat::q4_k) return k_moe_s8tc_block_q4_k_bytes;
    if (fmt == ExpertFormat::q2_k) return k_moe_s8tc_block_q2_k_bytes;
    if (fmt == ExpertFormat::q3_k) return k_moe_s8tc_block_q3_k_bytes;
    if (fmt == ExpertFormat::q2_0) return k_moe_s8tc_block_q2_0_bytes;
    if (fmt == ExpertFormat::iq2_xxs) return k_moe_s8tc_block_iq2_xxs_bytes;
    if (fmt == ExpertFormat::iq2_xs) return k_moe_s8tc_block_iq2_xs_bytes;
    if (fmt == ExpertFormat::iq3_xxs) return k_moe_s8tc_block_iq3_xxs_bytes;
    return 0;
}

ENGRAM_S8TC_HD constexpr std::size_t moe_s8tc_tile_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return sizeof(MoeS8tcTileIQ4_XS);
    if (fmt == ExpertFormat::q4_k) return sizeof(MoeS8tcTileQ4_K);
    if (fmt == ExpertFormat::q2_k) return sizeof(MoeS8tcTileQ2_K);
    if (fmt == ExpertFormat::q3_k) return sizeof(MoeS8tcTileQ3_K);
    if (fmt == ExpertFormat::q2_0) return sizeof(MoeS8tcTileQ2_0);
    if (fmt == ExpertFormat::iq2_xxs) return sizeof(MoeS8tcTileIQ2_XXS);
    if (fmt == ExpertFormat::iq2_xs) return sizeof(MoeS8tcTileIQ2_XS);
    if (fmt == ExpertFormat::iq3_xxs) return sizeof(MoeS8tcTileIQ3_XXS);
    return 0;
}

template <ExpertFormat k_fmt>
struct MoeS8tcTileTrait;
template <>
struct MoeS8tcTileTrait<ExpertFormat::iq4_xs> {
    using Type = MoeS8tcTileIQ4_XS;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q4_k> {
    using Type = MoeS8tcTileQ4_K;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q2_k> {
    using Type = MoeS8tcTileQ2_K;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q3_k> {
    using Type = MoeS8tcTileQ3_K;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q2_0> {
    using Type = MoeS8tcTileQ2_0;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::iq2_xxs> {
    using Type = MoeS8tcTileIQ2_XXS;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::iq2_xs> {
    using Type = MoeS8tcTileIQ2_XS;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::iq3_xxs> {
    using Type = MoeS8tcTileIQ3_XXS;
};

template <ExpertFormat k_fmt>
using MoeS8tcTile = typename MoeS8tcTileTrait<k_fmt>::Type;

template <class Fn>
inline void dispatch_moe_s8tc_fmt(ExpertFormat fmt, Fn&& fn) {
    if (fmt == ExpertFormat::iq4_xs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{});
    } else if (fmt == ExpertFormat::q4_k) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
    } else if (fmt == ExpertFormat::q2_k) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_k>{});
    } else if (fmt == ExpertFormat::q2_0) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_0>{});
    } else if (fmt == ExpertFormat::iq2_xxs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xxs>{});
    } else if (fmt == ExpertFormat::iq2_xs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xs>{});
    } else if (fmt == ExpertFormat::iq3_xxs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_xxs>{});
    } else {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q3_k>{});
    }
}

ENGRAM_S8TC_HD uint16_t s8tc_load_u16(const void* ptr) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

ENGRAM_S8TC_HD uint32_t s8tc_load_u32(const void* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD S8tcU32x2 s8tc_pack_ql(const uint8_t* blk_row0, const uint8_t* blk_row1, int sub,
                                      int gth) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const std::size_t off =
            8u + static_cast<std::size_t>(sub) * 16u + static_cast<std::size_t>(gth) * 4u;
        return S8tcU32x2{s8tc_load_u32(blk_row0 + off), s8tc_load_u32(blk_row1 + off)};
    } else {
        const int grp = sub >> 1;
        const int shift = (sub & 1) * 4;
        const std::size_t off_lo =
            16u + static_cast<std::size_t>(grp) * 32u + static_cast<std::size_t>(gth) * 4u;
        const std::size_t off_hi = off_lo + 16u;
        const uint32_t a0 = (s8tc_load_u32(blk_row0 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a2 = (s8tc_load_u32(blk_row0 + off_hi) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a1 = (s8tc_load_u32(blk_row1 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a3 = (s8tc_load_u32(blk_row1 + off_hi) >> shift) & 0x0F0F0F0Fu;
        return S8tcU32x2{a0 | (a2 << 4), a1 | (a3 << 4)};
    }
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD auto s8tc_pack_hdr(const uint8_t* blk_row) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        return S8tcU32x2{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u)};
    } else {
        return S8tcU32x4{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u),
                         s8tc_load_u32(blk_row + 8u), s8tc_load_u32(blk_row + 12u)};
    }
}

ENGRAM_S8TC_HD uint32_t s8tc_spread_q2_0_byte(uint32_t v) noexcept {
    return (v & 0x03u) | ((v & 0x0Cu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18);
}

ENGRAM_S8TC_HD uint32_t s8tc_pack_q2_0_word(const uint8_t* row, int half, int w16, int gth) noexcept {
    uint32_t out = 0u;
    for (int j = 0; j < 4; ++j) {
        const int weight = half * 128 + j * 32 + w16 * 16 + gth * 4;
        const uint8_t* blk = row + static_cast<std::size_t>(weight >> 6) * 18u;
        out |= s8tc_spread_q2_0_byte(blk[2 + ((weight & 63) >> 2)]) << (2 * j);
    }
    return out;
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD uint32_t s8tc_iq_signs7(const uint8_t* blk, int sub, int grp) noexcept {
    static_assert(is_iq_grid_s8tc(k_fmt));
    if constexpr (k_fmt == ExpertFormat::iq2_xs) {
        return static_cast<uint32_t>(s8tc_load_u16(blk + 2 + (sub * 4 + grp) * 2)) >> 9;
    } else {
        const int off = (k_fmt == ExpertFormat::iq2_xxs) ? (6 + sub * 8) : (66 + sub * 4);
        return (s8tc_load_u32(blk + off) >> (7 * grp)) & 0x7Fu;
    }
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD uint32_t s8tc_iq_side_byte(const uint8_t* blk, int grp) noexcept {
    if constexpr (k_fmt == ExpertFormat::iq2_xs) {
        uint32_t bits = 0u;
        for (int j = 0; j < 8; ++j) {
            bits |= (static_cast<uint32_t>(blk[3 + (j * 4 + grp) * 2]) & 1u) << j;
        }
        return bits;
    } else {
        const int base = (k_fmt == ExpertFormat::iq2_xxs) ? 9 : 69;
        const int step = (k_fmt == ExpertFormat::iq2_xxs) ? 8 : 4;
        const uint32_t lo = static_cast<uint32_t>(blk[base + (2 * grp) * step]) >> 4;
        const uint32_t hi = static_cast<uint32_t>(blk[base + (2 * grp + 1) * step]) >> 4;
        return lo | (hi << 4);
    }
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD uint32_t s8tc_iq_sign_word(const uint8_t* blk, int grp, int half) noexcept {
    uint32_t out = (half != 0) ? (s8tc_iq_side_byte<k_fmt>(blk, grp) << 24) : 0u;
    for (int j = 0; j < 8; ++j) {
        const uint32_t s = s8tc_iq_signs7<k_fmt>(blk, j, grp) >> (4 * half);
        out |= ((s & 1u) | ((s & 2u) << 7) | ((s & 4u) << 14) | ((s & 8u) << 21)) << j;
    }
    return out;
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD uint32_t s8tc_iq_index_byte(const uint8_t* blk, int sub, int grp, int half) noexcept {
    if constexpr (k_fmt == ExpertFormat::iq2_xxs) {
        return blk[2 + sub * 8 + grp];
    } else if constexpr (k_fmt == ExpertFormat::iq2_xs) {
        return blk[2 + (sub * 4 + grp) * 2];
    } else {
        return blk[2 + sub * 8 + grp * 2 + half];
    }
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD uint32_t s8tc_iq_index_word(const uint8_t* b0, const uint8_t* b1, int sub, int grp,
                                           int half) noexcept {
    return s8tc_iq_index_byte<k_fmt>(b0, sub, grp, half) |
           (s8tc_iq_index_byte<k_fmt>(b1, sub, grp, half) << 8) |
           (s8tc_iq_index_byte<k_fmt>(b0, sub, grp + 2, half) << 16) |
           (s8tc_iq_index_byte<k_fmt>(b1, sub, grp + 2, half) << 24);
}

template <ExpertFormat k_fmt>
ENGRAM_S8TC_HD void s8tc_repack_lane(const uint8_t* strip_src, std::size_t row_bytes,
                                     std::size_t sb_off, int lane, MoeS8tcTile<k_fmt>* tile) noexcept {
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* b0 = strip_src + static_cast<std::size_t>(gid) * row_bytes + sb_off;
    const uint8_t* b1 = strip_src + static_cast<std::size_t>(gid + 8) * row_bytes + sb_off;
    if constexpr (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k) {
        for (int g = 0; g < 4; ++g) {
            const S8tcU32x2 q0 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
            const S8tcU32x2 q1 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
            tile->ql[g][lane] = S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->hdr[lane] = s8tc_pack_hdr<k_fmt>(bh);
        }
    } else if constexpr (k_fmt == ExpertFormat::q2_k) {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 16u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane] = S8tcU32x4{s8tc_load_u32(bh), s8tc_load_u32(bh + 4u),
                                       s8tc_load_u32(bh + 8u), s8tc_load_u32(bh + 12u)};
            tile->dm[lane] = s8tc_load_u32(bh + 80u);
        }
    } else if constexpr (is_iq_grid_s8tc(k_fmt)) {
        const int half = gth & 1;
        const int grp = gth >> 1;
        tile->sg[lane] = S8tcU32x4{
            s8tc_iq_sign_word<k_fmt>(b0, grp, half), s8tc_iq_sign_word<k_fmt>(b1, grp, half),
            s8tc_iq_sign_word<k_fmt>(b0, grp + 2, half), s8tc_iq_sign_word<k_fmt>(b1, grp + 2, half)};
        constexpr bool k_paired = k_fmt != ExpertFormat::iq3_xxs;
        if (!k_paired || half == 0) {
            for (int n = 0; n < 2; ++n) {
                tile->qs[n][k_paired ? (lane >> 1) : lane] =
                    S8tcU32x4{s8tc_iq_index_word<k_fmt>(b0, b1, 4 * n, grp, half),
                              s8tc_iq_index_word<k_fmt>(b0, b1, 4 * n + 1, grp, half),
                              s8tc_iq_index_word<k_fmt>(b0, b1, 4 * n + 2, grp, half),
                              s8tc_iq_index_word<k_fmt>(b0, b1, 4 * n + 3, grp, half)};
            }
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->d[lane] = s8tc_load_u16(bh);
            if constexpr (k_fmt == ExpertFormat::iq2_xs) {
                tile->sc[lane] = S8tcU32x2{s8tc_load_u32(bh + 66u), s8tc_load_u32(bh + 70u)};
            }
        }
    } else if constexpr (k_fmt == ExpertFormat::q2_0) {
        for (int n = 0; n < 2; ++n) {
            tile->qs[n][lane] =
                S8tcU32x4{s8tc_pack_q2_0_word(b0, n, 0, gth), s8tc_pack_q2_0_word(b1, n, 0, gth),
                          s8tc_pack_q2_0_word(b0, n, 1, gth), s8tc_pack_q2_0_word(b1, n, 1, gth)};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            for (int b = 0; b < 4; ++b) {
                tile->d[lane][b] = s8tc_load_u16(bh + static_cast<std::size_t>(b) * 18u);
            }
        }
    } else {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 32u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        const std::size_t hlo = static_cast<std::size_t>(gth) * 4u;
        const std::size_t hhi = hlo + 16u;
        tile->hm[lane] = S8tcU32x4{s8tc_load_u32(b0 + hlo), s8tc_load_u32(b1 + hlo),
                                   s8tc_load_u32(b0 + hhi), s8tc_load_u32(b1 + hhi)};
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane][0] = s8tc_load_u32(bh + 96u);
            tile->sc[lane][1] = s8tc_load_u32(bh + 100u);
            tile->sc[lane][2] = s8tc_load_u32(bh + 104u);
            tile->d[lane] = s8tc_load_u16(bh + 108u);
        }
    }
}

}  // namespace engram::kernels

#undef ENGRAM_S8TC_HD
