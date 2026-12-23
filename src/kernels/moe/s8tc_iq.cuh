#pragma once

#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/decode_formats.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace engram::kernels::moe::detail {

template <ExpertFormat k_fmt>
inline constexpr int k_iq_grid_words = (k_fmt == ExpertFormat::iq2_xs)    ? 1024
                                       : (k_fmt == ExpertFormat::iq2_xxs) ? 512
                                                                          : 256;

template <ExpertFormat k_fmt>
__device__ __forceinline__ const uint32_t* iq_grid_words() {
    static_assert(is_iq_grid_s8tc(k_fmt));
    if constexpr (k_fmt == ExpertFormat::iq2_xs) {
        return reinterpret_cast<const uint32_t*>(iq_dev::k_iq2xs_grid);
    } else if constexpr (k_fmt == ExpertFormat::iq2_xxs) {
        return reinterpret_cast<const uint32_t*>(iq_dev::k_iq2xxs_grid);
    } else {
        return iq_dev::k_iq3xxs_grid;
    }
}

template <ExpertFormat k_fmt>
struct IqGridGlobal {
    const uint32_t* base;
    __device__ __forceinline__ explicit IqGridGlobal(int half)
        : base(iq_grid_words<k_fmt>() + half) {}
    __device__ __forceinline__ uint32_t operator()(uint32_t idx) const {
        return __ldg(base + (k_fmt == ExpertFormat::iq3_xxs ? idx : 2u * idx));
    }
};

template <ExpertFormat k_fmt>
struct IqGridShared {
    const uint32_t* base;
    __device__ __forceinline__ IqGridShared(const uint32_t* s_grid, int half)
        : base(s_grid + half) {}
    __device__ __forceinline__ uint32_t operator()(uint32_t idx) const {
        return base[k_fmt == ExpertFormat::iq3_xxs ? idx : 2u * idx];
    }
};

template <ExpertFormat k_fmt>
__device__ __forceinline__ void load_iq_grid(uint32_t* s_grid, int tid, int n_threads) {
    constexpr int k_n4 = k_iq_grid_words<k_fmt> / 4;
    const uint32_t* src = iq_grid_words<k_fmt>();
    for (int i = tid; i < k_n4; i += n_threads) {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(src + 4 * i));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(src + 4 * i + 2));
        s_grid[4 * i] = lo.x;
        s_grid[4 * i + 1] = lo.y;
        s_grid[4 * i + 2] = hi.x;
        s_grid[4 * i + 3] = hi.y;
    }
}

__device__ __forceinline__ uint32_t prmt4(uint32_t a, uint32_t b, uint32_t sel) {
    return __byte_perm(a, b, sel);
}

__device__ __forceinline__ uint32_t u4_word(const uint4& v, int i) {
    return (i == 0) ? v.x : (i == 1) ? v.y : (i == 2) ? v.z : v.w;
}

// Restores the even-parity eighth sign of odd lanes; ex receives the four side bytes.
__device__ __forceinline__ uint4 expand_iq_signs(const uint4& sg, bool odd, uint32_t& ex) {
    const uint32_t a = prmt4(sg.x, sg.y, 0x5140u);
    const uint32_t b = prmt4(sg.x, sg.y, 0x7362u);
    const uint32_t c = prmt4(sg.z, sg.w, 0x5140u);
    const uint32_t d = prmt4(sg.z, sg.w, 0x7362u);
    const uint32_t u = a ^ b;
    const uint32_t v = c ^ d;
    const uint32_t self = prmt4(u, v, 0x5410u) ^ prmt4(u, v, 0x7632u);
    ex = prmt4(b, d, 0x7632u);
    const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, self, 1);
    const uint32_t top = odd ? (self ^ peer ^ ex) : ex;
    return make_uint4(prmt4(sg.x, top, 0x4210u), prmt4(sg.y, top, 0x5210u),
                      prmt4(sg.z, top, 0x6210u), prmt4(sg.w, top, 0x7210u));
}

__device__ __forceinline__ uint32_t apply_sign_plane(uint32_t mag, uint32_t plane, int j) {
    const uint32_t x = (plane >> j) & 0x01010101u;
    return (mag ^ (x * 255u)) + x;
}

__device__ __forceinline__ int32_t iq_scale_nibble(uint32_t packed, int j) {
    const uint32_t v = (j == 0) ? (packed << 1) : (packed >> (4 * j - 1));
    return static_cast<int32_t>((v & 0x1Eu) | 1u);
}

template <ExpertFormat k_fmt>
inline constexpr float k_iq_scale_unit = (k_fmt == ExpertFormat::iq3_xxs) ? 0.25f : 0.125f;

template <ExpertFormat k_fmt, bool k_m1, int BT, l2::Evict E, class GridFn, class LoadBFn,
          class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_iq(const uint8_t* __restrict__ tile_ptr, int sb,
                                                 int lane, int gid, const GridFn& grid,
                                                 LoadBFn&& load_b, LoadDsFn&& load_ds,
                                                 float (&acc)[BT][4]) {
    static_assert(is_iq_grid_s8tc(k_fmt));
    constexpr bool k_xs = k_fmt == ExpertFormat::iq2_xs;
    constexpr bool k_paired = k_fmt != ExpertFormat::iq3_xxs;
    const uint64_t pol = l2::policy<E>();
    const auto* tile = reinterpret_cast<const MoeS8tcTile<k_fmt>*>(tile_ptr);
    const bool odd = (lane & 1) != 0;

    const uint4 sg_raw = l2::ld_stream<E>(&tile->sg[lane], pol);
    const int q_lane = k_paired ? (lane >> 1) : lane;
    const uint4 q0 = l2::ld_stream<E>(&tile->qs[0][q_lane], pol);
    const uint4 q1 = l2::ld_stream<E>(&tile->qs[1][q_lane], pol);
    const uint16_t d0_bits = __ldg(&tile->d[gid]);
    const uint16_t d1_bits = __ldg(&tile->d[gid + 8]);

    uint32_t ex = 0u;
    const uint4 sg = expand_iq_signs(sg_raw, odd, ex);
    uint32_t sc0 = 0u;
    uint32_t sc1 = 0u;
    uint32_t sc0_hi = 0u;
    uint32_t sc1_hi = 0u;
    uint32_t idx8 = 0u;
    if constexpr (k_xs) {
        const uint2 s0 = __ldg(reinterpret_cast<const uint2*>(&tile->sc[gid]));
        const uint2 s1 = __ldg(reinterpret_cast<const uint2*>(&tile->sc[gid + 8]));
        sc0 = s0.x;
        sc0_hi = s0.y;
        sc1 = s1.x;
        sc1_hi = s1.y;
        idx8 = __shfl_sync(0xFFFFFFFFu, ex, lane | 1);
    } else {
        const uint32_t e0 = __shfl_sync(0xFFFFFFFFu, ex, (lane & ~3) | 1);
        const uint32_t e1 = __shfl_sync(0xFFFFFFFFu, ex, lane | 3);
        sc0 = prmt4(e0, e1, 0x6240u);
        sc1 = prmt4(e0, e1, 0x7351u);
    }

    float part[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) part[bt][i] = 0.0f;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t qw = u4_word((j < 4) ? q0 : q1, j & 3);
        uint32_t off[4] = {qw & 0xFFu, prmt4(qw, 0u, 0x4441u), prmt4(qw, 0u, 0x4442u), qw >> 24};
        if constexpr (k_xs) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int from = 8 * i + j;
                off[i] |= ((from <= 8) ? (idx8 << (8 - from)) : (idx8 >> (from - 8))) & 0x100u;
            }
        }
        const uint32_t a_op[4] = {
            apply_sign_plane(grid(off[0]), sg.x, j), apply_sign_plane(grid(off[1]), sg.y, j),
            apply_sign_plane(grid(off[2]), sg.z, j), apply_sign_plane(grid(off[3]), sg.w, j)};
        const int blk = sb * 8 + j;
        int32_t s0 = 0;
        int32_t s1 = 0;
        int32_t s0b = 0;
        int32_t s1b = 0;
        if constexpr (k_xs) {
            s0 = iq_scale_nibble((j < 4) ? sc0 : sc0_hi, 2 * (j & 3));
            s0b = iq_scale_nibble((j < 4) ? sc0 : sc0_hi, 2 * (j & 3) + 1);
            s1 = iq_scale_nibble((j < 4) ? sc1 : sc1_hi, 2 * (j & 3));
            s1b = iq_scale_nibble((j < 4) ? sc1 : sc1_hi, 2 * (j & 3) + 1);
        } else {
            s0 = iq_scale_nibble(sc0, j);
            s1 = iq_scale_nibble(sc1, j);
        }
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            uint32_t b0 = 0u;
            uint32_t b1 = 0u;
            load_b(bt, blk, b0, b1);
            int32_t v[4];
            if constexpr (k_xs) {
                const uint32_t a_lo[4] = {a_op[0], a_op[1], 0u, 0u};
                const uint32_t a_hi[4] = {0u, 0u, a_op[2], a_op[3]};
                int32_t d_lo[4];
                int32_t d_hi[4];
                mma_m16n8k32_s8_z(d_lo, a_lo, b0, 0u);
                mma_m16n8k32_s8_z(d_hi, a_hi, 0u, b1);
                v[0] = d_lo[0] * s0 + d_hi[0] * s0b;
                v[1] = d_lo[1] * s0 + d_hi[1] * s0b;
                v[2] = d_lo[2] * s1 + d_hi[2] * s1b;
                v[3] = d_lo[3] * s1 + d_hi[3] * s1b;
            } else {
                int32_t d_int[4];
                mma_m16n8k32_s8_z(d_int, a_op, b0, b1);
                v[0] = d_int[0] * s0;
                v[1] = d_int[1] * s0;
                v[2] = d_int[2] * s1;
                v[3] = d_int[3] * s1;
            }
            float2 xd0{};
            float2 xd1{};
            load_ds(bt, blk, xd0, xd1);
            part[bt][0] = fmaf(xd0.x, static_cast<float>(v[0]), part[bt][0]);
            part[bt][2] = fmaf(xd0.x, static_cast<float>(v[2]), part[bt][2]);
            if constexpr (!k_m1) {
                part[bt][1] = fmaf(xd1.x, static_cast<float>(v[1]), part[bt][1]);
                part[bt][3] = fmaf(xd1.x, static_cast<float>(v[3]), part[bt][3]);
            }
        }
    }

    const float d0 = quant_f16_to_f32(d0_bits) * k_iq_scale_unit<k_fmt>;
    const float d1 = quant_f16_to_f32(d1_bits) * k_iq_scale_unit<k_fmt>;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = fmaf(d0, part[bt][0], acc[bt][0]);
        acc[bt][2] = fmaf(d1, part[bt][2], acc[bt][2]);
        if constexpr (!k_m1) {
            acc[bt][1] = fmaf(d0, part[bt][1], acc[bt][1]);
            acc[bt][3] = fmaf(d1, part[bt][3], acc[bt][3]);
        }
    }
}

}  // namespace engram::kernels::moe::detail
