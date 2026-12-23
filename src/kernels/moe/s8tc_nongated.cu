#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/s8tc_device.cuh"
#include "kernels/moe/s8tc_iq.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace engram::kernels::moe {
namespace {

using namespace detail;

constexpr int k_ng_warps = 4;
constexpr int k_ng_threads = k_ng_warps * 32;
constexpr int k_ng_up_rows = k_ng_warps * k_moe_s8tc_tile_rows;
static_assert(k_ng_up_rows == k_moe_s8tc_nongated_rows);

template <ExpertFormat k_fmt>
inline constexpr int k_smem_grid_words = is_iq_grid_s8tc(k_fmt) ? k_iq_grid_words<k_fmt> : 1;

template <ExpertFormat k_fmt>
inline constexpr int k_ng_cta_per_sm =
    (k_fmt == ExpertFormat::iq2_xs || k_fmt == ExpertFormat::q3_k || k_fmt == ExpertFormat::q4_k) ? 6
                                                                                              : 8;

template <ExpertFormat k_fmt, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void mma_tile_range(const uint8_t* __restrict__ w_strip, int sb_begin,
                                               int sb_end, int lane, int gid,
                                               const uint32_t* s_grid, LoadBFn&& load_b,
                                               LoadDsFn&& load_ds, float (&acc)[1][4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
#pragma unroll 1
    for (int sb = sb_begin; sb < sb_end; ++sb) {
        const uint8_t* tile = w_strip + static_cast<std::size_t>(sb) * k_tile_bytes;
        if constexpr (is_iq_grid_s8tc(k_fmt)) {
            const IqGridShared<k_fmt> grid(s_grid, k_fmt == ExpertFormat::iq3_xxs ? 0 : (lane & 1));
            s8tc_mma_tile_iq<k_fmt, false, 1, E>(tile, sb, lane, gid, grid, load_b, load_ds, acc);
        } else {
            (void)s_grid;
            s8tc_mma_tile_sb_bt<k_fmt, false, 1, E>(tile, sb, lane, gid, load_b, load_ds, acc);
        }
    }
}

template <ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(k_ng_threads, k_ng_cta_per_sm<k_fmt>)
moe_up_s8tc_nongated_kernel(const S8tcWorklist* __restrict__ wl, const uint32_t* __restrict__ x_qs,
                            const float2* __restrict__ x_ds, const uint8_t* __restrict__ w,
                            int hidden, int inter, float act_clamp,
                            uint32_t* __restrict__ inter_qs, float2* __restrict__ inter_ds) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    __shared__ __align__(8) uint32_t s_grid[k_smem_grid_words<k_fmt>];
    __shared__ float s_acc[8][k_ng_up_rows];
    __shared__ int s_tok[8];

    const int group = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    pdl_wait();
    const int cnt =
        (u < pdl_load_gpu_relaxed_i32(&wl->n_active)) ? pdl_load_gpu_relaxed_i32(&wl->exp_cnt[u]) : 0;
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = pdl_load_gpu_relaxed_i32(&wl->uexp[u]);
    const int start = pdl_load_gpu_relaxed_i32(&wl->exp_start[u]);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_x_blks = hidden >> 5;
    const std::size_t strip =
        static_cast<std::size_t>(e) * static_cast<std::size_t>(inter >> 4) +
        static_cast<std::size_t>(group * k_ng_warps + wid);
    const uint8_t* w_strip = w + strip * static_cast<std::size_t>(n_sb) * k_tile_bytes;
    if constexpr (is_iq_grid_s8tc(k_fmt)) load_iq_grid<k_fmt>(s_grid, tid, k_ng_threads);

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < m_chunk) {
            s_tok[tid] = pdl_load_gpu_relaxed_i32(&wl->sorted_tok[start + chunk + tid]);
        }
        __syncthreads();

        const int t0 = 2 * gth;
        const int t1 = t0 + 1;
        const int blk_g = (gid < m_chunk) ? s_tok[gid] * n_x_blks : -1;
        const int blk_0 = (t0 < m_chunk) ? s_tok[t0] * n_x_blks : -1;
        const int blk_1 = (t1 < m_chunk) ? s_tok[t1] * n_x_blks : -1;
        auto load_b = [&](int, int blk, uint32_t& b0, uint32_t& b1) {
            if (blk_g >= 0) {
                const uint32_t* q = x_qs + (blk_g + blk) * 8 + gth;
                b0 = q[0];
                b1 = q[4];
            }
        };
        auto load_ds = [&](int, int blk, float2& xd0, float2& xd1) {
            xd0 = (blk_0 >= 0) ? x_ds[blk_0 + blk] : make_float2(0.0f, 0.0f);
            xd1 = (blk_1 >= 0) ? x_ds[blk_1 + blk] : make_float2(0.0f, 0.0f);
        };
        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        mma_tile_range<k_fmt, E>(w_strip, 0, n_sb, lane, gid, s_grid, load_b, load_ds, acc);

        const int r0 = wid * k_moe_s8tc_tile_rows + gid;
        if (t0 < m_chunk) {
            s_acc[t0][r0] = acc[0][0];
            s_acc[t0][r0 + 8] = acc[0][2];
        }
        if (t1 < m_chunk) {
            s_acc[t1][r0] = acc[0][1];
            s_acc[t1][r0 + 8] = acc[0][3];
        }
        __syncthreads();

#pragma unroll 1
        for (int task = wid; task < 2 * m_chunk; task += k_ng_warps) {
            const int ti = task >> 1;
            const int half = task & 1;
            const float v =
                round_bf16(squared_relu_tanh_act(s_acc[ti][half * 32 + lane], act_clamp));
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax >= 1e-30f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
            const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
            const uint32_t b01 = b0 | (__shfl_down_sync(0xFFFFFFFFu, b0, 1) << 8);
            const uint32_t word = b01 | (__shfl_down_sync(0xFFFFFFFFu, b01, 2) << 16);
            const int sum_q = warp_reduce_sum(q);
            const std::size_t dst =
                static_cast<std::size_t>(start + chunk + ti) * static_cast<std::size_t>(inter >> 5) +
                static_cast<std::size_t>(group * 2 + half);
            if (gth == 0) inter_qs[dst * 8u + static_cast<std::size_t>(gid)] = word;
            if (lane == 0) inter_ds[dst] = make_float2(d, d * static_cast<float>(sum_q));
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(k_ng_threads, k_ng_cta_per_sm<k_fmt>)
moe_down_s8tc_split_kernel(const S8tcWorklist* __restrict__ wl,
                           const uint32_t* __restrict__ inter_qs,
                           const float2* __restrict__ inter_ds, const float* __restrict__ wts,
                           const uint8_t* __restrict__ w, int hidden, int inter,
                           float* __restrict__ part_f32) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    __shared__ __align__(8) uint32_t s_grid[k_smem_grid_words<k_fmt>];
    __shared__ float s_acc[k_ng_warps][8][k_moe_s8tc_tile_rows];

    const int strip = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    pdl_wait();
    const int cnt =
        (u < pdl_load_gpu_relaxed_i32(&wl->n_active)) ? pdl_load_gpu_relaxed_i32(&wl->exp_cnt[u]) : 0;
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = pdl_load_gpu_relaxed_i32(&wl->uexp[u]);
    const int start = pdl_load_gpu_relaxed_i32(&wl->exp_start[u]);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;
    const std::size_t strip_idx =
        static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden >> 4) +
        static_cast<std::size_t>(strip);
    const uint8_t* w_strip = w + strip_idx * static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const int sb_begin = (wid * n_sb) / k_ng_warps;
    const int sb_end = ((wid + 1) * n_sb) / k_ng_warps;
    if constexpr (is_iq_grid_s8tc(k_fmt)) {
        load_iq_grid<k_fmt>(s_grid, tid, k_ng_threads);
        __syncthreads();
    }

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        const int t0 = 2 * gth;
        const int t1 = t0 + 1;
        const int pos = start + chunk;
        const int blk_g = (gid < m_chunk) ? (pos + gid) * n_blks : -1;
        const int blk_0 = (t0 < m_chunk) ? (pos + t0) * n_blks : -1;
        const int blk_1 = (t1 < m_chunk) ? (pos + t1) * n_blks : -1;
        auto load_b = [&](int, int blk, uint32_t& b0, uint32_t& b1) {
            if (blk_g >= 0) {
                const uint32_t* q = inter_qs + static_cast<std::size_t>(blk_g + blk) * 8u + gth;
                b0 = q[0];
                b1 = q[4];
            }
        };
        auto load_ds = [&](int, int blk, float2& xd0, float2& xd1) {
            xd0 = (blk_0 >= 0) ? inter_ds[blk_0 + blk] : make_float2(0.0f, 0.0f);
            xd1 = (blk_1 >= 0) ? inter_ds[blk_1 + blk] : make_float2(0.0f, 0.0f);
        };
        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        mma_tile_range<k_fmt, E>(w_strip, sb_begin, sb_end, lane, gid, s_grid, load_b, load_ds,
                                 acc);
        if (t0 < m_chunk) {
            s_acc[wid][t0][gid] = acc[0][0];
            s_acc[wid][t0][gid + 8] = acc[0][2];
        }
        if (t1 < m_chunk) {
            s_acc[wid][t1][gid] = acc[0][1];
            s_acc[wid][t1][gid + 8] = acc[0][3];
        }
        __syncthreads();

        const int ti = tid >> 4;
        const int row = tid & 15;
        if (ti < m_chunk) {
            const float lo = __fadd_rn(s_acc[0][ti][row], s_acc[1][ti][row]);
            const float hi = __fadd_rn(s_acc[2][ti][row], s_acc[3][ti][row]);
            const int slot = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[pos + ti]);
            part_f32[static_cast<std::size_t>(slot) * static_cast<std::size_t>(hidden) +
                     static_cast<std::size_t>(strip * 16 + row)] =
                __fmul_rn(pdl_load_gpu_relaxed_f32(wts + slot), round_bf16(__fadd_rn(lo, hi)));
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

}  // namespace

namespace detail {

void up_s8tc_nongated_emit_q8(const S8tcScratch& s, const uint8_t* w13, ExpertFormat fmt, int m,
                              const LaunchPolicy& policy, const Shape& shape, const uint32_t* x_qs,
                              const float2* x_ds, cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const dim3 grid(static_cast<unsigned>(shape.inter / k_ng_up_rows),
                    static_cast<unsigned>(max_active));
    dispatch_moe_s8tc_fmt(fmt, [&](auto fmt_tag) {
        dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
            constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
            constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
            CUDA_CHECK(pdl_launch(moe_up_s8tc_nongated_kernel<k_f, k_ev>, grid, dim3(k_ng_threads),
                                  0, stream, policy.pdl, s.wl, x_qs, x_ds, w13, shape.hidden,
                                  shape.inter, shape.act_clamp, s.inter_qs, s.inter_ds));
        });
    });
}

void down_s8tc_split_slots(const S8tcScratch& s, int m, const float* wts, const uint8_t* w2,
                           ExpertFormat fmt, const LaunchPolicy& policy, const Shape& shape,
                           cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const dim3 grid(static_cast<unsigned>(shape.hidden / k_moe_s8tc_tile_rows),
                    static_cast<unsigned>(max_active));
    dispatch_moe_s8tc_fmt(fmt, [&](auto fmt_tag) {
        dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
            constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
            constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
            CUDA_CHECK(pdl_launch(moe_down_s8tc_split_kernel<k_f, k_ev>, grid, dim3(k_ng_threads),
                                  0, stream, policy.pdl, s.wl, s.inter_qs, s.inter_ds, wts, w2,
                                  shape.hidden, shape.inter, s.part_f32));
        });
    });
}

}  // namespace detail
}  // namespace engram::kernels::moe
