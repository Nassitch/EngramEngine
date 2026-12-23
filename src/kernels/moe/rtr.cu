#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/rtr_layout.h"
#include "kernels/moe/s8tc_device.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace engram::kernels::moe {
namespace {

using namespace detail;

constexpr int k_rtr_ctx_bits = 16;
constexpr int k_rtr_paley = 12;
constexpr int k_rtr_down_split = 4;

template <bool k_pair, int k_bt>
struct RtrGrid {
    static constexpr int k_up_warps = k_pair ? 32 : 4;
    static constexpr int k_down_strips = k_pair ? 6 : 1;
    static constexpr int k_down_warps = k_down_strips * k_rtr_down_split;
    static constexpr int k_up_groups = k_rtr_inter / (k_up_warps * k_rtr_strip_rows);
    static constexpr int k_down_groups = k_rtr_hidden / (k_down_strips * k_rtr_strip_rows);
    static constexpr std::size_t k_up_smem =
        (k_pair ? 2 * k_rtr_pair_table_size : k_rtr_table_size) * sizeof(uint16_t);
    static constexpr std::size_t k_down_smem =
        k_up_smem + k_down_warps * 8 * k_bt * k_rtr_strip_rows * sizeof(float);
};

template <int k_bt>
__device__ __forceinline__ void clear_acc(float (&acc)[k_bt][4]) {
#pragma unroll
    for (int i = 0; i < 4 * k_bt; ++i) acc[i >> 2][i & 3] = 0.0f;
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

struct RtrTileWork {
    const S8tcWorklist* wl;
    const TileDesc* tiles;
    const int32_t* tiles_n;
    const int32_t* pair_token;
    const int32_t* pair_dst;
};

struct RtrGroup {
    int expert;
    int start;
    int cnt;
};

template <bool k_prefill>
__device__ __forceinline__ RtrGroup load_group(const RtrTileWork& w, int u) {
    RtrGroup g{0, 0, 0};
    if constexpr (k_prefill) {
        if (u < *w.tiles_n) {
            const TileDesc t = w.tiles[u];
            g = RtrGroup{t.expert, t.pair_begin, t.pairs};
        }
    } else if (u < pdl_load_gpu_relaxed_i32(&w.wl->n_active)) {
        g.expert = pdl_load_gpu_relaxed_i32(&w.wl->uexp[u]);
        g.start = pdl_load_gpu_relaxed_i32(&w.wl->exp_start[u]);
        g.cnt = pdl_load_gpu_relaxed_i32(&w.wl->exp_cnt[u]);
    }
    return g;
}

template <int k_bits, int k_at, int k_shl>
__device__ __forceinline__ uint32_t rtr_window(const uint32_t (&n)[4]) {
    constexpr int k_w = k_at >> 5;
    constexpr int k_right = 32 - k_bits - (k_at & 31) - k_shl;
    constexpr uint32_t k_mask = ((1u << k_bits) - 1u) << k_shl;
    if constexpr (k_right >= 0) {
        return (n[k_w] >> k_right) & k_mask;
    } else if constexpr (k_right >= -k_shl) {
        return (n[k_w] << -k_right) & k_mask;
    } else {
        return __funnelshift_l(n[k_w + 1], n[k_w], static_cast<uint32_t>(-k_right)) & k_mask;
    }
}

template <class T>
__device__ __forceinline__ T smem_at(const void* base, uint32_t byte_off) {
    return *reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + byte_off);
}

struct RtrTableSingle {
    static constexpr int k_words = k_rtr_table_size / 2;
    const uint32_t* s_tab;

    __device__ __forceinline__ static const uint32_t* source(const RtrAux* aux) {
        return reinterpret_cast<const uint32_t*>(aux->table_bf16);
    }

    template <int k_bits4, int k_i>
    __device__ __forceinline__ uint32_t pair(const uint32_t (&n)[4]) const {
        constexpr int k_a0 = k_rtr_ctx_bits + rtr_symbol_end(k_bits4, k_i) - 12;
        constexpr int k_a1 = k_rtr_ctx_bits + rtr_symbol_end(k_bits4, k_i + 1) - 12;
        const uint32_t lo = smem_at<uint16_t>(s_tab, rtr_window<12, k_a0, 1>(n));
        const uint32_t hi = smem_at<uint16_t>(s_tab, rtr_window<12, k_a1, 1>(n));
        return lo | (hi << 16);
    }
};

struct RtrTablePair {
    static constexpr int k_words = k_rtr_pair_table_size;
    const uint32_t* s_tab;

    __device__ __forceinline__ static const uint32_t* source(const RtrAux* aux) {
        return aux->pair_bf16x2;
    }

    template <int k_bits4, int k_i>
    __device__ __forceinline__ uint32_t pair(const uint32_t (&n)[4]) const {
        constexpr int k_e0 = rtr_symbol_end(k_bits4, k_i);
        constexpr int k_e1 = rtr_symbol_end(k_bits4, k_i + 1);
        if constexpr (k_e1 - k_e0 == 2) {
            return smem_at<uint32_t>(s_tab, rtr_window<14, k_rtr_ctx_bits + k_e1 - 14, 2>(n));
        } else {
            const uint32_t lo =
                smem_at<uint32_t>(s_tab, rtr_window<12, k_rtr_ctx_bits + k_e0 - 12, 2>(n));
            const uint32_t hi =
                smem_at<uint32_t>(s_tab, rtr_window<12, k_rtr_ctx_bits + k_e1 - 12, 2>(n));
            return (lo >> 16) | (hi & 0xFFFF0000u);
        }
    }
};

template <class Table>
__device__ __forceinline__ void load_rtr_table(uint32_t* s_tab, const RtrAux* aux, int tid,
                                               int threads) {
    const auto* src = reinterpret_cast<const uint4*>(Table::source(aux));
    auto* dst = reinterpret_cast<uint4*>(s_tab);
#pragma unroll 1
    for (int i = tid; i < Table::k_words / 4; i += threads) dst[i] = src[i];
}

template <class Table, int k_bits4, int k_step>
__device__ __forceinline__ void rtr_a_frag(const Table& tab, const uint32_t (&n0)[4],
                                           const uint32_t (&n1)[4], uint32_t (&a)[4]) {
    constexpr int k_b = 4 * k_step;
    a[0] = tab.template pair<k_bits4, k_b>(n0);
    a[1] = tab.template pair<k_bits4, k_b>(n1);
    a[2] = tab.template pair<k_bits4, k_b + 2>(n0);
    a[3] = tab.template pair<k_bits4, k_b + 2>(n1);
}

template <int k_bits4, class Table, int k_bt>
__device__ __forceinline__ void rtr_strip(const uint32_t* __restrict__ strip,
                                          const Table& tab, int lane, int blk_begin, int blk_end,
                                          const uint16_t* const (&x)[k_bt],
                                          float (&acc)[k_bt][4]) {
    const int gid = lane >> 2;
    const int gth = lane & 3;
#pragma unroll 1
    for (int b = blk_begin; b < blk_end; ++b) {
        const int s = b * 32 * k_bits4 + gth * 8 * k_bits4 - k_rtr_ctx_bits;
        const int j0 = s >> 5;
        const auto o = static_cast<uint32_t>(s & 31);
        const auto* p = reinterpret_cast<const uint2*>(strip) + (j0 * 8 + gid);
        uint32_t w0[4];
        uint32_t w1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = (j0 + j >= 0) ? p[j * 8] : make_uint2(0u, 0u);
            w0[j] = v.x;
            w1[j] = v.y;
        }
        uint32_t n0[4];
        uint32_t n1[4];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            n0[j] = __funnelshift_l(w0[j + 1], w0[j], o);
            n1[j] = __funnelshift_l(w1[j + 1], w1[j], o);
        }
        n0[3] = 0u;
        n1[3] = 0u;
        const int col = b * k_rtr_block_cols + gth * 32;
        auto pair_step = [&](auto half_c) {
            constexpr int k_h = decltype(half_c)::value;
            uint32_t a0[4];
            uint32_t a1[4];
            rtr_a_frag<Table, k_bits4, 2 * k_h>(tab, n0, n1, a0);
            rtr_a_frag<Table, k_bits4, 2 * k_h + 1>(tab, n0, n1, a1);
#pragma unroll
            for (int bt = 0; bt < k_bt; ++bt) {
                const uint4 xv = (x[bt] != nullptr)
                                     ? *reinterpret_cast<const uint4*>(x[bt] + col + 8 * k_h)
                                     : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(acc[bt], a0, xv.x, xv.y);
                mma_m16n8k16_bf16(acc[bt], a1, xv.z, xv.w);
            }
        };
        pair_step(std::integral_constant<int, 0>{});
        pair_step(std::integral_constant<int, 1>{});
        pair_step(std::integral_constant<int, 2>{});
        pair_step(std::integral_constant<int, 3>{});
    }
}

template <class Table, int k_bt>
__device__ __forceinline__ void rtr_strip_any(int bits4, const uint32_t* __restrict__ strip,
                                              const Table& tab, int lane, int blk_begin, int blk_end,
                                              const uint16_t* const (&x)[k_bt],
                                              float (&acc)[k_bt][4]) {
    switch (bits4) {
        case 7: rtr_strip<7>(strip, tab, lane, blk_begin, blk_end, x, acc); break;
        case 8: rtr_strip<8>(strip, tab, lane, blk_begin, blk_end, x, acc); break;
        case 9: rtr_strip<9>(strip, tab, lane, blk_begin, blk_end, x, acc); break;
        default: rtr_strip<10>(strip, tab, lane, blk_begin, blk_end, x, acc); break;
    }
}

template <bool k_prefill, int k_bt, bool k_pair>
__global__ void __launch_bounds__(32 * RtrGrid<k_pair, k_bt>::k_up_warps, k_pair ? 1 : (k_bt > 1 ? 3 : 8))
moe_up_rtr_kernel(RtrTileWork work, const uint16_t* __restrict__ x_rot,
                  const uint8_t* __restrict__ base, const RtrExpertRef* __restrict__ refs,
                  const RtrAux* __restrict__ aux, float act_clamp, uint16_t* __restrict__ act) {
    using Table = std::conditional_t<k_pair, RtrTablePair, RtrTableSingle>;
    extern __shared__ __align__(16) uint32_t s_tab[];
    constexpr int k_chunk = 8 * k_bt;

    const int u = static_cast<int>(blockIdx.x) / RtrGrid<k_pair, k_bt>::k_up_groups;
    const int group = static_cast<int>(blockIdx.x) % RtrGrid<k_pair, k_bt>::k_up_groups;
    pdl_wait();
    const RtrGroup g = load_group<k_prefill>(work, u);
    if (g.cnt <= 0) {
        pdl_trigger();
        return;
    }
    const RtrExpertRef ref = refs[g.expert];
    const int bits4 = static_cast<int>(ref.bits4);
    const uint8_t* mat = base + static_cast<std::size_t>(ref.up_128) * k_rtr_align;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int strip = group * RtrGrid<k_pair, k_bt>::k_up_warps + (tid >> 5);
    const auto* w_strip =
        reinterpret_cast<const uint32_t*>(mat) +
        static_cast<std::size_t>(strip) * k_rtr_strip_rows * rtr_row_words(bits4, k_rtr_hidden);
    const auto* scales = reinterpret_cast<const uint16_t*>(
        mat + rtr_codes_bytes(bits4, k_rtr_inter, k_rtr_hidden));
    load_rtr_table<Table>(s_tab, aux, tid, 32 * RtrGrid<k_pair, k_bt>::k_up_warps);
    const Table tab{s_tab};
    const int row0 = strip * k_rtr_strip_rows + gid;
    const float sc0 = half_bits_to_f32(scales[row0]);
    const float sc1 = half_bits_to_f32(scales[row0 + 8]);
    __syncthreads();

#pragma unroll 1
    for (int chunk = 0; chunk < g.cnt; chunk += k_chunk) {
        const uint16_t* x[k_bt];
#pragma unroll
        for (int bt = 0; bt < k_bt; ++bt) {
            const int t = chunk + bt * 8 + gid;
            x[bt] = nullptr;
            if (t < g.cnt) {
                const int tok = k_prefill
                                    ? work.pair_token[g.start + t]
                                    : pdl_load_gpu_relaxed_i32(&work.wl->sorted_tok[g.start + t]);
                x[bt] = x_rot + static_cast<std::size_t>(tok) * k_rtr_hidden;
            }
        }
        float acc[k_bt][4];
        clear_acc(acc);
        rtr_strip_any(bits4, w_strip, tab, lane, 0, k_rtr_hidden / k_rtr_block_cols, x,
                            acc);
#pragma unroll
        for (int i = 0; i < 2 * k_bt; ++i) {
            const int t = chunk + (i >> 1) * 8 + 2 * gth + (i & 1);
            if (t >= g.cnt) continue;
            uint16_t* dst = act + static_cast<std::size_t>(g.start + t) * k_rtr_inter + row0;
            const float (&d)[4] = acc[i >> 1];
            dst[0] = f32_to_bf16_bits(squared_relu_tanh_act(d[i & 1] * sc0, act_clamp));
            dst[8] = f32_to_bf16_bits(squared_relu_tanh_act(d[2 + (i & 1)] * sc1, act_clamp));
        }
    }
    pdl_trigger();
}

template <bool k_prefill, int k_bt, bool k_pair>
__global__ void __launch_bounds__(32 * RtrGrid<k_pair, k_bt>::k_down_warps, k_pair ? 1 : (k_bt > 1 ? 3 : 8))
moe_down_rtr_kernel(RtrTileWork work, const uint16_t* __restrict__ act_rot,
                    const uint8_t* __restrict__ base, const RtrExpertRef* __restrict__ refs,
                    const RtrAux* __restrict__ aux, const float* __restrict__ wts,
                    float* __restrict__ part_f32, uint16_t* __restrict__ out_bf16) {
    using Table = std::conditional_t<k_pair, RtrTablePair, RtrTableSingle>;
    extern __shared__ __align__(16) uint32_t s_tab[];
    constexpr int k_chunk = 8 * k_bt;
    constexpr int k_warps = RtrGrid<k_pair, k_bt>::k_down_warps;
    auto* s_acc = reinterpret_cast<float (*)[k_chunk][k_rtr_strip_rows]>(s_tab + Table::k_words);

    const int u = static_cast<int>(blockIdx.x) / RtrGrid<k_pair, k_bt>::k_down_groups;
    const int strip = (static_cast<int>(blockIdx.x) % RtrGrid<k_pair, k_bt>::k_down_groups) *
                          RtrGrid<k_pair, k_bt>::k_down_strips +
                      (static_cast<int>(threadIdx.x) >> 5) / k_rtr_down_split;
    pdl_wait();
    const RtrGroup g = load_group<k_prefill>(work, u);
    if (g.cnt <= 0) {
        pdl_trigger();
        return;
    }
    const RtrExpertRef ref = refs[g.expert];
    const int bits4 = static_cast<int>(ref.bits4);
    const uint8_t* mat = base + static_cast<std::size_t>(ref.down_128) * k_rtr_align;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int part = wid % k_rtr_down_split;
    const int first = wid - part;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const auto* w_strip =
        reinterpret_cast<const uint32_t*>(mat) +
        static_cast<std::size_t>(strip) * k_rtr_strip_rows * rtr_row_words(bits4, k_rtr_inter);
    const auto* scales = reinterpret_cast<const uint16_t*>(
                             mat + rtr_codes_bytes(bits4, k_rtr_hidden, k_rtr_inter)) +
                         strip * k_rtr_strip_rows;
    constexpr int k_warp_blks = k_rtr_inter / k_rtr_block_cols / k_rtr_down_split;
    load_rtr_table<Table>(s_tab, aux, tid, 32 * k_warps);
    const Table tab{s_tab};
    __syncthreads();

#pragma unroll 1
    for (int chunk = 0; chunk < g.cnt; chunk += k_chunk) {
        const uint16_t* x[k_bt];
#pragma unroll
        for (int bt = 0; bt < k_bt; ++bt) {
            const int t = chunk + bt * 8 + gid;
            x[bt] = t < g.cnt ? act_rot + static_cast<std::size_t>(g.start + t) * k_rtr_inter
                              : nullptr;
        }
        float acc[k_bt][4];
        clear_acc(acc);
        rtr_strip_any(bits4, w_strip, tab, lane, part * k_warp_blks,
                            (part + 1) * k_warp_blks, x, acc);
#pragma unroll
        for (int bt = 0; bt < k_bt; ++bt) {
            const int t0 = bt * 8 + 2 * gth;
            s_acc[wid][t0][gid] = acc[bt][0];
            s_acc[wid][t0 + 1][gid] = acc[bt][1];
            s_acc[wid][t0][gid + 8] = acc[bt][2];
            s_acc[wid][t0 + 1][gid + 8] = acc[bt][3];
        }
        __syncthreads();
        const int row = tid & 15;
#pragma unroll
        for (int i = 0; i < k_bt; ++i) {
            const int ti = part * 2 + (lane >> 4) + i * 8;
            if (chunk + ti >= g.cnt) break;
            const float lo = s_acc[first][ti][row] + s_acc[first + 1][ti][row];
            const float hi = s_acc[first + 2][ti][row] + s_acc[first + 3][ti][row];
            const float v = (lo + hi) * half_bits_to_f32(scales[row]);
            const int pos = g.start + chunk + ti;
            const int col = strip * k_rtr_strip_rows + row;
            if constexpr (k_prefill) {
                out_bf16[static_cast<std::size_t>(work.pair_dst[pos]) * k_rtr_hidden + col] =
                    f32_to_bf16_bits(v);
            } else {
                const int slot = pdl_load_gpu_relaxed_i32(&work.wl->sorted_slot[pos]);
                part_f32[static_cast<std::size_t>(slot) * k_rtr_hidden + col] =
                    pdl_load_gpu_relaxed_f32(wts + slot) * v;
            }
        }
        if (chunk + k_chunk < g.cnt) __syncthreads();
    }
    pdl_trigger();
}

__device__ __forceinline__ float flip_sign(float v, uint32_t word, int bit) {
    return __uint_as_float(__float_as_uint(v) ^ ((word >> bit) << 31));
}

template <int k_n>
__device__ __forceinline__ void fwht(float (&v)[k_n]) {
#pragma unroll
    for (int h = 1; h < k_n; h *= 2) {
#pragma unroll
        for (int i = 0; i < k_n; ++i) {
            if ((i & h) != 0) continue;
            const float a = v[i];
            const float b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
}

constexpr uint32_t paley_neg_mask(int r) {
    constexpr int k_q = k_rtr_paley - 1;
    uint32_t mask = 0;
    for (int c = 0; c < k_rtr_paley; ++c) {
        bool neg = false;
        if (r != c && r != 0) {
            if (c == 0) {
                neg = true;
            } else {
                const int d = ((c - r) % k_q + k_q) % k_q;
                bool square = false;
                for (int x = 1; x < k_q; ++x) square = square || (x * x) % k_q == d;
                neg = !square;
            }
        }
        if (neg) mask |= 1u << c;
    }
    return mask;
}

template <int... k_r>
constexpr auto make_paley(std::integer_sequence<int, k_r...>) {
    return std::array<uint32_t, sizeof...(k_r)>{paley_neg_mask(k_r)...};
}
constexpr auto k_paley_host = make_paley(std::make_integer_sequence<int, k_rtr_paley>{});
__constant__ uint32_t c_paley[k_rtr_paley] = {
    k_paley_host[0], k_paley_host[1], k_paley_host[2],  k_paley_host[3],
    k_paley_host[4], k_paley_host[5], k_paley_host[6],  k_paley_host[7],
    k_paley_host[8], k_paley_host[9], k_paley_host[10], k_paley_host[11]};

enum class RtrWorklist { none, narrow, wide };

template <RtrWorklist k_wl>
__global__ void __launch_bounds__(256)
rtr_rotate_hidden_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         int nslots, int top_k, int tokens, const RtrAux* __restrict__ aux,
                         S8tcWorklist* __restrict__ wl, uint16_t* __restrict__ out) {
    __shared__ float s_v[k_rtr_hidden];
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.x);
    pdl_wait();
    if constexpr (k_wl == RtrWorklist::wide) {
        __shared__ int s_e[k_s8tc_max_slots];
        __shared__ int s_rep_cnt[k_s8tc_max_slots];
        __shared__ int s_start[k_s8tc_max_slots];
        if (tok == 0) build_s8tc_worklist_cta256(idx, nslots, top_k, s_e, s_rep_cnt, s_start, wl);
    } else if constexpr (k_wl == RtrWorklist::narrow) {
        __shared__ int s_uexp[k_s8tc_m1_max_slots];
        __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
        __shared__ int s_nuniq;
        if (tok == 0 && (tid >> 5) == 0) {
            build_s8tc_worklist_warp0(idx, nslots, top_k, s_uexp, s_umask, &s_nuniq, wl, nullptr);
        }
    }
    if (tok < tokens) {
        const uint16_t* xr = x + static_cast<std::size_t>(tok) * k_rtr_hidden;
#pragma unroll
        for (int i = 0; i < k_rtr_hidden / 256; ++i) {
            const int j = tid + i * 256;
            s_v[j] = flip_sign(bf16_bits_to_f32(xr[j]), aux->sign_hidden[j >> 5] >> (j & 31), 0);
        }
        __syncthreads();
        constexpr int k_groups = k_rtr_hidden / 8;
#pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (tid < k_groups) {
                const int col = tid % k_rtr_paley;
                const int row = tid / k_rtr_paley;
                const int stride = phase == 0 ? 8 : 1;
                const int first = phase == 0 ? row : row * 8;
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = s_v[(first + j * stride) * k_rtr_paley + col];
                fwht(v);
#pragma unroll
                for (int j = 0; j < 8; ++j) s_v[(first + j * stride) * k_rtr_paley + col] = v[j];
            }
            __syncthreads();
        }
        constexpr float k_scale = 0.036084391824351615f;
        uint16_t* dst = out + static_cast<std::size_t>(tok) * k_rtr_hidden;
#pragma unroll
        for (int i = 0; i < k_rtr_hidden / 256; ++i) {
            const int k = tid + i * 256;
            const int a = k / k_rtr_paley;
            const uint32_t neg = c_paley[k - a * k_rtr_paley];
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < k_rtr_paley; ++j) {
                sum += flip_sign(s_v[a * k_rtr_paley + j], neg >> j, 0);
            }
            dst[k] = f32_to_bf16_bits(sum * k_scale);
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
rtr_rotate_inter_kernel(uint16_t* __restrict__ act, const RtrAux* __restrict__ aux) {
    __shared__ float s_v[k_rtr_inter];
    const int tid = static_cast<int>(threadIdx.x);
    uint16_t* row = act + static_cast<std::size_t>(blockIdx.x) * k_rtr_inter;
    float v[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = tid + j * 256;
        v[j] = flip_sign(bf16_bits_to_f32(row[i]), aux->sign_inter[i >> 5] >> (i & 31), 0);
    }
    fwht(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) s_v[tid + j * 256] = v[j];
    __syncthreads();
    const int mid = (tid >> 4) * 256 + (tid & 15);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = s_v[mid + j * 16];
    fwht(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) s_v[mid + j * 16] = v[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = s_v[tid * 16 + j];
    fwht(v);
    uint4 q[2];
    auto* bits = reinterpret_cast<uint32_t*>(q);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        bits[j] = static_cast<uint32_t>(f32_to_bf16_bits(v[2 * j] * 0.015625f)) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(v[2 * j + 1] * 0.015625f)) << 16);
    }
    auto* dst = reinterpret_cast<uint4*>(row + tid * 16);
    dst[0] = q[0];
    dst[1] = q[1];
    pdl_trigger();
}

struct RtrScratch {
    S8tcWorklist* wl = nullptr;
    uint16_t* x_rot = nullptr;
    uint16_t* act = nullptr;
    float* part_f32 = nullptr;
    std::size_t bytes = 0;
};

RtrScratch bind_rtr_scratch(void* scratch, int m, const Shape& shape) {
    constexpr std::size_t k_al = k_workspace_align_bytes;
    const auto slots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t x_off = math::align_up(k_s8tc_wl_bytes, k_al);
    const std::size_t act_off =
        x_off + math::align_up(static_cast<std::size_t>(m) * k_rtr_hidden * 2u, k_al);
    const std::size_t part_off = act_off + math::align_up(slots * k_rtr_inter * 2u, k_al);
    RtrScratch s{};
    s.bytes = part_off + math::align_up(slots * k_rtr_hidden * 4u, k_al);
    if (scratch != nullptr) {
        auto* base = static_cast<uint8_t*>(scratch);
        s.wl = reinterpret_cast<S8tcWorklist*>(base);
        s.x_rot = reinterpret_cast<uint16_t*>(base + x_off);
        s.act = reinterpret_cast<uint16_t*>(base + act_off);
        s.part_f32 = reinterpret_cast<float*>(base + part_off);
    }
    return s;
}

struct RtrBinding {
    const uint8_t* base;
    const RtrExpertRef* refs;
    const RtrAux* aux;
};

RtrBinding bind_rtr_expert(const Expert& ex) {
    return RtrBinding{static_cast<const uint8_t*>(ex.w13),
                      static_cast<const RtrExpertRef*>(ex.w13_scale),
                      static_cast<const RtrAux*>(ex.w2_scale)};
}

template <bool k_prefill>
void launch_rtr_up(const RtrTileWork& work, int groups, const uint16_t* x_rot, const RtrBinding& b,
                   float act_clamp, uint16_t* act, bool pdl, cudaStream_t stream) {
    constexpr int k_bt = k_prefill ? 4 : 1;
    using Grid = RtrGrid<!k_prefill, k_bt>;
    constexpr auto k_fn = moe_up_rtr_kernel<k_prefill, k_bt, !k_prefill>;
    set_dynamic_smem_once(k_fn, Grid::k_up_smem);
    CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(groups * Grid::k_up_groups)),
                          dim3(32 * Grid::k_up_warps), Grid::k_up_smem, stream, pdl, work, x_rot,
                          b.base, b.refs, b.aux, act_clamp, act));
}

template <bool k_prefill>
void launch_rtr_down(const RtrTileWork& work, int groups, const uint16_t* act_rot,
                     const RtrBinding& b, const float* wts, float* part_f32, uint16_t* out_bf16,
                     bool pdl, cudaStream_t stream) {
    constexpr int k_bt = k_prefill ? 4 : 1;
    using Grid = RtrGrid<!k_prefill, k_bt>;
    constexpr auto k_fn = moe_down_rtr_kernel<k_prefill, k_bt, !k_prefill>;
    set_dynamic_smem_once(k_fn, Grid::k_down_smem);
    CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(groups * Grid::k_down_groups)),
                          dim3(32 * Grid::k_down_warps), Grid::k_down_smem, stream, pdl, work,
                          act_rot, b.base, b.refs, b.aux, wts, part_f32, out_bf16));
}

void launch_rtr_rotate_inter(uint16_t* act, int rows, const RtrAux* aux, bool pdl,
                             cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(rtr_rotate_inter_kernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
                          stream, pdl, act, aux));
}

}  // namespace

bool rtr_supported(const Expert& ex, const Shape& shape) noexcept {
    return ex.w13_format == ExpertFormat::rtr && ex.w2_format == ExpertFormat::rtr &&
           ex.w13 != nullptr && ex.w13_scale != nullptr && ex.w2_scale != nullptr &&
           supports_rtr_shape(ex.gate_up, shape);
}

std::size_t rtr_decode_scratch_bytes(int m, const Shape& shape) noexcept {
    return bind_rtr_scratch(nullptr, m, shape).bytes;
}

const float* rtr_up_down_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                               const Expert& expert, void* ws, std::size_t ws_bytes,
                               const LaunchPolicy& policy, cudaStream_t stream,
                               const Shape& shape) {
    ENGRAM_CHECK(rtr_supported(expert, shape) && m >= 1 && m <= k_s8tc_max_decode_m,
                 "moe::rtr: unsupported decode");
    const RtrScratch s = bind_rtr_scratch(ws, m, shape);
    ENGRAM_CHECK(ws != nullptr && ws_bytes >= s.bytes, "moe::rtr: insufficient scratch");
    const RtrBinding b = bind_rtr_expert(expert);
    const int nslots = m * shape.top_k;
    const int groups = std::min(nslots, shape.experts);
    dispatch_bool(nslots > k_s8tc_m1_max_slots, [&](auto wide_c) {
        constexpr RtrWorklist k_wl = std::decay_t<decltype(wide_c)>::value ? RtrWorklist::wide
                                                                          : RtrWorklist::narrow;
        CUDA_CHECK(pdl_launch(rtr_rotate_hidden_kernel<k_wl>, dim3(static_cast<unsigned>(m)),
                              dim3(256), 0, stream, policy.pdl, x_bf16, idx, nslots, shape.top_k, m,
                              b.aux, s.wl, s.x_rot));
    });
    const RtrTileWork work{s.wl, nullptr, nullptr, nullptr, nullptr};
    launch_rtr_up<false>(work, groups, s.x_rot, b, shape.act_clamp, s.act, policy.pdl, stream);
    launch_rtr_rotate_inter(s.act, nslots, b.aux, policy.pdl, stream);
    launch_rtr_down<false>(work, groups, s.act, b, wts, s.part_f32, nullptr, policy.pdl, stream);
    return s.part_f32;
}

void rtr_prefill(const uint16_t* x_bf16, int tokens, const Expert& expert, const RouteWork& work,
                 uint16_t* x_rot, uint16_t* act_bf16, uint16_t* down_bf16, cudaStream_t stream) {
    ENGRAM_CHECK(rtr_supported(expert, work.shape), "moe::rtr: unsupported prefill");
    if (tokens == 0) return;
    const RtrBinding b = bind_rtr_expert(expert);
    CUDA_CHECK(pdl_launch(rtr_rotate_hidden_kernel<RtrWorklist::none>,
                          dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream, false, x_bf16,
                          nullptr, 0, 0, tokens, b.aux, nullptr, x_rot));
    const RtrTileWork tw{nullptr, work.tiles, work.tiles_n, work.pair_token, work.pair_dst};
    const int groups = tiles_capacity(tokens, work.shape);
    launch_rtr_up<true>(tw, groups, x_rot, b, work.shape.act_clamp, act_bf16, false, stream);
    launch_rtr_rotate_inter(act_bf16, tokens * work.shape.top_k, b.aux, false, stream);
    launch_rtr_down<true>(tw, groups, act_bf16, b, nullptr, nullptr, down_bf16, false, stream);
}

}  // namespace engram::kernels::moe
