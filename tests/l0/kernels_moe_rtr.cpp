#include "l0_common.h"
#include "test_gpu_utils.h"

#include "kernels/common/rtr_layout.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "engram/weights.h"
#include "weights/repack_rtr.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace engram;
using namespace engram::test::l0;
namespace kmoe = engram::kernels::moe;

constexpr int k_hidden = kernels::k_rtr_hidden;
constexpr int k_inter = kernels::k_rtr_inter;
constexpr int k_experts = 12;
constexpr int k_top_k = 4;

std::vector<double> lamq_signs(int n) {
    std::mt19937 gen(0);
    std::vector<double> out(static_cast<std::size_t>(n));
    for (double& s : out) {
        const uint64_t hi = gen();
        const uint64_t lo = gen();
        const double u = static_cast<double>(((hi << 32) | lo) & ((uint64_t{1} << 53) - 1)) * 0x1p-53;
        s = u < 0.5 ? -1.0 : 1.0;
    }
    return out;
}

double paley12(int r, int c) {
    if (r == c) return 1.0;
    if (r == 0) return 1.0;
    if (c == 0) return -1.0;
    const int d = ((c - r) % 11 + 11) % 11;
    for (int x = 1; x < 11; ++x) {
        if ((x * x) % 11 == d) return 1.0;
    }
    return -1.0;
}

void hadamard_columns(std::vector<double>& v, int groups, int cols) {
    for (int h = 1; h < groups; h *= 2) {
        for (int g = 0; g < groups; ++g) {
            if ((g & h) != 0) continue;
            for (int c = 0; c < cols; ++c) {
                double& a = v[static_cast<std::size_t>(g) * cols + c];
                double& b = v[static_cast<std::size_t>(g + h) * cols + c];
                const double sum = a + b;
                b = a - b;
                a = sum;
            }
        }
    }
}

std::vector<double> unrotate_row(std::vector<double> v, const std::vector<double>& signs) {
    const int n = static_cast<int>(v.size());
    if (n == k_inter) {
        hadamard_columns(v, n, 1);
    } else {
        hadamard_columns(v, n / 12, 12);
        std::vector<double> out(v.size(), 0.0);
        for (int g = 0; g < n / 12; ++g) {
            for (int c = 0; c < 12; ++c) {
                for (int b = 0; b < 12; ++b) out[g * 12 + c] += paley12(b, c) * v[g * 12 + b];
            }
        }
        v = std::move(out);
    }
    for (int i = 0; i < n; ++i) v[i] *= signs[i] / std::sqrt(static_cast<double>(n));
    return v;
}

void decode_lamq_matrix(const uint8_t* src, int rows, int cols, int bits4,
                        const std::vector<double>& table, uint16_t* out_bf16) {
    const std::vector<double> signs = lamq_signs(cols);
    const int periods[4][4] = {{1, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 3}, {2, 3, 2, 3}};
    const int words = cols * bits4 / 128;
    const auto* scales = reinterpret_cast<const uint16_t*>(src + sz(rows, words) * 4);
    auto work = [&](int first, int step) {
        for (int r = first; r < rows; r += step) {
            std::vector<uint32_t> w(static_cast<std::size_t>(words) + 1, 0u);
            std::memcpy(w.data(), src + sz(r, words) * 4, static_cast<std::size_t>(words) * 4);
            std::vector<double> v(static_cast<std::size_t>(cols));
            int pos = cols * bits4 / 4;
            for (int k = 0; k < cols; ++k) {
                pos -= periods[bits4 - 7][k & 3];
                const uint64_t pair =
                    static_cast<uint64_t>(w[pos >> 5]) | (static_cast<uint64_t>(w[(pos >> 5) + 1]) << 32);
                v[k] = table[(pair >> (pos & 31)) & 0xFFFu] * static_cast<double>(f16_to_f32(scales[r]));
            }
            v = unrotate_row(std::move(v), signs);
            for (int k = 0; k < cols; ++k) {
                out_bf16[sz(r, cols) + k] = f32_to_bf16(static_cast<float>(v[k]));
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < 16; ++t) pool.emplace_back(work, t, 16);
    for (std::thread& t : pool) t.join();
}

template <class T>
double rel_err(const std::vector<T>& got, const std::vector<T>& ref) {
    auto f = [](T v) {
        if constexpr (std::is_same_v<T, uint16_t>) return static_cast<double>(bf16_to_f32(v));
        else return static_cast<double>(v);
    };
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = f(got[i]) - f(ref[i]);
        num += d * d;
        den += f(ref[i]) * f(ref[i]);
    }
    return std::sqrt(num / den);
}

void run(const GpuContext& ctx) {
    Rng rng(0x127u);
    std::vector<uint16_t> table_f16(kernels::k_rtr_table_size);
    std::vector<double> table(table_f16.size());
    for (std::size_t i = 0; i < table.size(); ++i) {
        table_f16[i] = f32_to_f16(static_cast<float>(rng.normal()));
        table[i] = static_cast<double>(f16_to_f32(table_f16[i]));
    }
    std::vector<kernels::RtrAux> aux(1);
    weights::build_rtr_aux(table_f16.data(), aux[0]);

    std::vector<uint8_t> packed;
    std::vector<kernels::RtrExpertRef> refs;
    std::vector<uint16_t> w1(sz(k_experts, k_inter, k_hidden));
    std::vector<uint16_t> w2(sz(k_experts, k_hidden, k_inter));
    std::mt19937_64 bits(0x5a5au);
    for (int e = 0; e < k_experts; ++e) {
        const int bits4 = 7 + (e & 3);
        const std::size_t up = kernels::rtr_matrix_bytes(bits4, k_inter, k_hidden);
        std::vector<uint8_t> raw(kernels::rtr_expert_bytes(bits4, k_hidden, k_inter));
        for (std::size_t i = 0; i + 8 <= raw.size(); i += 8) {
            const uint64_t v = bits();
            std::memcpy(raw.data() + i, &v, 8);
        }
        auto fill_scales = [&](std::size_t off, int rows) {
            for (int r = 0; r < rows; ++r) {
                const uint16_t s = f32_to_f16(0.01f + 0.01f * static_cast<float>(r % 7) / 7.0f);
                std::memcpy(raw.data() + off + sz(r) * 2, &s, 2);
            }
        };
        fill_scales(kernels::rtr_codes_bytes(bits4, k_inter, k_hidden), k_inter);
        fill_scales(up + kernels::rtr_codes_bytes(bits4, k_hidden, k_inter), k_hidden);
        decode_lamq_matrix(raw.data(), k_inter, k_hidden, bits4, table,
                           w1.data() + sz(e, k_inter, k_hidden));
        decode_lamq_matrix(raw.data() + up, k_hidden, k_inter, bits4, table,
                           w2.data() + sz(e, k_hidden, k_inter));
        const std::size_t off = packed.size();
        packed.resize(off + raw.size());
        weights::repack_rtr_expert(reinterpret_cast<const std::byte*>(raw.data()),
                                   reinterpret_cast<std::byte*>(packed.data() + off), k_hidden,
                                   k_inter, bits4);
        refs.push_back({static_cast<uint32_t>(off / kernels::k_rtr_align),
                        static_cast<uint32_t>((off + up) / kernels::k_rtr_align),
                        static_cast<uint32_t>(bits4), 0u});
    }

    DeviceArray<uint8_t> d_packed(packed);
    DeviceArray<kernels::RtrExpertRef> d_refs(refs);
    DeviceArray<kernels::RtrAux> d_aux(aux);
    DeviceArray<uint16_t> d_w1(w1);
    DeviceArray<uint16_t> d_w2(w2);

    nn::MoE ref_moe{};
    ref_moe.shape.hidden = k_hidden;
    ref_moe.shape.inter = k_inter;
    ref_moe.shape.experts = k_experts;
    ref_moe.shape.top_k = k_top_k;
    ref_moe.shape.act = kmoe::MoeAct::squared_relu_tanh;
    ref_moe.shape.act_clamp = 16.0f;
    ref_moe.facts = &ctx.facts;
    ref_moe.paths = &ctx.paths;
    ref_moe.experts.w13 = d_w1.get();
    ref_moe.experts.w2 = d_w2.get();
    ref_moe.experts.w13_format = weights::ExpertFormat::bf16;
    ref_moe.experts.w2_format = weights::ExpertFormat::bf16;
    ref_moe.experts.gate_up = weights::GateUpLayout::nongated;
    nn::MoE rtr_moe = ref_moe;
    rtr_moe.experts.w13 = d_packed.get();
    rtr_moe.experts.w2 = d_packed.get();
    rtr_moe.experts.w13_scale = d_refs.get();
    rtr_moe.experts.w2_scale = d_aux.get();
    rtr_moe.experts.w13_format = weights::ExpertFormat::rtr;
    rtr_moe.experts.w2_format = weights::ExpertFormat::rtr;
    ENGRAM_TEST_CHECK(kmoe::rtr_supported(rtr_moe.experts, rtr_moe.shape));

    for (const int m : {1, 4, 8, 13, 40}) {
        std::vector<uint16_t> x(sz(m, k_hidden));
        for (uint16_t& v : x) v = f32_to_bf16(static_cast<float>(0.2 * rng.normal()));
        std::vector<int32_t> idx(sz(m, k_top_k));
        std::vector<float> wts(sz(m, k_top_k));
        std::vector<float> logits(sz(m, k_experts));
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < k_top_k; ++k) {
                idx[sz(t, k_top_k) + k] = (t * 5 + k * 3) % k_experts;
                wts[sz(t, k_top_k) + k] = 0.1f + 0.1f * static_cast<float>(k);
            }
        }
        for (float& v : logits) v = static_cast<float>(rng.normal());
        DeviceArray<uint16_t> d_x(x);
        DeviceArray<int32_t> d_idx(idx);
        DeviceArray<float> d_wts(wts);
        DeviceArray<float> d_logits(logits);
        const nn::Tensor<const __nv_bfloat16> x_view{
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, k_hidden};
        const auto ws_req = ref_moe.workspace_bytes(m, m);
        DeviceArray<uint8_t> d_moe_ws(std::max<std::size_t>(ws_req.scratch_bytes, 4096u));
        DeviceArray<uint32_t> d_ctr(std::max<std::size_t>(ws_req.counter_bytes / 4u, 64u));
        const kmoe::Workspace ws{d_moe_ws.get(), d_moe_ws.bytes(), d_ctr.get(), d_ctr.bytes()};

        auto decode = [&](const nn::MoE& moe) {
            DeviceArray<float> out(sz(m, k_hidden));
            out.poison_nan(ctx.stream.get());
            nn::Ctx meas = nn::Ctx::measure();
            moe.decode_chunked(meas, x_view, d_idx.get(), d_wts.get(), out.get(), ws);
            DeviceArray<uint8_t> tmp(std::max<std::size_t>(meas.peak_bytes, 256));
            tmp.poison(0xA5, ctx.stream.get());
            nn::Ctx c = nn::Ctx::over(tmp.get(), tmp.bytes(), ctx.stream.get());
            moe.decode_chunked(c, x_view, d_idx.get(), d_wts.get(), out.get(), ws);
            ctx.sync();
            return out.download();
        };
        auto prefill = [&](const nn::MoE& moe) {
            DeviceArray<uint16_t> out(sz(m, k_hidden));
            const nn::Tensor<__nv_bfloat16> view{reinterpret_cast<__nv_bfloat16*>(out.get()), m,
                                                 k_hidden};
            nn::Ctx meas = nn::Ctx::measure();
            moe.prefill(meas, x_view, d_logits.get(), view, ws, nullptr);
            DeviceArray<uint8_t> tmp(std::max<std::size_t>(meas.peak_bytes, 256));
            tmp.poison(0xA5, ctx.stream.get());
            nn::Ctx c = nn::Ctx::over(tmp.get(), tmp.bytes(), ctx.stream.get());
            moe.prefill(c, x_view, d_logits.get(), view, ws, nullptr);
            ctx.sync();
            return out.download();
        };
        ENGRAM_TEST_CHECK(rel_err(decode(rtr_moe), decode(ref_moe)) < 1.0e-2);
        ENGRAM_TEST_CHECK(rel_err(prefill(rtr_moe), prefill(ref_moe)) < 1.0e-2);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return engram::test::k_skip_code;
    return engram::test::run("kernels_moe_rtr", [] {
        GpuContext ctx;
        run(ctx);
    });
}
