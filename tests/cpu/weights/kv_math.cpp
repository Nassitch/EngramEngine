#include "models/common/footprint.h"
#include "engram/gpu.h"
#include "engram/kv.h"
#include "engram/memory_plan.h"
#include "test_support.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {

using namespace engram;

void test_specs_and_alignment() {
    static_assert(std::is_trivially_copyable_v<kv::Spec>);
    static_assert(std::is_trivially_copyable_v<kv::CacheView>);
    static_assert(kv::k_format_names.size() == 12);

    for (const auto& [name, fmt] : kv::k_format_names) {
        const kv::Spec s = kv::spec(fmt);
        ENGRAM_TEST_CHECK(s.format == fmt);
        ENGRAM_TEST_CHECK(s.block_tokens > 0);
        ENGRAM_TEST_CHECK(s.k_block_bytes > 0);
        ENGRAM_TEST_CHECK(s.v_block_bytes > 0);
        ENGRAM_TEST_CHECK(s.k_block_bytes % 16 == 0);
        ENGRAM_TEST_CHECK(s.v_block_bytes % 16 == 0);
        ENGRAM_TEST_CHECK(s.aux_block_bytes % 16 == 0);
        ENGRAM_TEST_CHECK(!s.is_hw_fp8_required);
        ENGRAM_TEST_CHECK(kv::is_low_bit(fmt) == s.is_low_bit);
        ENGRAM_TEST_CHECK(kv::name_of(fmt) == name);
        ENGRAM_TEST_CHECK(kv::parse(name) == fmt);
    }

    ENGRAM_TEST_CHECK(!kv::parse("tq2").has_value());
    ENGRAM_TEST_CHECK(!kv::parse("").has_value());
    ENGRAM_TEST_CHECK(kv::name_of(static_cast<kv::Format>(255)) == "unknown");

    ENGRAM_TEST_CHECK(!kv::spec(kv::Format::bf16).is_low_bit);
    ENGRAM_TEST_CHECK(!kv::spec(kv::Format::bf16).has_rotation);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::bf16).block_tokens == 1);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::bf16).k_block_bytes == 256);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::bf16).v_block_bytes == 256);

    ENGRAM_TEST_CHECK(!kv::spec(kv::Format::fp8).is_low_bit);
    ENGRAM_TEST_CHECK(!kv::spec(kv::Format::fp8).has_rotation);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::fp8).block_tokens == 1);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::fp8).k_block_bytes == 128);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::fp8).v_block_bytes == 128);

    for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                           kv::Format::tq4, kv::Format::tq3}) {
        ENGRAM_TEST_CHECK(kv::spec(fmt).is_low_bit);
        ENGRAM_TEST_CHECK(kv::spec(fmt).has_rotation);
        ENGRAM_TEST_CHECK(kv::spec(fmt).block_tokens == 16);
    }
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::int8).k_block_bytes == 2080);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::int8).v_block_bytes == 2080);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::k8v4).k_block_bytes == 2080);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::k8v4).v_block_bytes == 1024);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::int4).k_block_bytes == 1056);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::int4).v_block_bytes == 1024);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::fp4).k_block_bytes == 1152);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::fp4).v_block_bytes == 1152);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::tq4).k_block_bytes == 1056);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::tq4).v_block_bytes == 1024);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::tq3).k_block_bytes == 800);
    ENGRAM_TEST_CHECK(kv::spec(kv::Format::tq3).v_block_bytes == 768);
}

void test_block_boundaries() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        ENGRAM_TEST_CHECK(kv::blocks(fmt, -16) == 0);
        ENGRAM_TEST_CHECK(kv::blocks(fmt, -1) == 0);
        ENGRAM_TEST_CHECK(kv::blocks(fmt, 0) == 0);
        ENGRAM_TEST_CHECK(kv::total_bytes(fmt, 0) == 0);
        ENGRAM_TEST_CHECK(kv::total_bytes(fmt, -1) == 0);
    }

    for (int n : {1, 2, 15, 16, 17, 31, 32, 33, 1024}) {
        ENGRAM_TEST_CHECK(kv::blocks(kv::Format::bf16, n) == static_cast<std::size_t>(n));
        ENGRAM_TEST_CHECK(kv::blocks(kv::Format::fp8, n) == static_cast<std::size_t>(n));
        const std::size_t want_lb = static_cast<std::size_t>((n + 15) / 16);
        for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                               kv::Format::tq4, kv::Format::tq3}) {
            ENGRAM_TEST_CHECK(kv::blocks(fmt, n) == want_lb);
            ENGRAM_TEST_CHECK(kv::k_bytes(fmt, n) % 16 == 0);
            ENGRAM_TEST_CHECK(kv::v_bytes(fmt, n) % 16 == 0);
            ENGRAM_TEST_CHECK(kv::aux_bytes(fmt, n) == 0);
            ENGRAM_TEST_CHECK(kv::visit_bytes(fmt, n) == kv::k_bytes(fmt, n) + kv::v_bytes(fmt, n) + kv::aux_bytes(fmt, n));
            ENGRAM_TEST_CHECK(kv::total_bytes(fmt, n) == static_cast<std::size_t>(ModelConfig::inkling2_mini().full_visits) * kv::visit_bytes(fmt, n));
        }
    }

    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 1) == kv::total_bytes(kv::Format::k8v4, 16));
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 17) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 32) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 33) == 3 * kv::total_bytes(kv::Format::k8v4, 16));
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::tq4, 16) == kv::total_bytes(kv::Format::int4, 16));
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::tq3, 16) == 16ULL * 6272ULL);
}

void test_512k_and_1m_context_sizing() {
    constexpr int k_ctx_512k = 512000;
    constexpr int k_ctx_1m = 1000000;
    constexpr std::size_t k_u32_max = std::numeric_limits<uint32_t>::max();

    const std::size_t bf16_total = kv::total_bytes(kv::Format::bf16, k_ctx_512k);
    const std::size_t fp8_total = kv::total_bytes(kv::Format::fp8, k_ctx_512k);
    const std::size_t int8_total = kv::total_bytes(kv::Format::int8, k_ctx_512k);
    const std::size_t k8v4_total = kv::total_bytes(kv::Format::k8v4, k_ctx_512k);
    const std::size_t fp4_total = kv::total_bytes(kv::Format::fp4, k_ctx_512k);
    const std::size_t int4_total = kv::total_bytes(kv::Format::int4, k_ctx_512k);
    const std::size_t tq4_total = kv::total_bytes(kv::Format::tq4, k_ctx_512k);
    const std::size_t tq3_total = kv::total_bytes(kv::Format::tq3, k_ctx_512k);
    const std::size_t tq3_1m = kv::total_bytes(kv::Format::tq3, k_ctx_1m);

    ENGRAM_TEST_CHECK(bf16_total == 8ULL * 512000ULL * 8ULL * 512ULL);
    ENGRAM_TEST_CHECK(fp8_total == 8ULL * 512000ULL * 8ULL * 256ULL);
    ENGRAM_TEST_CHECK(int8_total == 8ULL * 32000ULL * 8ULL * 4160ULL);
    ENGRAM_TEST_CHECK(k8v4_total == 8ULL * 32000ULL * 8ULL * 3104ULL);
    ENGRAM_TEST_CHECK(fp4_total == 8ULL * 32000ULL * 8ULL * 2304ULL);
    ENGRAM_TEST_CHECK(int4_total == 8ULL * 32000ULL * 8ULL * 2080ULL);
    ENGRAM_TEST_CHECK(tq4_total == int4_total);
    ENGRAM_TEST_CHECK(tq3_total == 8ULL * 32000ULL * 8ULL * 1568ULL);
    ENGRAM_TEST_CHECK(tq3_total == 3211264000ULL);
    ENGRAM_TEST_CHECK(tq3_1m == 6272000000ULL);

    ENGRAM_TEST_CHECK(bf16_total > k_u32_max);
    ENGRAM_TEST_CHECK(fp8_total > k_u32_max);
    ENGRAM_TEST_CHECK(int8_total > k_u32_max);
    ENGRAM_TEST_CHECK(k8v4_total > k_u32_max);
    ENGRAM_TEST_CHECK(fp4_total > k_u32_max);
    ENGRAM_TEST_CHECK(int4_total == 4259840000ULL);
    ENGRAM_TEST_CHECK(bf16_total > int8_total && int8_total > fp8_total);
    ENGRAM_TEST_CHECK(fp8_total > k8v4_total && k8v4_total > fp4_total && fp4_total > int4_total);
    ENGRAM_TEST_CHECK(tq4_total > tq3_total);

    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::fp8, 262144) == 8ULL * 262144ULL * 8ULL * 256ULL);
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::int8, 65536) == 8ULL * 4096ULL * 8ULL * 4160ULL);

    kv::CacheView view{};
    ENGRAM_TEST_CHECK(view.capacity_tokens == 0);
    ENGRAM_TEST_CHECK(view.format == kv::Format::int8);
    for (int i = 0; i < ModelConfig::inkling2_mini().full_visits; ++i) {
        ENGRAM_TEST_CHECK(view.k[i] == nullptr);
        ENGRAM_TEST_CHECK(view.v[i] == nullptr);
        ENGRAM_TEST_CHECK(view.aux[i] == nullptr);
    }
}

void test_multi_model_config_sizing() {
    ModelConfig llama8b{};
    llama8b.num_layers = 32;
    llama8b.q_heads = 32;
    llama8b.kv_heads = 8;
    llama8b.head_dim = 128;
    ENGRAM_TEST_EQ(kv::visit_bytes(kv::Format::bf16, 1, llama8b), std::size_t{8 * 512});
    ENGRAM_TEST_EQ(kv::total_bytes(kv::Format::bf16, 1, llama8b), std::size_t{32 * 8 * 512});

    ModelConfig small_hd64{};
    small_hd64.num_layers = 12;
    small_hd64.kv_heads = 4;
    small_hd64.head_dim = 64;
    ENGRAM_TEST_EQ(kv::spec(kv::Format::bf16, 64).k_block_bytes, std::size_t{128});
    ENGRAM_TEST_EQ(kv::total_bytes(kv::Format::bf16, 10, small_hd64), std::size_t{12 * 10 * 4 * 256});
}

void test_sealkv_specs_and_geometry() {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec s = kv::spec(fmt);
        ENGRAM_TEST_CHECK(kv::is_sealed(fmt));
        ENGRAM_TEST_CHECK(kv::is_low_bit(fmt));
        ENGRAM_TEST_EQ(s.block_tokens, 16);
        ENGRAM_TEST_EQ(s.aux_block_bytes, std::size_t{144});
        ENGRAM_TEST_EQ(kv::fixed_bytes(fmt), std::size_t{12} << 20);
    }
    ENGRAM_TEST_CHECK(!kv::is_sealed(kv::Format::tq4));
    ENGRAM_TEST_EQ(kv::fixed_bytes(kv::Format::tq4), std::size_t{0});

    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal4).k_block_bytes, std::size_t{1056});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal4).v_block_bytes, std::size_t{1056});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal42).k_block_bytes, std::size_t{1056});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal42).v_block_bytes, std::size_t{544});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal3).k_block_bytes, std::size_t{800});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal3).v_block_bytes, std::size_t{800});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal2).k_block_bytes, std::size_t{544});
    ENGRAM_TEST_EQ(kv::spec(kv::Format::seal2).v_block_bytes, std::size_t{544});

    const std::size_t free_bytes = std::size_t{6500} << 20;
    const std::size_t margin_bytes = std::size_t{320} << 20;
    const gpu::KvFormatFootprint seal2_fp{
        .page_tokens = 16,
        .bytes_per_page = kv::total_bytes(kv::Format::seal2, 16),
        .fixed_bytes = kv::fixed_bytes(kv::Format::seal2),
    };
    const int fitted = gpu::largest_context(free_bytes - margin_bytes, seal2_fp, 1500000);
    ENGRAM_TEST_CHECK(fitted >= 1200000);
    ENGRAM_TEST_CHECK(kv::total_bytes(kv::Format::seal2, fitted) + kv::fixed_bytes(kv::Format::seal2) <=
                      free_bytes - margin_bytes);
}

void test_mla_compressed_latent_kv_sizing() {
    static_assert(std::is_trivially_copyable_v<kv::MlaSpec>);

    ModelConfig mla{};
    mla.num_layers = 61;
    mla.full_visits = 61;
    mla.q_heads = 128;
    mla.kv_heads = 1;
    mla.head_dim = 128;
    mla.indexer_head_dim = 128;
    mla.kv_lora_rank = 512;
    mla.qk_rope_head_dim = 64;
    mla.mla_page_tokens = 64;

    ENGRAM_TEST_CHECK(mla.is_mla());
    ENGRAM_TEST_EQ(mla.effective_mla_page_tokens(), 64);

    const kv::MlaSpec fp8 = kv::mla_spec(kv::Format::fp8, mla);
    ENGRAM_TEST_EQ(fp8.page_tokens, 64);
    ENGRAM_TEST_EQ(fp8.latent_pos_bytes, std::size_t{580});
    ENGRAM_TEST_EQ(fp8.compressed_pos_bytes, std::size_t{272});
    ENGRAM_TEST_EQ(fp8.indexer_pos_bytes, std::size_t{68});
    ENGRAM_TEST_EQ(fp8.pos_bytes(), std::size_t{920});
    ENGRAM_TEST_EQ(fp8.page_bytes(), std::size_t{920 * 64});
    ENGRAM_TEST_EQ(fp8.page_bytes() % 256, std::size_t{0});

    const std::size_t one_layer_1m = kv::visit_bytes(kv::Format::fp8, 1048576, mla);
    ENGRAM_TEST_EQ(one_layer_1m, std::size_t{920} * std::size_t{1048576});
    ENGRAM_TEST_EQ(kv::total_bytes(kv::Format::fp8, 64, mla),
                   std::size_t{61} * std::size_t{920 * 64});
    ENGRAM_TEST_EQ(kv::visit_bytes(kv::Format::fp8, 1, mla), fp8.page_bytes());
    ENGRAM_TEST_EQ(kv::visit_bytes(kv::Format::fp8, 65, mla), fp8.page_bytes() * 2u);

    const kv::MlaSpec bf16 = kv::mla_spec(kv::Format::bf16, mla);
    const kv::MlaSpec fp4 = kv::mla_spec(kv::Format::fp4, mla);
    ENGRAM_TEST_CHECK(bf16.pos_bytes() > fp8.pos_bytes());
    ENGRAM_TEST_CHECK(fp8.pos_bytes() > fp4.pos_bytes());

    gpu::ModelFootprint fp{};
    models::fill_mla_kv_footprints(mla, fp, kv::Format::fp8, true);
    const auto& fp8_slot = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    ENGRAM_TEST_EQ(fp8_slot.page_tokens, 64);
    ENGRAM_TEST_EQ(fp8_slot.bytes_per_page, std::size_t{61} * std::size_t{920 * 64});
    ENGRAM_TEST_EQ(fp8_slot.fixed_bytes, std::size_t{0});

    const std::size_t vram_56g = std::size_t{56} << 30;
    const int max_ctx = gpu::largest_context(vram_56g, fp8_slot, 2000000);
    ENGRAM_TEST_CHECK(max_ctx >= 1048576);
}

void test_sealkv_boundary_invariants() {

    constexpr int k_sink = kv::k_seal_sink_tokens;
    constexpr int k_ring = kv::k_seal_ring_tokens;
    constexpr int k_dist = kv::k_seal_distance_tokens;
    constexpr int k_blk = kv::k_seal_block_tokens;

    for (int p0 = 0; p0 < 4096; ++p0) {
        const int m_cut = kv::seal_boundary(p0);
        if (m_cut > k_sink) {
            ENGRAM_TEST_EQ((m_cut - k_sink) % k_blk, 0);
            ENGRAM_TEST_CHECK(m_cut <= p0 - k_dist);
        }
        for (int m = 1; m <= 8; ++m) {
            for (int k = 0; k < m; ++k) {
                const int t = p0 - k_dist + k;
                if (t < k_sink) continue;
                const int blk_start = (t / k_blk) * k_blk;
                const int blk_end = blk_start + k_blk;
                ENGRAM_TEST_CHECK(blk_end <= p0);
                ENGRAM_TEST_CHECK(blk_start >= p0 - k_ring);
            }
            for (int commit = 1; commit <= m; ++commit) {
                const int p_next = p0 + commit;
                const int m_next = kv::seal_boundary(p_next);
                const int oldest_untouched = p0 + m - k_ring;
                if (m_next < p_next) {
                    ENGRAM_TEST_CHECK(std::max(k_sink, m_next) >= oldest_untouched);
                }
            }
        }
    }
}

}  // namespace

int main() {
    return engram::test::run("kv_math", [] {
        test_specs_and_alignment();
        test_block_boundaries();
        test_512k_and_1m_context_sizing();
        test_multi_model_config_sizing();
        test_sealkv_specs_and_geometry();
        test_sealkv_boundary_invariants();
        test_mla_compressed_latent_kv_sizing();
    });
}
