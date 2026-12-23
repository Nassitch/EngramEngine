#include "weights/repack_rtr.h"

#include "core/check.h"
#include "core/convert.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <span>

namespace engram::weights {
namespace {

void fill_sign_bits(std::span<uint32_t> out) {
    std::mt19937 gen(0);
    for (uint32_t& word : out) {
        word = 0;
        for (int bit = 0; bit < 32; ++bit) {
            const uint64_t hi = gen();
            const uint64_t lo = gen();
            const uint64_t r = ((hi << 32) | lo) & ((uint64_t{1} << 53) - 1);
            if (r < (uint64_t{1} << 52)) word |= 1u << bit;
        }
    }
}

}  // namespace

void repack_rtr_matrix(const std::byte* src, std::byte* dst, int rows, int cols, int bits4) {
    ENGRAM_CHECK(kernels::is_rtr_bits4(bits4) && rows % kernels::k_rtr_strip_rows == 0 &&
                     cols % kernels::k_rtr_block_cols == 0,
                 "weights::repack_rtr_matrix: unsupported shape or rate");
    const int words = kernels::rtr_row_words(bits4, cols);
    const std::size_t codes = kernels::rtr_codes_bytes(bits4, rows, cols);
    for (int r = 0; r < rows; ++r) {
        const int in_strip = r % kernels::k_rtr_strip_rows;
        const std::size_t strip = static_cast<std::size_t>(r - in_strip) * words * 4u;
        const std::size_t lane = static_cast<std::size_t>((in_strip & 7) * 2 + (in_strip >> 3));
        const std::byte* row = src + static_cast<std::size_t>(r) * words * 4u;
        for (int j = 0; j < words; ++j) {
            std::memcpy(dst + strip +
                            (static_cast<std::size_t>(j) * kernels::k_rtr_strip_rows + lane) * 4u,
                        row + static_cast<std::size_t>(words - 1 - j) * 4u, 4u);
        }
    }
    std::memcpy(dst + codes, src + codes, static_cast<std::size_t>(rows) * 2u);
}

void repack_rtr_expert(const std::byte* src, std::byte* dst, int hidden, int inter, int bits4) {
    const std::size_t up = kernels::rtr_matrix_bytes(bits4, inter, hidden);
    repack_rtr_matrix(src, dst, inter, hidden, bits4);
    repack_rtr_matrix(src + up, dst + up, hidden, inter, bits4);
}

void build_rtr_aux(const uint16_t* table_f16, kernels::RtrAux& out) {
    for (int i = 0; i < kernels::k_rtr_table_size; ++i) {
        out.table_bf16[i] = f32_to_bf16(f16_to_f32(table_f16[i]));
    }
    for (int i = 0; i < kernels::k_rtr_pair_table_size; ++i) {
        out.pair_bf16x2[i] =
            static_cast<uint32_t>(out.table_bf16[i >> 2]) |
            (static_cast<uint32_t>(out.table_bf16[i & (kernels::k_rtr_table_size - 1)]) << 16);
    }
    fill_sign_bits(out.sign_hidden);
    fill_sign_bits(out.sign_inter);
}

}  // namespace engram::weights
