#pragma once

#include "kernels/common/expert_types.h"

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define ENGRAM_RTR_HD __host__ __device__
#else
#define ENGRAM_RTR_HD
#endif

namespace engram::kernels {

inline constexpr int k_rtr_strip_rows = 16;
inline constexpr int k_rtr_block_cols = 128;
inline constexpr int k_rtr_table_size = 4096;
inline constexpr int k_rtr_pair_table_size = 4 * k_rtr_table_size;
inline constexpr int k_rtr_min_bits4 = 7;
inline constexpr int k_rtr_max_bits4 = 10;
inline constexpr int k_rtr_hidden = 768;
inline constexpr int k_rtr_inter = 4096;
inline constexpr std::size_t k_rtr_align = 128;

struct RtrExpertRef {
    uint32_t up_128 = 0;
    uint32_t down_128 = 0;
    uint32_t bits4 = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(RtrExpertRef) == 16);

struct alignas(16) RtrAux {
    uint16_t table_bf16[k_rtr_table_size];
    uint32_t pair_bf16x2[k_rtr_pair_table_size];
    uint32_t sign_hidden[k_rtr_hidden / 32];
    uint32_t sign_inter[k_rtr_inter / 32];
};

ENGRAM_RTR_HD constexpr bool is_rtr_bits4(int bits4) noexcept {
    return bits4 >= k_rtr_min_bits4 && bits4 <= k_rtr_max_bits4;
}

ENGRAM_RTR_HD constexpr int rtr_row_words(int bits4, int cols) noexcept {
    return bits4 * (cols / k_rtr_block_cols);
}

ENGRAM_RTR_HD constexpr std::size_t rtr_codes_bytes(int bits4, int rows, int cols) noexcept {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(rtr_row_words(bits4, cols)) *
           4u;
}

ENGRAM_RTR_HD constexpr std::size_t rtr_matrix_bytes(int bits4, int rows, int cols) noexcept {
    return rtr_codes_bytes(bits4, rows, cols) + static_cast<std::size_t>(rows) * 2u;
}

ENGRAM_RTR_HD constexpr std::size_t rtr_expert_bytes(int bits4, int hidden, int inter) noexcept {
    return rtr_matrix_bytes(bits4, inter, hidden) + rtr_matrix_bytes(bits4, hidden, inter);
}

ENGRAM_RTR_HD constexpr int rtr_symbol_end(int bits4, int i) noexcept {
    const int p = i & 3;
    const int within = bits4 == 7   ? 2 * p + 1
                       : bits4 == 8 ? 2 * p + 2
                       : bits4 == 9 ? 2 * p + 2 + (p == 3 ? 1 : 0)
                                    : 2 * p + 2 + (p + 1) / 2;
    return (i >> 2) * bits4 + within;
}

}  // namespace engram::kernels
