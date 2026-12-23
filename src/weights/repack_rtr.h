#pragma once

#include "kernels/common/rtr_layout.h"

#include <cstddef>

namespace engram::weights {

void repack_rtr_matrix(const std::byte* src, std::byte* dst, int rows, int cols, int bits4);

void repack_rtr_expert(const std::byte* src, std::byte* dst, int hidden, int inter, int bits4);

void build_rtr_aux(const uint16_t* table_f16, kernels::RtrAux& out);

}  // namespace engram::weights
