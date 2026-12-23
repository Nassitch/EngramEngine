#pragma once

#include "kernels/common/expert_types.h"
#include "kernels/common/rtr_layout.h"
#include "engram/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace engram::models::nemochonk {

struct RtrExpertRecord {
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    int bits4 = 0;
};

struct RtrLayer {
    std::filesystem::path file;
    std::vector<RtrExpertRecord> experts;
    std::size_t bytes = 0;
};

std::vector<RtrLayer> read_rtr_manifest(const std::filesystem::path& dir, int moe_layers,
                                        int experts, int hidden, int inter);

void read_rtr_table(const std::filesystem::path& dir, std::vector<uint16_t>& table_f16);

kernels::Expert load_rtr_layer(const RtrLayer& layer, int hidden, int inter,
                               const kernels::RtrAux* aux_dev,
                               const std::function<void*(std::size_t)>& alloc_dev, Stream stream);

}  // namespace engram::models::nemochonk
