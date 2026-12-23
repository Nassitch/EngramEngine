#include "models/nemochonk/rtr_experts.h"

#include "core/check.h"
#include "core/convert.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <string_view>

namespace engram::models::nemochonk {
namespace {

constexpr std::string_view k_rtr_format = "mistral5-nano-lamq-mixed-v1";
constexpr std::size_t k_table_bytes = kernels::k_rtr_table_size * sizeof(uint16_t);

int rate_bits4(const std::string& name) {
    if (name == "rtr1p75") return 7;
    if (name == "rtr2") return 8;
    if (name == "rtr2p25") return 9;
    if (name == "rtr2p5") return 10;
    return 0;
}

template <class T>
T read_le(const std::string& buf, std::size_t off) {
    ENGRAM_CHECK(off + sizeof(T) <= buf.size(), "nemochonk::rtr: truncated codebook archive");
    T v{};
    std::memcpy(&v, buf.data() + off, sizeof(T));
    return v;
}

std::string read_zip_stored(const std::string& zip, std::string_view suffix) {
    constexpr uint32_t k_eocd = 0x06054b50u;
    constexpr uint32_t k_central = 0x02014b50u;
    ENGRAM_CHECK(zip.size() >= 22, "nemochonk::rtr: codebooks.pt is not a zip archive");
    std::size_t end = zip.size() - 22;
    while (read_le<uint32_t>(zip, end) != k_eocd) {
        ENGRAM_CHECK(end > 0, "nemochonk::rtr: codebooks.pt is not a zip archive");
        --end;
    }
    const int entries = read_le<uint16_t>(zip, end + 10);
    std::size_t pos = read_le<uint32_t>(zip, end + 16);
    for (int i = 0; i < entries; ++i) {
        ENGRAM_CHECK(read_le<uint32_t>(zip, pos) == k_central,
                     "nemochonk::rtr: invalid codebook archive");
        const auto method = read_le<uint16_t>(zip, pos + 10);
        const std::size_t bytes = read_le<uint32_t>(zip, pos + 24);
        const std::size_t name_len = read_le<uint16_t>(zip, pos + 28);
        const std::size_t extra_len = read_le<uint16_t>(zip, pos + 30);
        const std::size_t comment_len = read_le<uint16_t>(zip, pos + 32);
        const std::size_t local = read_le<uint32_t>(zip, pos + 42);
        ENGRAM_CHECK(pos + 46 + name_len <= zip.size(), "nemochonk::rtr: invalid codebook archive");
        const std::string_view name(zip.data() + pos + 46, name_len);
        if (name.ends_with(suffix)) {
            ENGRAM_CHECK(method == 0, "nemochonk::rtr: compressed codebook archive");
            const std::size_t data = local + 30 + read_le<uint16_t>(zip, local + 26) +
                                     read_le<uint16_t>(zip, local + 28);
            ENGRAM_CHECK(data <= zip.size() && bytes <= zip.size() - data,
                         "nemochonk::rtr: truncated codebook archive");
            return zip.substr(data, bytes);
        }
        pos += 46 + name_len + extra_len + comment_len;
    }
    ENGRAM_CHECK(false, "nemochonk::rtr: missing codebook " + std::string(suffix));
    return {};
}

}  // namespace

std::vector<RtrLayer> read_rtr_manifest(const std::filesystem::path& dir, int moe_layers,
                                        int experts, int hidden, int inter) {
    ENGRAM_CHECK(hidden == kernels::k_rtr_hidden && inter == kernels::k_rtr_inter,
                 "nemochonk::rtr: unsupported expert shape");
    std::ifstream in(dir / "manifest.json", std::ios::binary);
    ENGRAM_CHECK(in.good(), "nemochonk::rtr: missing manifest.json in " + dir.string());
    const nlohmann::json root = nlohmann::json::parse(in);
    ENGRAM_CHECK(root.value("format", std::string()) == k_rtr_format,
                 "nemochonk::rtr: unsupported LAMQ manifest format");
    const auto rates = root.at("expert_rate_table").get<std::vector<std::string>>();
    std::map<int, const nlohmann::json*> by_index;
    for (const auto& [key, layer] : root.at("layers").items()) by_index[std::stoi(key)] = &layer;
    ENGRAM_CHECK(static_cast<int>(by_index.size()) == moe_layers,
                 "nemochonk::rtr: MoE layer count mismatch");

    std::vector<RtrLayer> out;
    out.reserve(by_index.size());
    for (const auto& [index, layer] : by_index) {
        const auto offsets = layer->at("expert_offsets").get<std::vector<uint64_t>>();
        const auto ids = layer->at("expert_rate_ids").get<std::vector<int>>();
        ENGRAM_CHECK(static_cast<int>(offsets.size()) == experts &&
                         static_cast<int>(ids.size()) == experts,
                     "nemochonk::rtr: expert count mismatch");
        RtrLayer l{};
        const std::string num = std::to_string(index);
        l.file = dir / ("experts_layer_" + (num.size() < 2 ? "0" + num : num) + ".bin");
        const std::uint64_t file_bytes = std::filesystem::file_size(l.file);
        for (int e = 0; e < experts; ++e) {
            const int id = ids[static_cast<std::size_t>(e)];
            ENGRAM_CHECK(id >= 0 && id < static_cast<int>(rates.size()),
                         "nemochonk::rtr: invalid rate id");
            RtrExpertRecord r{};
            r.bits4 = rate_bits4(rates[static_cast<std::size_t>(id)]);
            ENGRAM_CHECK(r.bits4 != 0, "nemochonk::rtr: unsupported rate " +
                                           rates[static_cast<std::size_t>(id)]);
            r.file_offset = offsets[static_cast<std::size_t>(e)];
            r.bytes = kernels::rtr_expert_bytes(r.bits4, hidden, inter);
            ENGRAM_CHECK(r.bytes % kernels::k_rtr_align == 0 && r.file_offset <= file_bytes &&
                             r.bytes <= file_bytes - r.file_offset,
                         "nemochonk::rtr: expert record out of range in " + l.file.string());
            l.bytes += r.bytes;
            l.experts.push_back(r);
        }
        out.push_back(std::move(l));
    }
    return out;
}

void read_rtr_table(const std::filesystem::path& dir, std::vector<uint16_t>& table_f16) {
    std::ifstream in(dir / "codebooks.pt", std::ios::binary);
    ENGRAM_CHECK(in.good(), "nemochonk::rtr: missing codebooks.pt in " + dir.string());
    const std::string zip((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string table = read_zip_stored(zip, "/data/4");
    ENGRAM_CHECK(table.size() == k_table_bytes, "nemochonk::rtr: unexpected codebook size");
    for (const char* other : {"/data/5", "/data/6", "/data/7"}) {
        ENGRAM_CHECK(read_zip_stored(zip, other) == table,
                     "nemochonk::rtr: per-rate codebooks are not supported");
    }
    table_f16.resize(kernels::k_rtr_table_size);
    std::memcpy(table_f16.data(), table.data(), k_table_bytes);
    for (const uint16_t bits : table_f16) {
        const float v = f16_to_f32(bits);
        ENGRAM_CHECK(v > -8.0f && v < 8.0f, "nemochonk::rtr: codebook value out of range");
    }
}

}  // namespace engram::models::nemochonk
