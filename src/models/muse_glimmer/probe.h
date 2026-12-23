#pragma once

#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"

#include <filesystem>
#include <string_view>

namespace engram::gguf {
class File;
}

namespace engram::models::muse_glimmer {

const Family& family() noexcept;

ArchParams parse_arch_json(const JsonProbeView& view);

ArchParams parse_arch_gguf(const gguf::File& file, std::string_view prefix);

ArchParams load_arch_params(const std::filesystem::path& model_path);

}  // namespace engram::models::muse_glimmer
