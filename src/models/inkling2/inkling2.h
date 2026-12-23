#pragma once

#include "models/common/model.h"

#include <memory>

namespace engram::models::inkling2 {

void register_family();
std::unique_ptr<ModelRuntime> open(const RuntimeConfig& cfg, edit::Plan edit_plan);

}
