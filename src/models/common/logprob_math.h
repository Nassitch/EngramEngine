#pragma once

#include "engram/engine.h"

#include <cstdint>
#include <span>

namespace engram::models {

TokenLogprob compute_token_logprob(const float* row, int vocab, std::span<const int32_t> tokens,
                                   int k);

}  // namespace engram::models
