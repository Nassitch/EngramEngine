#pragma once

#include "engram/draft.h"

#include <memory>

namespace engram::draft {

std::unique_ptr<Drafter> make_suffix_drafter(const Settings& settings, int max_ctx_tokens,
                                             Stream stream);

}  // namespace engram::draft
