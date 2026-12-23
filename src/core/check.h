#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace engram::detail {

[[noreturn]] inline void check_failed(const char* expr, std::string_view msg,
                                      const char* file, int line) {
    std::string out(file);
    out += ':';
    out += std::to_string(line);
    out += ": check failed (";
    out += expr;
    out += ')';
    if (!msg.empty()) {
        out += ": ";
        out += msg;
    }
    throw std::runtime_error(std::move(out));
}

inline bool as_bool(bool v) noexcept { return v; }

[[noreturn]] inline void unreachable_hit(const char* file, int line) noexcept {
    std::fprintf(stderr, "%s:%d: unreachable\n", file, line);
    std::abort();
}

}  // namespace engram::detail

#define ENGRAM_CHECK(cond, msg)                                                                   \
    do {                                                                                          \
        if (!::engram::detail::as_bool(static_cast<bool>(cond)))                                  \
            ::engram::detail::check_failed(#cond, (msg), __FILE__, __LINE__);                     \
    } while (false)

#define ENGRAM_UNREACHABLE() ::engram::detail::unreachable_hit(__FILE__, __LINE__)
