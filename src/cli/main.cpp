#include "cli/args.h"
#include "cli/commands.h"

#include <array>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

namespace {

using Command = int (*)(int, char**);

constexpr std::array<std::pair<std::string_view, Command>, 8> k_commands{{
    {"serve", engram::cli::serve},
    {"bench", engram::cli::bench},
    {"ppl", engram::cli::ppl},
    {"validate", engram::cli::validate},
    {"warmup", engram::cli::warmup},
    {"suffix-build", engram::cli::suffix_build},
    {"doctor", engram::cli::doctor},
    {"plan", engram::cli::plan},
}};

}

int main(int argc, char** argv) {
    const std::string_view cmd = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    for (const auto& [name, run] : k_commands) {
        if (cmd == name) return run(argc - 1, argv + 1);
    }
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
        std::printf("engram v%s\n", std::string(engram::cli::k_version).c_str());
        return 0;
    }

    const bool is_help = cmd.empty() || cmd == "-h" || cmd == "--help" || cmd == "help";
    if (!is_help) std::fprintf(stderr, "engram: unknown command '%.*s'\n\n", static_cast<int>(cmd.size()), cmd.data());
    std::fprintf(is_help ? stdout : stderr,
                 "usage: engram <command> [MODEL] [options]\n\n"
                 "  serve         OpenAI-compatible HTTP/SSE server + engram chat UI\n"
                 "  warmup        park an agent prompt prefix (OpenCode) in the NVMe KV cache\n"
                 "  suffix-build  build a Tier-2 suffix corpus from OpenCode / Claude Code history\n"
                 "  bench         throughput and llm-serving-bench v3.3 benchmark\n"
                 "  ppl           exact teacher-forced cross-entropy NLL and perplexity\n"
                 "  validate      verify logits, greedy generation, and speculative invariance\n"
                 "  plan          dry-run GPU/RAM/NVMe memory planner (headers only)\n"
                 "  doctor        check GPU, model sidecars, KV cache, and corpora\n\n"
                 "  -V, --version print the version\n\n"
                 "engram <command> --help lists common options; --help-all lists every option.\n");
    return is_help ? 0 : 2;
}
