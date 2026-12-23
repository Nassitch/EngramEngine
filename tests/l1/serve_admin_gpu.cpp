#include "serve/telemetry.h"
#include "test_support.h"

namespace {

void test_gpu_telemetry_live_sample() {
    const auto snap = engram::serve::telemetry::sample();
    ENGRAM_TEST_CHECK(snap.system.ram_total_bytes > 0);
    if (snap.gpu.util_pct.has_value()) {
        ENGRAM_TEST_CHECK(*snap.gpu.util_pct >= 0 && *snap.gpu.util_pct <= 100);
    }
    if (snap.gpu.temp_c.has_value()) {
        ENGRAM_TEST_CHECK(*snap.gpu.temp_c > 0 && *snap.gpu.temp_c < 130);
    }
}

}  // namespace

int main() {
    return engram::test::run("serve_admin_gpu", [] { test_gpu_telemetry_live_sample(); });
}
