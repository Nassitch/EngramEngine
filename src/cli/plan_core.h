#pragma once

#include "engram/engine.h"
#include "engram/memory_plan.h"

#include <functional>
#include <iostream>
#include <vector>

namespace engram::cli {

struct PlanHardware {
    std::vector<gpu::DeviceSnapshot> devices;
    gpu::HostSnapshot host{};
    bool vmm_supported = true;
};

using PlanHardwareProbe = std::function<PlanHardware(const Options&)>;

int run_plan_options(const Options& options, bool as_json, const PlanHardwareProbe& probe_hw,
                     std::ostream& out = std::cout, std::ostream& err = std::cerr);

int run_plan(int argc, char** argv, PlanHardwareProbe probe_hw, std::ostream& out = std::cout,
             std::ostream& err = std::cerr);

}  // namespace engram::cli
