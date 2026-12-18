// SPDX-License-Identifier: Apache-2.0
#include "realtime.hpp"

#include <spck_rt.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace arms::cosim {
namespace {

void check(int code, const std::string& operation) {
    if (code != 0) {
        throw std::runtime_error(operation + " failed with SIMPACK code " + std::to_string(code));
    }
}

}  // namespace

void Realtime::Finish::operator()(SpckRtInstance* solver) const noexcept {
    SpckRtFinish(&solver);
}

Realtime::Realtime(const std::filesystem::path& installation, const std::filesystem::path& model,
                   const Names& inputs, const Names& outputs) {
    SpckRtInstance* solver = nullptr;
    const int result = SpckRtInitPM(0, installation.c_str(), model.c_str(), nullptr, nullptr, 0, 0,
                                    nullptr, nullptr, nullptr, 1.0, &solver);
    solver_.reset(solver);
    check(result, "SpckRtInitPM");
    if (!solver) throw std::runtime_error("SIMPACK did not create a solver instance");

    int nu = 0;
    int ny = 0;
    SpckRtGetUYDim(solver, &nu, &ny);
    if (nu != 18 || ny != 132 || inputs.size() != 18 || outputs.size() != 132) {
        throw std::runtime_error("Expected 18 actuator inputs and 132 feedback channels");
    }
    for (int i = 0; i < nu; ++i) {
        const char* name = SpckRtGetUInputName(solver, i);
        if (!name || name != inputs[i] || SpckRtGetUInputID(solver, i) != i) {
            throw std::runtime_error("Unexpected actuator name or ID for " + inputs[i]);
        }
    }
    // Output order comes from the live solver. Resolve the contract by name.
    std::set<std::string> expected(outputs.begin(), outputs.end());
    for (int i = 0; i < ny; ++i) {
        const char* name = SpckRtGetYOutputName(solver, i);
        if (name && *name == '$') ++name;
        if (!name || !expected.erase(name)) {
            throw std::runtime_error("Unexpected or duplicate feedback channel " + std::to_string(i));
        }
        output_names_.emplace_back(name);
    }
}

Feedback Realtime::read() const {
    Feedback y{};
    SpckRtGetY(solver_.get(), y.data());
    if (!std::ranges::all_of(y, [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error("Nonfinite SIMPACK feedback");
    }
    return y;
}

Feedback Realtime::initialize(const Command& inputs) {
    check(SpckRtSetInitialU(solver_.get(), inputs.data()), "SpckRtSetInitialU");
    const auto initial = read();
    check(SpckRtStart(solver_.get()), "SpckRtStart");
    return initial;
}

Feedback Realtime::advance(const Command& inputs, double time_s) {
    SpckRtSetU(solver_.get(), inputs.data());
    check(SpckRtAdvance(solver_.get(), time_s), "SpckRtAdvance at " + std::to_string(time_s) + " s");
    return read();
}

}  // namespace arms::cosim
