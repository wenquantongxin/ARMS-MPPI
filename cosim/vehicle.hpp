// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "realtime.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace arms::cosim {

using Loads = std::array<double, 12>;

inline Command checked_command(const std::vector<double>& values) {
    Command u{};
    if (values.size() != u.size() || !std::ranges::all_of(values, [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error("Expected 18 finite wheel commands");
    }
    std::ranges::copy(values, u.begin());
    return u;
}

class StateMapper {
    struct Module {
        size_t x, y, alpha, beta, gamma, vx, vy, wx, wy, wz, front, rear;
        std::array<size_t, 4> fy, fz;
    };
    std::array<Module, 3> modules_{};
    std::array<double, 3> heading_{};
    bool initialized_ = false;

public:
    explicit StateMapper(const Names& names) {
        std::unordered_map<std::string, size_t> index;
        for (size_t i = 0; i < names.size(); ++i) index.emplace(names[i], i);
        const std::array<std::string, 4> wheels{"FL", "FR", "RL", "RR"};
        for (size_t m = 0; m < modules_.size(); ++m) {
            const auto prefix = "Y_M" + std::to_string(m + 1) + "_";
            const auto port = [&](const std::string& suffix) { return index.at(prefix + suffix); };
            auto& p = modules_[m];
            p = {port("CG_X"), port("CG_Y"), port("Cardan_Alpha"), port("Cardan_Beta"),
                 port("Cardan_Gamma"), port("Velocity_X"), port("Velocity_Y"),
                 port("Omega_X"), port("Omega_Y"), port("Omega_Z"),
                 port("Steer_Front"), port("Steer_Rear"), {}, {}};
            for (size_t w = 0; w < wheels.size(); ++w) {
                p.fy[w] = port(wheels[w] + "_Fy");
                p.fz[w] = port(wheels[w] + "_Fz");
            }
        }
    }

    Loads loads(const Feedback& y) const {
        Loads fz{};
        for (size_t m = 0; m < modules_.size(); ++m) {
            for (size_t w = 0; w < 4; ++w) fz[4 * m + w] = y[modules_[m].fz[w]];
        }
        return fz;
    }

    // Eqs. (2)–(3). Project the chassis axes and angular velocities onto the road plane.
    nlohmann::json input(double time, const Feedback& y, const Command& previous) {
        std::array<double, 18> state{};
        std::array<double, 6> axles{};
        std::array<double, 12> delta{}, torque{}, fy{};
        for (size_t m = 0; m < modules_.size(); ++m) {
            const auto& p = modules_[m];
            const double ca = std::cos(y[p.alpha]), sa = std::sin(y[p.alpha]);
            const double cb = std::cos(y[p.beta]), sb = std::sin(y[p.beta]);
            const double cg = std::cos(y[p.gamma]), sg = std::sin(y[p.gamma]);

            // Forward unit vector f from Rx(alpha) Ry(beta) Rz(gamma), with df/dt = omega x f.
            const double fx = cb * cg;
            const double fy_axis = ca * sg + sa * sb * cg;
            const double fz_axis = sa * sg - ca * sb * cg;
            const double length2 = fx * fx + fy_axis * fy_axis;
            if (length2 <= 1e-12) throw std::runtime_error("Undefined horizontal heading");
            double heading = std::atan2(fy_axis, fx);
            if (initialized_) {
                const double offset = heading - heading_[m];
                heading = heading_[m] + std::atan2(std::sin(offset), std::cos(offset));
            }
            heading_[m] = heading;
            const double dx = y[p.wy] * fz_axis - y[p.wz] * fy_axis;
            const double dy = y[p.wz] * fx - y[p.wx] * fz_axis;
            state[3 * m] = y[p.x];
            state[3 * m + 1] = y[p.y];
            state[3 * m + 2] = heading;
            state[9 + 3 * m] = y[p.vx];
            state[10 + 3 * m] = y[p.vy];
            state[11 + 3 * m] = (fx * dy - fy_axis * dx) / length2;
            axles[2 * m] = y[p.front];
            axles[2 * m + 1] = y[p.rear];
            for (size_t w = 0; w < 4; ++w) {
                delta[4 * m + w] = axles[2 * m + w / 2];
                torque[4 * m + w] = previous[6 * m + 2 + w];
                fy[4 * m + w] = y[p.fy[w]];
            }
        }
        initialized_ = true;
        return {{"X", state}, {"time", time}, {"previous_delta", axles},
                {"execution", {{"delta", delta}, {"torque", torque}, {"fy", fy}}}};
    }
};

class Actuators {
    Loads scale_;
    double steer_step_, torque_step_;

public:
    explicit Actuators(const nlohmann::json& config)
        : scale_(config.at("scale").get<Loads>()),
          steer_step_(config.at("steer_step")), torque_step_(config.at("torque_step")) {
        const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
        if (!positive(steer_step_) || !positive(torque_step_) || !std::ranges::all_of(scale_, positive)) {
            throw std::invalid_argument("Expected positive actuator limits");
        }
    }

    // Fig. 8 and Table II. Limit target torque to 0.9 mu Fz r_eff before applying slew limits.
    Command apply(Command target, const Command& previous, const Loads& fz) const {
        for (size_t i = 0; i < target.size(); ++i) {
            const size_t channel = i % 6;
            if (channel >= 2) {
                const size_t wheel = 4 * (i / 6) + channel - 2;
                const double bound = std::max(0.0, fz[wheel]) * scale_[wheel];
                target[i] = std::clamp(target[i], -bound, bound);
            }
            const double step = channel < 2 ? steer_step_ : torque_step_;
            target[i] = std::clamp(target[i], previous[i] - step, previous[i] + step);
        }
        return target;
    }
};

}  // namespace arms::cosim
