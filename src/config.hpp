// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace arms {

inline nlohmann::json load_config(const std::filesystem::path &config_dir, const std::string &scenario,
                                  const std::string &method, int seed, std::optional<double> weight) {
    using Json = nlohmann::json;
    const auto read = [](const std::filesystem::path &file) {
        std::ifstream stream(file);
        if (!stream) {
            throw std::invalid_argument("Cannot open configuration " + file.string());
        }
        return Json::parse(stream);
    };
    const auto listed = [](const Json &values, const Json &value) {
        return std::find(values.begin(), values.end(), value) != values.end();
    };

    if (scenario.empty() || std::filesystem::path(scenario).has_parent_path()) {
        throw std::invalid_argument("Expected a scenario name");
    }
    const auto scene = read(config_dir / "scenarios" / (scenario + ".json"));
    const auto methods = read(config_dir / "methods.json");
    const auto &actuators = methods.at("actuators");
    const auto &rollout = scene.at("config").at("rollout");
    const double speed = rollout.at("v_desire");
    if (speed != 6.0 && speed != 8.0) {
        throw std::invalid_argument("No equilibrium for this scenario speed");
    }

    const bool ea = method == "EA-MPC";
    const auto &duration = scene.at("duration_s");
    if (!duration.is_number_integer() || duration <= 0 ||
        duration > std::numeric_limits<int>::max() / 200) {
        throw std::invalid_argument("Invalid scenario duration");
    }
    // A plant exchange takes 5 ms. EA-MPC decides every 2 exchanges, MPPI every 20.
    Json run = {{"speed_mps", speed},
                {"equilibrium", speed == 6.0 ? "6mps.spckst" : "8mps.spckst"},
                {"duration_s", duration},
                {"decision_count", duration.get<int>() * (ea ? 100 : 10)},
                {"scale", Json(12, actuators.at("scale"))},
                {"steer_step", actuators.at("steer_step")},
                {"torque_step", actuators.at("torque_step")},
                {"initial_inputs", Json(18, 0.0)}};
    if (ea) {
        if (seed != 0 || !weight || !listed(methods.at("ea_mpc").at("hinge_weights"), *weight)) {
            throw std::invalid_argument("EA-MPC requires a listed hinge weight and no seed");
        }
        run["hinge_weight"] = *weight;
        return run;
    }

    const auto &mppi = methods.at("mppi");
    const auto &presets = mppi.at("presets");
    if (!presets.contains(method) || !listed(mppi.at("seeds"), seed)) {
        throw std::invalid_argument("Unknown MPPI method or seed");
    }
    if (method == "MPPI with ARF penalty") {
        if (!weight || !listed(mppi.at("arf_weights"), *weight)) {
            throw std::invalid_argument("Expected a listed ARF penalty weight");
        }
    } else if (weight) {
        throw std::invalid_argument("This MPPI method only accepts a seed");
    }

    auto cfg = mppi.at("common");
    cfg.update(presets.at(method));
    cfg["k"] = scene.at("config").at("k");
    cfg.at("rollout").update(rollout);
    cfg.at("rollout")["w_lambda_phys"] = weight.value_or(0.0);
    cfg["wheel"] = Json(3, cfg.at("wheel"));

    // Algorithm 1 starts with a zero nominal sequence.
    const int steps = cfg.at("rollout").at("step_count");
    if (steps <= 0 || steps > std::numeric_limits<int>::max() / 6) {
        throw std::invalid_argument("Invalid prediction horizon");
    }
    run["bundle"] = {{"device", 0},
                     {"config", cfg},
                     {"environment", scene.at("environment")},
                     {"state", {{"integral", Json(3, 0)}, {"seed", seed}, {"attempt_counter", 0}}},
                     {"nominal", Json(6 * steps, 0)}};
    return run;
}

} // namespace arms
