// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arms_mppi/controller.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ArmsRolloutConfig, sample_count, step_count, obstacle_count,
                                   lane_mode, t0, dt, v_desire, mass, Izz, Lh, rcond_min, position_tol,
                                   velocity_tol, max_position_iterations, Kp, Ki, Fx_max, Fmax, Mzmax,
                                   friction_tol, vehicle_length, vehicle_width, collision_penalty,
                                   w_distance, w_delta, w_hinge, w_lambda_phys, lambda_phys_ref_N,
                                   w_lane, alpha_d, alpha_l, lane_y, control_scales, w_lateral, w_yaw,
                                   path_return_speed_limit_mps)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ArmsWheelAllocatorConfig, wheel_x_m, wheel_y_m, effective_radius_m,
                                   C_alpha_axle_N_per_rad, mu, Fz_per_wheel_N, min_abs_vx_mps,
                                   steer_limit_rad, steer_rate_limit_rad_s)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ArmsControllerConfig, rollout, sample_scales, k, motion_scales,
                                   force_ref, regularization, mu_threshold, lambda, ess_ratio, ess_min,
                                   lambda_max, hard_time, substep_dt, sampling_mode, decomposition,
                                   max_nullity, ess_min_count, ess_iterations, min_substeps, per, wheel)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ArmsControllerState, integral, seed, attempt_counter)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ArmsControllerInput, X, time, previous_delta)

namespace arms {
class Session {
    using Json = nlohmann::json;
    void *handle_{};
    char error_[1024]{};
    std::vector<double> sequence_;

    void check(int status) const {
        if (status)
            throw std::runtime_error(error_);
    }

    static std::vector<double> array(const Json &values, std::size_t count) {
        auto v = values.get<std::vector<double>>();
        if (v.size() != count ||
            !std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("Invalid controller array");
        return v;
    }

  public:
    explicit Session(const Json &bundle) {
        const auto cfg = bundle.at("config").get<ArmsControllerConfig>();
        const auto &r = cfg.rollout;
        if (r.dt != 0.1 || r.step_count <= 0 || r.obstacle_count <= 0 || r.mass <= 0 || r.Izz <= 0)
            throw std::invalid_argument("Invalid vehicle or prediction settings");
        const auto &env = bundle.at("environment");
        const auto geometry = array(env.at("geometry"), 6ULL * r.obstacle_count);
        const auto velocity = array(env.at("velocity"), 2ULL * r.obstacle_count);
        const auto lane = array(env.at("lane_params"), 4);
        const auto initial = bundle.at("state").get<ArmsControllerState>();
        const auto nominal = array(bundle.at("nominal"), 6ULL * r.step_count);
        ArmsRolloutInput view{};
        view.geometry = geometry.data();
        view.velocity = velocity.data();
        view.lane_params = lane.data();
        sequence_.resize(15ULL * r.step_count);
        check(arms_create(&cfg, bundle.at("device"), &handle_, error_, sizeof(error_)));
        try {
            check(arms_set_environment(handle_, &r, &view, error_, sizeof(error_)));
            check(arms_reset(handle_, &initial, nominal.data(), error_, sizeof(error_)));
        } catch (...) {
            arms_destroy(handle_, nullptr, 0);
            throw;
        }
    }

    ~Session() {
        arms_destroy(handle_, nullptr, 0);
    }
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;

    std::vector<double> step(const Json &feedback) {
        auto input = feedback.get<ArmsControllerInput>();
        ArmsControllerResult result{};
        check(arms_step(handle_, &input, &result, sequence_.data(), error_, sizeof(error_)));
        if (result.error || !result.success || result.wheel_failures)
            throw std::runtime_error("No feasible MPPI command at t=" + std::to_string(input.time));
        std::vector<double> command;
        command.reserve(18);
        for (const auto &w : result.wheels) {
            command.push_back(w.steer_rad[0]);
            command.push_back(w.steer_rad[2]);
            command.insert(command.end(), std::begin(w.torque_Nm), std::end(w.torque_Nm));
        }
        return command;
    }
};
} // namespace arms
