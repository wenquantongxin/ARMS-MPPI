// SPDX-License-Identifier: Apache-2.0
#pragma once

struct ArmsWheelAllocatorConfig {
    double wheel_x_m[4];
    double wheel_y_m[4];
    double effective_radius_m;
    double C_alpha_axle_N_per_rad;
    double mu;
    double Fz_per_wheel_N;
    double min_abs_vx_mps;
    double steer_limit_rad;
    // Front and rear axle steering measured at the start of the current period.
    double previous_delta_rad[2];
    double steer_rate_limit_rad_s;
    double reachability_dt_s;
};

struct ArmsExactRefinementStats {
    int solver_kind; /* 2 Kraft SLSQP + fixed-steer polish */
    int iterations, function_evaluations, jacobian_evaluations, polish_calls, finite_stops;
    double max_raw_constraint_violation;
};

struct ArmsWheelAllocatorResult {
    int status_code;
    int success;
    int error_code; /* 0 solved, 1 invalid input, 2 numerical failure */
    int branch;     /* 0 none, 1 exact, 2 best effort */
    int outer_evaluations;
    double torque_Nm[4];
    double steer_rad[4];
    double cg_force_N_N_Nm[3];
    double generalized_error[3];
    double friction_eta[4];
    double objective;
    double max_friction_eta;
    double max_alpha_rad;
    double alpha_rad[4];
    double tire_forces[8];
    double module_forces[8];
    int stage_evaluations[5];
    ArmsExactRefinementStats exact_stats;
};
