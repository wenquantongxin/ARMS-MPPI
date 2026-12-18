// SPDX-License-Identifier: Apache-2.0
#pragma once

// Wheel order is front left, front right, rear left, rear right.
struct ArmsFixedSteerInput {
    double target[3];
    double kinematics[3];
    double delta_rad[2];
    double wheel_x_m[4];
    double wheel_y_m[4];
    double effective_radius_m;
    double C_alpha_axle_N_per_rad;
    double mu;
    double Fz_per_wheel_N;
    double min_abs_vx_mps;
};

enum ArmsFixedSteerStatus {
    ARMS_FIXED_VALID = 0, /* Friction feasibility is checked after refinement. */
    ARMS_FIXED_NO_EXACT = 1,
    ARMS_FIXED_INVALID_INPUT = 2,
    ARMS_FIXED_NUMERICAL_FAILURE = 3
};

struct ArmsFixedSteerOutput {
    int status;
    double torque_Nm[4];
    double residual[3];
    double max_eta;
    double objective;
};
