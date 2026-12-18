// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include <stddef.h>
typedef struct ArmsRolloutConfig {
    int sample_count, step_count, obstacle_count, lane_mode;
    double t0, dt, v_desire, mass, Izz, Lh, rcond_min, position_tol, velocity_tol;
    int max_position_iterations;
    double Kp, Ki, Fx_max, Fmax, Mzmax, friction_tol;
    double vehicle_length, vehicle_width, collision_penalty;
    double w_distance, w_delta, w_hinge, w_lambda_phys, lambda_phys_ref_N;
    double w_lane, alpha_d, alpha_l, lane_y;
    double control_scales[6];
    double w_lateral, w_yaw;
    double path_return_speed_limit_mps; /* 0: unbounded preference; positive: symmetric cap */
} ArmsRolloutConfig;
// Geometry rows are [x, y, length or radius, width, yaw, kind].
// Kind 0 denotes a rectangle and 1 a circle. Velocities are [vx, vy].
typedef struct ArmsRolloutInput {
    double *controls, *delta;
    const double *X, *integral, *geometry, *velocity;
    const double *lane_params;
} ArmsRolloutInput;
typedef struct ArmsRolloutOutput {
    double *U, *J, *integral;
    int32_t *status;
} ArmsRolloutOutput;
