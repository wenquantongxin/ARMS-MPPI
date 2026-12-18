// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arms_mppi/rollout_types.h"
#include "arms_mppi/wheel_types.h"
typedef struct ArmsControllerConfig {
    ArmsRolloutConfig rollout;
    double sample_scales[6], k, motion_scales[9];
    double force_ref, regularization, mu_threshold, lambda, ess_ratio, ess_min, lambda_max;
    double hard_time, substep_dt;
    int sampling_mode, decomposition, max_nullity, ess_min_count, ess_iterations;
    int min_substeps, per;
    ArmsWheelAllocatorConfig wheel[3];
} ArmsControllerConfig;
typedef struct ArmsControllerState {
    double integral[3];
    uint64_t seed, attempt_counter;
} ArmsControllerState;
typedef struct ArmsControllerInput {
    double X[18], time;
    double previous_delta[6];
} ArmsControllerInput;
typedef struct ArmsControllerValidation {
    int hard_valid, horizon_valid, failure_step, reason, completed, node_count, substep_count,
        first_step;
    double min_node, min_substep, first_time;
    double diagnostic[10];
} ArmsControllerValidation;
typedef struct ArmsControllerResult {
    int error, success, attempts, valid_count, collision_count, finite_count, best_index;
    int weighted_rejected;
    int trimmed_step, temperature_status, per_applied, per_rejected;
    int sample_rank, sample_nullity, per_nullity, wheel_failures;
    double effective_lambda, target_ess, ess, weight_max, weight_entropy;
    double per_before, per_unconstrained, per_after, per_motion_error;
    double command[9], integral[3];
    ArmsControllerValidation weighted, selected, per_validation;
    ArmsWheelAllocatorResult wheels[3];
    uint64_t rng_counter;
} ArmsControllerResult;
// Inputs use SI units. The host owns the arrays passed to these five calls.
// Return zero on success, or report the error through the caller's text buffer.
extern "C" {
#define ARMS_API __attribute__((visibility("default")))
ARMS_API int arms_create(const ArmsControllerConfig *, int device, void **, char *, size_t);
ARMS_API int arms_set_environment(void *, const ArmsRolloutConfig *, const ArmsRolloutInput *, char *,
                                  size_t);
ARMS_API int arms_reset(void *, const ArmsControllerState *, const double *nominal, char *, size_t);
// sequence contains 9 x N selected forces, then the shifted 6 x N nominal inputs.
ARMS_API int arms_step(void *, const ArmsControllerInput *, ArmsControllerResult *, double *sequence,
                       char *, size_t);
ARMS_API int arms_destroy(void *, char *, size_t);
}

#undef ARMS_API
