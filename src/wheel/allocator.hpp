// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arms_mppi/wheel_types.h"

struct ArmsCudaWheelInput {
    double target[3], kinematics[3];
    ArmsWheelAllocatorConfig config;
};

struct ArmsCudaWheelContext;

int wheel_create(int device, int capacity, ArmsCudaWheelContext **out, char *error, int error_capacity);
void wheel_destroy(ArmsCudaWheelContext *context);
const char *wheel_error(ArmsCudaWheelContext *context);

// The controller owns the stream and all device buffers except the allocator workspace.
int wheel_capture(ArmsCudaWheelContext *context, const ArmsCudaWheelInput *inputs,
                  const int *device_count, ArmsWheelAllocatorResult *results, void *stream);
