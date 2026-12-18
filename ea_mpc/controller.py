# SPDX-License-Identifier: Apache-2.0
"""EA-MPC control cycle, from world-frame feedback to eighteen wheel commands."""

import numpy as np

from .allocation import allocate_unit
from .model import Vehicle
from .mpc import PredictiveController
from .moving import MovingReference
from .reference import static_reference, tracking_preview


def body_states(state: np.ndarray) -> np.ndarray:
    """Map three poses followed by world velocities into [vx, vy, yaw rate, x, y, yaw] rows."""
    out = np.zeros((3, 6))
    for i in range(3):
        x, y, psi = state[3 * i : 3 * i + 3]
        dx, dy, dpsi = state[9 + 3 * i : 9 + 3 * i + 3]
        c, s = np.cos(psi), np.sin(psi)
        out[i] = (c * dx + s * dy, -s * dx + c * dy, dpsi, x, y, psi)
    return out


def measured_forces(vehicle: Vehicle, delta, torque, lateral):
    """Initial realized forces in Eq. (84), reconstructed in each module frame."""
    result = np.zeros(6)
    xy = np.asarray(vehicle.wheel_xy)
    for i in range(3):
        c, s = np.cos(delta[i]), np.sin(delta[i])
        longitudinal = torque[i] / vehicle.R_w
        fx = longitudinal * c - lateral[i] * s
        fy = longitudinal * s + lateral[i] * c
        result[2 * i] = np.sum(fy)
        result[2 * i + 1] = np.sum(xy[:, 0] * fy - xy[:, 1] * fx)
    return result


class Controller:
    """The upper level produces one lateral force and yaw moment per module every 10 ms."""

    def __init__(self, scene: dict, weight: float):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("The articulation-force weight must be finite and nonnegative")
        cfg = scene["config"]["rollout"]
        env = scene["environment"]
        self.vehicle = Vehicle(m=cfg["mass"], Iz=cfg["Izz"], lh=cfg["Lh"])
        self.speed = cfg["v_desire"]
        self.mpc = PredictiveController(self.vehicle, self.speed, weight)
        self.integral = np.zeros(3)
        self.tick = 0
        self.moving = None
        if np.any(env["velocity"]):
            geometry = env["geometry"]
            if len(geometry) != 6 or geometry[4:] != [0, 0]:
                raise ValueError("Expected one axis-aligned moving rectangle")
            self.moving = MovingReference(
                geometry[:4], env["velocity"], cfg["vehicle_width"] / 2, cfg["lane_y"]
            )
        else:
            self.path = static_reference(self.vehicle, cfg, env)

    def step(self, time_s: float, state, execution: dict) -> np.ndarray:
        """Return [front steer, rear steer, FL, FR, RL, RR torque] for each module."""
        period = self.vehicle.period
        if not np.isfinite(time_s) or abs(time_s - self.tick * period) > 1e-8:
            raise ValueError(f"Expected EA-MPC cycle {self.tick}")
        state = np.asarray(state, float).reshape(18)
        delta, torque, lateral = (
            np.asarray(execution[key], float).reshape(3, 4) for key in ("delta", "torque", "fy")
        )
        if not all(np.isfinite(a).all() for a in (state, delta, torque, lateral)):
            raise ValueError("Nonfinite vehicle feedback")
        body = body_states(state)
        path = self.path if self.moving is None else self.moving.plan(time_s, body[0, 3], body[0, 0])
        target = tracking_preview(
            path, body[:, 3:6], self.vehicle.lh, state[9:11], period, self.mpc.horizon
        )
        dynamics = np.array([body[0, 1], *body[:, 2]])
        realized = measured_forces(self.vehicle, delta, torque, lateral)
        command = self.mpc.solve(body[0, 0], dynamics, realized, target)

        # Table III. Each module tracks the same longitudinal speed.
        kp, ki, max_force = 24000.0, 8000.0, 153000.0
        error = self.speed - body[:, 0]
        self.integral = np.clip(self.integral + error * period, -max_force / ki, max_force / ki)
        longitudinal = np.clip(kp * error + ki * self.integral, -max_force, max_force)

        axle_angles = np.column_stack([delta[:, :2].mean(axis=1), delta[:, 2:].mean(axis=1)])
        wheels = np.empty((3, 6))
        for i in range(3):
            desired = np.array([longitudinal[i], command[2 * i], command[2 * i + 1]])
            wheels[i] = allocate_unit(
                self.vehicle, desired, *body[i, :3], axle_angles[i], torque[i], lateral[i]
            )
        if not np.isfinite(wheels).all():
            raise RuntimeError("Nonfinite EA-MPC command")
        self.tick += 1
        return wheels.ravel()
