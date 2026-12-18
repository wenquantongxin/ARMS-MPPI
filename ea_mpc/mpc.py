# SPDX-License-Identifier: Apache-2.0
"""EA-MPC least-squares problem, Appendix B, Eqs. (83) and (84)."""

import numpy as np

from .model import Vehicle, augmented_model, lateral_joint_map
from .qp import solve_ls_qp


class PredictiveController:
    horizon = 30

    def __init__(self, vehicle: Vehicle, speed: float, weight: float):
        self.vehicle = vehicle
        self.previous = np.zeros(6)
        self.plan = None
        self.joints = lateral_joint_map(vehicle)
        self.weight = weight

        # Table VI. Limit each force and moment and their changes over one cycle.
        self.bound = np.tile([60000.0, 195000.0], 3)
        self.upper = np.tile(self.bound, self.horizon)
        self.lower = -self.upper
        p = vehicle
        d_fy = 4.0 * p.c_alpha_wheel * p.steer_rate * p.period
        axle_change = 2.0 * p.c_alpha_wheel * p.steer_rate * p.period
        steer_moment = 2.0 * axle_change * (0.5 * p.wheelbase)
        drive_moment = 4.0 * p.torque_rate * p.period / p.R_w * (0.5 * p.track)
        d_mz = steer_moment + drive_moment
        self.change = np.tile([d_fy, d_mz], 3 * self.horizon)
        self.difference = np.eye(6 * self.horizon)
        for k in range(1, self.horizon):
            self.difference[6 * k : 6 * (k + 1), 6 * (k - 1) : 6 * k] = -np.eye(6)
        self._build(speed)

    def _build(self, speed: float):
        """Stack z_k = Phi_k z_0 + Gamma_k U for k = 1, ..., N."""
        self.speed = speed
        Ad, Bd, C = augmented_model(self.vehicle, speed)
        N, n = self.horizon, Ad.shape[0]
        powers = [np.eye(n)]
        for _ in range(N):
            powers.append(powers[-1] @ Ad)
        phi = np.zeros((n * N, n))
        gamma = np.zeros((n * N, 6 * N))
        for k in range(1, N + 1):
            block = slice(n * (k - 1), n * k)
            phi[block] = powers[k]
            for j in range(k):
                gamma[block, 6 * j : 6 * (j + 1)] = powers[k - 1 - j] @ Bd

        # Eq. (83) applies the joint penalty to the realized forces at the next step.
        output = np.kron(np.eye(N), C)
        self.pose = output @ phi
        self.tracking = np.kron(np.eye(N), np.diag(np.sqrt([1e9, 1e9, 1e9, 1e10])))
        penalty = np.kron(np.eye(N), np.diag(np.sqrt([1e-7] * 6)))
        realized = np.zeros((6, n))
        realized[:, 8:] = np.eye(6)
        H = np.kron(np.eye(N), np.diag(np.sqrt([self.weight] * 2)) @ self.joints @ realized)
        self.hinge = H @ phi
        self.design = np.vstack([self.tracking @ (output @ gamma), penalty, H @ gamma])

    def solve(self, speed, dynamics, realized, preview):
        """Use the first command of the new plan as the next rate-limit anchor."""
        # Reuse the model within 0.05 m/s of its linearization speed.
        if abs(float(speed) - self.speed) > 0.05:
            self._build(max(float(speed), 0.5))
        z = np.concatenate([dynamics, np.zeros(4), realized])
        b = np.concatenate(
            [
                self.tracking @ (preview.ravel() - self.pose @ z),
                np.zeros(6 * self.horizon),
                -(self.hinge @ z),
            ]
        )

        previous = np.clip(self.previous, -self.bound, self.bound)
        lo, hi = -self.change, self.change.copy()
        lo[:6] += previous
        hi[:6] += previous
        hold = np.tile(previous, self.horizon)
        initial = hold
        if self.plan is not None:
            # Shift the previous plan one step and repeat its last command.
            shifted = np.concatenate([self.plan[6:], self.plan[-6:]])
            difference = self.difference @ shifted
            if (
                np.all(shifted <= self.upper + 1e-9)
                and np.all(shifted >= self.lower - 1e-9)
                and np.all(difference <= hi + 1e-6)
                and np.all(difference >= lo - 1e-6)
            ):
                initial = np.clip(shifted, self.lower, self.upper)
        args = (self.design, b, self.lower, self.upper, self.difference, lo, hi)
        self.plan = solve_ls_qp(*args, initial)
        if self.plan is None:
            self.plan = solve_ls_qp(*args, hold)
        if self.plan is None:
            raise RuntimeError("EA-MPC quadratic program did not meet its KKT tolerance")
        self.previous = self.plan[:6].copy()
        return self.previous
