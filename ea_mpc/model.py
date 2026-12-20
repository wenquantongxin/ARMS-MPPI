# SPDX-License-Identifier: Apache-2.0
"""Eight-state lateral and yaw dynamics and the joint-force map of Appendix B."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, expm


@dataclass(frozen=True)
class Vehicle:
    m: float  # mass per module (kg)
    Iz: float  # yaw inertia (kg m²)
    lh: float  # center to joint (m)
    wheelbase: float = 6.5
    track: float = 2.36
    R_w: float = 0.446171373128891  # effective rolling radius (m)
    c_alpha_wheel: float = 342000.0  # N/rad
    mu: float = 0.84
    steer_limit: float = 0.7  # rad
    steer_rate: float = 0.44  # rad/s
    torque_rate: float = 200000.0  # N m/s
    period: float = 0.01  # s

    @property
    def wheel_xy(self):
        x, y = 0.5 * self.wheelbase, 0.5 * self.track
        return ((x, y), (x, -y), (-x, y), (-x, -y))


def lateral_joint_map(p: Vehicle):
    """Eliminate joint forces using action-reaction and acceleration constraints.

    The first eight equations impose opposite joint wrenches and zero joint
    moments. The last four enforce matching acceleration at each connection.
    J_h retains the two lateral reactions and the six lateral/yaw inputs.
    """
    B = np.zeros((6, 3))
    B[0, 0] = B[1, 1] = 1.0 / p.m
    B[2, 2] = 1.0 / p.Iz
    rear, front = B.copy(), B.copy()
    rear[2, 1], front[2, 1] = -p.lh / p.Iz, p.lh / p.Iz
    joints = np.zeros((18, 12))
    continuity = np.zeros((4, 18))
    balance = np.zeros((8, 12))
    for k in range(2):
        i, j = 6 * k, 6 * k + 6
        joints[i : i + 6, i : i + 3] = rear
        joints[j : j + 6, i + 3 : i + 6] = front
        continuity[2 * k, [i, j]] = [1, -1]
        continuity[2 * k + 1, [i + 1, i + 2, j + 1, j + 2]] = [1, -p.lh, -1, -p.lh]
        balance[3 * k : 3 * k + 3, i : i + 6] = np.hstack([np.eye(3), np.eye(3)])
        balance[6 + k, i + 2] = 1
    lhs = np.vstack([balance, continuity @ joints])
    rhs = np.vstack([np.zeros((8, 9)), continuity @ block_diag(B, B, B)])
    return -np.linalg.solve(lhs, rhs)[np.ix_([1, 7], [1, 2, 4, 5, 7, 8])]


def reduced_matrices(p: Vehicle, vx: float):
    """Order the states as lateral velocity, three yaw rates, lateral displacement and three yaw angles."""
    m, Iz, lh = p.m, p.Iz, p.lh
    s1 = 3 * Iz**2 + 10 * m * Iz * lh**2 + 3 * m**2 * lh**4
    s2 = Iz**2 + 8 * m * lh**2 * Iz + 3 * m**2 * lh**4
    s3 = 3 * Iz**2 + 8 * m * lh**2 * Iz + m**2 * lh**4
    s4 = 3 * Iz**2 + 4 * m * Iz * lh**2 + m**2 * lh**4
    s5 = m * lh**2 + Iz
    s6 = 3 * m * lh**2 + Iz
    s7 = m * lh**2 + 3 * Iz
    s8 = m * lh**2 - Iz
    A = np.zeros((8, 8))
    A[0, 1] = -vx
    A[4, 0] = 1.0
    A[4, 5] = vx  # Lateral velocity in the frame held fixed over this prediction.
    A[5, 1] = 1.0
    A[6, 2] = 1.0
    A[7, 3] = 1.0
    B = np.zeros((8, 6))
    B[0] = [
        s2 / (m * s1),
        2 * lh * s5 / s1,
        Iz * s6 / (m * s1),
        lh * s7 / s1,
        -Iz * s8 / (m * s1),
        -lh * s8 / s1,
    ]
    B[1] = [
        2 * lh * s5 / s1,
        s3 / (Iz * s1),
        -lh * s6 / s1,
        -m * lh**2 * s7 / (Iz * s1),
        lh * s8 / s1,
        m * lh**2 * s8 / (Iz * s1),
    ]
    B[2] = [
        lh * s7 / s1,
        -m * lh**2 * s7 / (Iz * s1),
        0.0,
        s4 / (Iz * s1),
        -lh * s7 / s1,
        -m * lh**2 * s7 / (Iz * s1),
    ]
    B[3] = [
        -lh * s8 / s1,
        m * lh**2 * s8 / (Iz * s1),
        lh * s6 / s1,
        -m * lh**2 * s7 / (Iz * s1),
        -2 * lh * s5 / s1,
        s3 / (Iz * s1),
    ]
    C = np.zeros((4, 8))
    C[0, 4] = C[1, 5] = C[2, 6] = C[3, 7] = 1.0
    return A, B, C


def augmented_model(p: Vehicle, vx: float):
    """Eq. (B2). Append the six realized forces and apply exact zero-order-hold discretization."""
    A, B, C = reduced_matrices(p, vx)
    tau = max(0.59 / max(abs(float(vx)), 0.5), 0.02)
    continuous = np.zeros((20, 20))
    continuous[:8, :8] = A
    continuous[:8, 8:14] = B
    continuous[8:14, 8:14] = -np.eye(6) / tau
    continuous[8:14, 14:] = np.eye(6) / tau
    discrete = expm(continuous * p.period)
    output = np.zeros((4, 14))
    output[:, :8] = C
    return discrete[:14, :14], discrete[:14, 14:], output
