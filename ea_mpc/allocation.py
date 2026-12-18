# SPDX-License-Identifier: Apache-2.0
"""Allocation of one module's longitudinal force, lateral force and yaw moment."""

import numpy as np
from scipy.optimize import lsq_linear

from .model import Vehicle


def _affine_force_model(p: Vehicle, vx, vy, gamma, delta_prev):
    """Use the measured axle angles to rotate wheel forces into the module frame."""
    vx = max(abs(vx), 0.5) * (1.0 if vx >= 0 else -1.0)
    wheels = p.wheel_xy
    G = np.zeros((3, 6))
    g0 = np.zeros(3)
    alpha0 = np.zeros(4)
    for j, (xj, yj) in enumerate(wheels):
        axle = 0 if xj > 0 else 1
        d = delta_prev[axle]
        c, s = np.cos(d), np.sin(d)
        alpha0[j] = (vy + xj * gamma) / vx  # alpha = delta - (vy + l gamma)/vx
        # Torque columns rotate the longitudinal force Q/R. Each steer column
        # accumulates the two lateral forces on the corresponding axle.
        G[0, j] += c / p.R_w
        G[1, j] += s / p.R_w
        G[2, j] += (xj * s - yj * c) / p.R_w
        ca = p.c_alpha_wheel
        G[0, 4 + axle] += -ca * s
        G[1, 4 + axle] += ca * c
        G[2, 4 + axle] += ca * (xj * c + yj * s)
        # constant part from -c_alpha * alpha0
        fy0 = -ca * alpha0[j]
        g0[0] += -fy0 * s
        g0[1] += fy0 * c
        g0[2] += xj * fy0 * c + yj * fy0 * s
    return G, g0, alpha0


def allocate_unit(p: Vehicle, desired, vx, vy, gamma, delta_prev, torque_prev, fy_prev):
    """Fit the module wrench with two shared axle angles and four motor torques."""
    G, g0, alpha0 = _affine_force_model(p, vx, vy, gamma, delta_prev)
    weights = (1 / 500.0**2, 1 / 500.0**2, 1 / (500.0 * 3.25) ** 2)
    WF = np.sqrt(np.asarray(weights))
    rows = [np.diag(WF) @ G]
    rhs = [WF * (desired - g0)]
    # Penalize the wheel slip angle delta_axle(j) - alpha0_j.
    Wa = np.sqrt(1.0 / np.deg2rad(2.0) ** 2)
    Aa = np.zeros((4, 6))
    for j, (xj, _) in enumerate(p.wheel_xy):
        Aa[j, 4 + (0 if xj > 0 else 1)] = 1.0
    rows.append(Wa * Aa)
    rhs.append(Wa * alpha0)
    # torque smoothness rows
    Wq = np.sqrt(1.0 / 5e3**2)
    Aq = np.zeros((4, 6))
    Aq[:, :4] = np.eye(4)
    rows.append(Wq * Aq)
    rhs.append(Wq * torque_prev)
    A_ls = np.vstack(rows)
    b_ls = np.concatenate(rhs)
    # The allocator uses static quarter-weight. The host then enforces a
    # separate torque cap from measured vertical loads at each exchange.
    mu_fz = p.mu * (p.m * 9.81 / 4.0)
    axle_of = np.array([0, 0, 1, 1])

    def linear_fy(u):
        return p.c_alpha_wheel * (u[4 + axle_of] - alpha0)

    def torque_bound(fy):
        # Friction circle, lateral force clipped to the circle itself
        fy_c = np.minimum(np.abs(np.asarray(fy, float).reshape(4)), mu_fz)
        return np.minimum(20000.0, p.R_w * np.sqrt(np.maximum(mu_fz**2 - fy_c**2, 0.0)))

    d_rate = p.steer_rate * p.period
    t_rate = p.torque_rate * p.period
    d_ref = np.clip(delta_prev, -p.steer_limit, p.steer_limit)
    d_lo = np.maximum(-p.steer_limit, d_ref - d_rate)
    d_hi = np.minimum(p.steer_limit, d_ref + d_rate)

    def torque_box(q_hi):
        lb, ub = -q_hi, q_hi
        r_lo, r_hi = torque_prev - t_rate, torque_prev + t_rate
        lb2, ub2 = np.maximum(lb, r_lo), np.minimum(ub, r_hi)
        bad = lb2 > ub2
        if np.any(bad):
            # If the circle is unreachable this cycle, approach it at full rate.
            fixed = np.where(r_lo > q_hi, r_lo, r_hi)
            lb2 = np.where(bad, fixed, lb2)
            ub2 = np.where(bad, fixed, ub2)
        return lb2, ub2

    def solve_box(q_hi):
        t_lo, t_hi = torque_box(q_hi)
        lb = np.concatenate([t_lo, d_lo])
        ub = np.concatenate([t_hi, d_hi])
        # Variables whose box collapses (laterally saturated tire -> zero torque window) are
        # fixed at that value and eliminated from the least-squares problem.
        fixed = ub - lb <= 1e-9
        u = np.zeros(6)
        u[fixed] = 0.5 * (lb[fixed] + ub[fixed])
        free = ~fixed
        if free.any():
            res = lsq_linear(
                A_ls[:, free],
                b_ls - A_ls[:, fixed] @ u[fixed],
                bounds=(lb[free], ub[free]),
                method="bvls",
                max_iter=100,
            )
            u[free] = res.x
            return u, res.success
        return u, True

    # Iterate the friction-circle bound using the lateral forces from this cycle.
    q_hi = torque_bound(fy_prev)
    for _ in range(6):
        u, ok = solve_box(q_hi)
        updated = torque_bound(linear_fy(u))
        if np.max(np.abs(updated - q_hi)) <= 1.0:
            break
        q_hi = updated
    if not ok:
        raise RuntimeError("Wheel allocation did not converge")
    cap = torque_bound(linear_fy(u))
    torque = np.clip(u[:4], -cap, cap)
    torque = np.clip(torque, torque_prev - t_rate, torque_prev + t_rate)
    return np.concatenate([u[4:], torque])
