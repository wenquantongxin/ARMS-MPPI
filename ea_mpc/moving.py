# SPDX-License-Identifier: Apache-2.0
"""Moving-obstacle reference updated at each EA-MPC cycle (Appendix B, Table VI)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PolylinePath:
    """A moving polyline parameterized by arc length."""

    xy: np.ndarray  # (n, 2), increasing along travel

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, float)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.total = float(self.s[-1])

    def point(self, s: float) -> tuple[float, float, float]:
        if s <= 0.0:
            d = self.xy[0] + s * np.array([np.cos(self.heading[0]), np.sin(self.heading[0])])
            return float(d[0]), float(d[1]), float(self.heading[0])
        if s >= self.total:
            u = s - self.total
            d = self.xy[-1] + u * np.array([np.cos(self.heading[-1]), np.sin(self.heading[-1])])
            return float(d[0]), float(d[1]), float(self.heading[-1])
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        u = (s - self.s[i]) / max(self.seg_len[i], 1e-12)
        p = self.xy[i] + u * (self.xy[i + 1] - self.xy[i])
        return float(p[0]), float(p[1]), float(self.heading[i])

    def project(self, x: float, y: float) -> float:
        p = np.array([x, y])
        best, best_s = np.inf, 0.0
        for i in range(len(self.seg_len)):
            a, b = self.xy[i], self.xy[i + 1]
            ab = b - a
            denom = float(ab @ ab)
            t = 0.0 if denom <= 1e-15 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + t * ab)))
            if d < best:
                best, best_s = d, float(self.s[i] + t * self.seg_len[i])
        # straight extensions beyond the ends
        for end, sgn in ((0, -1.0), (-1, 1.0)):
            h = self.heading[0] if end == 0 else self.heading[-1]
            dvec = np.array([np.cos(h), np.sin(h)])
            u = float((p - self.xy[end]) @ dvec)
            if u * sgn > 0:
                q = self.xy[end] + u * dvec
                d = float(np.linalg.norm(p - q))
                if d < best:
                    best, best_s = d, float((0.0 if end == 0 else self.total) + u)
        return best_s

    def points(self, distances):
        return np.asarray([self.point(float(s))[:2] for s in distances])


@dataclass(frozen=True)
class YieldPlannerParams:
    d_safe: float = 0.30  # m, lateral clearance to the obstacle edge
    x_margin: float = 0.50  # m, longitudinal margin added to the obstacle extent
    T_plan: float = 3.0  # s, look-ahead for early yielding
    dt_plan: float = 0.025  # s, time resolution of the look-ahead
    slope_max: float = 0.25  # |dy/ds| along the train line
    y_cap: float = 2.5  # m, maximum lateral offset magnitude (lane availability)
    rate_max: float = 1.0  # m/s, maximum change of the profile between control steps
    first_step_s: float = 0.01  # s, nominal step used for the ramp on the first call
    s_ahead: float = 40.0  # m of reference ahead of the lead CG
    s_behind: float = 36.0  # m of reference behind the lead CG (polyline extent for the chord search)
    s_train: float = 25.6  # m from the lead center to the rear edge of the third module
    ds: float = 0.5  # m, profile resolution along the train line


class MovingReference:
    """Predict a rectangular obstacle and limit the slope and rate of the yielding path."""

    def __init__(self, rectangle, velocity, half_width: float, lane_y: float):
        self.rect0 = np.asarray(rectangle, float)
        self.vel = np.asarray(velocity, float)
        self.hw = half_width
        self.p = YieldPlannerParams()
        self.lane_y = lane_y
        self._last_t = None
        n = int(round((self.p.s_ahead + self.p.s_behind) / self.p.ds)) + 1
        self.profile_s = np.linspace(-self.p.s_ahead, self.p.s_behind, n)
        self._last_profile = np.zeros_like(self.profile_s)

    def plan(self, t: float, x_head: float, v: float) -> PolylinePath:
        p = self.p
        v = max(float(v), 0.5)
        s = self.profile_s
        y_req = np.zeros_like(s)
        for tau in np.arange(0.0, p.T_plan + 1e-9, p.dt_plan):
            cx, cy = self.rect0[:2] + self.vel * (t + tau)
            L, W = self.rect0[2:]
            x_lo, x_hi = cx - 0.5 * L - p.x_margin, cx + 0.5 * L + p.x_margin
            y_bottom = cy - 0.5 * W
            x_pts = x_head + v * tau - s  # world x of each train point at t+tau
            hit = (x_pts >= x_lo) & (x_pts <= x_hi) & (s <= p.s_train)  # only points occupied by the train
            if hit.any():
                need = min(0.0, y_bottom - self.hw - p.d_safe - self.lane_y)
                y_req[hit] = np.minimum(y_req[hit], need)
        y = np.clip(y_req, -p.y_cap, 0.0)
        # behind the train the reference simply continues the last occupied value
        tail = s > p.s_train
        if tail.any():
            y[tail] = y[~tail][-1]
        # slope limit along the train line (forward and backward passes)
        step = p.slope_max * p.ds
        for i in range(1, len(y)):
            y[i] = max(y[i], y[i - 1] - step)
        for i in range(len(y) - 2, -1, -1):
            y[i] = max(y[i], y[i + 1] - step)
        dt = p.first_step_s if self._last_t is None else max(t - self._last_t, 1e-6)
        limit = p.rate_max * dt
        y = self._last_profile + np.clip(y - self._last_profile, -limit, limit)
        self._last_profile = y
        self._last_t = t
        return PolylinePath(np.column_stack([x_head - s, self.lane_y + y])[::-1])
