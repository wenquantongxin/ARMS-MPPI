# SPDX-License-Identifier: Apache-2.0
"""Stationary-obstacle planning and chord-based preview for EA-MPC (Appendix B)."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .model import Vehicle

CLEARANCE = 0.30
SPACING = 0.10


@dataclass(frozen=True)
class LineArcLinePath:
    entry_length: float
    radius: float
    arc_angle: float

    @property
    def arc_length(self) -> float:
        return self.radius * self.arc_angle

    @property
    def s_arc_end(self) -> float:
        return self.entry_length + self.arc_length

    def point(self, s: float) -> tuple[float, float, float]:
        """Return the pose at arc length s with both straights extended indefinitely."""
        R, L = self.radius, self.entry_length
        if s <= L:
            return float(s), 0.0, 0.0
        if s <= self.s_arc_end:
            phi = (s - L) / R
            return float(L + R * np.sin(phi)), float(R - R * np.cos(phi)), float(phi)
        u = s - self.s_arc_end
        a = self.arc_angle
        ex, ey = L + R * np.sin(a), R - R * np.cos(a)
        return float(ex + u * np.cos(a)), float(ey + u * np.sin(a)), float(a)

    def project(self, x: float, y: float) -> float:
        """Arc length of the closest path point (candidates from each segment)."""
        R, L, a = self.radius, self.entry_length, self.arc_angle
        cands = []
        # entry straight (extended backwards)
        s_e = min(x, L)
        cands.append((np.hypot(x - s_e, y), s_e))
        # arc, centre (L, R)
        ang = np.arctan2(x - L, R - y)  # phi measured from the arc start
        if 0.0 <= ang <= a:
            s_a = L + R * ang
            px, py, _ = self.point(s_a)
            cands.append((np.hypot(x - px, y - py), s_a))
        # exit straight (extended forwards)
        ex, ey = L + R * np.sin(a), R - R * np.cos(a)
        u = max((x - ex) * np.cos(a) + (y - ey) * np.sin(a), 0.0)
        px, py = ex + u * np.cos(a), ey + u * np.sin(a)
        cands.append((np.hypot(x - px, y - py), self.s_arc_end + u))
        return float(min(cands)[1])


class SmoothOffsetPath:
    """C2 lateral transitions, reparametrised by actual path arc length.

    Road-station offsets use quintic smoothstep with zero first/second
    derivatives at each knot. A sampled cubic spline supplies a smooth path
    interface with straight extensions at both ends.
    """

    def __init__(self, base, lane_y, stations, offsets, end_station, spacing=SPACING):
        knots = np.asarray(stations, float)
        offsets = np.asarray(offsets, float)
        if len(knots) < 2 or np.any(np.diff(knots) <= 0):
            raise ValueError("Reference stations must increase strictly")
        road = np.arange(-40.0, max(end_station, knots[-1]) + 40.0 + spacing / 2, spacing)
        if base is None:
            reference = np.column_stack([road, np.full(len(road), lane_y), np.zeros(len(road))])
        else:
            reference = np.asarray([base.point(s) for s in road])
        j = np.clip(np.searchsorted(knots, road, side="right") - 1, 0, len(knots) - 2)
        f = np.clip((road - knots[j]) / (knots[j + 1] - knots[j]), 0.0, 1.0)
        blend = f**3 * (10.0 - 15.0 * f + 6.0 * f * f)
        lateral = offsets[j] + blend * (offsets[j + 1] - offsets[j])
        xy = reference[:, :2] + lateral[:, None] * np.column_stack(
            [-np.sin(reference[:, 2]), np.cos(reference[:, 2])]
        )
        self.xy = xy
        self.seg = np.diff(xy, axis=0)
        self.seg2 = np.sum(self.seg * self.seg, axis=1)
        self.arc = np.r_[0.0, np.cumsum(np.sqrt(self.seg2))]
        self.spline = CubicSpline(self.arc, xy, axis=0)
        self.total = float(self.arc[-1])
        self.start_heading = float(reference[0, 2])
        self.end_heading = float(reference[-1, 2])

    def point(self, s):
        if s < 0 or s > self.total:
            end, h = (0, self.start_heading) if s < 0 else (-1, self.end_heading)
            d = s if s < 0 else s - self.total
            p = self.xy[end] + d * np.array([np.cos(h), np.sin(h)])
            return float(p[0]), float(p[1]), h
        p = self.spline(s)
        v = self.spline(s, 1)
        return float(p[0]), float(p[1]), float(np.arctan2(v[1], v[0]))

    def project(self, x, y):
        p = np.array([x, y])
        delta = p - self.xy[:-1]
        f = np.clip(np.sum(delta * self.seg, axis=1) / self.seg2, 0.0, 1.0)
        distance = np.sum((delta - f[:, None] * self.seg) ** 2, axis=1)
        k = int(np.argmin(distance))
        s = float(self.arc[k] + f[k] * (self.arc[k + 1] - self.arc[k]))
        # Refine the nearest segment projection locally with bounded Newton steps.
        lo = self.arc[max(k - 1, 0)]
        hi = self.arc[min(k + 2, len(self.arc) - 1)]
        for _ in range(3):
            q = self.spline(s)
            v = self.spline(s, 1)
            a = self.spline(s, 2)
            den = float(v @ v + (q - p) @ a)
            if den <= 0:
                break
            s = float(np.clip(s - (q - p) @ v / den, lo, hi))
        candidates = [(np.linalg.norm(np.asarray(self.point(s)[:2]) - p), s)]
        for i, h, start, sign in ((0, self.start_heading, 0.0, -1), (-1, self.end_heading, self.total, 1)):
            tangent = np.array([np.cos(h), np.sin(h)])
            d = float((p - self.xy[i]) @ tangent)
            if sign * d > 0:
                candidates.append((np.linalg.norm(p - self.xy[i] - d * tangent), start + d))
        return float(min(candidates)[1])

    def points(self, distances):
        if np.all((distances >= 0.0) & (distances <= self.total)):
            return self.spline(distances)
        return np.asarray([self.point(float(s))[:2] for s in distances])


def _chords(points, stations, lh):
    """Trace the three body chords backwards from the lead projection."""
    reference_points = [points(stations)]
    for distance in (lh, 2 * lh, lh):
        front = reference_points[-1]
        lo, hi = stations - 2 * distance, stations.copy()
        for _ in range(40):
            mid = (lo + hi) / 2
            far = np.linalg.norm(points(mid) - front, axis=1) > distance
            lo, hi = np.where(far, mid, lo), np.where(far, hi, mid)
        stations = (lo + hi) / 2
        reference_points.append(points(stations))
    p = np.asarray(reference_points)
    chords = p[:-1] - p[1:]
    return p, np.arctan2(chords[:, :, 1], chords[:, :, 0])


def tracking_preview(path, poses, lh, velocity_world, Ts, N):
    """Position and heading targets for Eq. (B1) in the current cycle frame."""
    s0 = path.project(poses[0, 0], poses[0, 1])
    tangent = path.point(s0)[2]
    speed = max(0.0, float(velocity_world @ np.array([np.cos(tangent), np.sin(tangent)])))
    stations = s0 + speed * Ts * np.arange(1, N + 1)
    p, heading = _chords(path.points, stations, lh)
    normal = np.array([-np.sin(poses[0, 2]), np.cos(poses[0, 2])])
    y = (p[0] - poses[0, :2]) @ normal
    heading_error = (heading.T - poses[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack([y, heading_error])


def _train_poses(path, stations, lh):
    points, heading = _chords(path.spline, stations, lh)
    centers = np.array([points[0], (points[1] + points[2]) / 2, points[3]])
    return centers, heading


def _bypass_offset(lane_y, knots, minimum, obstacle, length, width, lh):
    """Find a passing offset from the separating-axis gaps of the three module footprints."""
    if abs(float(obstacle[4])) > 1e-12 or obstacle[5] != 0:
        raise ValueError("Expected an axis-aligned rectangle on the open road")
    direction = 1.0 if minimum >= 0 else -1.0
    half_x, half_y = obstacle[2] / 2, obstacle[3] / 2

    def clearance(amplitude):
        path = SmoothOffsetPath(
            None,
            lane_y,
            knots,
            [0.0, direction * amplitude, direction * amplitude, 0.0],
            knots[-1] + 4 * lh,
            SPACING,
        )
        start = path.project(0.0, lane_y)
        ss = np.arange(start, start + knots[-1] + 4 * lh, SPACING)
        centers, heading = _train_poses(path, ss, lh)
        hx = (length * np.abs(np.cos(heading)) + width * np.abs(np.sin(heading))) / 2
        hy = (length * np.abs(np.sin(heading)) + width * np.abs(np.cos(heading))) / 2
        dx = centers[:, :, 0] - obstacle[0]
        dy = centers[:, :, 1] - obstacle[1]
        c = np.cos(heading)
        s = np.sin(heading)
        gaps = np.array(
            [
                np.abs(dx) - hx - half_x,
                np.abs(dy) - hy - half_y,
                np.abs(c * dx + s * dy) - length / 2 - half_x * np.abs(c) - half_y * np.abs(s),
                np.abs(-s * dx + c * dy) - width / 2 - half_x * np.abs(s) - half_y * np.abs(c),
            ]
        )
        return float(np.min(np.max(gaps, axis=0)))

    lo = abs(float(minimum))
    hi = lo
    while clearance(hi) < CLEARANCE:
        hi = max(hi + SPACING, hi * 1.25)
        if hi > knots[1]:
            raise ValueError("The required offset exceeds the available approach length")
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2
        if clearance(mid) < CLEARANCE:
            lo = mid
        else:
            hi = mid
    amplitude = float(np.ceil(hi / SPACING) * SPACING)
    final = clearance(amplitude)
    if final < CLEARANCE:
        raise ValueError("Rounded single-bypass footprint failed geometric reserve")
    return direction * amplitude


def _axles_within_limits(path, vehicle, speed, end_station):
    """Check the no-slip wheel directions and rates on a candidate path."""
    start = path.project(0.0, 0.0)
    ss = np.arange(start, start + end_station + SPACING / 2, SPACING)
    time = (ss - start) / speed
    centers, heading = _train_poses(path, ss, vehicle.lh)
    heading = np.unwrap(heading, axis=1)
    velocity = np.gradient(centers, time, axis=1)
    yaw_rate = np.gradient(heading, time, axis=1)
    vx = np.cos(heading) * velocity[:, :, 0] + np.sin(heading) * velocity[:, :, 1]
    vy = -np.sin(heading) * velocity[:, :, 0] + np.cos(heading) * velocity[:, :, 1]
    axles = 0.5 * vehicle.wheelbase * np.array([1.0, -1.0])
    steer = np.arctan2(vy[:, None, :] + axles[None, :, None] * yaw_rate[:, None, :], vx[:, None, :])
    rates = np.gradient(steer, time, axis=2)
    rate_ratio = np.max(np.abs(rates) / vehicle.steer_rate)
    angle_ratio = np.max(np.abs(steer) / vehicle.steer_limit)
    return max(rate_ratio, angle_ratio) <= 1.0 + 1e-9


def _single_bypass(vehicle, speed, lane_y, minimum, obstacle, length, width):
    """Try the near face, center and far face as starts of the passing plateau."""
    lh = vehicle.lh
    center, half = obstacle[0], obstacle[2] / 2
    tail = center + half + length / 2
    end = tail + 4 * lh
    for onset in (center - half, center, center + half):
        if onset <= 0:
            continue
        knots = [0.0, onset, tail, end]
        offset = _bypass_offset(lane_y, knots, minimum, obstacle, length, width, lh)
        offsets = [0.0, offset, offset, 0.0]
        candidate = SmoothOffsetPath(None, lane_y, knots, offsets, end + 4 * lh)
        if _axles_within_limits(candidate, vehicle, speed, end + 4 * lh):
            return knots, offsets
    raise ValueError("No passing plateau satisfies the axle limits")


def static_reference(vehicle: Vehicle, cfg: dict, env: dict):
    """Build a smooth offset from the road centerline for one or more static obstacles."""
    width, length = cfg["vehicle_width"], cfg["vehicle_length"]
    lh = vehicle.lh
    geometry = np.asarray(env["geometry"], float).reshape(-1, 6)
    lane_y = cfg["lane_y"]
    base = LineArcLinePath(*env["lane_params"][:3]) if cfg["lane_mode"] == 2 else None
    active = geometry
    road = None
    if base is None:
        # Long rectangles on the straight road define the two road edges.
        edge = (geometry[:, 5] == 0) & (np.abs(geometry[:, 4]) < 1e-12) & (geometry[:, 2] > 4 * lh)
        edges, active = geometry[edge], geometry[~edge]
        if len(edges) == 2 and len(active) == 2:
            lower, upper = edges[np.argsort(edges[:, 1])]
            if not lower[1] < lane_y < upper[1]:
                raise ValueError("The two road edges must enclose the lane center")
            road = lower[1] + lower[3] / 2, upper[1] - upper[3] / 2
        elif len(edges) or len(active) != 1:
            raise ValueError("Expected one open-road obstacle or two obstacles between road edges")

    # Appendix B adds separate sagitta margins for the module body and the longest chord.
    sagitta = base.radius - np.sqrt(base.radius**2 - (length / 2) ** 2) if base else 0.0
    chord_margin = base.radius - np.sqrt(base.radius**2 - lh**2) if base else 0.0
    gates = []
    for r in active:
        s = base.project(*r[:2]) if base else float(r[0])
        p = np.asarray(base.point(s) if base else (s, lane_y, 0.0))
        normal = np.array([-np.sin(p[2]), np.cos(p[2])])
        d = float((r[:2] - p[:2]) @ normal)
        side = float(np.sign(d))
        if not side:
            raise ValueError("The obstacle requires a specified passing side")
        half_n = float(r[2] if r[5] == 1 else r[3] / 2)
        half_s = float(r[2] if r[5] == 1 else r[2] / 2)
        bound = d - side * (half_n + width / 2 + CLEARANCE + sagitta + chord_margin)
        target = min(0.0, bound) if side > 0 else max(0.0, bound)
        gates.append((s, half_s, target, bound, side))
    gates.sort(key=lambda g: g[0])
    if base:
        knots, offsets = [0.0], [0.0]
        for station, half, offset, _, _ in gates:
            knots.extend([station - half, station + half])
            offsets.extend([offset, offset])
        knots.append(knots[-1] + 4 * lh)
        offsets.append(0.0)
    elif road:
        lower = max([road[0] - lane_y + width / 2 + CLEARANCE] + [b for *_, b, side in gates if side < 0])
        upper = min([road[1] - lane_y - width / 2 - CLEARANCE] + [b for *_, b, side in gates if side > 0])
        if lower > upper:
            raise ValueError("No shared passing corridor on the straight road")
        offset = 0.0 if lower <= 0.0 <= upper else float((lower + upper) / 2)
        end = gates[-1][0] + gates[-1][1] + length / 2
        knots = [0.0, gates[0][0] - gates[0][1], end, end + 4 * lh]
        offsets = [0.0, offset, offset, 0.0]
    else:
        knots, offsets = _single_bypass(
            vehicle, cfg["v_desire"], lane_y, gates[0][2], active[0], length, width
        )
    return SmoothOffsetPath(base, lane_y, knots, offsets, gates[-1][0] + 40.0)
