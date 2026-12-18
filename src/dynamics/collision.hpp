// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>

#if defined(__CUDACC__)
#define ARMS_GEOMETRY_HD __host__ __device__ inline
#else
#define ARMS_GEOMETRY_HD inline
#endif

namespace arms {
namespace geometry {

struct IntersectionDistance {
    bool hit;
    double distance;
};

// Exact geometry at one pose. Temporal sampling belongs to the caller.
// Rectangle supplies cx, cy, width, height and theta; circle[2] is its radius.
template <class Rectangle>
ARMS_GEOMETRY_HD IntersectionDistance rectangle_circle_distance(const Rectangle &r,
                                                                const double *circle) {
    const double dx = circle[0] - r.cx, dy = circle[1] - r.cy;
    const double c = std::cos(r.theta), s = std::sin(r.theta);
    const double x = c * dx + s * dy, y = -s * dx + c * dy;
    const double sx = x - std::max(-r.width * .5, std::min(r.width * .5, x));
    const double sy = y - std::max(-r.height * .5, std::min(r.height * .5, y));
    const double d = std::sqrt(sx * sx + sy * sy) - circle[2];
    return {d <= 0., std::max(0., d)};
}

} // namespace geometry
} // namespace arms

#undef ARMS_GEOMETRY_HD
