"""Body-contact tests for the collision definition (B2).

SUMO reports a vehicle's position as the centre of its front bumper, and a
person's position as the person's centre. Headings are math headings
(radians counter-clockwise from +x; see state.builder.sumo_angle_to_psi).
"""

from __future__ import annotations

import numpy as np

EGO_MARGIN = 0.3   # m, added on every side of the ego's body
PED_RADIUS = 0.25  # m


def vehicle_rect(front: np.ndarray, psi: float, length: float, width: float, margin: float = 0.0):
    """Centre, unit axes (forward, left) and half-extents of a vehicle's body rectangle."""
    fwd = np.array([np.cos(psi), np.sin(psi)])
    left = np.array([-fwd[1], fwd[0]])
    centre = np.asarray(front, float) - 0.5 * length * fwd
    return centre, (fwd, left), (0.5 * length + margin, 0.5 * width + margin)


def rects_overlap(r1, r2) -> bool:
    """Separating-axis test for two oriented rectangles from vehicle_rect."""
    c1, axes1, h1 = r1
    c2, axes2, h2 = r2
    d = c2 - c1
    for axis in (*axes1, *axes2):
        p1 = h1[0] * abs(axes1[0] @ axis) + h1[1] * abs(axes1[1] @ axis)
        p2 = h2[0] * abs(axes2[0] @ axis) + h2[1] * abs(axes2[1] @ axis)
        if abs(d @ axis) > p1 + p2:
            return False
    return True


def disc_touches_rect(p: np.ndarray, radius: float, rect) -> bool:
    """True if a disc of the given radius at p intersects the rectangle."""
    c, (fwd, left), (hl, hw) = rect
    d = np.asarray(p, float) - c
    u, v = d @ fwd, d @ left
    du, dv = max(abs(u) - hl, 0.0), max(abs(v) - hw, 0.0)
    return du * du + dv * dv <= radius * radius
