"""
================================================================================
MODUL: ORTAK GEOMETRI VE WEBOTS DONUSUM YARDIMCILARI (TURRET CORE GEOMETRY)
================================================================================
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def rot_matrix_to_axis_angle(R: Sequence[Sequence[float]] | Any) -> str:
    """3x3 donus matrisini Webots VRML eksen-aci (`"x y z angle"`) dizgisine cevirir."""
    trace = R[0][0] + R[1][1] + R[2][2]
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    theta = math.acos(cos_theta)
    if abs(theta) < 1e-4:
        return "0 0 1 0"
    sin_theta = math.sin(theta)
    x = (R[2][1] - R[1][2]) / (2.0 * sin_theta)
    y = (R[0][2] - R[2][0]) / (2.0 * sin_theta)
    z = (R[1][0] - R[0][1]) / (2.0 * sin_theta)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-6:
        return "0 0 1 0"
    return f"{x / norm:.4f} {y / norm:.4f} {z / norm:.4f} {theta:.4f}"


def apply_centered_backlash(cmd_deg: float, prev_out_deg: float, backlash_deg: float) -> float:
    """Merkezlenmis mekanik disli boslugu (backlash) nedensel gozlemci modeli."""
    half = 0.5 * max(0.0, float(backlash_deg))
    cmd = float(cmd_deg)
    out = float(prev_out_deg)
    if half <= 0.0:
        return cmd
    if cmd - out > half:
        return cmd - half
    if cmd - out < -half:
        return cmd + half
    return out


__all__ = ["rot_matrix_to_axis_angle", "apply_centered_backlash"]
