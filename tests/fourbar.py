"""Planar four-bar in the x-z plane, hinges about world y.

Ground pivots O2 = (0,0,0) and O4 = (d,0,0); crank a, coupler b, rocker c.
Angles are measured from +x towards +z.
"""
import math

import numpy as np

from anvil_motion.spatial import axis_angle_quat, quat_mul
from helpers import box, hinge

D, A, B, C = 0.30, 0.10, 0.28, 0.20
HY = (0.7071067811865476, -0.7071067811865476, 0, 0)  # frame z -> world +y


def rocker_angle(th2: float, branch: int = 1) -> float:
    return _solve(th2, branch)


def _solve(th2, branch):
    px, pz = A * math.cos(th2), A * math.sin(th2)
    # |O4 + c u(th4) - P| = B  ->  (D-px + c cos)^2 + (-pz + c sin)^2 = B^2
    u, v = D - px, -pz
    # 2c(u cos + v sin) = B^2 - c^2 - u^2 - v^2
    rhs = (B * B - C * C - u * u - v * v) / (2 * C)
    R = math.hypot(u, v)
    phi = math.atan2(v, u)
    return phi + branch * math.acos(max(-1.0, min(1.0, rhs / R)))


def rod(id, p0, p1, mass=0.05, w=0.008):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    ang = math.atan2(p1[2] - p0[2], p1[0] - p0[0])
    q = axis_angle_quat([0, -1, 0], ang)  # rotate +x towards +z about -y
    return box(id, (p0 + p1) / 2, (L, w, w), mass, quat=q)


def fourbar_asm(th2=math.radians(60), branch=1):
    th4 = _solve(th2, branch)
    O2, O4 = np.zeros(3), np.array([D, 0, 0])
    P = O2 + A * np.array([math.cos(th2), 0, math.sin(th2)])
    Q = O4 + C * np.array([math.cos(th4), 0, math.sin(th4)])
    return {"instances": [box("ground", (D / 2, 0, -0.02), (D, 0.02, 0.01), 1.0, grounded=True),
                          rod("crank", O2, P), rod("coupler", P, Q), rod("rocker", O4, Q)],
            "joints": [hinge("j2", "ground", "crank", O2, HY), hinge("jP", "crank", "coupler", P, HY),
                       hinge("jQ", "coupler", "rocker", Q, HY), hinge("j4", "ground", "rocker", O4, HY)]}
