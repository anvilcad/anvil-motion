"""Triangle meshes for the body's surfaces, from a segment's sections (body.py).

Section rows:
  ("z", z, a, b, cx, cy)   an ellipse in the horizontal plane at height z, semi-axes a (x) and b (y),
                           centred at (cx, cy)
  ("x", x, hw, h, _, cy)   a rounded box section across the foot at x: half-width hw, from the floor to
                           height h (the shoe)
"""

from __future__ import annotations

import numpy as np

N_AROUND = 32


def _ring(row, n: int) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    kind = row[0]
    if kind == "z":
        _, z, a, b, cx, cy = row
        return np.c_[cx + a * np.cos(t), cy + b * np.sin(t), np.full(n, z)]
    _, x, hw, h, _u, cy = row
    e = 0.35  # superellipse exponent: a squarish shoe section (trial2's shoe)
    y = hw * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e
    zz = h / 2 + h / 2 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e
    return np.c_[np.full(n, x), cy + y, zz]


def loft(rows: list, n: int = N_AROUND) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (V, 3), triangles (F, 3)), closed, outward normals."""
    rings = [_ring(r, n) for r in rows]
    V = np.vstack(rings + [rings[0].mean(0, keepdims=True), rings[-1].mean(0, keepdims=True)])
    F = []
    m = len(rings)
    for i in range(m - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            F += [[a0, a1, a1 + n], [a0, a1 + n, a0 + n]]
    c0, c1 = m * n, m * n + 1
    for j in range(n):
        F.append([c0, (j + 1) % n, j])
        F.append([c1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n])
    F = np.asarray(F, int)
    # Orientation depends on the direction the rows run; make the volume positive (outward normals).
    if signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    return V, F


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def ring_perimeter(row, n: int = 720) -> float:
    r = _ring(row, n)
    return float(np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1).sum())


def section_sdf(rows: list, local: np.ndarray) -> np.ndarray:
    """Signed distance (m, + outside) from points to a loft of "z" rows, the points given in the same (standing)
    coordinates as the rows. The ellipse at each point's height is interpolated between the rows and the
    point's distance to it is solved exactly in that plane (Newton on the ellipse parameter); the loft's slope
    is neglected (sub-mm near the skin, checked against trimesh in tests). Beyond the loft's ends the vertical
    overshoot is combined in; inside near an end cap, the cap is nearer."""
    Z = np.array([r[1] for r in rows])
    order = np.argsort(Z)
    Z = Z[order]
    A = np.array([r[2] for r in rows])[order]
    B = np.array([r[3] for r in rows])[order]
    CX = np.array([r[4] for r in rows])[order]
    CY = np.array([r[5] for r in rows])[order]
    z = local[:, 2]
    zc = np.clip(z, Z[0], Z[-1])
    a, b = np.interp(zc, Z, A), np.interp(zc, Z, B)
    x, y = local[:, 0] - np.interp(zc, Z, CX), local[:, 1] - np.interp(zc, Z, CY)
    ax, ay = np.abs(x), np.abs(y)
    t = np.arctan2(a * ay, b * ax)
    for _ in range(8):
        ct, st = np.cos(t), np.sin(t)
        F = (a * a - b * b) * ct * st - ax * a * st + ay * b * ct
        dF = (a * a - b * b) * (ct * ct - st * st) - ax * a * ct - ay * b * st
        t = np.clip(t - F / np.where(np.abs(dF) > 1e-12, dF, 1e-12), 0.0, np.pi / 2)
    dist = np.hypot(ax - a * np.cos(t), ay - b * np.sin(t))
    inside = (x / a) ** 2 + (y / b) ** 2 < 1.0
    radial = np.where(inside, -dist, dist)
    dz = np.maximum(Z[0] - z, 0) + np.maximum(z - Z[-1], 0)
    cap = np.minimum(z - Z[0], Z[-1] - z)
    return np.where(dz > 0, np.hypot(np.maximum(radial, 0), dz), np.where(radial < 0, np.maximum(radial, -cap), radial))
