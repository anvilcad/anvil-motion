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
