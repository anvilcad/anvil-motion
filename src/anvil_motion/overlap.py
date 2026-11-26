"""Overlapping solids: a screen, not a measurement.

exo-trial M15: a strut overlapping a shaft collar surfaced as "a cylindrical joint that closes a
loop is not supported", a message about the symptom. Two parts that share material are a modelling
error to report first, by name and place.

Method: points just inside part A (area-weighted random surface points moved DEPTH inward along the face normal)
are tested for being inside part B's closed tessellation with the generalised winding number
(Van Oosterom-Strackee solid angles, which tolerate duplicated vertices along face seams).
- Touching faces, a shaft in a zero-clearance bore and press fits (<= 0.05 mm) are not overlaps:
  their inset points stay outside B.
- An overlap thinner than DEPTH, or one that falls between the sampled points, is missed.
- The exact check (a boolean common volume) belongs to the engine.
"""

from __future__ import annotations

import hashlib

import numpy as np

DEPTH = 0.3e-3  # m: shared material thinner than this is not reported
SAMPLES = 600  # sampled points per part
_cache: dict[str, list] = {}


def _world(inst: dict, pose) -> tuple[np.ndarray, np.ndarray] | None:
    col = inst.get("collision") or {}
    v, t = col.get("vertices"), col.get("triangles")
    if not v or len(v) < 4:
        return None
    V = np.asarray(v, float)
    if not t:  # a point cloud: the model collides with its convex hull, so test that
        from scipy.spatial import ConvexHull, QhullError
        try:
            h = ConvexHull(V)
        except QhullError:
            return None
        # orient every hull facet outward (qhull's equations give outward normals)
        T = h.simplices.copy()
        nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        flip = np.einsum("ij,ij->i", nrm, h.equations[:, :3]) < 0
        T[flip] = T[flip][:, ::-1]
        t = T
    W = V @ pose.R.T + pose.p
    return W, np.asarray(t, int)


def _winding(P: np.ndarray, V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Generalised winding number of each point in P against the triangle mesh (V, T)."""
    w = np.zeros(len(P))
    for k in range(0, len(T), 2000):
        tri = V[T[k:k + 2000]]  # (m, 3, 3)
        a = tri[None, :, 0, :] - P[:, None, :]
        b = tri[None, :, 1, :] - P[:, None, :]
        c = tri[None, :, 2, :] - P[:, None, :]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("nmi,nmi->nm", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("nmi,nmi->nm", a, b) * lc + np.einsum("nmi,nmi->nm", b, c) * la
               + np.einsum("nmi,nmi->nm", c, a) * lb)
        w += np.arctan2(det, den).sum(axis=1)
    return w / (2 * np.pi)


def _inset_points(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, float]:
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(n, axis=1)
    ok = area2 > 1e-14
    tri, n, area2 = tri[ok], n[ok], area2[ok]
    n = n / area2[:, None]
    signed_vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6
    outward = 1.0 if signed_vol >= 0 else -1.0
    rng = np.random.default_rng(0)
    pick = rng.choice(len(tri), size=SAMPLES, replace=True, p=area2 / area2.sum())
    r1, r2 = rng.random(SAMPLES), rng.random(SAMPLES)
    s1 = np.sqrt(r1)  # uniform on each triangle
    bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], axis=1)
    pts = np.einsum("nk,nki->ni", bary, tri[pick])
    return pts - outward * DEPTH * n[pick], abs(signed_vol)


def find_overlaps(insts: list[dict], poses: dict) -> list[dict]:
    """[{a, b, points, near_mm}] for each pair of parts sharing material deeper than DEPTH."""
    meshes = {}
    for i in insts:
        if i.get("context") is not None:
            continue  # scenery: a leg through the cuff is the study's business, not a modelling error
        m = _world(i, poses[i["id"]])
        if m is not None:
            meshes[i["id"]] = m
    ids = sorted(meshes)
    key = hashlib.sha1()
    for i in ids:
        key.update(i.encode())
        key.update(np.round(meshes[i][0], 7).tobytes())
        key.update(meshes[i][1].tobytes())
    k = key.hexdigest()
    if k in _cache:
        return _cache[k]
    boxes = {i: (meshes[i][0].min(0), meshes[i][0].max(0)) for i in ids}
    out = []
    for n_a, a in enumerate(ids):
        for b in ids[n_a + 1:]:
            (a0, a1), (b0, b1) = boxes[a], boxes[b]
            if np.any(np.minimum(a1, b1) - np.maximum(a0, b0) <= DEPTH):
                continue
            hits = []
            for x, y in ((a, b), (b, a)):
                P, _ = _inset_points(*meshes[x])
                lo, hi = boxes[y]
                inbox = np.all((P > lo) & (P < hi), axis=1)
                if not inbox.any():
                    continue
                Q = P[inbox]
                w = np.abs(_winding(Q, *meshes[y]))
                hits.append(Q[w > 0.5])
            pts = np.concatenate(hits) if hits else np.zeros((0, 3))
            if len(pts):
                out.append({"a": a, "b": b, "points": int(len(pts)),
                            "near_mm": [round(float(v) * 1e3, 1) for v in pts.mean(0)]})
    _cache[k] = out
    if len(_cache) > 64:
        _cache.pop(next(iter(_cache)))
    return out


def describe(o: dict) -> str:
    x, y, z = o["near_mm"]
    return (f"{o['a']} and {o['b']} overlap: they share material near ({x}, {y}, {z}) mm in world "
            "coordinates. Move one of them (or change a dimension) so they only touch; seats and contacts "
            "between overlapping parts are not reliable")
