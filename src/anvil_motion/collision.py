"""Collision shapes for contact between parts that are not seated in each other.

MuJoCo collides a mesh as its convex hull. That is exact for a convex part and
wrong for a concave one (a bracket, a cup, a block with a slot: a part resting in
the slot would sit on the hull's lid). docs/AB.md measured the options:
- CoACD convex decomposition: 1.4-27 s per concave part, good enough for resting
  and impact contact (tens of micrometres of hull error);
- mesh SDF: 1.8x real time for ONE pair, too slow.

So a concave part collides as its hull at first, while CoACD runs in a background
process; the pieces are cached on disk by mesh hash, and the next load (or run)
uses them. The service announces `assembly.collision_ready` when a part's pieces
land.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONVEX_RATIO = 0.97  # mesh volume / hull volume at or above this: treat as convex (measured parts: cubes 1.0)
THRESHOLD = 0.02  # CoACD concavity threshold, as measured in docs/AB.md


def cache_dir() -> Path:
    d = Path(os.environ.get("ANVIL_MOTION_HOME", Path.home() / ".local/share/anvil-motion")) / "coacd"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mesh_key(vertices, triangles) -> str:
    v = np.round(np.asarray(vertices, float).reshape(-1, 3), 9)
    t = np.asarray(triangles, np.int64).reshape(-1, 3) if triangles is not None else np.zeros((0, 3), np.int64)
    return hashlib.sha256(v.tobytes() + t.tobytes() + str(THRESHOLD).encode()).hexdigest()[:24]


def from_tessellation(tess: dict) -> dict | None:
    """The engine's geometry.tessellate reply -> {vertices, triangles}, duplicates merged."""
    pos = np.asarray(tess.get("positions") or [], float).reshape(-1, 3)
    ind = np.asarray(tess.get("indices") or [], np.int64).reshape(-1, 3)
    if not len(pos) or not len(ind):
        return None
    q = np.round(pos, 9)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    tri = inv.reshape(-1)[ind]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return {"vertices": uniq.tolist(), "triangles": tri.tolist()}


def convexity(vertices, triangles) -> float | None:
    """Mesh volume over hull volume (1 = convex), or None when the mesh is not a closed solid."""
    import trimesh
    m = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(triangles, np.int64), process=True)
    if not m.is_volume:
        return None
    hv = m.convex_hull.volume
    return float(m.volume / hv) if hv > 0 else None


def _decompose(vertices, triangles, key: str) -> str:
    """Worker process: CoACD, written to the cache. Returns the key."""
    import time
    import coacd
    coacd.set_log_level("error")
    t0 = time.perf_counter()
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(vertices, float), np.asarray(triangles, np.int64)), threshold=THRESHOLD)
    pieces = [{"vertices": np.asarray(v, float).tolist(), "triangles": np.asarray(f, np.int64).tolist()} for v, f in parts]
    tmp = cache_dir() / f"{key}.tmp"
    tmp.write_bytes(pickle.dumps(pieces))
    tmp.replace(cache_dir() / f"{key}.pkl")
    _record_time(time.perf_counter() - t0, len(triangles))
    return key


def _record_time(seconds: float, triangles: int) -> None:
    import json
    f = cache_dir() / "timings.json"
    try:
        rows = json.loads(f.read_text()) if f.exists() else []
    except (OSError, ValueError):
        rows = []
    rows = (rows + [{"s": round(seconds, 2), "triangles": triangles}])[-50:]
    try:
        f.write_text(json.dumps(rows))
    except OSError:
        pass


def typical_seconds() -> float:
    """The median of measured decompositions on this machine (10 s before there are any)."""
    import json
    try:
        rows = json.loads((cache_dir() / "timings.json").read_text())
        return float(np.median([r["s"] for r in rows])) if rows else 10.0
    except (OSError, ValueError, KeyError):
        return 10.0


def cached(key: str) -> list[dict] | None:
    f = cache_dir() / f"{key}.pkl"
    return pickle.loads(f.read_bytes()) if f.exists() else None


WORKERS = 2  # CoACD is single-threaded; two leave a 6-core box's other cores for runs and the engine


class Decomposer:
    """Background CoACD workers, started at assembly.load so the pieces are usually ready by Play."""

    def __init__(self):
        self._pool: ProcessPoolExecutor | None = None
        self.pending: dict[str, Future] = {}

    def submit(self, vertices, triangles, key: str) -> Future:
        if key in self.pending:
            return self.pending[key]
        if self._pool is None:
            import multiprocessing as mp
            self._pool = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
        fut = self._pool.submit(_decompose, vertices, triangles, key)
        self.pending[key] = fut
        fut.add_done_callback(lambda f, k=key: self.pending.pop(k, None))
        return fut


_convexity_memo: dict[str, float | None] = {}


def prepare(spec: dict, decomposer: Decomposer | None) -> tuple[list[str], list[tuple[str, str, Future]]]:
    """Give every instance with a collision mesh the best shape available now. Concave parts get
    their cached CoACD pieces, or keep the mesh (MuJoCo's hull) while a decomposition is queued.
    Returns (warnings, [(instance, key, future)] for decompositions started)."""
    warnings: list[str] = []
    started = []
    for inst in spec.get("instances", []):
        col = inst.get("collision")
        if not col or not col.get("vertices") or col.get("pieces"):
            continue
        if not col.get("triangles"):
            continue  # a point cloud: MuJoCo takes its hull, which is all it can mean
        key = mesh_key(col["vertices"], col["triangles"])
        ratio = col.get("convexity")
        if ratio is None:
            # memoised per mesh: Play called prepare two or three times, 250 ms each on three parts
            ratio = _convexity_memo[key] if key in _convexity_memo else convexity(col["vertices"], col["triangles"])
            _convexity_memo[key] = ratio
            if len(_convexity_memo) > 512:
                _convexity_memo.pop(next(iter(_convexity_memo)))
            col["convexity"] = ratio
        if ratio is None:
            warnings.append(f"{inst['id']}: its mesh is not a closed solid; it collides as its convex hull")
            continue
        if ratio >= CONVEX_RATIO:
            continue
        pieces = cached(key)
        if pieces is not None:
            col["pieces"] = pieces
            continue
        if decomposer is None:
            warnings.append(f"{inst['id']} is concave ({100 * ratio:.0f} % of its hull) and collides as its hull "
                            "(no decomposition available)")
            continue
        fut = decomposer.submit(col["vertices"], col["triangles"], key)
        started.append((inst["id"], key, fut))
        warnings.append(f"{inst['id']} is concave ({100 * ratio:.0f} % of its hull): it collides as its convex hull "
                        "until its decomposition finishes (1-30 s, measured; assembly.collision_ready announces it)")
    return warnings, started
