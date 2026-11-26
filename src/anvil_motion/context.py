"""Context bodies: scenery a study places around the mechanism (trial2: a wearer's leg in the clip).

A study's "context" block:

  "context": [{"id": "leg",
               "stl": "scan/leg.stl", "unit": "mm"      # or "box": [0.1, 0.1, 0.4] (m), or "mesh": {vertices, triangles}
               "pose": {"pos": [0, 0, 0.5], "quat": [1, 0, 0, 0]},
               "keyframes": [{"t": 0, "pos": [...], "quat": [...]}, {"t": 1.0, ...}],   # optional
               "collide": false, "color": [0.8, 0.7, 0.6]}]

A context body is never simulated. It sits at its pose or follows its keyframes (position linear,
orientation slerp, held before the first and after the last), and collides with the mechanism only
when "collide" is true. It is recorded and rendered like a part.
STL units: the engine exports STL in millimetres by default, so "unit" defaults to "mm".
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np


class ContextError(ValueError):
    pass


def _len(x, what: str) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    from anvil_lang import units as U
    try:
        return float(U.quantity(str(x)).to("m").magnitude)
    except Exception as e:
        raise ContextError(f"{what}: {x!r} is not a length ({e})") from e


def _pose(p: dict | None, what: str) -> tuple[list, list]:
    p = p or {}
    pos = [_len(v, f"{what}.pos") for v in (p.get("pos") or [0, 0, 0])]
    q = np.asarray(p.get("quat") or [1, 0, 0, 0], float)
    if len(pos) != 3 or q.shape != (4,) or np.linalg.norm(q) < 1e-9:
        raise ContextError(f"{what}: pose is {{pos: [x, y, z], quat: [w, x, y, z]}}")
    return pos, (q / np.linalg.norm(q)).tolist()


def _mesh(c: dict, base: Path | None, what: str) -> dict:
    if "box" in c:
        sx, sy, sz = (_len(v, f"{what}.box") / 2 for v in c["box"])
        V = [[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
        return {"vertices": V}  # a point cloud: collides and renders as its hull, the box
    if "mesh" in c:
        m = c["mesh"]
        return {"vertices": m["vertices"], "triangles": m.get("triangles")}
    if "stl" in c:
        import trimesh
        f = Path(c["stl"]).expanduser()
        if not f.is_absolute() and base is not None:
            f = base / f
        if not f.exists():
            raise ContextError(f"{what}: no STL at {f}")
        unit = c.get("unit", "mm")
        k = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}.get(unit)
        if k is None:
            raise ContextError(f"{what}: unit is mm, cm, m or in, not {unit!r}")
        tm = trimesh.load(str(f), force="mesh")
        return {"vertices": (np.asarray(tm.vertices, float) * k).tolist(), "triangles": np.asarray(tm.faces, int).tolist()}
    raise ContextError(f"{what}: give its shape: box, stl or mesh")


def with_context(spec: dict, study: dict | None, base: Path | None = None) -> dict:
    """The spec with the study's context bodies added as scenery instances (a copy; the input is kept)."""
    ctx = (study or {}).get("context") or []
    if not ctx:
        return spec
    out = copy.copy(spec)
    insts = list(spec.get("instances") or [])
    taken = {i["id"] for i in insts}
    for n, c in enumerate(ctx):
        what = f"context[{n}]"
        cid = c.get("id")
        if not isinstance(cid, str) or not cid:
            raise ContextError(f"{what}: needs an id")
        if cid in taken:
            raise ContextError(f"{what}: id {cid!r} is already a part of the assembly")
        taken.add(cid)
        pos, quat = _pose(c.get("pose"), what)
        keys = []
        for k, kf in enumerate(c.get("keyframes") or []):
            t = kf.get("t")
            if not isinstance(t, (int, float)):
                from anvil_lang import units as U
                t = float(U.quantity(str(t)).to("s").magnitude)
            kp, kq = _pose({"pos": kf.get("pos", pos), "quat": kf.get("quat", quat)}, f"{what}.keyframes[{k}]")
            keys.append([float(t), kp, kq])
        if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
            raise ContextError(f"{what}: keyframe times must increase")
        if keys:
            pos, quat = keys[0][1], keys[0][2]
        inst = {"id": cid, "context": keys, "collide": bool(c.get("collide", False)),
                # a mocap body's mass moves nothing, but MuJoCo's energy totals count it: a 1 kg placeholder
                # moving 40 mm down showed as 0.39 J of energy_balance error
                "pose": {"pos": pos, "quat": quat}, "mass": 1e-9, "com": [0, 0, 0],
                "inertia": [[1e-12, 0, 0], [0, 1e-12, 0], [0, 0, 1e-12]], "faces": [],
                "collision": _mesh(c, base, what)}
        if c.get("color") is not None:
            inst["color"] = [float(x) for x in list(c["color"])[:4]]  # rgb, or rgba with an explicit alpha
        if c.get("friction") is not None:
            inst["friction"] = float(c["friction"])
        insts.append(inst)
    out["instances"] = insts
    return out


def pose_at(keys: list, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Keyframes at time t: position linear, orientation slerp; held outside the keyframes."""
    if t <= keys[0][0]:
        return np.asarray(keys[0][1]), np.asarray(keys[0][2])
    if t >= keys[-1][0]:
        return np.asarray(keys[-1][1]), np.asarray(keys[-1][2])
    k = next(i for i in range(len(keys) - 1) if keys[i][0] <= t <= keys[i + 1][0])
    (t0, p0, q0), (t1, p1, q1) = keys[k], keys[k + 1]
    s = (t - t0) / (t1 - t0)
    p = (1 - s) * np.asarray(p0) + s * np.asarray(p1)
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = (1 - s) * q0 + s * q1
    else:
        th = np.arccos(dot)
        q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    return p, q / np.linalg.norm(q)
