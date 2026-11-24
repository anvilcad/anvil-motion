"""Seat recognition: which instances are seated in which, and how they can move.

Input per instance: its world pose and its part's faces (CR-motion-1 section 2,
`geometry.faces`), in the part frame:

    plane:    {ref, type: "plane", origin, normal, u, extent: [[u0, u1], [v0, v1]]}
    cylinder: {ref, type: "cylinder", origin, axis, radius, axial_range: [lo, hi], inner}
    sphere:   {ref, type: "sphere", centre, radius, inner}

`inner` is true when the material is outside the surface (a bore, a socket).
Plane normals point out of the material, so two faces in contact have opposed
normals.

Output: seats [{id, a (other), b (moving), kind, frame, freedoms, clearance, faces, ...}]
and the joint list model.build() takes. The user never sees a seat id; studies do.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .spatial import Pose, frame_from_axis

# Tolerances (metres / radians). A seat is a fit, not an exact CAD coincidence.
FIT_MAX = 0.5e-3  # largest radial clearance that still seats
PRESS_MAX = 0.05e-3  # largest interference that still counts as a press fit
LINE_TOL = 0.2e-3  # axis lines further apart than this (plus the clearance) do not seat
ANG_TOL = math.radians(0.5)
TOUCH_TOL = 0.2e-3  # plane faces closer than this are in contact


@dataclass
class Face:
    inst: str
    ref: str
    type: str
    d: dict  # world-frame geometry


@dataclass
class Seat:
    id: str
    a: str  # the other (nearer ground)
    b: str  # the moving one
    kind: str  # hinge | cylindrical | ball | slider | fixed
    frame: Pose  # world, z = the free axis
    clearance: float = 0.0
    fit: str = "clearance"  # clearance | press
    radius: float | None = None
    faces: list[dict] = field(default_factory=list)
    limits: dict | None = None  # along/about z, SI
    notes: list[str] = field(default_factory=list)

    def freedoms(self) -> list[dict]:
        z = self.frame.rot([0, 0, 1]).tolist()
        o = self.frame.p.tolist()
        rot = {"kind": "rot", "axis": z, "origin": o}
        tr = {"kind": "trans", "axis": z, "origin": o}
        if self.limits and self.kind == "slider":
            tr["range"] = [self.limits["min"], self.limits["max"]]
        if self.limits and self.kind == "cylindrical":
            tr["range"] = [self.limits["min"], self.limits["max"]]
        return {"hinge": [rot], "cylindrical": [rot, tr], "slider": [tr],
                "ball": [{"kind": "rot", "axis": ax, "origin": o} for ax in ([1, 0, 0], [0, 1, 0], [0, 0, 1])],
                "fixed": []}[self.kind]

    def to_dict(self) -> dict:
        return {"id": self.id, "a": self.a, "b": self.b, "kind": self.kind, "frame": self.frame.to_dict(),
                "freedoms": self.freedoms(), "clearance": self.clearance, "fit": self.fit,
                "radius": self.radius, "faces": self.faces, "limits": self.limits, "notes": self.notes}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def world_faces(inst_id: str, pose: Pose, faces: list[dict]) -> list[Face]:
    out = []
    for f in faces:
        t = f.get("type")
        if t == "plane":
            n = _unit(pose.rot(f["normal"]))
            u = _unit(pose.rot(f.get("u") or _any_perp(f["normal"])))
            out.append(Face(inst_id, f["ref"], t, {"o": pose.apply(f["origin"]), "n": n, "u": u, "v": np.cross(n, u),
                                                   "ext": np.asarray(f.get("extent", [[-1e9, 1e9], [-1e9, 1e9]]), float)}))
        elif t == "cylinder":
            out.append(Face(inst_id, f["ref"], t, {"o": pose.apply(f["origin"]), "ax": _unit(pose.rot(f["axis"])),
                                                   "r": float(f["radius"]), "rng": np.asarray(f["axial_range"], float),
                                                   "inner": bool(f.get("inner"))}))
        elif t == "sphere":
            out.append(Face(inst_id, f["ref"], t, {"c": pose.apply(f["centre"]), "r": float(f["radius"]),
                                                   "inner": bool(f.get("inner"))}))
    return out


def _any_perp(n) -> list[float]:
    n = _unit(n)
    x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    return (x / np.linalg.norm(x)).tolist()


def _cyl_pair(f: Face, g: Face):
    """f outer (shaft), g inner (bore). -> (clearance, axis point, axis, overlap [lo, hi] along axis) | None"""
    a1, a2 = f.d["ax"], g.d["ax"]
    if abs(abs(np.dot(a1, a2)) - 1) > 1 - math.cos(ANG_TOL):
        return None
    clr = g.d["r"] - f.d["r"]
    if clr > FIT_MAX or clr < -PRESS_MAX:
        return None
    w = g.d["o"] - f.d["o"]
    off = np.linalg.norm(w - np.dot(w, a1) * a1)
    if off > LINE_TOL + max(clr, 0):
        return None
    # Axial overlap in f's axis coordinate.
    s1 = f.d["rng"]
    o2 = np.dot(g.d["o"] - f.d["o"], a1)
    s2 = np.sort(o2 + np.sign(np.dot(a1, a2)) * g.d["rng"])
    lo, hi = max(s1[0], s2[0]), min(s1[1], s2[1])
    if hi - lo <= 1e-6:
        return None
    return clr, f.d["o"], a1, (lo, hi)


def _plane_contact(f: Face, g: Face) -> bool:
    if np.dot(f.d["n"], g.d["n"]) > -math.cos(ANG_TOL):
        return False
    if abs(np.dot(g.d["o"] - f.d["o"], f.d["n"])) > TOUCH_TOL:
        return False
    # Overlap of the two extents, projected on f's (u, v) axes (bounding boxes: conservative).
    def box(face, ua, va):
        (u0, u1), (v0, v1) = face.d["ext"]
        corners = [face.d["o"] + a * face.d["u"] + b * face.d["v"] for a in (u0, u1) for b in (v0, v1)]
        pu = [np.dot(c - f.d["o"], ua) for c in corners]
        pv = [np.dot(c - f.d["o"], va) for c in corners]
        return min(pu), max(pu), min(pv), max(pv)
    a = box(f, f.d["u"], f.d["v"])
    b = box(g, f.d["u"], f.d["v"])
    return min(a[1], b[1]) - max(a[0], b[0]) > 1e-6 and min(a[3], b[3]) - max(a[2], b[2]) > 1e-6


def _interval_along(face: Face, d: np.ndarray, origin: np.ndarray) -> tuple[float, float]:
    (u0, u1), (v0, v1) = face.d["ext"]
    pts = [face.d["o"] + a * face.d["u"] + b * face.d["v"] for a in (u0, u1) for b in (v0, v1)]
    s = [float(np.dot(p - origin, d)) for p in pts]
    return min(s), max(s)


def recognise(instances: dict[str, Pose], faces: dict[str, list[dict]], grounded: list[str]) -> tuple[list[Seat], list[str]]:
    """instances: id -> world pose; faces: id -> part-frame faces; grounded: ids."""
    wf = {i: world_faces(i, p, faces.get(i, [])) for i, p in instances.items()}
    raw: list[tuple[str, str, dict]] = []  # (i, j, info) unordered pair, info per pair
    notes: list[str] = []
    for i, j in combinations(sorted(instances), 2):
        found: dict = {"cyl": [], "sph": [], "planes": []}
        for f in wf[i]:
            for g in wf[j]:
                for x, y in ((f, g), (g, f)):
                    if x.type == "cylinder" and y.type == "cylinder" and not x.d["inner"] and y.d["inner"]:
                        r = _cyl_pair(x, y)
                        if r:
                            found["cyl"].append((x, y, r))
                    if x.type == "sphere" and y.type == "sphere" and not x.d["inner"] and y.d["inner"]:
                        clr = y.d["r"] - x.d["r"]
                        if -PRESS_MAX <= clr <= FIT_MAX and np.linalg.norm(x.d["c"] - y.d["c"]) <= LINE_TOL + max(clr, 0):
                            found["sph"].append((x, y, clr))
                if f.type == "plane" and g.type == "plane" and _plane_contact(f, g):
                    found["planes"].append((f, g))
        if found["cyl"] or found["sph"] or found["planes"]:
            raw.append((i, j, found))

    # Orientation of each seat: "other" is nearer ground in the contact graph.
    adj: dict[str, set] = {k: set() for k in instances}
    for i, j, fd in raw:
        if fd["cyl"] or fd["sph"] or len(_span(fd["planes"])) >= 2:
            adj[i].add(j)
            adj[j].add(i)
    depth = {g: 0 for g in grounded}
    q = deque(grounded)
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in depth:
                depth[v] = depth[u] + 1
                q.append(v)
    INF = 10 ** 9

    seats: list[Seat] = []
    counts: dict[str, int] = {}
    for i, j, fd in raw:
        di, dj = depth.get(i, INF), depth.get(j, INF)
        a, b = (i, j) if (di, i) <= (dj, j) else (j, i)
        s = _classify(a, b, fd)
        if s is None:
            continue
        base = f"{b}/{a}"
        counts[base] = counts.get(base, 0) + 1
        s.id = base if counts[base] == 1 else f"{base}#{counts[base]}"
        seats.append(s)
    return seats, notes


def _span(planes) -> list[np.ndarray]:
    """Independent contact normals among plane pairs."""
    basis: list[np.ndarray] = []
    for f, _g in planes:
        n = f.d["n"]
        v = n - sum(np.dot(n, e) * e for e in basis)
        if np.linalg.norm(v) > 0.1:
            basis.append(v / np.linalg.norm(v))
    return basis


def _classify(a: str, b: str, fd: dict) -> Seat | None:
    def ref(face: Face) -> dict:
        return {"instance": face.inst, "face": face.ref}

    if fd["cyl"]:
        # Merge coaxial pairs (a shaft in two bearings is one hinge).
        x, y, (clr, o, ax, (lo, hi)) = fd["cyl"][0]
        lo_all, hi_all = lo, hi
        faces = []
        for x2, y2, (c2, o2, ax2, (l2, h2)) in fd["cyl"]:
            faces += [ref(x2), ref(y2)]
            clr = min(clr, c2)
        mid = o + ax * (lo_all + hi_all) / 2
        # Axial stops: plane contacts whose normal is along the axis.
        stops = [(f, g) for f, g in fd["planes"] if abs(np.dot(f.d["n"], ax)) > math.cos(ANG_TOL)]
        sides = {int(np.sign(np.dot(f.d["n"] if f.inst == b else g.d["n"], ax))) for f, g in stops}
        seat = Seat("", a, b, "hinge", frame_from_axis(mid, ax), clearance=float(clr),
                    fit="press" if clr < 0 else "clearance", radius=float(x.d["r"]), faces=faces)
        if clr < 0:
            seat.kind = "fixed"
            seat.notes.append(f"press fit: {(-clr) * 1e6:.0f} um interference; treated as fixed")
        elif len(sides) < 2:
            seat.kind = "cylindrical"
            # Moving part's shaft may slide while it stays engaged: the overlap is the travel.
            seat.limits = {"min": float(lo_all - (lo_all + hi_all) / 2) if 1 not in sides else 0.0,
                           "max": float(hi_all - (lo_all + hi_all) / 2) if -1 not in sides else 0.0}
            seat.notes.append("no axial stop on " + ("either side" if not sides else "one side") +
                              "; it slides along the axis and disengages at the end of the overlap")
        if clr > 0:
            seat.notes.append(f"radial clearance {clr * 1e3:.3f} mm (not simulated as play)")
        return seat
    if fd["sph"]:
        x, y, clr = fd["sph"][0]
        seat = Seat("", a, b, "ball", Pose(y.d["c"]), clearance=float(clr), radius=float(x.d["r"]),
                    fit="press" if clr < 0 else "clearance", faces=[ref(x), ref(y)])
        if clr < 0:
            seat.kind = "fixed"
            seat.notes.append("press fit; treated as fixed")
        return seat
    basis = _span(fd["planes"])
    if len(basis) >= 3:
        return Seat("", a, b, "fixed", Pose(fd["planes"][0][0].d["o"]),
                    faces=[r for f, g in fd["planes"] for r in (ref(f), ref(g))],
                    notes=["boxed in on all sides: fixed"])
    if len(basis) == 2:
        d = _unit(np.cross(basis[0], basis[1]))
        f0 = fd["planes"][0]
        o = f0[0].d["o"]
        # Travel: the moving part's contact faces must stay within the other part's.
        lo, hi = -1e9, 1e9
        for f, g in fd["planes"]:
            mv, st = (f, g) if f.inst == b else (g, f)
            m0, m1 = _interval_along(mv, d, o)
            s0, s1 = _interval_along(st, d, o)
            lo, hi = max(lo, s0 - m0), min(hi, s1 - m1)
        seat = Seat("", a, b, "slider", frame_from_axis(o, d),
                    faces=[r for f, g in fd["planes"] for r in (ref(f), ref(g))])
        if hi > lo and hi < 1e8:
            seat.limits = {"min": float(lo), "max": float(hi)}
            seat.notes.append("travel limited to the channel's length; it leaves the channel beyond that")
        return seat
    return None  # flat resting contact: left to the contact fallback


def joints_for_model(seats: list[Seat]) -> list[dict]:
    out = []
    for s in seats:
        typ = {"hinge": "hinge", "cylindrical": "cylindrical", "ball": "ball", "slider": "slider", "fixed": "fixed"}[s.kind]
        j = {"id": s.id, "type": typ, "a": s.a, "b": s.b, "frame": s.frame.to_dict()}
        if s.limits:
            j["limits"] = s.limits
        out.append(j)
    return out
