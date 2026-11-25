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
# End play (exo-trial M15): real hinges have axial play, and 0.5 mm of it made a hinge "cylindrical".
# A shaft held between two facing stops whose gaps add up to at most END_PLAY_MAX is a hinge (the play
# is named in its text, not simulated, like radial clearance); more, and it slides between the stops.
END_PLAY_MAX = 1.0e-3
# A thread (exo-trial M20): the engine does not model threads, so a tapped hole or a nut shows as a
# coaxial hole SMALLER than the shaft by the tap-drill margin: M4 into 3.3 mm is 17.5 % of the
# radius, M12 into 10.2 mm 15 %, M3 into 2.5 mm 17 %. A tapped hole drawn at nominal size reads as
# a plain fit (zero play) and is not a thread: nothing in the geometry says so.
THREAD_MIN, THREAD_MAX = 0.08, 0.25
NEAR_MAX = 5e-3  # facing stops this far away still bound a sliding seat's travel


@dataclass
class Face:
    inst: str
    ref: str
    type: str
    d: dict  # world-frame geometry


@dataclass
class Seat:
    id: str
    a: str  # the first-named part of the id (sorted); the seat's value is b relative to a
    b: str  # the second-named part. Which part MOVES is `moving` / `other`, not a / b
    kind: str  # hinge | cylindrical | ball | slider | fixed
    frame: Pose  # world, z = the free axis
    clearance: float = 0.0
    fit: str = "clearance"  # clearance | press
    radius: float | None = None
    faces: list[dict] = field(default_factory=list)
    limits: dict | None = None  # along/about z, SI
    notes: list[str] = field(default_factory=list)
    end_play: float = 0.0  # m of axial play a hinge has between its stops (not simulated)
    moving: str = ""  # the part that moves (nearer the free end of the chain), for the plain-words text
    other: str = ""
    old_id: str = ""  # the id before stable ids ("moving/other"), kept as an alias
    aliases: list[dict] = field(default_factory=list)
    fastened: str = ""  # plain words when a thread or a clamp fixes it ("bolted: m4 clamps plate to base")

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
        return {"id": self.id, "a": self.a, "b": self.b, "kind": self.kind, "description": describe_seat(self),
                "frame": self.frame.to_dict(),
                "freedoms": self.freedoms(), "clearance": self.clearance, "fit": self.fit,
                "radius": self.radius, "faces": self.faces, "limits": self.limits, "notes": self.notes,
                "end_play": self.end_play, "moving": self.moving or self.b, "other": self.other or self.a,
                "old_id": self.old_id or None, "aliases": self.aliases, "fastened": self.fastened or None}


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
                                                   "inner": bool(f.get("inner")), "thread": f.get("thread")}))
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
    return clr, f.d["o"], a1, (lo, hi), (float(s1[0]), float(s1[1])), (float(s2[0]), float(s2[1]))


def _apply_axial(seat: "Seat") -> None:
    """Hinge or cylindrical from the axial stops: touching stops (`sides`: +1 blocks +axis travel of the
    moving part, -1 blocks -axis) and facing stops a little way off (`near`: side -> gap). Both sides
    held, with gaps adding up to at most END_PLAY_MAX: a hinge with end play. Otherwise it slides."""
    ax_ = seat._axial
    sides, near = ax_["sides"], {k: v for k, v in ax_["near"].items() if k not in ax_["sides"]}
    lo_t, hi_t = ax_["travel"]
    seat.notes = [n for n in seat.notes if not n.startswith(("end play", "no axial stop"))]
    captured = sides | set(near)
    play = sum(near.values())
    seat.end_play, seat.limits = 0.0, None
    if len(captured) == 2 and play <= END_PLAY_MAX + 1e-9:
        seat.kind = "hinge"
        if play > 0:
            seat.notes.append(f"end play {play * 1e3:.2f} mm: it can slide {play * 1e3:.2f} mm along its axis "
                              "between its stops; simulated as a hinge (the sliding is not simulated)")
            seat.end_play = float(play)
        return
    seat.kind = "cylindrical"
    if 1 in sides:
        hi_t = 0.0
    if -1 in sides:
        lo_t = 0.0
    if 1 in near:
        hi_t = min(hi_t, near[1])
    if -1 in near:
        lo_t = max(lo_t, -near[-1])
    seat.limits = {"min": float(lo_t), "max": float(hi_t)}
    if len(captured) == 2:
        seat.notes.append(f"end play {play * 1e3:.2f} mm, over the {END_PLAY_MAX * 1e3:.0f} mm a hinge "
                          f"allows: it turns and slides {(hi_t - lo_t) * 1e3:.2f} mm along its axis between its stops")
    else:
        seat.notes.append("no axial stop on " + ("either side" if not captured else "one side") +
                          "; it slides along the axis and disengages at the end of the overlap")


def _third_party_stops(seats: list["Seat"], raw, grounded: list[str]) -> None:
    """A moving part's axial stop may be on a THIRD part rigidly tied to the seat's other part (grounded
    with it, or joined by a fixed seat): a plate on a shoulder screw rests on the base the screw is
    threaded into. Pairwise recognition missed those and called the seat sliding until it disengaged."""
    parent: dict[str, str] = {}

    def find(u):
        while parent.get(u, u) != u:
            u = parent[u]
        return u

    def union(u, v):
        parent[find(u)] = find(v)
    for g_ in grounded[1:]:
        union(g_, grounded[0])
    for st in seats:
        if st.kind == "fixed":
            union(st.a, st.b)
    planes = {frozenset((i, j)): fd for i, j, fd in raw}
    for st in seats:
        ctx = getattr(st, "_axial", None)
        if ctx is None or st.kind not in ("hinge", "cylindrical") or len(ctx["sides"]) == 2:
            continue
        ax, b, group = ctx["ax"], st.b, find(st.a)
        changed = False
        for key, fd in planes.items():
            if b not in key:
                continue
            (p_,) = tuple(key - {b}) or (b,)
            if p_ in (st.a, b) or find(p_) != group:
                continue
            for f, g in fd["planes"]:
                if abs(float(np.dot(f.d["n"], ax))) > math.cos(ANG_TOL):
                    sd = int(np.sign(np.dot(f.d["n"] if f.inst == b else g.d["n"], ax)))
                    if sd not in ctx["sides"]:
                        ctx["sides"].add(sd)
                        changed = True
            for f, g, gap in fd.get("near", []):
                if abs(float(np.dot(f.d["n"], ax))) > math.cos(ANG_TOL):
                    sd = int(np.sign(np.dot(f.d["n"] if f.inst == b else g.d["n"], ax)))
                    if sd not in ctx["sides"] and gap < ctx["near"].get(sd, math.inf):
                        ctx["near"][sd] = gap
                        changed = True
        if changed:
            _apply_axial(st)


def _thread_pair(f: Face, g: Face):
    """f outer (shaft), g inner hole smaller by the tap-drill margin, coaxial, overlapping -> axis | None."""
    a1, a2 = f.d["ax"], g.d["ax"]
    if abs(abs(np.dot(a1, a2)) - 1) > 1 - math.cos(ANG_TOL):
        return None
    # a hole the engine tags as threaded ("thread": "M4x0.7") may be drawn at nominal size
    tagged = bool(g.d.get("thread")) and -PRESS_MAX <= g.d["r"] - f.d["r"] <= FIT_MAX
    if not tagged and not (THREAD_MIN <= (f.d["r"] - g.d["r"]) / f.d["r"] <= THREAD_MAX):
        return None
    w = g.d["o"] - f.d["o"]
    if np.linalg.norm(w - np.dot(w, a1) * a1) > LINE_TOL:
        return None
    s1 = f.d["rng"]
    o2 = np.dot(g.d["o"] - f.d["o"], a1)
    s2 = np.sort(o2 + np.sign(np.dot(a1, a2)) * g.d["rng"])
    if min(s1[1], s2[1]) - max(s1[0], s2[0]) <= 1e-6:
        return None
    return f.d["o"], a1


def _plane_gap(f: Face, g: Face) -> float | None:
    """Free space between two facing plane faces whose extents overlap (negative: they interpenetrate),
    or None when they do not face each other."""
    if np.dot(f.d["n"], g.d["n"]) > -math.cos(ANG_TOL):
        return None
    gap = float(np.dot(g.d["o"] - f.d["o"], f.d["n"]))
    if gap < -TOUCH_TOL or gap > NEAR_MAX:
        return None
    # Overlap of the two extents, projected on f's (u, v) axes (bounding boxes: conservative).
    def box(face, ua, va):
        (u0, u1), (v0, v1) = face.d["ext"]
        corners = [face.d["o"] + a * face.d["u"] + b * face.d["v"] for a in (u0, u1) for b in (v0, v1)]
        pu = [np.dot(c - f.d["o"], ua) for c in corners]
        pv = [np.dot(c - f.d["o"], va) for c in corners]
        return min(pu), max(pu), min(pv), max(pv)
    a = box(f, f.d["u"], f.d["v"])
    b = box(g, f.d["u"], f.d["v"])
    if min(a[1], b[1]) - max(a[0], b[0]) > 1e-6 and min(a[3], b[3]) - max(a[2], b[2]) > 1e-6:
        return gap
    return None


def _plane_contact(f: Face, g: Face) -> bool:
    gap = _plane_gap(f, g)
    return gap is not None and abs(gap) <= TOUCH_TOL


def _interval_along(face: Face, d: np.ndarray, origin: np.ndarray) -> tuple[float, float]:
    (u0, u1), (v0, v1) = face.d["ext"]
    pts = [face.d["o"] + a * face.d["u"] + b * face.d["v"] for a in (u0, u1) for b in (v0, v1)]
    s = [float(np.dot(p - origin, d)) for p in pts]
    return min(s), max(s)


def recognise(instances: dict[str, Pose], faces: dict[str, list[dict]], grounded: list[str],
              coms: dict[str, np.ndarray] | None = None, bonds: list[dict] | None = None) -> tuple[list[Seat], list[str]]:
    """instances: id -> world pose; faces: id -> part-frame faces; grounded: ids; coms: id -> world
    centre of mass (for the canonical direction of each seat's axis, see canonical())."""
    wf = {i: world_faces(i, p, faces.get(i, [])) for i, p in instances.items()}
    raw: list[tuple[str, str, dict]] = []  # (i, j, info) unordered pair, info per pair
    notes: list[str] = []
    for i, j in combinations(sorted(instances), 2):
        found: dict = {"cyl": [], "sph": [], "planes": [], "near": [], "thread": []}
        for f in wf[i]:
            for g in wf[j]:
                for x, y in ((f, g), (g, f)):
                    if x.type == "cylinder" and y.type == "cylinder" and not x.d["inner"] and y.d["inner"]:
                        r = _cyl_pair(x, y)
                        if r:
                            found["cyl"].append((x, y, r))
                    if x.type == "cylinder" and y.type == "cylinder" and not x.d["inner"] and y.d["inner"]:
                        th = _thread_pair(x, y)
                        if th:
                            found["thread"].append((x, y, th))
                    if x.type == "sphere" and y.type == "sphere" and not x.d["inner"] and y.d["inner"]:
                        clr = y.d["r"] - x.d["r"]
                        if -PRESS_MAX <= clr <= FIT_MAX and np.linalg.norm(x.d["c"] - y.d["c"]) <= LINE_TOL + max(clr, 0):
                            found["sph"].append((x, y, clr))
                if f.type == "plane" and g.type == "plane":
                    gap = _plane_gap(f, g)
                    if gap is not None and abs(gap) <= TOUCH_TOL:
                        found["planes"].append((f, g))
                    elif gap is not None and gap > TOUCH_TOL:
                        found["near"].append((f, g, gap))
        if found["cyl"] or found["sph"] or found["planes"] or found["thread"]:
            raw.append((i, j, found))

    # Bonds (exo-trial M20): face pairs the project marks bonded or welded (assembly.bonds, engine
    # data, like surface conditions). A bond whose faces do not touch is reported and ignored.
    bonded: list[tuple[str, str, dict, Face, Face]] = []
    for bd in bonds or []:
        i, j = bd.get("instance_a"), bd.get("instance_b")
        if i not in wf or j not in wf:
            notes.append(f"bond {i}/{j}: unknown instance; ignored")
            continue
        fa = [f for f in wf[i] if f.ref in (bd.get("faces_a") or [])]
        fb = [g for g in wf[j] if g.ref in (bd.get("faces_b") or [])]
        touch = [(f, g) for f in fa for g in fb if f.type == "plane" and g.type == "plane" and _plane_contact(f, g)]
        if not touch:
            notes.append(f"bond {i}/{j} ({bd.get('kind', 'bonded')}): faces {bd.get('faces_a')} and {bd.get('faces_b')} "
                         "do not touch flush; ignored")
            continue
        bonded.append((i, j, bd, *touch[0]))

    # Orientation of each seat: "other" is nearer ground in the contact graph.
    adj: dict[str, set] = {k: set() for k in instances}
    for i, j, *_ in bonded:
        adj[i].add(j)
        adj[j].add(i)
    for i, j, fd in raw:
        if fd["cyl"] or fd["sph"] or fd["thread"] or len(_span(fd["planes"])) >= 2:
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
        s._n = counts[base]
        s.old_id = base if s._n == 1 else f"{base}#{s._n}"
        s.moving, s.other = b, a
        seats.append(s)
    for i, j, bd, f, g in bonded:
        kind = bd.get("kind") or "bonded"
        words = f"{kind}: {f.inst}'s {f.ref} to {g.inst}'s {g.ref}"
        st = next((x for x in seats if {x.a, x.b} == {i, j}), None)
        if st is None:
            di, dj = depth.get(i, INF), depth.get(j, INF)
            a, b = (i, j) if (di, i) <= (dj, j) else (j, i)
            st = Seat("", a, b, "fixed", Pose(f.d["o"]), faces=[{"instance": f.inst, "face": f.ref},
                                                                 {"instance": g.inst, "face": g.ref}])
            st.old_id, st._n = f"{b}/{a}", 1
            st.moving, st.other = b, a
            seats.append(st)
        st.kind, st.limits, st.end_play = "fixed", None, 0.0
        st.fastened = words
        st.notes.append(words + "; fixed")
    _clamps(seats, raw, notes)
    _third_party_stops(seats, raw, grounded)
    for st in seats:
        canonical(st, (coms or {}).get(st.b))
        _stable_id(st, st._n, coms or {})
    return seats, notes


def _clamps(seats: list[Seat], raw, notes: list[str]) -> None:
    """A fastener X threaded into T (a tapped part or a nut) whose head sits flush on a part H it passes
    through, with H, the parts between and T touching flush across the axis one to the next, clamps that
    stack: each of those seats on X becomes fixed. A gap anywhere in the stack (a shoulder screw that is
    longer than the link it carries) leaves that part turning on X."""
    planes = {frozenset((i, j)): fd["planes"] for i, j, fd in raw}
    for th in [s for s in seats if s.fit == "thread"]:
        ax = th.frame.rot([0, 0, 1])
        x = th.faces[0]["instance"]  # the shaft (_classify puts the shaft's face first)
        t = th.faces[1]["instance"]
        through = {(s.a if s.b == x else s.b): s for s in seats
                   if x in (s.a, s.b) and s.kind in ("hinge", "cylindrical") and abs(abs(float(np.dot(s.frame.rot([0, 0, 1]), ax))) - 1) < 1e-3}

        def axial(i, j):
            return any(abs(float(np.dot(f.d["n"], ax))) > math.cos(ANG_TOL) for f, _g in planes.get(frozenset((i, j)), []))
        heads = [h for h in through if axial(x, h)]
        for h in heads:
            # breadth-first from the head's part to T over flush axial contacts, through parts X passes through
            prev, q, found = {h: None}, [h], False
            while q and not found:
                u = q.pop(0)
                for v in list(through) + [t]:
                    if v not in prev and axial(u, v):
                        prev[v] = u
                        if v == t:
                            found = True
                            break
                        q.append(v)
            if not found:
                continue
            chain, u = [], prev.get(t)
            while u is not None:
                chain.append(u)
                u = prev[u]
            chain.reverse()
            words = f"bolted: {x} clamps {', '.join(chain)} to {t}"
            for p_ in chain:
                st = through[p_]
                st.kind, st.limits, st.end_play = "fixed", None, 0.0
                st.fastened = words
                st.notes.append(words + "; fixed")
            th.fastened = words
            notes.append(words)
            break


def _stable_id(s: Seat, n: int, coms: dict) -> None:
    """Seat ids that survive grounding changes (exo-trial batch 10: thigh_strut/hip_shaft became
    hip_link/hip_shaft when the grounding changed, and studies naming it broke).
    - id: the two instance ids sorted, joined by "~" (never "/", so an old id can't be mistaken
      for a new one).
    - The seat is re-expressed as the SECOND-named part relative to the first. A hinge's + axis
      points toward that part's centre of mass; a slide's + is where it has more travel.
    - The old "moving/other" id stays an alias with its OLD frame and sign, so an old study gives
      identical numbers (alias_sign maps the joint's value onto the old frame)."""
    p1, p2 = sorted((s.a, s.b))
    s.id = f"{p1}~{p2}" if n == 1 else f"{p1}~{p2}#{n}"
    legacy = s.to_dict()
    legacy["id"] = s.old_id
    z_old = s.frame.rot([0, 0, 1])
    swapped = s.b != p2
    if swapped:
        s.a, s.b = s.b, s.a
        if s.limits:
            s.limits = {"min": -s.limits["max"], "max": -s.limits["min"]}
        canonical(s, coms.get(s.b))
    dot = 1.0 if float(np.dot(z_old, s.frame.rot([0, 0, 1]))) >= 0 else -1.0
    legacy.pop("aliases", None)
    legacy.update({"joint": s.id, "alias_of": s.id, "alias_sign": -dot if swapped else dot})
    s.aliases = [legacy]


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

    if fd.get("thread"):
        x, y, (o, ax) = fd["thread"][0]
        pct = 100 * (x.d["r"] - y.d["r"]) / x.d["r"]
        why = (f"its hole is tagged {y.d['thread']}" if y.d.get("thread") else
               f"its {2 * y.d['r'] * 1e3:.3g} mm hole is {pct:.0f} % under the {2 * x.d['r'] * 1e3:.3g} mm shaft, a tap-drill size")
        seat = Seat("", a, b, "fixed", frame_from_axis(o, ax), radius=float(x.d["r"]), fit="thread",
                    faces=[ref(x), ref(y)], notes=[f"threaded: {x.inst} screws into {y.inst} ({why}); fixed"])
        seat.fastened = f"{x.inst} screws into {y.inst}"
        return seat
    if fd["cyl"]:
        # Merge coaxial pairs (a shaft in two bearings is one hinge).
        x, y, (clr, o, ax, (lo, hi), s1, s2) = fd["cyl"][0]
        lo_all, hi_all = lo, hi
        faces = []
        for x2, y2, (c2, o2, ax2, (l2, h2), _s1, _s2) in fd["cyl"]:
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
        else:
            # Facing stops a little way off on the sides nothing touches: end play (M15).
            near: dict[int, float] = {}
            for f, g, gap in fd.get("near", []):
                if abs(np.dot(f.d["n"], ax)) <= math.cos(ANG_TOL):
                    continue
                sd = int(np.sign(np.dot(f.d["n"] if f.inst == b else g.d["n"], ax)))
                if sd not in sides:
                    near[sd] = min(near.get(sd, math.inf), gap)
            # Travel of the MOVING part b along ax with no stops, from where it sits now: inside the
            # bore it may slide until it reaches either end (a piston); partly in, until it disengages.
            lo_t = min(0.0, s2[0] - s1[0])
            hi_t = max(0.0, s2[1] - s1[1])
            if hi_t - lo_t < 1e-9:
                lo_t, hi_t = s2[0] - s1[1], s2[1] - s1[0]
            if x.inst != b:  # the bore is the moving part: its travel is the shaft's, reversed
                lo_t, hi_t = -hi_t, -lo_t
            seat._axial = {"ax": ax, "travel": (lo_t, hi_t), "sides": set(sides), "near": near}
            _apply_axial(seat)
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


def canonical(seat: Seat, com_b) -> None:
    """Make the sign of a seat's coordinate independent of how the engine happened to orient the
    face (a hole cut from the top has its cylinder axis pointing down; anvil-19 found a piston's
    pos() positive DOWNWARD that way). Rules, in order:
    - a seat that slides (slider, cylindrical): + is the direction with more travel, which is out of a
      closed end, away from a stop;
    - a seat that only turns (hinge): + is right-handed about an axis pointing from the seat toward the
      moving part's centre of mass;
    - a tie keeps the engine's direction."""
    z = seat.frame.rot([0, 0, 1])
    flip = False
    if seat.kind in ("slider", "cylindrical") and seat.limits:
        lo, hi = seat.limits["min"], seat.limits["max"]
        if abs(lo) > abs(hi) + 1e-9:
            flip = True
    elif seat.kind == "hinge" and com_b is not None:
        if float(np.dot(np.asarray(com_b, float) - seat.frame.p, z)) < -1e-9:
            flip = True
    if flip:
        from .spatial import quat_mul
        seat.frame = Pose(seat.frame.p, quat_mul(seat.frame.q, [0.0, 1.0, 0.0, 0.0]))  # 180 deg about x: z -> -z
        if seat.limits:
            seat.limits = {"min": -seat.limits["max"], "max": -seat.limits["min"]}


def joints_for_model(seats: list[Seat]) -> list[dict]:
    out = []
    for s in seats:
        typ = {"hinge": "hinge", "cylindrical": "cylindrical", "ball": "ball", "slider": "slider", "fixed": "fixed"}[s.kind]
        j = {"id": s.id, "type": typ, "a": s.a, "b": s.b, "frame": s.frame.to_dict()}
        if s.limits:
            j["limits"] = s.limits
        out.append(j)
    return out


# ---------------------------------------------------------------- snapping (place.preview)

CAPTURE_DIST = 5e-3  # a dragged shaft within 5 mm of a bore's axis snaps into it
CAPTURE_ANG = math.radians(10)


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion of the smallest rotation taking unit vector a onto b."""
    from .spatial import axis_angle_quat
    c = float(np.clip(np.dot(a, b), -1, 1))
    ax = np.cross(a, b)
    if np.linalg.norm(ax) < 1e-12:
        if c > 0:
            return np.array([1.0, 0, 0, 0])
        ax = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    return axis_angle_quat(ax, math.acos(c))


def snap(moving: str, pose: Pose, faces: dict[str, list[dict]], poses: dict[str, Pose]) -> tuple[Pose, list[dict]] | None:
    """The nearest seated pose for `moving` dropped at `pose`, or None.

    Pass 1: a shaft/bore or ball/socket pair that fits (strict radii; axes within 10 deg and
    5 mm) wins over any flat pair: it is what makes a joint. Pass 2, from that pose: a flat
    face pair whose normal runs along the axis and lies within 5 mm slides the part along the
    axis until flush (a pin's head on the block). With no round pair, the nearest flat pair
    snaps flush on its own.
    """
    first = _snap_best(moving, pose, faces, poses, kinds=("round",))
    if first is None:
        return _snap_best(moving, pose, faces, poses, kinds=("plane",))
    new, on, axis = first
    if axis is not None:
        flush = _snap_best(moving, new, faces, poses, kinds=("plane",), along=axis)
        if flush is not None:
            new, on2, _ = flush
            on = on + on2
    return new, on


def _snap_best(moving, pose, faces, poses, kinds, along=None):
    best = None  # (cost, Pose, seated_on, axis)
    mine = world_faces(moving, pose, faces.get(moving, []))
    for other, op in poses.items():
        if other == moving:
            continue
        theirs = world_faces(other, op, faces.get(other, []))
        for f in mine:
            for g in theirs:
                cand = None
                if "round" in kinds and f.type == "cylinder" and g.type == "cylinder" and f.d["inner"] != g.d["inner"]:
                    shaft, bore = (f, g) if not f.d["inner"] else (g, f)
                    clr = bore.d["r"] - shaft.d["r"]
                    if not (-PRESS_MAX <= clr <= FIT_MAX):
                        continue
                    a_m, a_o = f.d["ax"], g.d["ax"]
                    if np.dot(a_m, a_o) < 0:
                        a_o = -a_o
                    ang = math.acos(float(np.clip(np.dot(a_m, a_o), -1, 1)))
                    if ang > CAPTURE_ANG:
                        continue
                    q = _rot_between(a_m, a_o)
                    rot = Pose([0, 0, 0], q)
                    # rotate the moving part about its own face origin, then shift onto the axis line
                    o_m = f.d["o"]
                    new = Pose(o_m, [1, 0, 0, 0]) * rot * Pose(-o_m, [1, 0, 0, 0]) * pose
                    w = g.d["o"] - o_m
                    shift = w - np.dot(w, a_o) * a_o
                    if np.linalg.norm(shift) > CAPTURE_DIST:
                        continue
                    new = Pose(new.p + shift, new.q)
                    cand = (np.linalg.norm(shift) + 0.01 * ang, new, a_o)
                elif "round" in kinds and f.type == "sphere" and g.type == "sphere" and f.d["inner"] != g.d["inner"]:
                    clr = (g.d["r"] - f.d["r"]) if g.d["inner"] else (f.d["r"] - g.d["r"])
                    if not (-PRESS_MAX <= clr <= FIT_MAX):
                        continue
                    shift = g.d["c"] - f.d["c"]
                    if np.linalg.norm(shift) > CAPTURE_DIST:
                        continue
                    cand = (float(np.linalg.norm(shift)), Pose(pose.p + shift, pose.q), None)
                elif "plane" in kinds and f.type == "plane" and g.type == "plane":
                    n_m, n_o = f.d["n"], g.d["n"]
                    if along is not None and abs(float(np.dot(n_o, along))) < math.cos(ANG_TOL):
                        continue  # after an axis snap only stops along the axis may move it
                    c = float(np.dot(n_m, -n_o))
                    if c < math.cos(CAPTURE_ANG):
                        continue
                    gap = float(np.dot(f.d["o"] - g.d["o"], n_o))
                    if abs(gap) > CAPTURE_DIST:
                        continue
                    q = _rot_between(n_m, -n_o)
                    o_m = f.d["o"]
                    new = Pose(o_m, [1, 0, 0, 0]) * Pose([0, 0, 0], q) * Pose(-o_m, [1, 0, 0, 0]) * pose
                    new = Pose(new.p - gap * n_o, new.q)
                    # only if the faces actually overlap once flush
                    f2 = world_faces(moving, new, [next(x for x in faces[moving] if x["ref"] == f.ref)])[0]
                    if not _plane_contact(f2, g):
                        continue
                    if along is not None:  # keep the axis: translate along it only, no rotation
                        new = Pose(pose.p - gap * n_o, pose.q)
                        f2 = world_faces(moving, new, [next(x for x in faces[moving] if x["ref"] == f.ref)])[0]
                        if not _plane_contact(f2, g):
                            continue
                    cand = (abs(gap) + 0.01 * math.acos(min(1.0, c)), new, None)
                if cand and (best is None or cand[0] < best[0]):
                    best = (cand[0], cand[1], [{"instance": other, "face": g.ref}, {"instance": moving, "face": f.ref}], cand[2])
    if best is None:
        return None
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- suggestions (seat.suggest)

def _freedom_words(kind: str) -> str:
    return {"hinge": "turns", "cylindrical": "turns and slides", "slider": "slides", "ball": "swivels",
            "fixed": "is held fixed"}.get(kind, kind)


def describe_seat(s: "Seat") -> str:
    """A seat in plain words, for people and for Ask's answers."""
    # the bore (or socket) the user cut: the shaft's radius plus the clearance
    r = f"{2 * (s.radius + max(s.clearance, 0.0)) * 1e3:.3g} mm " if s.radius else ""
    what = {"hinge": f"{r}bore", "cylindrical": f"{r}bore", "ball": f"{r}socket", "slider": "channel",
            "fixed": "fit"}.get(s.kind, "seat")
    if s.fastened:
        return s.fastened
    play = f", {s.clearance * 1e3:.3g} mm play" if s.clearance > 0 else (", press fit" if s.fit == "press" else "")
    if s.kind == "hinge" and s.end_play > 0:
        play += f", {s.end_play * 1e3:.3g} mm end play"
    elif s.kind == "cylindrical" and s.limits:
        play += f", sliding {(s.limits['max'] - s.limits['min']) * 1e3:.3g} mm along it"
    return f"{s.moving or s.b} {_freedom_words(s.kind)} in {s.other or s.a}'s {what}{play}"


def suggest(moving: str, faces: dict[str, list[dict]], poses: dict[str, Pose], current: Pose,
            onto: str | None = None, coms: dict | None = None) -> list[dict]:
    """Every way `moving` can be seated in or on the others, wherever it is now: each fitting
    shaft/bore or ball/socket pair gives a pose with the axes aligned (both ways round) and the
    engagement centred, then slid along the axis until a flat stop sits flush (a pin's head on the
    block) if one is in reach without disengaging. Each is verified by recognition. Sorted by how
    little the part has to turn, then move."""
    from .spatial import quat_mul
    mine_part = faces.get(moving, [])
    out = []
    for other, op in poses.items():
        if other == moving or (onto and other != onto):
            continue
        theirs = world_faces(other, op, faces.get(other, []))
        mine = world_faces(moving, current, mine_part)
        for f in mine:
            for g in theirs:
                if f.type != g.type or f.type not in ("cylinder", "sphere") or f.d["inner"] == g.d["inner"]:
                    continue
                clr = (g.d["r"] - f.d["r"]) if g.d["inner"] else (f.d["r"] - g.d["r"])
                if not (-PRESS_MAX <= clr <= FIT_MAX):
                    continue
                cands = []
                if f.type == "sphere":
                    cands.append(Pose(current.p + (g.d["c"] - f.d["c"]), current.q))
                else:
                    for d in (g.d["ax"], -g.d["ax"]):
                        q = _rot_between(f.d["ax"], d)
                        o_m = f.d["o"]
                        rot = Pose(o_m, [1, 0, 0, 0]) * Pose([0, 0, 0], q) * Pose(-o_m, [1, 0, 0, 0]) * current
                        fr = world_faces(moving, rot, [next(x for x in mine_part if x["ref"] == f.ref)])[0]
                        c_f = fr.d["o"] + fr.d["ax"] * (fr.d["rng"][0] + fr.d["rng"][1]) / 2
                        c_g = g.d["o"] + g.d["ax"] * (g.d["rng"][0] + g.d["rng"][1]) / 2
                        cands.append(Pose(rot.p + (c_g - c_f), rot.q))
                for cand in cands:
                    fl: list = []
                    cand = _flush_along_axis(moving, cand, f.ref, faces, poses, other, g, fl)
                    all_p = {**poses, moving: cand}
                    grounded = [k for k in poses if k != moving][:1]
                    seats, _ = recognise(all_p, faces, grounded, coms)
                    mine_seats = [s for s in seats if moving in (s.a, s.b) and other in (s.a, s.b)]
                    if not mine_seats:
                        continue
                    s = mine_seats[0]
                    turn = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(cand.q, current.q))))))
                    out.append({"onto": other, "pose": cand.to_dict(), "kind": s.kind, "clearance": s.clearance,
                                "faces": [{"instance": moving, "face": f.ref}, {"instance": other, "face": g.ref}],
                                "description": describe_seat(s) + (f"; its {fl[0][0]} sits flush on {other}'s {fl[0][1]}" if fl else ""),
                                "flush": ({"face": fl[0][0], "on": fl[0][1]} if fl else None), "seat": s.to_dict(),
                                "turn_deg": round(turn, 2), "move_mm": round(float(np.linalg.norm(cand.p - current.p)) * 1e3, 2)})
    # one per (other, faces, kind, pose rounded): the two directions can land on the same seat
    seen, uniq = set(), []
    # a seat held by a flush stop first (a pin resting on its head), then the least turning and moving
    for c in sorted(out, key=lambda c: (c["flush"] is None, c["turn_deg"], c["move_mm"])):
        key = (c["onto"], c["faces"][1]["face"], c["kind"], tuple(round(x, 4) for x in c["pose"]["pos"]))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def _flush_along_axis(moving: str, pose: Pose, shaft_ref: str, faces, poses, other: str, g: "Face",
                      found: list | None = None) -> Pose:
    """Slide along the bore's axis until a flat face of the moving part sits flush on one of the
    other part's (normals opposed, both along the axis), choosing the smallest slide that keeps the
    shaft engaged. No such pair: the pose is returned unchanged."""
    if g.type != "cylinder":
        return pose
    ax = g.d["ax"]
    mine = world_faces(moving, pose, faces.get(moving, []))
    theirs = world_faces(other, poses[other], faces.get(other, []))
    shaft = next((x for x in mine if x.ref == shaft_ref), None)
    best = None
    for f in mine:
        if f.type != "plane" or abs(float(np.dot(f.d["n"], ax))) < math.cos(ANG_TOL):
            continue
        for h in theirs:
            if h.type != "plane" or float(np.dot(f.d["n"], h.d["n"])) > -math.cos(ANG_TOL):
                continue
            shift = float(np.dot(h.d["o"] - f.d["o"], ax))  # slide along ax that makes them coplanar
            moved = Pose(pose.p + shift * ax, pose.q)
            f2 = world_faces(moving, moved, [next(x for x in faces[moving] if x["ref"] == f.ref)])[0]
            if not _plane_contact(f2, h):
                continue
            if shaft is not None:
                sh = world_faces(moving, moved, [next(x for x in faces[moving] if x["ref"] == shaft_ref)])[0]
                if _cyl_pair(sh, g) is None and _cyl_pair(g, sh) is None:
                    continue  # that slide pulls the shaft out of the bore
            if best is None or abs(shift) < abs(best[0]):
                best = (shift, moved, f.ref, h.ref)
    if best and found is not None:
        found.append((best[2], best[3]))
    return best[1] if best else pose
