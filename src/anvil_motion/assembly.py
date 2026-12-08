"""An assembly spec -> seats -> MuJoCo model. The one place the pieces meet.

Spec (engine-free form; the engine path fills the same shape from E's methods):

    {"name"?, "revision"?,
     "instances": [{id, part?, pose, grounded?, mass, com, inertia, faces: [...], collision?: {vertices, triangles}}],
     "surfaces": [{instance, face, condition?, mu_kinetic?, mu_static?, source?}]}

Parts are given per instance here for simplicity; with the engine they are fetched per
part and shared by its instances.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .model import AssemblyError, Built, build
from .seats import joints_for_model, recognise
from .spatial import Pose


@dataclass
class Assembly:
    spec: dict
    built: Built
    seats: list[dict]
    revision: int
    warnings: list[str] = field(default_factory=list)

    @property
    def seat_map(self) -> dict[str, dict]:
        out = {s["id"]: s for s in self.seats}
        for s in self.seats:
            for al in s.get("aliases") or []:
                out.setdefault(al["id"], al)
        return out

    @property
    def faces(self) -> dict[str, list[dict]]:
        return {i["id"]: i.get("faces") or [] for i in self.spec.get("instances", [])}

    @property
    def instance_ids(self) -> set[str]:
        return set(self.built.body_of)


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _thrust_pairs(poses, faces, seats) -> tuple[list, list[str]]:
    """Unseated pairs touching flush across the axis of a hinge that holds one of them axially."""
    import math

    import numpy as np

    from .seats import ANG_TOL, _plane_contact, world_faces
    seated = {frozenset((s.a, s.b)) for s in seats}
    hinges = [s for s in seats if s.kind == "hinge"]
    out, notes = [], []
    ids = sorted(poses)
    wf = {i: [f for f in world_faces(i, poses[i], faces.get(i, [])) if f.type == "plane"] for i in ids}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            i, j = ids[x], ids[y]
            if frozenset((i, j)) in seated:
                continue
            for h in hinges:
                mv = h.moving or h.b
                if mv not in (i, j):
                    continue
                ax = h.frame.rot([0, 0, 1])
                hit = any(_plane_contact(f, g) and abs(float(np.dot(f.d["n"], ax))) > math.cos(ANG_TOL)
                          for f in wf[i] for g in wf[j])
                if hit:
                    out.append([i, j])
                    other = j if mv == i else i
                    notes.append(f"{other} touches {mv} flush across the axis of seat {h.id}, which already holds it "
                                 "axially: that contact is simulated without friction (its load would be statically "
                                 "indeterminate)")
                    break
    return out, notes


def _contact_friction(insts, surfaces) -> tuple[dict, list[str]]:
    """Contact friction per instance from its faces' surface records (the highest dry value, or the
    lowest lubricated one); none recorded: frictionless, and the notes say so. Scenery that does not
    collide (a study's context bodies) needs none."""
    insts = [i for i in insts if i.get("context") is None or i.get("collide")]
    from .surfaces import resolve
    by: dict[str, list] = {}
    for s in resolve(surfaces or []):
        mu = s.get("mu_kinetic") if s.get("mu_kinetic") is not None else s.get("mu_static")
        if mu is not None and s.get("instance"):
            lub = any(w in str(s.get("condition") or s.get("record") or "").lower() for w in ("grease", "oil", "lubric"))
            by.setdefault(s["instance"], []).append((float(mu), lub))
    out, missing = {}, []
    for i in insts:
        if i.get("friction") is not None or not i.get("collision"):
            continue
        c = by.get(i["id"])
        if c:
            lub = [m for m, l in c if l]
            out[i["id"]] = min(lub) if lub else max(m for m, _ in c)
        else:
            missing.append(i["id"])
    notes = ([f"contact friction: no surface data for {', '.join(missing)}; their contacts are frictionless "
              "(set a surface condition on their faces for friction)"] if missing else [])
    return out, notes


def expand_collision(insts: list[dict]) -> None:
    """Shorthand for hand-written specs: "collision": {"box": [sx, sy, sz], "centre"?: [x, y, z]} (m,
    the part's own frame) becomes its eight corners. Done in place, so a run's recorded shapes see it."""
    for i in insts:
        col = i.get("collision")
        if isinstance(col, dict) and "box" in col and not col.get("vertices"):
            hx, hy, hz = (float(v) / 2 for v in col["box"])
            cx, cy, cz = (float(v) for v in col.get("centre", [0, 0, 0]))
            col["vertices"] = [[cx + x, cy + y, cz + z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)]


def load(spec: dict, options: dict | None = None) -> Assembly:
    insts = spec.get("instances") or []
    expand_collision(insts)
    poses = {i["id"]: Pose.from_dict(i.get("pose")) for i in insts}
    faces = {i["id"]: i.get("faces") or [] for i in insts}
    grounded = [i["id"] for i in insts if i.get("grounded")] or ([insts[0]["id"]] if insts else [])
    coms = {i["id"]: poses[i["id"]].apply(i.get("com", [0, 0, 0])) for i in insts}
    seats, notes = recognise(poses, faces, grounded, coms, spec.get("bonds") or [])
    # M15: overlapping solids first, by name and place: everything downstream (seats, joints, loops,
    # contacts) misreads them, and the error that surfaces names the symptom.
    from .overlap import describe, find_overlaps
    overlaps = find_overlaps(insts, poses)
    notes = [describe(o) for o in overlaps] + notes
    # M17: a seat between two grounded parts can never move; say so instead of listing it silently.
    for st in seats:
        if st.a in grounded and st.b in grounded and st.kind != "fixed":
            msg = (f"{st.kind} {st.id}: both parts are held in place (grounded), so it cannot "
                   f"{'turn' if st.kind in ('hinge', 'ball') else 'move'}; un-ground one of them")
            st.notes.append(msg)
            notes.append(msg)
    thrust, thrust_notes = _thrust_pairs(poses, faces, seats)
    fric, fric_notes = _contact_friction(insts, spec.get("surfaces", []))
    model_spec = {"name": spec.get("name", "assembly"),
                  "instances": [{**i, "grounded": i["id"] in grounded,
                                 **({"friction": fric[i["id"]]} if i.get("friction") is None and i["id"] in fric else {})}
                                for i in insts],
                  # a seat between two grounded parts gets no joint: neither part moves, and as a joint it
                  # would close a loop and be refused with a message about loops, not about grounding
                  "joints": joints_for_model([st for st in seats if not (st.a in grounded and st.b in grounded)]),
                  "thrust_pairs": thrust,
                  **({"wearer": spec["wearer"]} if spec.get("wearer") else {})}
    notes = notes + thrust_notes + fric_notes
    try:
        built = build(model_spec, options)
    except AssemblyError as e:
        if overlaps:
            raise AssemblyError("; ".join(describe(o) for o in overlaps) + f". (Building the model then failed: {e})") from e
        raise
    if not insts:
        # An empty assembly is where every project starts: not an error (Ask got "assembly has no
        # instances" as an error and gave up); say what to do instead.
        notes = notes + ["the assembly has no instances yet: place parts with the engine's assembly.instance_add, "
                         "then seat each moving part: `anvil motion suggest INSTANCE --apply 0` (lists every fit and "
                         "commits the first), or ask Ask to seat it"]
    sdicts = [s.to_dict() for s in seats]
    for sd, st in zip(sdicts, seats):
        if st.a in grounded and st.b in grounded:
            sd["held"] = True  # both parts grounded: no joint in the model (M17), nothing to read or drive
            for al in sd.get("aliases") or []:
                al["held"] = True
    return Assembly(spec, built, sdicts, int(spec.get("revision", 0)), notes + built.warnings)
