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

from .model import Built, build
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
        return {s["id"]: s for s in self.seats}

    @property
    def faces(self) -> dict[str, list[dict]]:
        return {i["id"]: i.get("faces") or [] for i in self.spec.get("instances", [])}

    @property
    def instance_ids(self) -> set[str]:
        return set(self.built.body_of)


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load(spec: dict, options: dict | None = None) -> Assembly:
    insts = spec.get("instances") or []
    poses = {i["id"]: Pose.from_dict(i.get("pose")) for i in insts}
    faces = {i["id"]: i.get("faces") or [] for i in insts}
    grounded = [i["id"] for i in insts if i.get("grounded")] or ([insts[0]["id"]] if insts else [])
    coms = {i["id"]: poses[i["id"]].apply(i.get("com", [0, 0, 0])) for i in insts}
    seats, notes = recognise(poses, faces, grounded, coms)
    model_spec = {"name": spec.get("name", "assembly"),
                  "instances": [{**i, "grounded": i["id"] in grounded} for i in insts],
                  "joints": joints_for_model(seats)}
    built = build(model_spec, options)
    if not insts:
        # An empty assembly is where every project starts: not an error (Ask got "assembly has no
        # instances" as an error and gave up); say what to do instead.
        notes = notes + ["the assembly has no instances yet: place parts with the engine's assembly.instance_add, "
                         "then seat them with seat.suggest"]
    return Assembly(spec, built, [s.to_dict() for s in seats], int(spec.get("revision", 0)), notes + built.warnings)
