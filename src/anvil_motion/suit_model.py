"""A suit worn by the wearer, as real bodies in the run (CR-motion-4 3.1, M3).

The assembly's "wearer" block carries:

  "suit": {"origin": "kjc_l",                 # a body landmark: the parts' own frame origin lands here (standing)
           "units": "mm", "material": "aluminium-a356-t6-sand",
           "parts": [{"id": "cuff", "stl": ".../o2_cuff.stl", "carrier": "bushing:thigh_l",
                      "stiffness": "low" | "high" | {"trans": [N/m x3], "rot": [N*m/rad x3]}, "damping_ratio": 0.3},
                     {"id": "pack", "stl": [".../o2_greave_u.stl", ...], "carrier": "pin:cuff", "follow": "knee_flex_l",
                      "axis": [0, 1, 0]}]}

Carriers:
- "bushing:<segment>": a free body held to the segment by a 6-DOF linear spring-damper about its standing pose
  (suit_run.py applies it each step). The cuff on the bare thigh.
- "pin:<part>": a hinge on the parent part through the origin, about `axis`, driven to a body joint's angle
  (`follow`). trial2's single-pin knee: the pack turns with the knee about the suit's pin while the body's tibia
  slides on its own knee.

Mass from the mesh volume times the material's density (the shared materials DB, cited per row). The geoms only
draw: suit-body contact is not MuJoCo's (it would collide with the convex hull, and a cuff's hull swallows the
thigh); clearance is measured on the body's own loft (suit_run.py).

Bushing stiffness: Sun, Baček, Kulić et al. 2023 (a leg cuff, measured over users, cuffs and strap pressures):
translation 1926-5654, 188.2-6165, 3655.97-10835 N/m; rotation 28.4-99.6, 6.29-24.6, 17.1-71.8 N*m/rad. "low" and
"high" are the two ends; their axes are taken as the segment's x, y, z in that order, an assumption (the paper's
cuff frame is not mapped to anatomy). Results are meant to be read at both ends.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import trimesh

SUN2023 = {"low": {"trans": [1926.0, 188.2, 3655.97], "rot": [28.4, 6.29, 17.1]},
           "high": {"trans": [5654.0, 6165.0, 10835.0], "rot": [99.6, 24.6, 71.8]}}
SUN2023_SOURCE = ("Sun, Bacek, Kulic, McGinley, Oetomo, Tan 2023, Modelling Physical Human-Robot Interface with "
                  "Different Users, Cuffs, and Strapping Pressures (Table I ranges)")


class SuitError(ValueError):
    pass


def _density(material: str) -> tuple[float, str]:
    from anvil_lang import materials as M
    rec = M.MaterialsDB().get(material)
    props = (rec or {}).get("properties", {})
    r = props.get("density") or props.get("rho")
    if r is None:
        raise SuitError(f"suit: material {material!r} has no density in the materials DB")
    from anvil_lang import units as U
    return float(U.quantity(f"{r['value']} {r['unit']}").to("kg/m**3").magnitude), r.get("source", "")


def load_meshes(part: dict, origin: np.ndarray, scale: float, base: Path | None) -> trimesh.Trimesh:
    if part.get("mesh"):  # resolved from the project through the engine (engine.py): metres, relative to the origin
        m = part["mesh"]
        return trimesh.Trimesh(np.asarray(m["vertices"], float) * scale + origin, np.asarray(m["triangles"], int))
    files = part["stl"] if isinstance(part["stl"], list) else [part["stl"]]
    meshes = []
    for f in files:
        p = Path(f).expanduser()
        if not p.is_absolute() and base is not None:
            p = base / p
        if not p.exists():
            raise SuitError(f"suit part {part['id']}: no file {p}")
        m = trimesh.load(p, force="mesh")
        meshes.append(trimesh.Trimesh(np.asarray(m.vertices) * scale + origin, m.faces))  # merges the STL soup
    return trimesh.util.concatenate(meshes)


SUITS = Path(__file__).resolve().parent / "wearer" / "data" / "suits"


def suits() -> list[dict]:
    """Preset suit configs shipped with motion (wearer/data/suits/*.json), for demos: {id, label, source, note,
    parts: [ids], preset: true}. The source of truth for a user's suit is meant to be their anvil project
    (manager-18, 2026-12-08); a project section is proposed separately."""
    import json
    out = []
    for f in sorted(SUITS.glob("*.json")):
        d = json.loads(f.read_text())
        out.append({"id": d["id"], "label": d.get("label", d["id"]), "source": d.get("source", ""),
                    "note": d.get("note", ""), "parts": [p["id"] for p in d.get("parts", [])], "preset": True})
    return out


def resolve(cfg) -> dict:
    """A suit config, or the id of a named one."""
    import json
    if isinstance(cfg, str):
        f = SUITS / f"{cfg}.json"
        if not f.exists():
            raise SuitError(f"no suit {cfg!r}; suits: {', '.join(s['id'] for s in suits())}")
        return json.loads(f.read_text())
    if not isinstance(cfg, dict):
        raise SuitError("a suit is a config {origin, parts: [...]} or a suit id")
    return cfg


def add_to_spec(spec: mujoco.MjSpec, body, cfg: dict, base: Path | None = None) -> dict:
    """Adds the suit's bodies. Returns {"parts": {id: {...}}} for suit_run."""
    cfg = resolve(cfg)
    origin = np.asarray(body.landmarks[cfg.get("origin", "kjc_l")], float)
    scale = {"mm": 1e-3, "m": 1.0}[cfg.get("units", "mm")]
    rho, rho_src = _density(cfg.get("material", "aluminium-a356-t6-sand"))
    made: dict = {}
    info: dict = {"parts": {}, "origin": origin, "density": rho, "density_source": rho_src,
                  "skin": cfg.get("skin")}  # overrides of suit_run.SKIN (E0, layer thicknesses, ...)
    for part in cfg.get("parts", []):
        pid = part["id"]
        mesh = load_meshes(part, origin, scale, base)
        if part.get("mass_props"):  # the engine's own (the part's material and geometry)
            mpp = part["mass_props"]
            mp = {"mass": float(mpp["mass"]), "center_mass": np.asarray(mpp["com"], float) * scale + origin,
                  "inertia": np.asarray(mpp["inertia"], float)}
            mass_src = part.get("mass_source", "engine part.mass_properties")
        elif not mesh.is_volume:
            try:
                mesh.fill_holes()  # needs networkx, which is optional here
            except ImportError:
                pass
        if part.get("mass_props"):
            pass
        elif mesh.is_volume:
            mesh.density = rho
            mp = mesh.mass_properties
            mass_src = f"mesh volume x {rho:g} kg/m3 ({rho_src})"
            if "mass" in part:
                f = float(part["mass"]) / float(mp["mass"])
                mp = {"mass": float(part["mass"]), "center_mass": mp["center_mass"], "inertia": np.asarray(mp["inertia"]) * f}
                mass_src = f"declared {part['mass']} kg ({part.get('mass_source', 'no source given')}); inertia scaled from the mesh"
        elif "mass" in part:
            # Not a closed volume (trial2's o2_cuff.stl is open): the declared mass spread over the surface by area.
            tri = mesh.triangles
            w = mesh.area_faces / mesh.area_faces.sum()
            c = tri.mean(axis=1)
            M = float(part["mass"])
            com = (w[:, None] * c).sum(0)
            r = c - com
            I = M * (np.eye(3) * (w * (r * r).sum(1)).sum() - (w[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0))
            mp = {"mass": M, "center_mass": com, "inertia": I}
            mass_src = (f"declared {M} kg ({part.get('mass_source', 'no source given')}); the mesh is open, so the "
                        "inertia is the mass spread over its surface")
        else:
            raise SuitError(f"suit part {pid}: its mesh is not a closed volume; give its \"mass\" (kg) and a source")
        kind, *arg = part["carrier"].split(":")
        if kind == "bushing":
            parent, pos = spec.worldbody, np.zeros(3)
        elif kind == "pin":
            if arg[0] not in made:
                raise SuitError(f"suit part {pid}: its pin's parent {arg[0]!r} must come first")
            parent, pos = made[arg[0]], origin - info["parts"][arg[0]]["frame_origin"]
        else:
            raise SuitError(f"suit part {pid}: carrier {part['carrier']!r} is bushing:<segment> or pin:<part>")
        b = parent.add_body(name=f"suit.{pid}")
        frame_origin = origin.copy()  # every part's body frame sits at the suit origin, world-aligned standing
        b.pos = frame_origin if kind == "bushing" else pos
        b.mass = float(mp["mass"])
        b.ipos = np.asarray(mp["center_mass"]) - frame_origin
        I = np.asarray(mp["inertia"])
        b.fullinertia = np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
        b.explicitinertial = True
        if kind == "bushing":
            b.add_freejoint(name=f"suit.{pid}__free")
        else:
            j = b.add_joint(name=f"suit.{pid}__pin", type=mujoco.mjtJoint.mjJNT_HINGE)
            j.axis = np.asarray(part.get("axis", [0, 1, 0]), float)
            j.pos = np.zeros(3)
            de = spec.add_equality(name=f"suit.{pid}__pin__drive", type=mujoco.mjtEq.mjEQ_JOINT,
                                   objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=f"suit.{pid}__pin")
            de.active = False
        m = spec.add_mesh(name=f"suit.{pid}__mesh")
        m.uservert = (np.asarray(mesh.vertices) - frame_origin).reshape(-1)
        m.userface = np.asarray(mesh.faces).reshape(-1)
        g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m.name, name=f"suit.{pid}__geom")
        g.mass = 0
        g.density = 0
        g.contype = 0
        g.conaffinity = 0
        g.rgba = np.array([0.62, 0.65, 0.7, 1.0])
        made[pid] = b
        info["parts"][pid] = {"cfg": part, "mesh_world": mesh, "mass": float(mp["mass"]), "frame_origin": frame_origin,
                              "mass_source": mass_src}
    return info
