"""The body into a MuJoCo spec.

Names: body "wearer.<segment>", joint "wearer.<joint>", site "wearer.<site>", geom "wearer.<segment>__skin".
The knee's two slides follow its hinge through joint equalities (a quartic, body.knee_coupling_generic).
Every hinge also gets a switched-off joint equality "<joint>__drive", the same mechanism model.py gives
assembly seats: a clip or a study prescribes the joint by switching it on and moving its target.

The skin geoms are for drawing and clearance; in M1 they collide with nothing (contype 0). Contact
between the suit and the body arrives with the fitting (M3).
"""

from __future__ import annotations

import mujoco
import numpy as np

from .body import BodyDef
from .loft import loft

PREFIX = "wearer."
_MJT = {"hinge": mujoco.mjtJoint.mjJNT_HINGE, "slide": mujoco.mjtJoint.mjJNT_SLIDE}


def name(x: str) -> str:
    return PREFIX + x


def add_to_spec(spec: mujoco.MjSpec, body: BodyDef, root: str = "fixed", offset=(0.0, 0.0, 0.0),
                skin: bool = True) -> dict:
    """Adds the body under the world. root: "fixed" (the pelvis held where it stands: posing and drag),
    "free" (a free joint) or "driven" (six driven freedoms, for clip playback: wearer_drive.py). Returns {segment: body name, joints: [...]}."""
    off = np.asarray(offset, float)
    created: dict = {"bodies": {}, "joints": [], "coupled": []}
    order = _topo(body)
    mj_bodies = {}
    for sname in order:
        s = body.segments[sname]
        parent = spec.worldbody if s.parent is None else mj_bodies[s.parent]
        porigin = off if s.parent is None else body.segments[s.parent].origin
        b = parent.add_body(name=name(sname))
        b.pos = (s.origin + (off if s.parent is None else 0)) - (porigin if s.parent is not None else 0)
        if s.parent is None:
            b.pos = s.origin + off
        b.mass = s.mass
        b.ipos = s.com - s.origin
        b.inertia = s.inertia
        b.explicitinertial = True
        mj_bodies[sname] = b
        created["bodies"][sname] = b.name
        if s.parent is None and root == "free":
            b.add_freejoint(name=name("root"))
        elif s.parent is None and root == "driven":
            # Six drivable freedoms (slides x y z, then hinges yaw z, roll x, pitch y): each gets a drive like
            # a joint, so the clip moves the pelvis with no lag and the drive forces are the support. A weld to a
            # mocap target lagged and kicked (MuJoCo gives a mocap body no velocity, so the weld's damping braked
            # the pelvis every step). Singular only at a 90 deg roll.
            for nm, kind, ax in (("root_x", "slide", (1, 0, 0)), ("root_y", "slide", (0, 1, 0)),
                                 ("root_z", "slide", (0, 0, 1)), ("root_yaw", "hinge", (0, 0, 1)),
                                 ("root_roll", "hinge", (1, 0, 0)), ("root_pitch", "hinge", (0, 1, 0))):
                rj = b.add_joint(name=name(nm), type=_MJT[kind])
                rj.axis = np.array(ax, float)
                de = spec.add_equality(name=f"{name(nm)}__drive", type=mujoco.mjtEq.mjEQ_JOINT,
                                       objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=name(nm))
                de.active = False
        for j in body.joints:
            if j.segment != sname:
                continue
            mj = b.add_joint(name=name(j.name), type=_MJT[j.kind])
            mj.pos = np.zeros(3)
            mj.axis = j.axis
            mj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            mj.range = np.array(j.range, float)
            mj.solref_limit = np.array([2 * spec.option.timestep, 1.0])
            mj.damping = np.array([0.0, 0.0, 0.0])
            created["joints"].append(j.name)
            if j.coupled_to:
                created["coupled"].append(j)
            elif j.kind == "hinge":
                de = spec.add_equality(name=f"{mj.name}__drive", type=mujoco.mjtEq.mjEQ_JOINT,
                                       objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=mj.name)
                de.active = False
        if skin and s.sections:
            V, F = loft(s.sections)
            mesh = spec.add_mesh(name=f"{name(sname)}__skinmesh")
            mesh.uservert = (V - s.origin - (off if s.parent is None else 0)).reshape(-1)
            mesh.userface = F.reshape(-1)
            g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, name=f"{name(sname)}__skin")
            g.mass = 0
            g.density = 0
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            g.rgba = np.array([0.85, 0.72, 0.62, 1.0])
    for j in created["coupled"]:
        e = spec.add_equality(name=f"{name(j.name)}__couple", type=mujoco.mjtEq.mjEQ_JOINT,
                              objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=name(j.name), name2=name(j.coupled_to))
        d = np.zeros(12)
        d[0:5] = j.polycoef
        e.data = d
    for st in body.sites.values():
        seg = body.segments[st.segment]
        site = mj_bodies[st.segment].add_site(name=name(st.name))
        site.pos = st.pos - seg.origin
        site.quat = st.quat
    return created


def _topo(body: BodyDef) -> list[str]:
    out, seen = [], set()

    def visit(n):
        if n in seen:
            return
        p = body.segments[n].parent
        if p is not None:
            visit(p)
        seen.add(n)
        out.append(n)
    for n in body.segments:
        visit(n)
    return out


def model(body: BodyDef, root: str = "fixed", timestep: float = 1e-3) -> mujoco.MjModel:
    """The body alone, for tests and tools."""
    spec = mujoco.MjSpec()
    spec.modelname = "wearer"
    spec.option.timestep = timestep
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.compiler.degree = False
    add_to_spec(spec, body, root=root)
    stiff = np.array([2 * timestep, 1.0])
    for e in spec.equalities:
        e.solref = stiff
    return spec.compile()
