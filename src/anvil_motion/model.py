"""Assembly spec -> MuJoCo model.

The assembly spec is what motion receives from the engine (CONTRACT section
"Assembly", CR-motion-1), already resolved to SI numbers in WORLD coordinates
at the assembled pose:

    instances: [{id, pose: {pos, quat}, mass, com, inertia (3x3 about com, instance frame),
                 grounded?, collision?: {vertices: [[x,y,z]...], triangles?: [[i,j,k]...]}}]
    joints:    [{id, type, a: instance id (parent side), b: instance id,
                 frame: {pos, quat}  (world; z is the joint axis),
                 limits?: {min, max} (rad or m; for planar/cylindrical the rotation range),
                 damping?, frictionloss?}]

Joints form a graph. A spanning tree from the grounded instances becomes MuJoCo's
body tree; every joint left over closes a loop and becomes an equality constraint
(connect for hinge and ball, weld for fixed). An instance not reachable from ground
gets a free joint: a projectile is just an unjointed part.

There is no actuator here. Forces come from motion studies (study.py).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from .spatial import Pose

JOINT_TYPES = ("fixed", "hinge", "slider", "ball", "cylindrical", "planar")
# MuJoCo joints created per assembly joint, in qpos order, with the axis in the joint frame.
_MJ = {
    "hinge": [("hinge", (0, 0, 1))],
    "slider": [("slide", (0, 0, 1))],
    "ball": [("ball", (0, 0, 1))],
    "cylindrical": [("slide", (0, 0, 1)), ("hinge", (0, 0, 1))],
    "planar": [("slide", (1, 0, 0)), ("slide", (0, 1, 0)), ("hinge", (0, 0, 1))],
    "fixed": [],
}
_MJTYPE = {"hinge": mujoco.mjtJoint.mjJNT_HINGE, "slide": mujoco.mjtJoint.mjJNT_SLIDE,
           "ball": mujoco.mjtJoint.mjJNT_BALL, "free": mujoco.mjtJoint.mjJNT_FREE}
# Distance between the two connect points that pin a loop-closing hinge's axis.
_HINGE_SPAN = 0.05
CONTACT_TIMECONST = 0.0  # s; 0 = 2*timestep, MuJoCo's stable minimum


class AssemblyError(Exception):
    def __init__(self, message: str, kind: str = "validation", where: str | None = None):
        super().__init__(message)
        self.kind = kind
        self.where = where


@dataclass
class JointMap:
    id: str
    type: str
    mj_joints: list[int] = field(default_factory=list)  # MuJoCo joint ids
    loop: bool = False
    eq: list[int] = field(default_factory=list)  # equality ids when loop-closing
    child: str | None = None


@dataclass
class Built:
    model: mujoco.MjModel
    spec: mujoco.MjSpec
    body_of: dict[str, int]  # instance id -> body id
    joints: dict[str, JointMap]
    free: list[str]  # instances with a free joint
    rest: dict[str, Pose]  # assembled world pose per instance
    warnings: list[str]
    context: dict = field(default_factory=dict)  # context body id -> keyframes [(t, pos, quat)] (study "context")
    wearer: Any = None  # wearer.BodyDef when the assembly carries a wearer (CR-motion-4)
    wearer_cfg: dict = field(default_factory=dict)  # the assembly's "wearer" block (profile, root, motion)
    suit: Any = None  # suit_model.add_to_spec's info when the wearer wears a suit (CR-motion-4 M3)

    def joint_qadr(self, jid: str) -> list[tuple[int, int, int]]:
        """[(mj joint id, qpos adr, dof adr)] for an assembly joint."""
        m = self.model
        return [(j, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])) for j in self.joints[jid].mj_joints]


def _num(v: Any, where: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise AssemblyError(f"{where}: expected a number in SI units, got {v!r}", where=where) from None


def build(asm: dict, options: dict | None = None) -> Built:
    options = options or {}
    insts = {i["id"]: i for i in asm.get("instances", [])}
    joints = asm.get("joints", [])
    warnings: list[str] = []
    for j in joints:
        w = f"joint {j.get('id')}"
        if j.get("type") not in JOINT_TYPES:
            raise AssemblyError(f"{w}: unknown type {j.get('type')!r}; one of {', '.join(JOINT_TYPES)}", where=w)
        for side in ("a", "b"):
            if j.get(side) not in insts:
                raise AssemblyError(f"{w}: {side} = {j.get(side)!r} is not an instance", where=w)
        if j["a"] == j["b"]:
            raise AssemblyError(f"{w}: joins an instance to itself", where=w)

    rest = {k: Pose.from_dict(v.get("pose")) for k, v in insts.items()}
    # Context bodies (a study's "context": a wearer's leg, a table) are scenery: kinematic, never simulated
    ctx_ids = [k for k, v in insts.items() if v.get("context") is not None]
    grounded = [k for k, v in insts.items() if v.get("grounded") and k not in ctx_ids]
    if not grounded and len(insts) > len(ctx_ids):
        # The first instance is grounded by default (the app's rule, too).
        grounded = [next(k for k in insts if k not in ctx_ids)]
        warnings.append(f"no instance grounded; grounding {grounded[0]}")

    # Spanning tree, breadth first from ground, so loops close as far from ground as possible.
    adj: dict[str, list[dict]] = {k: [] for k in insts}
    for j in joints:
        adj[j["a"]].append(j)
        adj[j["b"]].append(j)
    parent: dict[str, tuple[str | None, dict | None]] = {g: (None, None) for g in grounded}
    tree: set[str] = set()
    q = deque(grounded)
    while q:
        u = q.popleft()
        for j in adj[u]:
            v = j["b"] if j["a"] == u else j["a"]
            if v in parent:
                continue
            parent[v] = (u, j)
            tree.add(j["id"])
            q.append(v)
    free = [k for k in insts if k not in parent and k not in ctx_ids]

    spec = mujoco.MjSpec()
    spec.modelname = str(asm.get("name", "assembly"))
    spec.option.timestep = float(options.get("timestep", 1e-3))
    g = options.get("gravity", [0, 0, -9.81])
    spec.option.gravity = np.asarray(g, float)
    integ = options.get("integrator", "implicitfast")
    spec.option.integrator = {"Euler": mujoco.mjtIntegrator.mjINT_EULER,
                              "RK4": mujoco.mjtIntegrator.mjINT_RK4,
                              "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                              "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[integ]
    # Mass properties are given; never let MuJoCo infer them from geoms.
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.compiler.degree = False  # MjSpec defaults to degrees for joint ranges; we are SI

    bodies: dict[str, Any] = {}
    jmaps: dict[str, JointMap] = {j["id"]: JointMap(j["id"], j["type"]) for j in joints}
    pending_mj: list[tuple[str, int, str]] = []  # (assembly joint, index, mj joint name)

    def add_body(inst_id: str, under, parent_pose: Pose):
        inst = insts[inst_id]
        b = under.add_body(name=inst_id)
        rel = parent_pose.inv() * rest[inst_id]
        b.pos = rel.p
        b.quat = rel.q
        w = f"instance {inst_id}"
        mass = _num(inst.get("mass"), f"{w}.mass")
        if mass <= 0:
            raise AssemblyError(f"{w}: mass must be positive, got {mass}", where=w)
        b.mass = mass
        b.ipos = np.asarray(inst.get("com", [0, 0, 0]), float)
        I = np.asarray(inst.get("inertia"), float).reshape(3, 3)
        if not np.allclose(I, I.T, rtol=1e-6, atol=1e-12):
            raise AssemblyError(f"{w}: inertia tensor is not symmetric", where=w)
        ev = np.linalg.eigvalsh(I)
        if ev.min() <= 0 or ev[0] + ev[1] < ev[2] * (1 - 1e-6):
            raise AssemblyError(f"{w}: inertia tensor is not physical (principal moments {ev.tolist()})", where=w)
        b.fullinertia = np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
        b.explicitinertial = True
        col = inst.get("collision")
        if col and (col.get("pieces") or col.get("vertices")):
            # A concave part arrives as convex pieces (collision.py, CoACD); anything else is one mesh,
            # which MuJoCo collides as its convex hull.
            shapes = col.get("pieces") or [col]
            for n, sh in enumerate(shapes):
                mesh = spec.add_mesh(name=f"{inst_id}__mesh{n}")
                mesh.uservert = np.asarray(sh["vertices"], float).reshape(-1)
                if sh.get("triangles"):
                    mesh.userface = np.asarray(sh["triangles"], int).reshape(-1)
                geom = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, name=f"{inst_id}__geom{n}")
                geom.mass = 0
                geom.density = 0
                # Contact friction comes from data (the instance's "friction", set by assembly.load from
                # the faces' surface records) or is zero: a hard-coded 0.8 once held a thigh strut still
                # with friction nobody had chosen (exo-trial F12).
                mu_c = float(inst.get("friction") or 0.0)
                geom.friction = np.array([mu_c, 0.005, 0.0001])
                # Frictionless means a normal-only contact (condim 1): MuJoCo's pyramidal cone with
                # mu = 0 is degenerate, and a ball resting in a slot was thrown out at 247 m/s with it.
                # (Two geoms combine by the larger condim, so a frictional partner still gets friction.)
                geom.condim = 1 if mu_c == 0.0 else 3
                # Stiffer than MuJoCo's default 0.02 s: a 70 g ball landing at 3 m/s sank 2.3 mm with it.
                geom.solref = np.array([max(CONTACT_TIMECONST, 2 * spec.option.timestep), 1.0])
                if inst.get("context") is not None and not inst.get("collide"):
                    geom.contype = 0  # scenery that collides only when the study asks
                    geom.conaffinity = 0
        bodies[inst_id] = b
        return b

    # Grounded instances are children of the world with no joint.
    world = spec.worldbody
    order: list[str] = []
    q = deque(grounded)
    seen = set(grounded)
    for gid in grounded:
        add_body(gid, world, Pose())
    while q:
        u = q.popleft()
        order.append(u)
        for j in adj[u]:
            v = j["b"] if j["a"] == u else j["a"]
            if v in seen or parent.get(v, (None, None))[1] is not j:
                continue
            seen.add(v)
            b = add_body(v, bodies[u], rest[u])
            jm = jmaps[j["id"]]
            jm.child = v
            # Joint frame in the child body's frame. If the tree walks the joint from b
            # to a (b is nearer ground), the motion is the same; only the sign of the
            # coordinate flips, which we record so angle(j) keeps meaning "b relative to a".
            jf = rest[v].inv() * Pose.from_dict(j.get("frame"))
            for k, (kind, axis) in enumerate(_MJ[j["type"]]):
                mj = b.add_joint(name=f"{j['id']}__{k}", type=_MJTYPE[kind])
                mj.pos = jf.p
                mj.axis = jf.rot(axis)
                lim = j.get("limits")
                # Which MuJoCo joint the seat's limits belong to: a hinge's turn, a slider's or a
                # cylindrical seat's SLIDE (seats.py gives cylindrical limits along the axis). This once
                # put a cylindrical seat's slide limits on its rotation: a seated pin then fell out of
                # its bore while seat_limits reported it resting (found by anvil-19, end to end).
                limited_kind = {"hinge": "hinge", "slider": "slide", "cylindrical": "slide"}.get(j["type"])
                if lim and kind == limited_kind:
                    lo, hi = _num(lim.get("min"), f"joint {j['id']}.limits.min"), _num(lim.get("max"), f"joint {j['id']}.limits.max")
                    if j["a"] != u:  # walked b -> a: coordinates flip sign
                        lo, hi = -hi, -lo
                    mj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                    mj.range = np.array([lo, hi])
                    # Stiff stop: the default solref (0.02 s) let a 23 g pin sink 0.37 mm into its head stop.
                    mj.solref_limit = np.array([2 * spec.option.timestep, 1.0])
                elif lim and j["type"] == "ball":
                    warnings.append(f"joint {j['id']}: ball joint limits are not applied yet")
                # MuJoCo 4 stores damping as a 3-vector (linear term first).
                mj.damping = np.array([float(j.get("damping", 0.0)), 0.0, 0.0])
                mj.frictionloss = float(j.get("frictionloss", 0.0))
                pending_mj.append((j["id"], k, mj.name))
                if kind in ("hinge", "slide"):
                    # A switched-off joint constraint per freedom: a study's {"prescribe": expr, "on": seat}
                    # switches it on and moves its target every step; its force is the drive it took.
                    # (MuJoCo: joint1 - qpos0 = data[0] with no joint2; qpos0 is the assembled pose.)
                    de = spec.add_equality(name=f"{mj.name}__drive", type=mujoco.mjtEq.mjEQ_JOINT,
                                           objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=mj.name)
                    de.active = False
            if j["a"] != u:
                jm.flipped = True  # type: ignore[attr-defined]
            q.append(v)
    for fid in free:
        b = add_body(fid, world, Pose())
        b.add_freejoint(name=f"{fid}__free")
    for cid in ctx_ids:
        b = add_body(cid, world, Pose())
        b.mocap = True  # moved by its keyframes each step (run.py), never by forces

    # Loop closures.
    pending_eq: list[tuple[str, str]] = []
    for j in joints:
        if j["id"] in tree:
            continue
        if j["a"] in free or j["b"] in free:
            continue  # cannot happen: a jointed instance is reachable
        jm = jmaps[j["id"]]
        jm.loop = True
        fr = Pose.from_dict(j.get("frame"))
        pa, pb = rest[j["a"]], rest[j["b"]]
        if j["type"] == "hinge":
            pts = [fr.p, fr.apply([0, 0, _HINGE_SPAN])]
        elif j["type"] == "ball":
            pts = [fr.p]
        elif j["type"] == "fixed":
            pts = None
        else:
            raise AssemblyError(f"joint {j['id']}: a {j['type']} joint that closes a loop is not supported yet; "
                                "make it part of the tree by grounding differently, or use hinge/ball/fixed", "not_supported", f"joint {j['id']}")
        if pts is None:
            e = spec.add_equality(name=f"{j['id']}__weld", type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=j["a"], name2=j["b"])
            # relpose quat all-zero: the compiler takes the relative pose at qpos0, which is
            # the assembled pose by construction.
            d = np.zeros(12)
            d[10] = 1.0  # torquescale
            e.data = d
            pending_eq.append((j["id"], e.name))
            continue
        for k, p in enumerate(pts):
            e = spec.add_equality(name=f"{j['id']}__c{k}", type=mujoco.mjtEq.mjEQ_CONNECT,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=j["a"], name2=j["b"])
            # MuJoCo 4 eq data: [anchor in body1 (3), anchor in body2 (3, filled by the
            # compiler at qpos0 = the assembled pose), ..., torquescale at 10].
            d = np.zeros(12)
            d[0:3] = pa.inv().apply(p)
            d[10] = 1.0
            e.data = d
            pending_eq.append((j["id"], e.name))
        if j.get("limits"):
            warnings.append(f"joint {j['id']}: closes a loop; its limits are not enforced (limits apply to tree joints)")
        warnings.append(f"joint {j['id']}: closes a loop and is solved as a constraint (soft, see residual in checks)")

    # Jointed pairs never collide with each other: their meshes touch at the mating faces by design.
    for j in joints:
        if insts[j["a"]].get("collision") and insts[j["b"]].get("collision"):
            spec.add_exclude(bodyname1=j["a"], bodyname2=j["b"])

    # Thrust pairs (assembly.load finds them): a part flush on another across the axis of a hinge that
    # already holds it axially. Their contact load is statically indeterminate (the hinge's stops and
    # the face share it however the solver likes), so they keep a normal-only contact and no friction.
    for pa, pb in asm.get("thrust_pairs", []):
        ga = [g for g in range(len((insts[pa].get("collision") or {}).get("pieces") or [1]))]
        gb = [g for g in range(len((insts[pb].get("collision") or {}).get("pieces") or [1]))]
        if not (insts[pa].get("collision") and insts[pb].get("collision")):
            continue
        spec.add_exclude(bodyname1=pa, bodyname2=pb)
        for x in ga:
            for y in gb:
                pr = spec.add_pair(geomname1=f"{pa}__geom{x}", geomname2=f"{pb}__geom{y}")
                pr.condim = 1
                pr.solref = np.array([max(CONTACT_TIMECONST, 2 * spec.option.timestep), 1.0])

    # The wearer (CR-motion-4): a body built from a profile, under the world, never an instance.
    wearer = None
    suit_info = None
    if asm.get("wearer"):
        from .wearer import build as wbuild, load as wload
        from .wearer import mj as wmj
        wcfg = asm["wearer"]
        try:
            wdef = wbuild(wload(wcfg.get("profile", "ansur2-male-p50")))
        except ValueError as e:
            raise AssemblyError(f"wearer: {e}", where="wearer") from e
        wmj.add_to_spec(spec, wdef, root=wcfg.get("root", "fixed"), offset=wcfg.get("offset", (0, 0, 0)))
        wearer = wdef
        if wcfg.get("suit"):
            from .suit_model import SuitError, add_to_spec as suit_add
            try:
                suit_info = suit_add(spec, wdef, wcfg["suit"])
            except (SuitError, KeyError, ValueError) as e:
                raise AssemblyError(f"wearer suit: {e}", where="wearer.suit") from e

    # Loop closures stiff: MuJoCo's default solref (0.02 s) let a four-bar's loop open
    # 12 mm and its rocker drift 0.7 deg; 2*timestep (the stable minimum) gives 0.07 mm
    # and 0.017 deg (measured, tests/test_model.py::test_four_bar_tracks_freudenstein).
    stiff = [2 * spec.option.timestep, 1.0]
    for e in spec.equalities:
        e.solref = np.array(stiff)
    try:
        model = spec.compile()
    except Exception as e:  # MuJoCo's message names the offending element
        raise AssemblyError(f"MuJoCo rejected the model: {e}", "solver") from e

    for jid, k, name in pending_mj:
        jmaps[jid].mj_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
    for jid, name in pending_eq:
        jmaps[jid].eq.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name))
    body_of = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, k) for k in insts}
    context = {cid: insts[cid]["context"] for cid in ctx_ids}
    if wearer is not None:
        from .wearer import mj as wmj
        for sname in wearer.segments:
            body_of[wmj.name(sname)] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wmj.name(sname))
        for wj in wearer.joints:
            jn = wmj.name(wj.name)
            jmaps[jn] = JointMap(jn, wj.kind, [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)],
                                 child=wmj.name(wj.segment))
        for pid in (suit_info or {}).get("parts", {}):
            body_of[f"suit.{pid}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"suit.{pid}")
    return Built(model, spec, body_of, jmaps, free, rest, warnings, context, wearer, dict(asm.get("wearer") or {}),
                 suit_info)


def joint_sign(b: Built, jid: str) -> float:
    return -1.0 if getattr(b.joints[jid], "flipped", False) else 1.0
