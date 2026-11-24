"""A/B: pure contact (A1 mesh SDF, A2 CoACD hulls) vs geometry-recognised constraints (B).

ASSEMBLY.md "Joints come from geometry" asks for this head to head on identical cases,
scored on accuracy against the analytic answer, realtime factor (RTF) and jitter, with
the speed bars from 224ccd3 (20 parts with co-simulation at >= 1x, preview <= 30 ms,
first motion <= 1 s with the model cached).

Run:  uv run python bench/ab.py [--cases pin,pin0,ball,slider,fourbar,scene20] [--variants A1,A2,B] [--json out.json]

Geometry is built with manifold3d and mass properties come from the solid mesh
(trimesh), the same way the engine derives them from the B-rep. B is told the
mating surfaces (axis, radius) as the engine would report them from face types;
recognising them is the engine's job and is not timed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import coacd
import manifold3d as mf
import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anvil_motion.spatial import Pose, axis_angle_quat  # noqa: E402

STEEL = 7850.0
G = 9.81
DT = 1e-3
CACHE = Path(os.environ.get("AB_CACHE", Path(__file__).resolve().parent / ".coacd-cache"))
coacd.set_log_level("error")


# ----------------------------------------------------------------- geometry

def mesh_of(m: mf.Manifold) -> trimesh.Trimesh:
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def cyl_y(r, y0, y1, x=0.0, z=0.0, n=96):
    c = mf.Manifold.cylinder(y1 - y0, r, r, n)  # along +z from 0
    return c.rotate([-90, 0, 0]).translate([x, y0, z])  # z -> +y


def massprops(tm: trimesh.Trimesh, rho=STEEL):
    """mass, com, inertia about com (3x3), all in the mesh frame."""
    assert tm.is_volume, "not a closed solid"
    tm = tm.copy()
    tm.density = rho
    return float(tm.mass), np.asarray(tm.center_mass), np.asarray(tm.moment_inertia)


def decompose(tm: trimesh.Trimesh, threshold=0.02):
    key = hashlib.sha256(tm.vertices.tobytes() + tm.faces.tobytes() + str(threshold).encode()).hexdigest()[:20]
    f = CACHE / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes()), 0.0
    t0 = time.perf_counter()
    parts = coacd.run_coacd(coacd.Mesh(tm.vertices, tm.faces), threshold=threshold)
    dt = time.perf_counter() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(parts))
    return parts, dt


# ----------------------------------------------------------------- model building

class Scene:
    """A list of rigid parts (mesh in part frame, world pose) plus B-joints."""

    def __init__(self, name):
        self.name = name
        self.parts = []  # dict(id, mesh, pose, grounded, convex)
        self.joints = []  # B only: dict(type, a, b, frame Pose, mu, r)
        self.gravity = [0, 0, -G]
        self.friction = 0.0

    def part(self, id, tm, pose=None, grounded=False, convex=False):
        self.parts.append(dict(id=id, mesh=tm, pose=pose or Pose(), grounded=grounded, convex=convex))

    def build(self, variant: str, decompose_s: list):
        s = mujoco.MjSpec()
        s.option.timestep = DT
        s.option.gravity = np.asarray(self.gravity, float)
        s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        s.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        bodies = {}
        jointed = {(j["a"], j["b"]) for j in self.joints} | {(j["b"], j["a"]) for j in self.joints}
        tree_parent = {}
        if variant == "B":
            for j in self.joints:
                tree_parent[j["b"]] = j
        order = sorted(self.parts, key=lambda p: (not p["grounded"], p["id"] in tree_parent))
        for p in order:
            j = tree_parent.get(p["id"]) if variant == "B" else None
            under = s.worldbody
            parent_pose = Pose()
            if j is not None:
                under = bodies[j["a"]][0]
                parent_pose = bodies[j["a"]][1]
            b = under.add_body(name=p["id"])
            rel = parent_pose.inv() * p["pose"]
            b.pos, b.quat = rel.p, rel.q
            mass, com, I = massprops(p["mesh"])
            b.mass, b.ipos = mass, com
            b.fullinertia = np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
            b.explicitinertial = True
            bodies[p["id"]] = (b, p["pose"])
            if p["grounded"]:
                pass
            elif j is not None:
                jf = p["pose"].inv() * j["frame"]
                kinds = {"hinge": ["hinge"], "slider": ["slide"], "ball": ["ball"]}[j["type"]]
                for k in kinds:
                    mj = b.add_joint(name=f"{p['id']}__{k}", type={"hinge": mujoco.mjtJoint.mjJNT_HINGE,
                                                                   "slide": mujoco.mjtJoint.mjJNT_SLIDE,
                                                                   "ball": mujoco.mjtJoint.mjJNT_BALL}[k])
                    mj.pos = jf.p
                    mj.axis = jf.rot([0, 0, 1])
            elif variant != "B" or p["id"] not in tree_parent:
                if not any(p["id"] in pr for pr in jointed) or variant != "B":
                    b.add_freejoint(name=f"{p['id']}__free")
            # Collision geometry.
            if variant == "B" and all((p["id"], q["id"]) in jointed or q is p for q in self.parts):
                continue  # only touches its joint partners: no collision geometry needed
            tm = p["mesh"]
            if variant == "A1":
                me = s.add_mesh(name=f"{p['id']}__m")
                me.uservert, me.userface = tm.vertices.reshape(-1), tm.faces.reshape(-1)
                me.needsdf = True
                g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_SDF, meshname=me.name)
                g.friction = np.array([self.friction, 0.005, 0.0001])
                g.mass = 0
            else:
                pieces = [(tm.vertices, tm.faces)] if p["convex"] else None
                if pieces is None:
                    pieces, dt = decompose(tm)
                    decompose_s.append(dt)
                for k, (v, f) in enumerate(pieces):
                    me = s.add_mesh(name=f"{p['id']}__m{k}")
                    me.uservert, me.userface = np.asarray(v, float).reshape(-1), np.asarray(f, int).reshape(-1)
                    g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=me.name)
                    g.friction = np.array([self.friction, 0.005, 0.0001])
                    g.mass = 0
        if variant == "B":
            for a, c in jointed:
                if a < c:
                    s.add_exclude(bodyname1=a, bodyname2=c)
        return s.compile()


# ----------------------------------------------------------------- B friction: mu * |reaction| at the real surface

class BFriction:
    """Coulomb friction at a recognised pair: |torque| <= mu * r * |radial reaction| (hinge),
    |force| <= mu * |normal reaction| (slider). Applied as MuJoCo frictionloss, updated each
    step from the previous step's constraint reaction, so stiction is handled by the solver."""

    def __init__(self, m, scene):
        self.items = []
        for j in scene.joints:
            if j.get("mu", 0) <= 0:
                continue
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{j['b']}__{ {'hinge': 'hinge', 'slider': 'slide', 'ball': 'ball'}[j['type']]}")
            self.items.append((j, int(m.jnt_dofadr[jid]), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, j["b"])))

    def update(self, m, d):
        if not self.items:
            return
        mujoco.mj_rnePostConstraint(m, d)  # cfrc_int is only filled by this call
        for j, dof, bid in self.items:
            # cfrc_int: interaction force from parent on this body, [torque(3), force(3)] at the body's
            # subtree com frame; we use only the force, minus its component along the joint axis.
            f = d.cfrc_int[bid][3:].copy()
            axis = d.xaxis[m.dof_jntid[dof]]
            fn = f - np.dot(f, axis) * axis
            n = float(np.linalg.norm(fn))
            m.dof_frictionloss[dof] = j["mu"] * n * (j.get("r", 1.0) if j["type"] == "hinge" else 1.0)


# ----------------------------------------------------------------- cases

def pin_pendulum(clear: float, mu=0.0, x_off=0.0, tag="pin"):
    """A steel arm with an integral pin (r 5 mm, axis y) hanging in a bored block."""
    R = 0.005
    block = (mf.Manifold.cube([0.04, 0.02, 0.04], True) - cyl_y(R + clear, -0.02, 0.02, n=128)) if clear >= 0 else None
    # Arm on +y, a collar on -y: 1 mm axial play each side, so the pin cannot walk out.
    arm = (mf.Manifold.cube([0.012, 0.01, 0.15], True).translate([0, 0.016, -0.075 + 0.006])
           + cyl_y(R, -0.013, 0.012, n=128) + cyl_y(0.007, -0.015, -0.011, n=128))
    sc = Scene(tag)
    sc.friction = mu
    sc.part("block", mesh_of(block), Pose([x_off, 0, 0]), grounded=True)
    sc.part("arm", mesh_of(arm), Pose([x_off, 0, 0]))
    sc.joints.append(dict(type="hinge", a="block", b="arm", frame=Pose([x_off, 0, 0], axis_angle_quat([1, 0, 0], -math.pi / 2)),
                          mu=mu, r=R))
    return sc


def analytic_period(tm, amp):
    mass, com, I = massprops(tm)
    Ipiv = I[1, 1] + mass * (com[0] ** 2 + com[2] ** 2)
    dd = math.hypot(com[0], com[2])
    return 2 * math.pi * math.sqrt(Ipiv / (mass * G * dd)) * (1 + amp ** 2 / 16)


def run_pendulum(sc, variant, amp=math.radians(5), t_end=6.0):
    dec = []
    t0 = time.perf_counter()
    m = sc.build(variant, dec)
    t_build = time.perf_counter() - t0
    d = mujoco.MjData(m)
    arm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm")
    if variant == "B":
        d.qpos[0] = amp
    else:
        q = axis_angle_quat([0, 1, 0], amp)
        d.qpos[3:7] = q
    mujoco.mj_forward(m, d)
    fr = BFriction(m, sc) if variant == "B" else None
    ang, off, ts = [], [], []
    t0 = time.perf_counter()
    while d.time < t_end:
        if fr:
            fr.update(m, d)
        mujoco.mj_step(m, d)
        R = d.xmat[arm].reshape(3, 3)
        ang.append(math.atan2(R[0, 2], R[2, 2]))  # rotation about y
        off.append(d.xpos[arm].copy())
        ts.append(d.time)
    wall = time.perf_counter() - t0
    ang, off, ts = np.array(ang), np.array(off), np.array(ts)
    w = np.gradient(ang, ts)
    cross = ts[1:][(w[:-1] > 0) & (w[1:] <= 0)]
    T = float(np.mean(np.diff(cross))) if len(cross) > 2 else float("nan")
    T0 = analytic_period(sc.parts[1]["mesh"], amp)
    # Jitter: RMS of the pin centre's motion off the axis line (x, z) after the first 0.2 s.
    k = ts > 0.2
    jit = float(np.sqrt(np.mean(np.sum((off[k][:, [0, 2]] - off[k][:, [0, 2]].mean(0)) ** 2, axis=1))))
    extra = {}
    mu = sc.joints[0].get("mu", 0.0)
    if mu > 0:
        # Journal-bearing Coulomb friction, torque mu*r*N with N ~ m g: the amplitude drops by
        # 4 mu r / d per full cycle (d = pivot-to-com distance). Measured over the first cycle.
        mass, com, _ = massprops(sc.parts[1]["mesh"])
        dd = math.hypot(com[0], com[2])
        pk = [abs(ang[i]) for i in range(1, len(ang) - 1) if abs(ang[i]) >= abs(ang[i - 1]) and abs(ang[i]) > abs(ang[i + 1])]
        pk = [p_ for p_ in pk if p_ > 1e-3]
        drop = (pk[0] - pk[2]) if len(pk) >= 3 else float("nan")  # peaks alternate sides: [0] and [2] are one cycle apart
        want = 4 * mu * sc.joints[0]["r"] / dd
        extra = dict(decay_deg_per_cycle=math.degrees(drop), decay_analytic=math.degrees(want),
                     decay_err_pct=100 * (drop / want - 1))
    return dict(period=T, analytic=T0, err_pct=100 * (T / T0 - 1), rtf=t_end / wall, jitter_um=jit * 1e6,
                build_ms=1e3 * t_build, decompose_s=sum(dec), amp_end_deg=math.degrees(np.abs(ang[-1500:]).max()),
                ngeom=m.ngeom, **extra)


def ball_socket(clear: float):
    R, r_rod = 0.006, 0.002
    cavity = mf.Manifold.sphere(R + clear, 96)
    opening = mf.Manifold.cylinder(0.03, 0.0, 0.03 * math.tan(math.radians(35)), 96).rotate([180, 0, 0])  # cone downwards
    block = mf.Manifold.cube([0.03, 0.03, 0.03], True) - cavity - opening
    arm = mf.Manifold.sphere(R, 96) + mf.Manifold.cylinder(0.15, r_rod, r_rod, 48).translate([0, 0, -0.15])
    sc = Scene("ball")
    sc.part("block", mesh_of(block), grounded=True)
    sc.part("arm", mesh_of(arm))
    sc.joints.append(dict(type="ball", a="block", b="arm", frame=Pose()))
    return sc


def run_ball(sc, variant, amp=math.radians(5), t_end=6.0):
    dec = []
    t0 = time.perf_counter()
    m = sc.build(variant, dec)
    t_build = time.perf_counter() - t0
    d = mujoco.MjData(m)
    arm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm")
    q = axis_angle_quat([0, 1, 0], amp)
    if variant == "B":
        d.qpos[0:4] = q
    else:
        d.qpos[3:7] = q
    mujoco.mj_forward(m, d)
    ang, ctr, ts = [], [], []
    t0 = time.perf_counter()
    while d.time < t_end:
        mujoco.mj_step(m, d)
        R = d.xmat[arm].reshape(3, 3)
        ang.append(math.atan2(R[0, 2], R[2, 2]))
        ctr.append(d.xpos[arm].copy())
        ts.append(d.time)
    wall = time.perf_counter() - t0
    ang, ctr, ts = np.array(ang), np.array(ctr), np.array(ts)
    w = np.gradient(ang, ts)
    cross = ts[1:][(w[:-1] > 0) & (w[1:] <= 0)]
    T = float(np.mean(np.diff(cross))) if len(cross) > 2 else float("nan")
    mass, com, I = massprops(sc.parts[1]["mesh"])
    Ipiv = I[1, 1] + mass * (com[0] ** 2 + com[2] ** 2)
    T0 = 2 * math.pi * math.sqrt(Ipiv / (mass * G * abs(com[2]))) * (1 + amp ** 2 / 16)
    k = ts > 0.2
    jit = float(np.sqrt(np.mean(np.sum((ctr[k] - ctr[k].mean(0)) ** 2, axis=1))))
    return dict(period=T, analytic=T0, err_pct=100 * (T / T0 - 1), rtf=t_end / wall, jitter_um=jit * 1e6,
                build_ms=1e3 * t_build, decompose_s=sum(dec), ngeom=m.ngeom)


def slider_channel(clear=1e-4, mu=0.2, incline=math.radians(20)):
    """A 20 mm square bar in a U channel, inclined: a = g (sin th - mu cos th)."""
    W = 0.02
    chan = (mf.Manifold.cube([0.5, W + 2 * clear + 0.01, 0.015], True).translate([0, 0, -0.0075 + 0.005])
            - mf.Manifold.cube([0.6, W + 2 * clear, 0.02], True).translate([0, 0, 0.01]))
    bar = mf.Manifold.cube([0.04, W, W], True)
    sc = Scene("slider")
    sc.friction = mu
    q = axis_angle_quat([0, 1, 0], incline)  # +x tilts down (rotation about +y takes +x to -z)
    base = Pose([0, 0, 0], q)
    sc.part("channel", mesh_of(chan), base, grounded=True)
    sc.part("bar", mesh_of(bar), base * Pose([0.15, 0, W / 2 + 0.0002]), convex=True)
    # B: slider along the channel axis (+x of the base frame).
    sc.joints.append(dict(type="slider", a="channel", b="bar",
                          frame=base * Pose([0.15, 0, W / 2], axis_angle_quat([0, 1, 0], math.pi / 2)), mu=mu))
    sc.gravity = [0, 0, -G]
    return sc, incline, mu


def run_slider(case, variant, t_end=0.4):
    sc, th, mu = case
    dec = []
    t0 = time.perf_counter()
    m = sc.build(variant, dec)
    t_build = time.perf_counter() - t0
    d = mujoco.MjData(m)
    bar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bar")
    mujoco.mj_forward(m, d)
    fr = BFriction(m, sc) if variant == "B" else None
    xs, ts, lat = [], [], []
    axis = Pose([0, 0, 0], axis_angle_quat([0, 1, 0], th)).rot([1, 0, 0])
    side = np.array([0, 1.0, 0])
    p0 = d.xpos[bar].copy()
    t0 = time.perf_counter()
    while d.time < t_end:
        if fr:
            fr.update(m, d)
        mujoco.mj_step(m, d)
        dp = d.xpos[bar] - p0
        xs.append(np.dot(dp, axis))
        lat.append(np.dot(dp, side))
        ts.append(d.time)
    wall = time.perf_counter() - t0
    ts, xs = np.array(ts), np.array(xs)
    k = ts > 0.05  # skip settling onto the channel floor
    a = 2 * np.polyfit(ts[k], xs[k], 2)[0]
    a0 = G * (math.sin(th) - mu * math.cos(th))
    return dict(accel=float(a), analytic=a0, err_pct=100 * (a / a0 - 1), rtf=t_end / wall,
                jitter_um=float(np.std(np.array(lat)[k]) * 1e6), build_ms=1e3 * t_build, decompose_s=sum(dec), ngeom=m.ngeom)


def scene20(variant):
    """10 pin-in-hole pendulums (0.1 mm clearance) = 20 parts, side by side: the speed bar."""
    sc = Scene("scene20")
    for i in range(10):
        one = pin_pendulum(1e-4, x_off=0.06 * i, tag=f"p{i}")
        for p in one.parts:
            p = dict(p)
            p["id"] = f"{p['id']}{i}"
            sc.parts.append(p)
        j = dict(one.joints[0])
        j["a"], j["b"] = f"block{i}", f"arm{i}"
        sc.joints.append(j)
    dec = []
    t0 = time.perf_counter()
    m = sc.build(variant, dec)
    t_build = time.perf_counter() - t0
    d = mujoco.MjData(m)
    for i in range(10):
        if variant == "B":
            d.qpos[i] = math.radians(5 + i)
        else:
            d.qpos[7 * i + 3: 7 * i + 7] = axis_angle_quat([0, 1, 0], math.radians(5 + i))
    t0 = time.perf_counter()
    while d.time < 3.0:
        mujoco.mj_step(m, d)
    wall = time.perf_counter() - t0
    return dict(rtf=3.0 / wall, build_ms=1e3 * t_build, decompose_s=sum(dec), nbody=m.nbody - 1, ngeom=m.ngeom)


def fourbar(variant, clear=1e-4, t_end=2.0):
    """Four steel links joined by pins in bores (clearance `clear`), crank spun, gravity off."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from fourbar import A, B, C, D, _solve
    R, T = 0.004, 0.006  # pin radius, link thickness (y)
    th2 = math.radians(60)
    th4 = _solve(th2, 1)
    O2, O4 = np.zeros(3), np.array([D, 0, 0])
    P = O2 + A * np.array([math.cos(th2), 0, math.sin(th2)])
    Q = O4 + C * np.array([math.cos(th4), 0, math.sin(th4)])

    def link(p0, p1, y, pin_at=(), bore_at=()):
        L = float(np.linalg.norm(p1 - p0))
        body = mf.Manifold.cube([L, T, 0.012], True).translate([L / 2, 0, 0])
        body += cyl_y(0.006, -T / 2, T / 2, 0, 0) + cyl_y(0.006, -T / 2, T / 2, L, 0)
        for x in bore_at:
            body -= cyl_y(R + clear, -T, T, x * L, 0, n=96)
        for x in pin_at:  # pins point -y through the link below, with a 1 mm head under it
            body += cyl_y(R, -T / 2 - T - 0.0015, -T / 2, x * L, 0, n=96)
            body += cyl_y(R + 0.0015, -T / 2 - T - 0.0025, -T / 2 - T - 0.0015, x * L, 0, n=96)
        ang = math.atan2(p1[2] - p0[2], p1[0] - p0[0])
        return mesh_of(body), Pose([p0[0], y, p0[2]], axis_angle_quat([0, -1, 0], ang))

    sc = Scene("fourbar")
    sc.gravity = [0, 0, 0]
    gy, cy = 0.0, T + 0.001
    # ground: two posts with pins at O2, O4 pointing +y; crank/rocker bores; coupler has pins into them.
    ground = (mf.Manifold.cube([D + 0.02, T, 0.01], True).translate([D / 2, 0, -0.03])
              + mf.Manifold.cube([0.01, T, 0.03], True).translate([0, 0, -0.015])
              + mf.Manifold.cube([0.01, T, 0.03], True).translate([D, 0, -0.015])
              + cyl_y(R, -T / 2, 1.5 * T + 0.0018, 0, 0) + cyl_y(R, -T / 2, 1.5 * T + 0.0018, D, 0)
              # thin heads above the crank and rocker (0.6 mm, below the coupler's level)
              + cyl_y(R + 0.0015, 1.5 * T + 0.0012, 1.5 * T + 0.0018, 0, 0)
              + cyl_y(R + 0.0015, 1.5 * T + 0.0012, 1.5 * T + 0.0018, D, 0))
    sc.part("ground", mesh_of(ground), grounded=True)
    m_c, p_c = link(O2, P, cy, bore_at=(0, 1))
    m_r, p_r = link(O4, Q, cy, bore_at=(0, 1))
    m_k, p_k = link(P, Q, 2 * cy, pin_at=(0, 1))
    m_k_fixed = m_k
    sc.part("crank", m_c, p_c)
    sc.part("rocker", m_r, p_r)
    sc.part("coupler", m_k_fixed, p_k)
    hy = axis_angle_quat([1, 0, 0], -math.pi / 2)
    sc.joints += [dict(type="hinge", a="ground", b="crank", frame=Pose(O2, hy)),
                  dict(type="hinge", a="ground", b="rocker", frame=Pose(O4, hy)),
                  dict(type="hinge", a="crank", b="coupler", frame=Pose(P, hy)),
                  dict(type="hinge", a="rocker", b="coupler", frame=Pose(Q, hy))]
    return sc, _solve


def run_fourbar(case, variant, t_end=2.0):
    sc, solve = case
    if variant == "B":
        # The tree builder in bench does not do loops; use the product builder for B.
        from anvil_motion.model import build
        insts, joints = [], []
        for p in sc.parts:
            mass, com, I = massprops(p["mesh"])
            insts.append(dict(id=p["id"], pose=p["pose"].to_dict(), mass=mass, com=com.tolist(), inertia=I.tolist(),
                              grounded=p["grounded"]))
        for k, j in enumerate(sc.joints):
            joints.append(dict(id=f"j{k}", type="hinge", a=j["a"], b=j["b"], frame=j["frame"].to_dict()))
        t0 = time.perf_counter()
        b = build(dict(instances=insts, joints=joints), dict(gravity=[0, 0, 0]))
        m, t_build, dec = b.model, time.perf_counter() - t0, [0.0]
    else:
        dec = []
        t0 = time.perf_counter()
        m = sc.build(variant, dec)
        t_build = time.perf_counter() - t0
    d = mujoco.MjData(m)
    crank = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "crank")
    rocker = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rocker")
    if variant == "B":
        d.qvel[m.jnt_dofadr[b.joints["j0"].mj_joints[0]]] = -2 * math.pi
    else:
        adr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "crank__free")]
        d.qvel[adr + 4] = -2 * math.pi  # angular velocity about world y
    mujoco.mj_forward(m, d)

    def ang(bid):
        x = d.xmat[bid].reshape(3, 3)[:, 0]
        return math.atan2(x[2], x[0])

    worst, errs = 0.0, []
    t0 = time.perf_counter()
    while d.time < t_end:
        mujoco.mj_step(m, d)
        e = (ang(rocker) - solve(ang(crank), 1) + math.pi) % (2 * math.pi) - math.pi
        errs.append(e)
    wall = time.perf_counter() - t0
    errs = np.degrees(np.abs(errs))
    return dict(worst_deg=float(errs.max()), rms_deg=float(np.sqrt(np.mean(errs ** 2))), rtf=t_end / wall,
                build_ms=1e3 * t_build, decompose_s=sum(dec), crank_turns=None, ngeom=m.ngeom)


CASES = {
    "pin": lambda v: run_pendulum(pin_pendulum(1e-4), v),
    "pin0": lambda v: run_pendulum(pin_pendulum(0.0), v),
    "pin_mu": lambda v: run_pendulum(pin_pendulum(1e-4, mu=0.3), v, amp=math.radians(10)),
    "ball": lambda v: run_ball(ball_socket(1e-4), v),
    "slider": lambda v: run_slider(slider_channel(), v),
    "fourbar": lambda v: run_fourbar(fourbar(v), v),
    "scene20": scene20,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--variants", default="A1,A2,B")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {"load": os.getloadavg(), "mujoco": mujoco.__version__, "results": {}}
    for c in a.cases.split(","):
        for v in a.variants.split(","):
            try:
                r = CASES[c](v)
            except Exception as e:  # report, do not hide
                r = {"error": f"{type(e).__name__}: {e}"}
            out["results"][f"{c}/{v}"] = r
            print(f"{c:8s} {v:3s} " + "  ".join(f"{k}={val:.4g}" if isinstance(val, float) else f"{k}={val}"
                                              for k, val in r.items()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
