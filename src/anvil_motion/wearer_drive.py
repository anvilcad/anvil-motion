"""Playing a wearer clip inside a run (CR-motion-4 M2).

The assembly's "wearer" block carries {"motion": {"clip", "speed"?, "loop"?, "travel"?, "start"?}}, and the body
is built with root "driven": the pelvis has six drivable freedoms (slides x y z, hinges yaw roll pitch).

Each physics step, every driven freedom (the root's six and every hinge of the body) gets a target. The target
is set so that the drive constraint's reference acceleration lands the freedom exactly on the clip's value at
the end of the step (run.py's prescribe method). Joints the clip does not carry are held at standing (0).
The drive forces are recorded:
- each joint's torque is the effort the motion takes, suit included;
- the root's slide forces are the support the motion needs, which is all of the ground reaction while the
  feet have no contact.

Clip data is low-passed at 6 Hz (zero lag) and splined (C2). The first and last 0.5 s are not played: the
filter rings there. speed is a number (1 = as recorded) or "control:NAME", a study control read every step.
loop wraps at the frame most like the first, and crossfades 0.3 s from the data past the loop point, so a walk
repeats without a jump. travel moves the root forward at the clip's treadmill speed: a Galilean shift, so the
physics is unchanged and the picture walks over the floor.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .wearer import clips as C
from .wearer import mj as W

_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
ROOT = ("root_x", "root_y", "root_z", "root_yaw", "root_roll", "root_pitch")


class WearerDriver:
    LOWPASS_HZ = 6.0
    EDGE = 0.5  # s
    BLEND = 0.3  # s

    def __init__(self, built, m, d, cfg: dict, dt: float):
        self.b, self.m, self.d, self.dt = built, m, d, dt
        self.clip = C.load(cfg["clip"])
        self.speed_cfg = cfg.get("speed", 1.0)
        self.loop = bool(cfg.get("loop", True))
        self.travel = float(self.clip.meta.get("speed_mps", 0.0)) if cfg.get("travel") else 0.0
        body = built.wearer
        self.p_stand = body.segments["pelvis"].origin + np.asarray((built.wearer_cfg or {}).get("offset", (0, 0, 0)), float)
        self.chan = {c: k for k, c in enumerate(self.clip.channels)}
        self._spline()
        self.t_lo = float(self.clip.t[0]) + self.EDGE
        self.tc = float(cfg.get("start", 0.0)) + self.t_lo
        names = list(ROOT) + [j.name for j in body.joints if not j.coupled_to and j.kind == "hinge"]
        self.joints = []  # (name, qadr, dadr, eid)
        tc = 2 * float(m.opt.timestep)
        for n in names:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(n))
            if jid < 0:
                raise KeyError(f"the body has no {n}: build the wearer with root 'driven' to play a clip")
            eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{W.name(n)}__drive")
            d.eq_active[eid] = 1
            m.eq_solref[eid] = [-1.0 / tc ** 2, -2.0 / tc]
            m.eq_solimp[eid] = [0.9999, 0.9999, 0.001, 0.5, 2.0]
            self.joints.append((n, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]), eid))
        self.coupled = []
        for j in body.joints:
            if j.coupled_to:
                ja = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.name))
                jm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.coupled_to))
                self.coupled.append((int(m.jnt_qposadr[ja]), int(m.jnt_dofadr[ja]), int(m.jnt_qposadr[jm]),
                                     int(m.jnt_dofadr[jm]), np.asarray(j.polycoef)))
        self.t_end_clip = float(self.clip.t[-1]) - self.EDGE
        if self.loop:
            fps = float(self.clip.meta["fps"])
            q = self.clip.q
            n = len(q)
            k0 = int(round(self.EDGE * fps))
            hi = n - 1 - int((self.BLEND + self.EDGE) * fps)
            lo = max(k0 + 1, hi - int(1.5 * fps))
            k = lo + int(np.argmin(np.linalg.norm(q[lo:hi] - q[k0], axis=1)))
            self.t_end_clip = float(self.clip.t[k])
        self.wraps = 0
        self.names = ([f"wearer.moment:{n}" for n, *_ in self.joints if not n.startswith("root_")]
                      + ["wearer.support_force", "wearer.support_force_z", "wearer.clip_t"])

    # -------------------------------------------------------------- the clip
    def _spline(self) -> None:
        """Low-pass (6 Hz, zero lag: the usual cut-off for gait kinematics) and a C2 cubic spline. Linear
        interpolation between 100 Hz frames has a velocity jump at every frame, which a 1 ms drive turns into an
        acceleration impulse: 700 N*m at the knee with no foot contact at all."""
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation

        from .wearer.play import lowpass
        c = self.clip
        fps = float(c.meta["fps"])
        quat = c.root_quat
        eul = Rotation.from_quat(np.c_[quat[:, 1:], quat[:, :1]]).as_euler("ZXY")  # yaw, roll, pitch (intrinsic)
        eul = np.unwrap(eul, axis=0)
        root = np.c_[c.root_pos, eul]
        fc = self.LOWPASS_HZ
        self._sr = CubicSpline(c.t, lowpass(root, fps, fc), axis=0)
        self._sa = CubicSpline(c.t, lowpass(c.q, fps, fc), axis=0)

    def _sample(self, t: float):
        t = min(max(t, float(self.clip.t[0])), float(self.clip.t[-1]))
        return self._sr(t), self._sa(t)

    def _wrap(self, tc: float) -> float:
        if not self.loop:
            return min(tc, self.t_end_clip)
        return self.t_lo + (tc - self.t_lo) % (self.t_end_clip - self.t_lo)

    def targets(self, tc: float) -> dict:
        tw = self._wrap(tc)
        r, a = self._sample(tw)
        if self.loop and tc >= self.t_end_clip and tw - self.t_lo < self.BLEND:
            # Crossfade from where the previous cycle would have gone on (data past the loop point) into this
            # cycle's start: no jump in pose or velocity across the wrap (179 kN of support without it, because the
            # root drifts a few cm over a treadmill cycle).
            r2, a2 = self._sample(tw + self.t_end_clip - self.t_lo)
            w = 0.5 - 0.5 * np.cos(np.pi * (tw - self.t_lo) / self.BLEND)
            r, a = (1 - w) * r2 + w * r, (1 - w) * a2 + w * a
        r = r.copy()
        r[0] += self.travel * (tc - self.t_lo)
        r[:3] -= self.p_stand
        out = dict(zip(ROOT, r))
        for n, *_ in self.joints:
            if not n.startswith("root_"):
                out[n] = a[self.chan[n]] if n in self.chan else 0.0
        return out

    def speed(self, ctrl: dict) -> float:
        s = self.speed_cfg
        if isinstance(s, str) and s.startswith("control:"):
            return float(ctrl.get(s.split(":", 1)[1], 1.0))
        return float(s)

    def init_state(self) -> None:
        """Start on the clip's first played frame, moving with it, so nothing kicks at t = 0."""
        m, d = self.m, self.d
        h = 1e-3
        t0, t1 = self.targets(self.tc), self.targets(self.tc + h)
        for n, qa, da, _e in self.joints:
            d.qpos[qa], d.qvel[da] = t0[n], (t1[n] - t0[n]) / h
        for sa, sd, ma, md, c in self.coupled:
            d.qpos[sa] = np.polynomial.polynomial.polyval(d.qpos[ma], c)
            d.qvel[sd] = np.polynomial.polynomial.polyval(d.qpos[ma], np.polynomial.polynomial.polyder(c)) * d.qvel[md]
        mujoco.mj_forward(m, d)

    # -------------------------------------------------------------- per step
    def before_step(self, ctrl: dict) -> None:
        m, d, dt = self.m, self.d, self.dt
        tn = self.tc + self.speed(ctrl) * dt
        tgt = self.targets(tn)
        for n, qa, da, eid in self.joints:
            q_n, v_n = float(d.qpos[qa]), float(d.qvel[da])
            a_des = (tgt[n] - q_n) / dt ** 2 - v_n / dt
            k_, b_ = -float(m.eq_solref[eid, 0]), -float(m.eq_solref[eid, 1])
            m.eq_data[eid, 0] = q_n + (a_des + b_ * v_n) / k_
        if self.loop and self._wrap(tn) < self._wrap(self.tc):
            self.wraps += 1
        self.tc = tn

    def after_step(self) -> list[float]:
        d = self.d
        ne = d.nefc
        eq = d.efc_type[:ne] == _EQ
        ids, f = d.efc_id[:ne], d.efc_force[:ne]
        force = {}
        for n, _qa, _da, eid in self.joints:
            rows = eq & (ids == eid)
            force[n] = float(f[rows].sum()) if rows.any() else 0.0
        out = [force[n] for n, *_ in self.joints if not n.startswith("root_")]
        sup = np.array([force["root_x"], force["root_y"], force["root_z"]])
        out += [float(np.linalg.norm(sup)), float(sup[2]), self._wrap(self.tc)]
        return out
