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
        # No clip: the body holds its pose (standing, or where a pull left it) with the same drives. Without
        # them a wearer in a run went limp under gravity.
        self.clip = C.load(cfg["clip"]) if cfg.get("clip") else None
        self.speed_cfg = cfg.get("speed", 1.0)
        self.loop = bool(cfg.get("loop", True))
        self.travel = float(self.clip.meta.get("speed_mps", 0.0)) if (cfg.get("travel") and self.clip) else 0.0
        body = built.wearer
        self.p_stand = body.segments["pelvis"].origin + np.asarray((built.wearer_cfg or {}).get("offset", (0, 0, 0)), float)
        self.chan = {c: k for k, c in enumerate(self.clip.channels)} if self.clip else {}
        if self.clip:
            self._spline()
            self.t_lo = float(self.clip.t[0]) + self.EDGE
            self.tc = float(cfg.get("start", 0.0)) + self.t_lo
        else:
            self.t_lo = self.tc = 0.0
        has_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name("root_x")) >= 0
        if self.clip and not has_root:
            raise KeyError("the body has no driven root: build the wearer with root 'driven' to play a clip")
        names = (list(ROOT) if has_root else []) + [j.name for j in body.joints if not j.coupled_to and j.kind == "hinge"]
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
        self._qa = np.array([j[1] for j in self.joints], int)
        self._da = np.array([j[2] for j in self.joints], int)
        self._eid = np.array([j[3] for j in self.joints], int)
        self._is_root = np.array([n.startswith("root_") for n, *_ in self.joints])
        self._names_list = [n for n, *_ in self.joints]
        self._chan_idx = np.array([self.chan.get(n, -1) for n, *_ in self.joints], int)
        # what a joint the clip does not carry holds: the body's rest pose (arms clear of the hips), else 0
        self._rest = np.array([(body.rest or {}).get(n, 0.0) for n, *_ in self.joints])
        self.coupled = []
        for j in body.joints:
            if j.coupled_to:
                ja = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.name))
                jm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.coupled_to))
                self.coupled.append((int(m.jnt_qposadr[ja]), int(m.jnt_dofadr[ja]), int(m.jnt_qposadr[jm]),
                                     int(m.jnt_dofadr[jm]), np.asarray(j.polycoef)))
        self.n_root = 6 if has_root else 0
        self.hold = None  # hold mode's targets (set at init_state)
        self.offset = None  # a pull's offset from the clip, fading out after resume
        self.offset_t0 = None
        self.t_end_clip = float(self.clip.t[-1]) - self.EDGE if self.clip else 0.0
        if self.loop and self.clip:
            fps = float(self.clip.meta["fps"])
            q = self.clip.q
            n = len(q)
            k0 = int(round(self.EDGE * fps))
            hi = n - 1 - int((self.BLEND + self.EDGE) * fps)
            lo = max(k0 + 1, hi - int(1.5 * fps))
            k = lo + int(np.argmin(np.linalg.norm(q[lo:hi] - q[k0], axis=1)))
            self.t_end_clip = float(self.clip.t[k])
        self.wraps = 0
        self.blend_cfg = cfg.get("blend", 0.0)
        self.B = None
        if cfg.get("blend_with"):
            self._setup_blend(cfg["blend_with"])
        self.x_travel = 0.0
        self.w_s = None
        self.s_s = None
        self._inited = False
        self.names = ([f"wearer.moment:{n}" for n, *_ in self.joints if not n.startswith("root_")]
                      + ["wearer.support_force", "wearer.support_force_z", "wearer.clip_t"])
        self.suit = None
        if getattr(built, "suit", None):
            from .suit_run import SuitDriver
            qadr = {j.name: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.name))])
                    for j in body.joints}
            self.suit = SuitDriver(built, m, d, dt, qadr)
            self.names += self.suit.names
        self.units = {n: ("N*m" if n.startswith("wearer.moment:") else "s" if n == "wearer.clip_t" else "N")
                      for n in self.names}
        if self.suit is not None:
            self.units.update(self.suit.units)

    # -------------------------------------------------------------- blending two clips by gait phase
    PHASE_BLEND = 0.25  # cycles: the crossfade after a phase wrap
    BLEND_TAU = 0.3  # s: a moved blend control is followed this smoothly (a step in it would jump the pose)

    def _setup_blend(self, other: str) -> None:
        """Blend with a second clip of the same task, aligned by gait phase (right heel strikes): the clock
        runs in cycles, the cadence follows the mix, and at any blend the two feet are at the same point of
        their stride. 0 = this clip, 1 = the other."""
        B = C.load(other)
        A = self.clip
        if A.meta["task"] != B.meta["task"]:
            raise ValueError(f"blend: {A.id} is {A.meta['task']} and {B.id} is {B.meta['task']}; blend clips of one task")
        ea, eb = (A.meta.get("events") or {}).get("RHS"), (B.meta.get("events") or {}).get("RHS")
        if not ea or not eb:
            raise ValueError(f"blend: {A.id if not ea else B.id} has no heel-strike events to align on")
        if A.channels != B.channels:
            raise ValueError("blend: the two clips carry different joints")
        sA, sB = self._sr, self._sa
        self._spline_for = {}
        self._spline_for["A"] = (sA, sB)
        self.clip = B
        self._spline()
        self._spline_for["B"] = (self._sr, self._sa)
        self.clip = A
        self._sr, self._sa = sA, sB

        def usable(e, clip):
            e = np.asarray(e, float)
            return e[(e >= float(clip.t[0]) + self.EDGE) & (e <= float(clip.t[-1]) - self.EDGE)]
        self.EA, self.EB = usable(ea, A), usable(eb, B)
        K = min(len(self.EA), len(self.EB)) - 1  # whole cycles in both
        self.K = K - 1  # one cycle kept beyond the loop for its crossfade
        if self.K < 1:
            raise ValueError("blend: fewer than three whole gait cycles in one of the clips")
        self.B = B
        self.va = float(A.meta.get("speed_mps", 0.0))
        self.vb = float(B.meta.get("speed_mps", 0.0))
        self.tc = 0.0  # in phase mode, the clock is in cycles from the first usable heel strike

    def _blend_target(self, ctrl: dict) -> float:
        b = self.blend_cfg
        if isinstance(b, str) and b.startswith("control:"):
            b = ctrl.get(b.split(":", 1)[1], 0.0)
        return float(min(max(float(b), 0.0), 1.0))

    def _blend_w(self, ctrl: dict) -> float:
        """The blend actually used: the control, followed by a critically damped second-order filter (BLEND_TAU)."""
        target = self._blend_target(ctrl)
        if self.w_s is None:
            self.w_s, self.w_v = target, 0.0
        else:
            # Critically damped, second order: w and its rate are continuous. A first-order lag still jumped
            # the rate when the control moved, and the root offset between the clips (a few cm) then gave a
            # one-step support spike of -1.5 body weights.
            om = 2.0 / self.BLEND_TAU
            acc = om * om * (target - self.w_s) - 2 * om * self.w_v
            self.w_v += acc * self.dt
            self.w_s += self.w_v * self.dt
        return min(max(self.w_s, 0.0), 1.0)

    def _phase_targets(self, phi: float, w: float) -> tuple[np.ndarray, np.ndarray]:
        def at(phi_):
            tA = float(np.interp(phi_, np.arange(len(self.EA)), self.EA))
            tB = float(np.interp(phi_, np.arange(len(self.EB)), self.EB))
            rA, aA = self._spline_for["A"][0](tA), self._spline_for["A"][1](tA)
            rB, aB = self._spline_for["B"][0](tB), self._spline_for["B"][1](tB)
            return (1 - w) * rA + w * rB, (1 - w) * aA + w * aB
        pw = phi % self.K
        r, a = at(pw)
        if phi >= self.K and pw < self.PHASE_BLEND:
            r2, a2 = at(pw + self.K)
            u = 0.5 - 0.5 * np.cos(np.pi * pw / self.PHASE_BLEND)
            r, a = (1 - u) * r2 + u * r, (1 - u) * a2 + u * a
        return r, a

    def _cycle_rate(self, phi: float, w: float) -> float:
        i = int(phi % self.K)
        Ta, Tb = self.EA[i + 1] - self.EA[i], self.EB[i + 1] - self.EB[i]
        return (1 - w) / Ta + w / Tb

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

    def _vec(self, r: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Targets in self.joints order: the root's six, then the hinges (0 where the clip has no channel)."""
        v = np.zeros(len(self.joints))
        k = self.n_root
        v[:k] = r[:k]
        idx = self._chan_idx[k:]
        v[k:] = np.where(idx >= 0, a[np.maximum(idx, 0)], self._rest[k:])
        return v

    def targets(self, tc: float, w: float = 0.0) -> np.ndarray:
        if self.clip is None:
            return self.hold.copy()
        return self._clip_targets(tc, w) + self._offset_now()

    OFFSET_FADE = 0.5  # s: after a pull and resume, the clip takes the body back over this long

    def _offset_now(self) -> np.ndarray | float:
        if self.offset is None:
            return 0.0
        if self.offset_t0 is None:  # paused: the pull holds in full
            return self.offset
        u = (self.d.time - self.offset_t0) / self.OFFSET_FADE
        if u >= 1.0:
            self.offset = None
            return 0.0
        return self.offset * (0.5 + 0.5 * np.cos(np.pi * u))  # 1 -> 0 with zero slope at both ends

    def grabbed(self) -> None:
        """A pull moved the body (the run is paused): hold the pulled pose, and after resume fade back."""
        q = self.d.qpos[self._qa].copy()
        if self.clip is None:
            self.hold = q
            return
        self.offset = None
        w = self.w_s if (self.B is not None and self.w_s is not None) else 0.0
        self.offset = q - self._clip_targets(self.tc, w)
        self.offset_t0 = None

    def resumed(self) -> None:
        if self.offset is not None and self.offset_t0 is None:
            self.offset_t0 = self.d.time

    def _clip_targets(self, tc: float, w: float = 0.0) -> np.ndarray:
        """Every driven freedom's value at clip time (or phase) tc, in self.joints order."""
        if self.B is not None:
            r, a = self._phase_targets(tc, w)
            r = r.copy()
            r[0] += self.x_travel
            r[:3] -= self.p_stand
            return self._vec(r, a)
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
        return self._vec(r, a)

    def speed(self, ctrl: dict) -> float:
        """The playback speed: a number, or a control followed by the same critically damped filter as the
        blend (a step in speed is a step in every joint's velocity)."""
        s = self.speed_cfg
        if not (isinstance(s, str) and s.startswith("control:")):
            return float(s)
        target = float(ctrl.get(s.split(":", 1)[1], 1.0))
        if self.s_s is None:
            self.s_s, self.s_v = target, 0.0
        else:
            om = 2.0 / self.BLEND_TAU
            self.s_v += (om * om * (target - self.s_s) - 2 * om * self.s_v) * self.dt
            self.s_s += self.s_v * self.dt
        return max(self.s_s, 0.0)

    def init_state(self, ctrl: dict | None = None) -> None:
        """Start on the clip's first played frame, moving with it, so nothing kicks at t = 0."""
        m, d = self.m, self.d
        h = 1e-3
        self._inited = True
        if self.clip is None:
            self._init_hold(m, d)
            if self.suit is not None:
                self.suit.init_state()
            return
        self._init_clip(ctrl, m, d, h)
        if self.suit is not None:
            self.suit.init_state()

    def _init_hold(self, m, d) -> None:
        q = d.qpos[self._qa].copy()
        k = self.n_root
        untouched = np.abs(q[k:]) < 1e-12  # still at the built pose: start from the rest pose
        q[k:] = np.where(untouched, self._rest[k:], q[k:])
        d.qpos[self._qa] = q
        mujoco.mj_forward(m, d)
        self.hold = q

    def _init_clip(self, ctrl, m, d, h) -> None:
        if self.B is not None:
            w = self._blend_w(ctrl or {})
            t0 = self.targets(self.tc, w)
            t1 = self.targets(self.tc + h * self._cycle_rate(self.tc, w), w)
        else:
            t0, t1 = self.targets(self.tc), self.targets(self.tc + h)
        d.qpos[self._qa], d.qvel[self._da] = t0, (t1 - t0) / h
        for sa, sd, ma, md, c in self.coupled:
            d.qpos[sa] = np.polynomial.polynomial.polyval(d.qpos[ma], c)
            d.qvel[sd] = np.polynomial.polynomial.polyval(d.qpos[ma], np.polynomial.polynomial.polyder(c)) * d.qvel[md]
        mujoco.mj_forward(m, d)

    # -------------------------------------------------------------- per step
    def before_step(self, ctrl: dict) -> None:
        m, d, dt = self.m, self.d, self.dt
        if not self._inited:  # the study's controls are known only once the run loop starts
            self.init_state(ctrl)
        if self.clip is None:
            tgt = self.hold
            tn = self.tc
        elif self.B is not None:
            w = self._blend_w(ctrl)
            sp = self.speed(ctrl)
            tn = self.tc + sp * dt * self._cycle_rate(self.tc, w)
            if self.travel:
                self.x_travel += sp * dt * ((1 - w) * self.va + w * self.vb)
            tgt = self.targets(tn, w)
            if int(tn // self.K) > int(self.tc // self.K):
                self.wraps += 1
            self.tc = tn
        else:
            tn = self.tc + self.speed(ctrl) * dt
            tgt = self.targets(tn)
        tv = tgt
        if self.suit is not None:
            self.suit.before_step(dict(zip(self._names_list, tv)))
        q_n, v_n = d.qpos[self._qa], d.qvel[self._da]
        a_des = (tv - q_n) / dt ** 2 - v_n / dt
        k_, b_ = -m.eq_solref[self._eid, 0], -m.eq_solref[self._eid, 1]
        m.eq_data[self._eid, 0] = q_n + (a_des + b_ * v_n) / k_
        if self.B is None and self.clip is not None:
            if self.loop and self._wrap(tn) < self._wrap(self.tc):
                self.wraps += 1
            self.tc = tn

    def after_step(self) -> list[float]:
        d, m = self.d, self.m
        ne = d.nefc
        eq = d.efc_type[:ne] == _EQ
        per_eq = np.bincount(d.efc_id[:ne][eq], weights=d.efc_force[:ne][eq], minlength=m.neq)
        fj = per_eq[self._eid]
        out = fj[~self._is_root].tolist()
        sup = fj[:3] if self.n_root else np.zeros(3)
        clip_t = (float(np.interp(self.tc % self.K, np.arange(len(self.EA)), self.EA)) if self.B is not None
                  else self._wrap(self.tc) if self.clip else 0.0)
        out += [float(np.linalg.norm(sup)), float(sup[2]), clip_t]
        if self.suit is not None:
            out += self.suit.after_step()
        return out
