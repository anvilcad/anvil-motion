"""Kinematic drag: move one instance towards a target pose within the seats' freedoms.

Damped least squares in joint space. The drag target is a soft task; loop
closures (connect equalities) are weighted 1e4 times harder so a closed chain
stays closed. Joint ranges are clamped after every iteration. No dynamics: the
result is the nearest reachable pose, which is what a hand on the part feels.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from .model import Built
from .spatial import Pose, quat_err

LOOP_W = 1e4
DAMP = 1e-6
MAX_STEP = 0.2  # rad or m per iteration


class Dragger:
    def __init__(self, built: Built):
        self.b = built
        self.m = built.model
        self.d = mujoco.MjData(self.m)
        mujoco.mj_kinematics(self.m, self.d)
        m = self.m
        self.connects = [k for k in range(m.neq) if m.eq_type[k] == mujoco.mjtEq.mjEQ_CONNECT]
        # Joint couplings (the wearer's knee: tibia slides as a quartic of flexion). Drives have no joint2.
        self.couplings = [k for k in range(m.neq) if m.eq_type[k] == mujoco.mjtEq.mjEQ_JOINT
                          and m.eq_obj2id[k] >= 0 and m.eq_active0[k]]
        self.welds = [k for k in range(m.neq) if m.eq_type[k] == mujoco.mjtEq.mjEQ_WELD]
        hs = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        self.limited = [j for j in range(m.njnt) if m.jnt_limited[j] and int(m.jnt_type[j]) in hs]
        self.seat_of_joint = {j: sid for sid, jm in built.joints.items() for j in jm.mj_joints}
        # a wearer starts in its rest pose (the arms clear of the hips), not the built one
        for jn, ang in (getattr(getattr(built, "wearer", None), "rest", None) or {}).items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wearer." + jn)
            if jid >= 0:
                self.d.qpos[m.jnt_qposadr[jid]] = ang
        mujoco.mj_kinematics(m, self.d)
        # A coupled joint is not a free variable: it is eliminated from the solve and set from its master
        # after every step. Kept as a soft row instead, a straight knee (where the slide has a vertical
        # Jacobian and the hinge none) jammed the solve: it pushed the slide against the coupling.
        self.slaves = [(m.jnt_qposadr[m.eq_obj1id[k]], m.jnt_dofadr[m.eq_obj1id[k]],
                        m.jnt_qposadr[m.eq_obj2id[k]], m.jnt_dofadr[m.eq_obj2id[k]], m.eq_data[k, 0:5].copy())
                       for k in self.couplings]

    def set_qpos(self, qpos: np.ndarray) -> None:
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)

    def poses(self) -> dict[str, dict]:
        return {iid: Pose(self.d.xpos[bid], self.d.xquat[bid]).to_dict() for iid, bid in self.b.body_of.items()}

    def _loop_rows(self):
        m, d = self.m, self.d
        rows, res = [], []
        jp1, jp2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for k in self.connects:
            b1, b2 = m.eq_obj1id[k], m.eq_obj2id[k]
            p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[k, 0:3]
            p2 = d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ m.eq_data[k, 3:6]
            mujoco.mj_jac(m, d, jp1, None, p1, b1)
            mujoco.mj_jac(m, d, jp2, None, p2, b2)
            rows.append(jp1 - jp2)
            res.append(p1 - p2)
        for k in self.couplings:
            j1, j2 = m.eq_obj1id[k], m.eq_obj2id[k]
            a1, a2 = m.jnt_qposadr[j1], m.jnt_qposadr[j2]
            c = m.eq_data[k, 0:5]
            x = d.qpos[a2] - m.qpos0[a2]
            row = np.zeros((1, m.nv))
            row[0, m.jnt_dofadr[j1]] = 1.0
            row[0, m.jnt_dofadr[j2]] = -(c[1] + 2 * c[2] * x + 3 * c[3] * x ** 2 + 4 * c[4] * x ** 3)
            rows.append(row)
            res.append(np.array([d.qpos[a1] - m.qpos0[a1] - (c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4)]))
        if rows:
            return np.vstack(rows), np.concatenate(res)
        return np.zeros((0, m.nv)), np.zeros(0)

    def _poly(self, c, x):
        return c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4

    def _set_slaves(self) -> None:
        m, d = self.m, self.d
        for qa, _da, qm, _dm, c in self.slaves:
            d.qpos[qa] = m.qpos0[qa] + self._poly(c, d.qpos[qm] - m.qpos0[qm])

    def _reduce(self) -> np.ndarray:
        """T (nv x nv): full dq = T @ reduced dq, with each slave following its master's derivative."""
        m, d = self.m, self.d
        T = np.eye(m.nv)
        for _qa, da, qm, dm, c in self.slaves:
            x = d.qpos[qm] - m.qpos0[qm]
            T[da, da] = 0.0
            T[da, dm] = c[1] + 2 * c[2] * x + 3 * c[3] * x ** 2 + 4 * c[4] * x ** 3
        return T

    def _gp(self, bid):
        return self.d.xpos[bid] + self.d.xmat[bid].reshape(3, 3) @ self._local

    def _cost(self, bid, tgt, want_rot) -> float:
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        c = float(np.sum((tgt.p - self._gp(bid)) ** 2))
        if want_rot:
            c += float(np.sum((0.1 * quat_err(tgt.q, d.xquat[bid])) ** 2))
        _, rl = self._loop_rows()
        return c + LOOP_W * float(rl @ rl)

    def drag(self, instance: str, target: dict, iters: int = 100, tol: float = 1e-7,
             budget_ms: float = 20.0, grab=None, frozen=None) -> dict:
        """Pull the point `grab` (instance frame; default its centre of mass) towards target pos,
        and the instance's orientation towards target quat if given. An instance origin often sits
        on its own axis, where pulling does nothing, hence the grab point. `frozen`: dof indices held still
        (a paused run's pull moves only the body, or only the suit)."""
        t0 = time.perf_counter()
        m, d = self.m, self.d
        if instance not in self.b.body_of:
            raise KeyError(instance)
        bid = self.b.body_of[instance]
        tgt = Pose.from_dict(target)
        local = np.asarray(grab, float) if grab is not None else m.body_ipos[bid].copy()

        self._local = local

        def gp():
            return d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ local
        want_rot = "quat" in target
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        it = 0
        for it in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jac(m, d, jacp, jacr, gp(), bid)
            e = [tgt.p - gp()]
            J = [jacp]
            if want_rot:
                e.append(0.1 * quat_err(tgt.q, d.xquat[bid]))  # 0.1 m per rad: position dominates
                J.append(0.1 * jacr)
            Jl, rl = self._loop_rows()
            A = np.vstack(J + [np.sqrt(LOOP_W) * Jl])
            b = np.concatenate(e + [-np.sqrt(LOOP_W) * rl])
            if m.nv == 0 or (time.perf_counter() - t0) * 1e3 > budget_ms:
                break  # the app sends the latest pose only; a partial answer now beats a late one
            if self.slaves or frozen is not None:
                T = self._reduce()
                if frozen is not None and len(frozen):
                    T[:, frozen] = 0.0
                Ar = A @ T
                # Error-scaled damping (Sugihara 2011): a coupled slide gives a straight knee a tiny
                # vertical Jacobian (its slope, 4 mm/rad), and undamped Gauss-Newton turned a 0.25 m
                # vertical pull into -59 rad of knee. Damping on the order of the error kills that
                # near-null direction far from the target and fades as the target is reached.
                lam = DAMP + float(e[0] @ e[0])
                dq = T @ np.linalg.solve(Ar.T @ Ar + lam * np.eye(m.nv), Ar.T @ b)
            else:
                dq = np.linalg.solve(A.T @ A + DAMP * np.eye(m.nv), A.T @ b)
            # Cap the step: a target far outside the reachable set otherwise makes Gauss-Newton
            # overshoot around a hinge's circle and settle on the wrong side.
            n = np.linalg.norm(dq)
            if n > MAX_STEP:
                dq *= MAX_STEP / n
            # Backtracking: Gauss-Newton 2-cycles around a hinge when the target is out of reach
            # (a large-residual problem), so only accept steps that lower the cost.
            c0 = float(b @ b)
            q0 = d.qpos.copy()
            for _ in range(8):
                d.qpos[:] = q0
                mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
                for j in self.limited:
                    a = m.jnt_qposadr[j]
                    d.qpos[a] = np.clip(d.qpos[a], *m.jnt_range[j])
                self._set_slaves()
                if self._cost(bid, tgt, want_rot) < c0:
                    break
                dq *= 0.5
            else:
                d.qpos[:] = q0
                break
            if np.linalg.norm(dq) < tol:
                break
        # Close loops exactly: minimum-norm Newton steps on the closure alone.
        for _ in range(20):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Jl, rl = self._loop_rows()
            if not len(rl) or np.abs(rl).max() < 1e-9:
                break
            dq = Jl.T @ np.linalg.solve(Jl @ Jl.T + 1e-12 * np.eye(len(rl)), -rl)
            mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        _, rl = self._loop_rows()
        at_limit = sorted({self.seat_of_joint[j] for j in self.limited
                           if min(abs(d.qpos[m.jnt_qposadr[j]] - m.jnt_range[j][0]),
                                  abs(d.qpos[m.jnt_qposadr[j]] - m.jnt_range[j][1])) < 1e-6})
        return {"poses": self.poses(), "residual": float(np.linalg.norm(tgt.p - gp())), "grab_pos": gp().tolist(),
                "loop_gap": float(np.abs(rl).max()) if len(rl) else 0.0, "at_limit": at_limit,
                "iterations": it + 1, "ms": 1e3 * (time.perf_counter() - t0)}
