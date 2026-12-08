"""The suit in a run, step by step (CR-motion-4 M3; the bodies come from suit_model.py).

Each step:
- the bushing between the cuff and its body segment applies its spring-damper wrench, equal and opposite, at
  the cuff's origin (the suit's knee pin). Its force is the cuff's interaction force.
- a "pin" part's hinge is driven to the body joint it follows (exact landing, as the wearer's joints are).

Measured (series, all streamable through run.start's `stream`):
- wearer.cuff_force (N): the bushing force; wearer.cuff_force_radial (N): its part across the segment (what the
  pad presses into the thigh); wearer.cuff_pressure (Pa): radial force over the pad area; wearer.cuff_torque (N*m);
- wearer.clearance:<part> (m): the part's smallest signed gap to the skin of the thigh and shank lofts
  (+ gap, - inside), every 10 ms;
- wearer.misalign:<part> (m): for a pin part, how far a point 200 mm below the pin, carried by the suit, is from
  the same point carried by the body's shank: the single-pin hinge against the sliding anatomical knee.

Not modelled in this slice (said in the run's notes): suit-skin contact forces (clearance only), the overshoe and
sole (so in stance the cuff carries the pack, which overstates the cuff force), strap slip.
"""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh

from .suit_model import SUN2023, SUN2023_SOURCE
from .wearer import mj as W
from .wearer.loft import section_sdf

CLEAR_EVERY = 10  # steps


def _rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class SuitDriver:
    def __init__(self, built, m, d, dt: float, joint_qadr: dict):
        self.b, self.m, self.d, self.dt = built, m, d, dt
        info = built.suit
        body = built.wearer
        self.body = body
        self.parts = info["parts"]
        self.notes = []
        self.bush = []  # (pid, bid, seg bid, seg name, r_rest (seg frame), K (6), C (6), jadr, dadr)
        self.pins = []  # (pid, bid, qadr, dadr, eid, follow qadr)
        tc = 2 * float(m.opt.timestep)
        total_mass = sum(p["mass"] for p in self.parts.values())
        for pid, p in self.parts.items():
            cfg = p["cfg"]
            kind, arg = cfg["carrier"].split(":", 1)
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"suit.{pid}")
            if kind == "bushing":
                seg = arg
                sbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, W.name(seg))
                st = cfg.get("stiffness", "low")
                K = SUN2023[st] if isinstance(st, str) else st
                K = np.array(list(K["trans"]) + list(K["rot"]), float)
                z = float(cfg.get("damping_ratio", 0.3))
                I_eff = total_mass * 0.15 ** 2  # [est] the suit's mass at 150 mm from the pin
                C = 2 * z * np.sqrt(K * np.array([total_mass] * 3 + [I_eff] * 3))
                r_rest = p["frame_origin"] - body.segments[seg].origin
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"suit.{pid}__free")
                self.bush.append((pid, bid, sbid, seg, r_rest, K, C, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])))
                self.notes.append(f"suit {pid}: bushing to {seg}, stiffness {st if isinstance(st, str) else 'given'} "
                                  f"(trans {K[:3].round(0).tolist()} N/m, rot {K[3:].round(2).tolist()} N*m/rad; "
                                  f"{SUN2023_SOURCE if isinstance(st, str) else 'from the study'}), damping ratio {z} [est]")
                self.pad_area = self._pad_area(p, seg)
            else:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"suit.{pid}__pin")
                eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"suit.{pid}__pin__drive")
                d.eq_active[eid] = 1
                m.eq_solref[eid] = [-1.0 / tc ** 2, -2.0 / tc]
                m.eq_solimp[eid] = [0.9999, 0.9999, 0.001, 0.5, 2.0]
                follow = cfg.get("follow", "knee_flex_l")
                self.pins.append((pid, bid, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]), eid, joint_qadr[follow],
                                  follow))
            p["samples"] = np.vstack([p["mesh_world"].vertices,
                                      trimesh.sample.sample_surface_even(p["mesh_world"], 1500, seed=1)[0]])
        self.segs = [s for s in ("thigh_l", "shank_l", "thigh_r", "shank_r")
                     if any(s.endswith(x) for x in ("_l",)) or True]
        self.seg_bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, W.name(s)) for s in self.segs}
        self.F = np.zeros(6)
        self.clear = {pid: np.nan for pid in self.parts}
        self.step_no = 0
        self.names = (["wearer.cuff_force", "wearer.cuff_force_radial", "wearer.cuff_pressure", "wearer.cuff_torque"]
                      + [f"wearer.clearance:{pid}" for pid in self.parts]
                      + [f"wearer.misalign:{pid}" for pid, *_ in self.pins])
        self.units = {"wearer.cuff_force": "N", "wearer.cuff_force_radial": "N", "wearer.cuff_pressure": "Pa",
                      "wearer.cuff_torque": "N*m", **{f"wearer.clearance:{pid}": "m" for pid in self.parts},
                      **{f"wearer.misalign:{pid}": "m" for pid, *_ in self.pins}}
        self.notes.append("suit: contact between the suit and the skin is not simulated yet; clearance is measured on "
                          "the body's lofts. No overshoe or sole: in stance the cuff carries the pack, which "
                          "overstates the cuff force.")

    def _pad_area(self, p, seg) -> float:
        """The cuff's inner surface within 15 mm of the segment's skin at standing (its pad)."""
        mesh = p["mesh_world"]
        c = mesh.triangles_center
        sd = section_sdf(self.body.segments[seg].sections, c)
        sel = sd < 0.015
        area = float(mesh.area_faces[sel].sum()) / 2.0  # an open shell's faces come in pairs (inside and outside)
        self.notes.append(f"suit pad area {area * 1e4:.0f} cm2: the cuff surface within 15 mm of the bare thigh, "
                          "halved for the shell's two faces [est]")
        return max(area, 1e-4)

    # ------------------------------------------------------------------ helpers
    def _seg_pose(self, bid):
        return self.d.xmat[bid].reshape(3, 3), self.d.xpos[bid]

    def init_state(self) -> None:
        """Cuffs start on their segment, moving with it; pins at the joint they follow."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        for pid, bid, sbid, seg, r_rest, K, C, qa, da in self.bush:
            R, p = self._seg_pose(sbid)
            pos = p + R @ r_rest
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.reshape(-1))
            d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos, q
            v = np.zeros(6)
            mujoco.mj_comPos(m, d)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sbid, v, 0)  # [ang, lin] at the body origin, world
            w, vlin = v[:3], v[3:] + np.cross(v[:3], pos - p)
            d.qvel[da:da + 3] = vlin
            d.qvel[da + 3:da + 6] = R.T @ w  # free joint angular velocity is local
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            d.qpos[qa] = d.qpos[fq]
        mujoco.mj_forward(m, d)

    def before_step(self, follow_targets: dict) -> None:
        m, d, dt = self.m, self.d, self.dt
        mujoco.mj_comPos(m, d)
        for pid, bid, sbid, seg, r_rest, K, C, qa, da in self.bush:
            R, p = self._seg_pose(sbid)
            Rc, pc = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            anchor = p + R @ r_rest
            e_pos = R.T @ (pc - anchor)
            e_rot = _rotvec(R.T @ Rc)
            vs, vc = np.zeros(6), np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sbid, vs, 0)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, vc, 0)
            v_anchor = vs[3:] + np.cross(vs[:3], anchor - p)
            v_cuff = vc[3:]
            ev = R.T @ (v_cuff - v_anchor)
            ew = R.T @ (vc[:3] - vs[:3])
            f_loc = -K[:3] * e_pos - C[:3] * ev
            t_loc = -K[3:] * e_rot - C[3:] * ew
            F, T = R @ f_loc, R @ t_loc
            mujoco.mj_applyFT(m, d, F, T, pc, bid, d.qfrc_applied)
            mujoco.mj_applyFT(m, d, -F, -T, pc, sbid, d.qfrc_applied)
            self.F = np.r_[f_loc, t_loc]
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            tgt = follow_targets.get(fname, float(d.qpos[fq]))
            q_n, v_n = float(d.qpos[qa]), float(d.qvel[da])
            a_des = (tgt - q_n) / dt ** 2 - v_n / dt
            k_, b_ = -float(m.eq_solref[eid, 0]), -float(m.eq_solref[eid, 1])
            m.eq_data[eid, 0] = q_n + (a_des + b_ * v_n) / k_

    def _clearance(self) -> None:
        d = self.d
        for pid, p in self.parts.items():
            bid = self.b.body_of[f"suit.{pid}"]
            R, pos = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            pts = (R @ (p["samples"] - p["frame_origin"]).T).T + pos
            best = np.inf
            for seg in ("thigh_l", "shank_l"):
                Rs, ps = self._seg_pose(self.seg_bid[seg])
                local = (Rs.T @ (pts - ps).T).T + self.body.segments[seg].origin
                best = min(best, float(section_sdf(self.body.segments[seg].sections, local).min()))
            self.clear[pid] = best

    def after_step(self) -> list[float]:
        d = self.d
        if self.step_no % CLEAR_EVERY == 0:
            self._clearance()
        self.step_no += 1
        f, t = self.F[:3], self.F[3:]
        radial = float(np.hypot(f[0], f[1]))
        out = [float(np.linalg.norm(f)), radial, radial / self.pad_area if self.bush else 0.0, float(np.linalg.norm(t))]
        out += [self.clear[pid] for pid in self.parts]
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            side = fname[-1]
            sb = self.seg_bid[f"shank_{side}"]
            P0 = self.body.landmarks[f"kjc_{side}"] + np.array([0.0, 0.0, -0.2])
            Rs, ps = self._seg_pose(sb)
            by_body = ps + Rs @ (P0 - self.body.segments[f"shank_{side}"].origin)
            R, pos = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            by_suit = pos + R @ (P0 - self.parts[pid]["frame_origin"])
            out.append(float(np.linalg.norm(by_suit - by_body)))
        return out
