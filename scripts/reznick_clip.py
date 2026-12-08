"""Convert a Reznick et al. 2021 treadmill trial (fetched by fetch_reznick.py) into wearer clips.

    uv run python scripts/reznick_clip.py AB01 [--seconds 10]

For each steady speed (0.8, 1.0, 1.2 m/s) it writes data/clips/reznick-AB01-walk-1x2.npz and so on.
How the motion maps onto the body (CR-motion-4 2.2). Every estimate goes into the clip's assumptions.
- Lab frame (x = subject's right, y = forward, z = up) -> ours (x forward, y left, z up).
- Pelvis: the ASIS/PSIS markers give its orientation. The hip joint centres come from Harrington et al.
  2007 (J Biomech 40:595-602), and their midpoint is the body's pelvis origin.
- Hips and knees: Plug-in Gait angles. They use the same order (flexion, adduction, rotation) and signs
  as body.py, relative to the same marker-defined pelvis and thigh. The knee's varus and rotation are
  dropped: the body's knee has one freedom. A hyperextended knee (PiG flexion < 0) is held at 0.
- Ankle: PiG dorsiflexion onto the talocrural axis. Subtalar and MTP are held at 0.
- Trunk: no upper-body markers in this set. The lumbar joint cancels the pelvis's tilt and obliquity, so
  the trunk stays upright, and the arms hang still.
- Body: ANSUR p50 scaled to the subject's own thigh and shank lengths (median over the trial).
- Mass: the mean vertical force over the whole trial divided by g. The plates are in N, not the README's
  N/kg (AB01: 866 N mean, so 88.3 kg).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anvil_motion.wearer.clips import CLIPS, Clip  # noqa: E402

RAW = Path("/mnt/anvil/motion-data/reznick")
G = 9.80665
LAB2W = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # ours = LAB2W @ lab
D = np.pi / 180


def _quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()  # x y z w
    return np.c_[q[:, 3], q[:, :3]]


def convert(part: str, seconds: float = 10.0) -> list[Path]:
    z = np.load(RAW / f"{part}_Tread_i0.npz")
    mk = {k[len("markers__"):]: (LAB2W @ z[k][:, :3].T).T for k in z.files if k.startswith("markers__")}
    F = -(z["forceplates__LForce"] + z["forceplates__RForce"])  # the force on the body, lab frame
    n = len(mk["RASI"])
    F100 = (LAB2W @ np.nanmean(F[: n * 10].reshape(n, 10, 3), axis=1).T).T
    mass = float(np.nanmean(F100[:, 2]) / G)

    # pelvis frame (ours): y from RASI to LASI, x forward from mid-PSIS to mid-ASIS, made orthogonal
    asi = 0.5 * (mk["RASI"] + mk["LASI"])
    psi = 0.5 * (mk["RPSI"] + mk["LPSI"])
    ey = mk["LASI"] - mk["RASI"]
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    fx = asi - psi
    ez = np.cross(fx, ey)
    ez /= np.linalg.norm(ez, axis=1)[:, None]
    ex = np.cross(ey, ez)
    R = np.stack([ex, ey, ez], axis=2)  # columns are the pelvis axes in world
    PW = np.nanmedian(np.linalg.norm(mk["LASI"] - mk["RASI"], axis=1)) * 1000
    PD = np.nanmedian(np.linalg.norm(asi - psi, axis=1)) * 1000
    # Harrington 2007 (mm, pelvis frame at mid-ASIS: x anterior, y lateral, z superior)
    hx, hy, hz = -0.24 * PD - 9.9, 0.33 * PW + 7.3, -0.30 * PW - 10.9
    hjc = {s: asi + np.einsum("nij,j->ni", R, np.array([hx, sg * hy, hz]) / 1000) for s, sg in (("l", 1), ("r", -1))}
    root = 0.5 * (hjc["l"] + hjc["r"])
    kjc = {s: 0.5 * (mk[f"{S}KNE"] + mk[f"{S}KNEM"]) for s, S in (("l", "L"), ("r", "R"))}
    ajc = {s: 0.5 * (mk[f"{S}ANK"] + mk[f"{S}ANKM"]) for s, S in (("l", "L"), ("r", "R"))}
    thigh = float(np.nanmedian([np.linalg.norm(hjc[s] - kjc[s], axis=1) for s in "lr"]))
    shank = float(np.nanmedian([np.linalg.norm(kjc[s] - ajc[s], axis=1) for s in "lr"]))

    # angles
    tilt = np.arctan2(R[:, 0, 2], R[:, 2, 2])  # pelvis z leaning forward = flexion about +y
    obl = np.arctan2(-R[:, 1, 2], R[:, 2, 2])  # about +x
    J: dict[str, np.ndarray] = {}
    for s, S in (("l", "L"), ("r", "R")):
        hip = z[f"jointAngles__{S}HipAngles"] * D
        knee = z[f"jointAngles__{S}KneeAngles"] * D
        ank = z[f"jointAngles__{S}AnkleAngles"] * D
        # Geometry, not PiG's hip and knee angles: PiG's knee centre (KNE marker + knee width) differs
        # from the mid-epicondyle centre, and borrowing its angles put the model's knee 41 mm lateral of
        # the measured one (5 deg of frontal-plane thigh direction, AB01).
        Rt = np.transpose(R, (0, 2, 1))
        u = np.einsum("nij,nj->ni", Rt, kjc[s] - hjc[s])
        u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.einsum("nij,nj->ni", Rt, ajc[s] - kjc[s])
        v /= np.linalg.norm(v, axis=1)[:, None]
        med = 1.0 if s == "r" else -1.0  # the medial direction is +y for the right leg
        add = np.arcsin(np.clip(med * u[:, 1], -1, 1))
        flex = np.arctan2(u[:, 0], -u[:, 2])
        kf = np.arccos(np.clip(np.sum(u * v, axis=1), -1, 1))
        # Hip rotation: the one that puts the shank in the body's knee plane. Undefined with the knee
        # straight, so it blends into PiG's rotation below 25 deg of flexion.
        cf, sf, ca, sa = np.cos(flex), np.sin(flex), np.cos(add), np.sin(add)
        s0 = np.empty_like(v)
        for i in range(len(v)):
            Ry = np.array([[cf[i], 0, -sf[i]], [0, 1, 0], [sf[i], 0, cf[i]]])  # rotation by -flex about y
            a_ = med * add[i]  # right: about +x by add; left: about -x by add, i.e. about +x by -add
            Rx = np.array([[1, 0, 0], [0, np.cos(a_), -np.sin(a_)], [0, np.sin(a_), np.cos(a_)]])
            s0[i] = (Ry @ Rx).T @ v[i]
        psi = np.arctan2(-s0[:, 1], -s0[:, 0])  # about +z
        rot_geo = psi if s == "r" else -psi
        w = np.clip((kf - 10 * D) / (15 * D), 0, 1)
        J[f"hip_flex_{s}"], J[f"hip_add_{s}"] = flex, add
        J[f"hip_rot_{s}"] = w * rot_geo + (1 - w) * hip[:, 2]
        J[f"knee_flex_{s}"] = kf
        J[f"ankle_{s}"] = ank[:, 0]
    J["lumbar_flex"] = -tilt
    J["lumbar_bend"] = -obl

    cut = z["events__cutPoints"].astype(int)
    cv = z["events__VelProf__cvel"][0]
    out = []
    for a, b in cut[:3]:
        speed = round(float(np.nanmean(cv[a:b])), 1)
        a0 = a + 300  # skip 3 s after the speed change
        b0 = min(b, a0 + int(seconds * 100))
        sl = slice(a0, b0)
        chans = sorted(J)
        Q = np.stack([J[c][sl] for c in chans], axis=1)
        prof = {"id": f"reznick-{part}", "base": "ansur2-male-p50", "mass": round(mass, 2),
                "mm": {**_profile_mm(thigh, shank), "hjc_separation": round(2 * hy, 1)}}
        meta = {"id": f"reznick-{part}-walk-{str(speed).replace('.', 'x')}", "task": "walk",
                "dataset": "Reznick et al. 2021, Sci Data 8:282, Streaming.mat (figshare 14558181)",
                "licence": "CC0", "citation": "E. Reznick, K. Embry, R. Neuman, E. Bolivar, N. Fey, R. Gregg, "
                "Human lower-limb kinematics and kinetics during continuously varying locomotion, Sci Data 2021",
                "subject": part, "speed_mps": speed, "frames": [int(a0), int(b0)], "fps": 100, "profile": prof,
                "channels": chans, "has_grf": True,
                "measured": {"mass_kg": mass, "thigh_m": thigh, "shank_m": shank, "PW_mm": PW, "PD_mm": PD},
                "assumptions": [
                    "hip joint centres by Harrington 2007 from ASIS/PSIS",
                    "hip flexion/adduction and knee flexion from measured joint-centre vectors; hip rotation puts the shank in the knee plane (PiG's value below 25 deg of knee flexion)",
                    "ankle = PiG dorsiflexion on the talocrural axis; subtalar and MTP at 0",
                    "no upper-body markers: trunk kept upright (lumbar cancels pelvic tilt and obliquity), arms still",
                    "body: ANSUR p50 scaled to the subject's measured thigh and shank",
                    "mass from mean vertical force / g over the whole trial"]}
        t = np.arange(b0 - a0) / 100.0
        markers = {k: mk[k][sl] for k in ("RHEE", "LHEE", "RTOE", "LTOE", "RKNE", "LKNE", "RANK", "LANK")}
        markers["HJC_R"], markers["HJC_L"] = hjc["r"][sl], hjc["l"][sl]
        markers["KJC_R"], markers["KJC_L"] = kjc["r"][sl], kjc["l"][sl]
        markers["AJC_R"], markers["AJC_L"] = ajc["r"][sl], ajc["l"][sl]
        clip = Clip(meta, t, root[sl], _quat(R[sl]), Q, F100[sl] / (mass * G), markers)
        out.append(clip.save(CLIPS / f"{meta['id']}.npz"))
        print(out[-1], f"{speed} m/s, {len(t)} frames, mass {mass:.1f} kg, thigh {thigh * 1000:.0f} shank {shank * 1000:.0f} mm")
    return out


def _profile_mm(thigh: float, shank: float) -> dict:
    """Scale every ANSUR p50 length by the leg ratio, then set the leg exactly."""
    import json
    from anvil_motion.wearer.profile import DATA
    base = json.loads((DATA / "profiles" / "ansur2-male-p50.json").read_text())["mm"]
    r = (thigh + shank) / ((base["trochanterionheight"] - base["lateralmalleolusheight"]) / 1000)
    mm = {k: round(v * r, 1) for k, v in base.items()}
    ank = mm["lateralmalleolusheight"]
    mm["lateralfemoralepicondyleheight"] = round(ank + shank * 1000, 1)
    mm["trochanterionheight"] = round(ank + (shank + thigh) * 1000, 1)
    return mm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    convert(a.part, a.seconds)
