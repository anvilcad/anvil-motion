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

from anvil_motion.wearer.clips import CLIPS, Clip

RAW = Path("/mnt/anvil/motion-data/reznick")
G = 9.80665
LAB2W = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # ours = LAB2W @ lab
D = np.pi / 180


def _quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()  # x y z w
    return np.c_[q[:, 3], q[:, :3]]


ASSUMPTIONS = [
    "hip joint centres by Harrington 2007 from ASIS/PSIS",
    "hip flexion/adduction and knee flexion from measured joint-centre vectors; hip rotation puts the shank in "
    "the knee plane (PiG's value below 25 deg of knee flexion)",
    "ankle = PiG dorsiflexion on the talocrural axis; subtalar and MTP at 0",
    "no upper-body markers: trunk kept upright (lumbar cancels pelvic tilt and obliquity), arms still",
    "body: ANSUR p50 lengths scaled to the subject's measured thigh and shank; de Leva's table for the "
    "subject's recorded sex",
    "mass from the mean vertical force / g over the subject's level treadmill trial"]
CITATION = ("E. Reznick, K. Embry, R. Neuman, E. Bolivar, N. Fey, R. Gregg, Human lower-limb kinematics and "
            "kinetics during continuously varying locomotion, Sci Data 2021")
NEEDED = ("RASI", "LASI", "RPSI", "LPSI", "RKNE", "RKNEM", "LKNE", "LKNEM", "RANK", "RANKM", "LANK", "LANKM")


def _markers(z) -> dict:
    mk = {}
    for k in z.files:
        if k.startswith("markers__"):
            a = z[k][:, :3].astype(float).copy()
            a[np.all(a == 0, axis=1)] = np.nan  # dropouts are written as zeros at the end of a stair trial
            mk[k[len("markers__"):]] = (LAB2W @ a.T).T
    return mk


def _forces(z, n: int) -> np.ndarray | None:
    if "forceplates__LForce" not in z.files:
        return None
    F = -(z["forceplates__LForce"] + z["forceplates__RForce"])  # the force on the body, lab frame
    return (LAB2W @ np.nanmean(F[: n * 10].reshape(n, 10, 3), axis=1).T).T


def retarget(z, mk) -> dict:
    """Pelvis frame, joint centres and joint angles for every frame (see the module docstring)."""
    asi = 0.5 * (mk["RASI"] + mk["LASI"])
    psi = 0.5 * (mk["RPSI"] + mk["LPSI"])
    ey = mk["LASI"] - mk["RASI"]
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    fx = asi - psi
    ez = np.cross(fx, ey)
    ez /= np.linalg.norm(ez, axis=1)[:, None]
    ex = np.cross(ey, ez)
    R = np.stack([ex, ey, ez], axis=2)  # columns are the pelvis axes in world
    PW = float(np.nanmedian(np.linalg.norm(mk["LASI"] - mk["RASI"], axis=1)) * 1000)
    PD = float(np.nanmedian(np.linalg.norm(asi - psi, axis=1)) * 1000)
    # Harrington 2007 (mm, pelvis frame at mid-ASIS: x anterior, y lateral, z superior)
    hx, hy, hz = -0.24 * PD - 9.9, 0.33 * PW + 7.3, -0.30 * PW - 10.9
    hjc = {s: asi + np.einsum("nij,j->ni", R, np.array([hx, sg * hy, hz]) / 1000) for s, sg in (("l", 1), ("r", -1))}
    kjc = {s: 0.5 * (mk[f"{S}KNE"] + mk[f"{S}KNEM"]) for s, S in (("l", "L"), ("r", "R"))}
    ajc = {s: 0.5 * (mk[f"{S}ANK"] + mk[f"{S}ANKM"]) for s, S in (("l", "L"), ("r", "R"))}
    tilt = np.arctan2(R[:, 0, 2], R[:, 2, 2])  # pelvis z leaning forward = flexion about +y
    obl = np.arctan2(-R[:, 1, 2], R[:, 2, 2])  # about +x
    J: dict[str, np.ndarray] = {}
    Rt = np.transpose(R, (0, 2, 1))
    for s, S in (("l", "L"), ("r", "R")):
        hip = z[f"jointAngles__{S}HipAngles"] * D
        ank = z[f"jointAngles__{S}AnkleAngles"] * D
        # Geometry, not PiG's hip and knee angles: PiG's knee centre (KNE marker + knee width) differs
        # from the mid-epicondyle centre, and borrowing its angles put the model's knee 41 mm lateral of
        # the measured one (5 deg of frontal-plane thigh direction, AB01).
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
        cf, sf = np.cos(flex), np.sin(flex)
        s0 = np.full_like(v, np.nan)
        for i in range(len(v)):
            if not np.isfinite(v[i]).all() or not np.isfinite(flex[i]):
                continue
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
    return {"R": R, "root": 0.5 * (hjc["l"] + hjc["r"]), "hjc": hjc, "kjc": kjc, "ajc": ajc, "J": J,
            "PW": PW, "PD": PD, "hy": hy}


def subject(part: str) -> dict:
    """Mass and segment lengths from the subject's level treadmill trial (the longest, steadiest record)."""
    z = np.load(RAW / f"{part}_Tread_i0.npz")
    mk = _markers(z)
    F = _forces(z, len(mk["RASI"]))
    r = retarget(z, mk)
    # Sex from Normalized.mat's ParticipantDetails (1 = female, 2 = male, per the dataset README), read by
    # range request into participant_details.json: it picks de Leva's table.
    import json
    det = json.loads((RAW / "participant_details.json").read_text())[part]
    sex = {1: "female", 2: "male"}[int(det[1][1][0])]
    return {"sex": sex, "mass": float(np.nanmean(F[:, 2]) / G),
            "thigh": float(np.nanmedian([np.linalg.norm(r["hjc"][s] - r["kjc"][s], axis=1) for s in "lr"])),
            "shank": float(np.nanmedian([np.linalg.norm(r["kjc"][s] - r["ajc"][s], axis=1) for s in "lr"])),
            "hy": r["hy"], "PW": r["PW"], "PD": r["PD"]}


def _save(part, sub, z_r, sl, cid, task, F, extra: dict) -> Path:
    J = z_r["J"]
    chans = sorted(J)
    Q = np.stack([J[c][sl] for c in chans], axis=1)
    prof = {"id": f"reznick-{part}", "base": "ansur2-male-p50", "mass": round(sub["mass"], 2), "sex": sub["sex"],
            "mm": {**_profile_mm(sub["thigh"], sub["shank"]), "hjc_separation": round(2 * sub["hy"], 1)}}
    meta = {"id": cid, "task": task, "dataset": "Reznick et al. 2021, Sci Data 8:282, Streaming.mat (figshare 14558181)",
            "licence": "CC0", "citation": CITATION, "subject": part, "frames": [int(sl.start), int(sl.stop)],
            "fps": 100, "profile": prof, "channels": chans, "has_grf": F is not None,
            "measured": {"mass_kg": sub["mass"], "thigh_m": sub["thigh"], "shank_m": sub["shank"], "PW_mm": sub["PW"],
                         "PD_mm": sub["PD"]},
            "assumptions": ASSUMPTIONS, **extra}
    n = sl.stop - sl.start
    markers = {}
    for side, S in (("r", "R"), ("l", "L")):
        markers[f"HJC_{S}"] = z_r["hjc"][side][sl]
        markers[f"KJC_{S}"] = z_r["kjc"][side][sl]
        markers[f"AJC_{S}"] = z_r["ajc"][side][sl]
    clip = Clip(meta, np.arange(n) / 100.0, z_r["root"][sl], _quat(z_r["R"][sl]), Q,
                None if F is None else F[sl] / (sub["mass"] * G), markers)
    p = clip.save(CLIPS / f"{cid}.npz")
    print(p, f"{task}, {n} frames")
    return p


def convert(part: str, seconds: float = 10.0) -> list[Path]:
    """The three steady treadmill speeds of the level trial."""
    sub = subject(part)
    z = np.load(RAW / f"{part}_Tread_i0.npz")
    mk = _markers(z)
    F = _forces(z, len(mk["RASI"]))
    r = retarget(z, mk)
    cut = z["events__cutPoints"].astype(int)
    cv = z["events__VelProf__cvel"][0]
    out = []
    for a, b in cut[:3]:
        speed = round(float(np.nanmean(cv[a:b])), 1)
        a0 = a + 300  # skip 3 s after the speed change
        sl = slice(a0, min(b, a0 + int(seconds * 100)))
        # Right heel strikes inside the window, as clip times (s): what blending phase-aligns on.
        rhs = np.asarray(z["events__RHS"]).ravel()
        rhs = (rhs - 1 - sl.start)  # MATLAB frames are 1-based
        rhs = rhs[(rhs >= 0) & (rhs < sl.stop - sl.start)] / 100.0
        out.append(_save(part, sub, r, sl, f"reznick-{part}-walk-{str(speed).replace('.', 'x')}", "walk", F,
                         {"speed_mps": speed, "events": {"RHS": [round(float(x), 3) for x in rhs]}}))
    return out


def convert_trial(part: str, mode: str, trial: str, task: str, name: str) -> Path:
    """A whole stair or sit-stand trial: the longest stretch where every marker it needs is present."""
    sub = subject(part)
    z = np.load(RAW / f"{part}_{mode}_{trial}.npz")
    mk = _markers(z)
    ok = np.all([np.isfinite(mk[k]).all(axis=1) for k in NEEDED], axis=0)
    best, cur, start = (0, 0), 0, 0
    for i, g in enumerate(np.r_[ok, False]):
        if g:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur > best[1] - best[0]:
                best = (start, start + cur)
            cur = 0
    sl = slice(*best)
    F = _forces(z, len(mk["RASI"]))
    extra = {"trial": f"{mode}/{trial}"}
    if mode == "Sts":
        extra["note"] = ("force plates: a backless stool on the right plate and the feet on the left, so their sum "
                         "is all the support (seat + feet)")
    return _save(part, sub, retarget(z, mk), sl, f"reznick-{part}-{name}", task, F, extra)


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
    ap.add_argument("--trial", nargs=4, metavar=("MODE", "TRIAL", "TASK", "NAME"),
                    help="e.g. Stair s25dg_01 stairs_up stairs25-up-1")
    a = ap.parse_args()
    if a.trial:
        convert_trial(a.part, *a.trial)
    else:
        convert(a.part, a.seconds)
