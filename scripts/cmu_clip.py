"""Convert CMU Graphics Lab motion capture (ASF/AMC) into wearer clips: squat and kneel.

    uv run python scripts/cmu_clip.py 13 13_29 squat cmu-13_29-squat --auto squat
    uv run python scripts/cmu_clip.py 23 23_03 kneel cmu-23_03-kneel --auto kneel

Licence (mocap.cs.cmu.edu): free for all uses, including commercial products, but the data itself may not
be resold. Requested credit: "The data used in this project was obtained from mocap.cs.cmu.edu. The database
was created with funding from NSF EIA-0196217." There is no force data.

Method: forward kinematics of the ASF skeleton (the usual AMC convention: a bone's world rotation is
parent * C * M * C^-1, with M the AMC Euler angles, Rz Ry Rx). That gives joint centres: the hips (the
ends of the hipjoint bones), the knees (femur ends) and the ankles (tibia ends). They are retargeted onto
the body by the same joint-centre geometry as the Reznick clips (scripts/reznick_clip.py).
- Pelvis: the hip axis, with up from the root's own frame.
- Ankle: the foot bone's angle to the shank, relative to its angle in the trial's standing frames.
- Trunk: the thorax bone's rotation relative to the pelvis, split half and half between lumbar and thorax.
- Arms: hang still.
- Scale: the root's path is scaled by the body's leg length / the skeleton's, and starts at the body's
  standing pelvis height.
CMU frame: x = subject's left, y = up, z = forward. 120 frames/s, downsampled here to 100 Hz.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from anvil_motion.wearer import build, load
from anvil_motion.wearer.clips import CLIPS, Clip

RAW = Path("/mnt/anvil/motion-data/cmu")
D = np.pi / 180
C2W = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # ours = C2W @ cmu


def _euler(a) -> np.ndarray:
    x, y, z = a
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def read_asf(path: Path) -> dict:
    bones, hier, sec = {}, {}, None
    cur = None
    for line in path.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0].startswith(":"):
            sec = t[0]
            continue
        if sec == ":bonedata":
            if t[0] == "begin":
                cur = {"dof": []}
            elif t[0] == "end":
                bones[cur["name"]] = cur
            elif t[0] == "name":
                cur["name"] = t[1]
            elif t[0] == "direction":
                cur["dir"] = np.array([float(v) for v in t[1:4]])
            elif t[0] == "length":
                cur["len"] = float(t[1])
            elif t[0] == "axis":
                cur["axis"] = np.array([float(v) for v in t[1:4]]) * D
            elif t[0] == "dof":
                cur["dof"] = t[1:]
        elif sec == ":hierarchy" and t[0] not in ("begin", "end"):
            for ch in t[1:]:
                hier[ch] = t[0]
    return {"bones": bones, "parent": hier}


def read_amc(path: Path) -> list[dict]:
    frames, cur = [], None
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith(("#", ":")):
            continue
        if t[0].isdigit() and len(t) == 1:
            cur = {}
            frames.append(cur)
        elif cur is not None:
            cur[t[0]] = np.array([float(v) for v in t[1:]])
    return frames


def fk(asf: dict, fr: dict) -> dict:
    """World rotation and end point of every bone (CMU frame, ASF length units)."""
    B, P = asf["bones"], asf["parent"]
    r = fr["root"]
    Rr = _euler(r[3:6] * D)
    out = {"root": (Rr, r[:3].copy())}
    order = []

    def visit(n):
        if n in out or n in order:
            return
        p = P[n]
        if p != "root" and p not in out:
            visit(p)
        b = B[n]
        C = _euler(b["axis"])
        ang = np.zeros(3)
        for k, dof in enumerate(b["dof"]):
            ang["xyz".index(dof[1])] = fr.get(n, np.zeros(3))[k] * D
        Rp, pp = out[p]
        R = Rp @ C @ _euler(ang) @ C.T
        out[n] = (R, pp + b["len"] * (R @ b["dir"]))
        order.append(n)
    for n in B:
        visit(n)
    return out


def convert(subj: str, trial: str, task: str, cid: str, window: tuple[int, int] | None, auto: str | None) -> Path:
    asf = read_asf(RAW / f"{subj}.asf")
    amc = read_amc(RAW / f"{trial}.amc")
    n120 = len(amc)
    t120 = np.arange(n120) / 120.0
    t100 = np.arange(int(t120[-1] * 100)) / 100.0
    idx = np.clip(np.round(t100 * 120).astype(int), 0, n120 - 1)  # nearest frame: 120 -> 100 Hz
    F = [fk(asf, amc[i]) for i in idx]
    P = lambda name: np.array([C2W @ f[name][1] for f in F])
    hjc = {"l": P("lhipjoint"), "r": P("rhipjoint")}
    kjc = {"l": P("lfemur"), "r": P("rfemur")}
    ajc = {"l": P("ltibia"), "r": P("rtibia")}
    toe = {"l": P("lfoot"), "r": P("rfoot")}
    Rroot = np.array([C2W @ f["root"][0] @ C2W.T for f in F])
    Rthx = np.array([C2W @ f["thorax"][0] @ C2W.T for f in F])
    ey = hjc["l"] - hjc["r"]
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    up = Rroot[:, :, 2]
    ex = np.cross(ey, up)
    ex /= np.linalg.norm(ex, axis=1)[:, None]
    ez = np.cross(ex, ey)
    R = np.stack([ex, ey, ez], axis=2)
    Rt = np.transpose(R, (0, 2, 1))
    J: dict[str, np.ndarray] = {}
    foot_ang: dict[str, np.ndarray] = {}
    for s in "lr":
        u = np.einsum("nij,nj->ni", Rt, kjc[s] - hjc[s])
        u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.einsum("nij,nj->ni", Rt, ajc[s] - kjc[s])
        v /= np.linalg.norm(v, axis=1)[:, None]
        med = 1.0 if s == "r" else -1.0
        add = np.arcsin(np.clip(med * u[:, 1], -1, 1))
        flex = np.arctan2(u[:, 0], -u[:, 2])
        kf = np.arccos(np.clip(np.sum(u * v, axis=1), -1, 1))
        s0 = np.empty_like(v)
        for i in range(len(v)):
            cf, sf, a_ = np.cos(flex[i]), np.sin(flex[i]), med * add[i]
            Ry = np.array([[cf, 0, -sf], [0, 1, 0], [sf, 0, cf]])
            Rx = np.array([[1, 0, 0], [0, np.cos(a_), -np.sin(a_)], [0, np.sin(a_), np.cos(a_)]])
            s0[i] = (Ry @ Rx).T @ v[i]
        psi = np.arctan2(-s0[:, 1], -s0[:, 0])
        rot_geo = psi if s == "r" else -psi
        w = np.clip((kf - 10 * D) / (15 * D), 0, 1)
        J[f"hip_flex_{s}"], J[f"hip_add_{s}"], J[f"hip_rot_{s}"] = flex, add, w * rot_geo
        J[f"knee_flex_{s}"] = kf
        sh = ajc[s] - kjc[s]
        fo = toe[s] - ajc[s]
        ang = np.arccos(np.clip(np.sum(sh * fo, 1) / np.linalg.norm(sh, axis=1) / np.linalg.norm(fo, axis=1), -1, 1))
        foot_ang[s] = ang
    # Ankle neutral: the shank-foot angle while standing in this trial (knees and hips within 20 deg).
    # The ASF rest pose is not anatomical neutral: its foot bone points 14 deg down, which read a squat's
    # dorsiflexion as -40 deg of plantarflexion.
    # (the CMU skeletons stand with about 11 deg of geometric knee flexion, so the bar is 20 deg)
    stand = np.all([np.abs(J[f"{j}_{s}"]) < 25 * D for j in ("knee_flex", "hip_flex") for s in "lr"], axis=0)
    if stand.sum() >= 10:
        neutral = {s: float(np.median(foot_ang[s][stand])) for s in "lr"}
        ankle_note = f"ankle neutral = the shank-foot angle in this trial's {int(stand.sum())} standing frames"
    else:
        rest = fk(asf, {"root": np.zeros(6)})
        neutral = {}
        for s in "lr":
            sh = rest[f"{s}tibia"][1] - rest[f"{s}femur"][1]
            fo = rest[f"{s}foot"][1] - rest[f"{s}tibia"][1]
            neutral[s] = float(np.arccos(np.dot(sh, fo) / np.linalg.norm(sh) / np.linalg.norm(fo)))
        ankle_note = ("ankle neutral = the ASF rest pose (this trial never stands: knees and hips never both within "
                      "25 deg); the rest pose's foot points about 14 deg down, so dorsiflexion reads about 14 deg low")
    for s in "lr":
        J[f"ankle_{s}"] = neutral[s] - foot_ang[s]  # a smaller angle is dorsiflexion
    # trunk: thorax relative to pelvis, half to each spine joint (flex about y, bend about x)
    Rrel = np.einsum("nji,njk->nik", R, Rthx)
    # thorax's up axis in the pelvis frame: lean forward is flexion, sideways is bend
    zt = Rrel @ np.array([0, 0, 1.0])
    flex_t = np.arctan2(zt[:, 0], zt[:, 2])
    bend_t = np.arctan2(-zt[:, 1], zt[:, 2])
    # the ASF rest pose's own thorax lean is zero by construction
    J["lumbar_flex"], J["thorax_flex"] = 0.5 * flex_t, 0.5 * flex_t
    J["lumbar_bend"], J["thorax_bend"] = 0.5 * bend_t, 0.5 * bend_t

    body = build(load("ansur2-male-p50"))
    leg_b = body.landmarks["hjc_r"][2] - body.landmarks["ajc_r"][2]
    leg_c = float(np.median(np.linalg.norm(hjc["r"] - kjc["r"], axis=1) + np.linalg.norm(kjc["r"] - ajc["r"], axis=1)))
    scale = leg_b / leg_c
    root = 0.5 * (hjc["l"] + hjc["r"]) * scale
    if auto:
        kmax = np.maximum(J["knee_flex_l"], J["knee_flex_r"])
        k = int(np.argmax(kmax))
        window = (max(0, k - 300), min(len(t100), k + 300))
    a, b = window or (0, len(t100))
    sl = slice(a, b)
    # Floor: the lowest support over the clip touches it. A foot is on the floor with the ankle at its standing
    # height; a kneeling knee is on the floor with its centre 50 mm up [est: the kneecap's thickness].
    a_st = body.landmarks["ajc_r"][2]
    sup = np.minimum(np.minimum(ajc["l"][:, 2], ajc["r"][:, 2]) * scale - a_st,
                     np.minimum(kjc["l"][:, 2], kjc["r"][:, 2]) * scale - 0.05)
    root = root.copy()
    root[:, 2] -= float(np.min(sup[sl]))
    root[:, :2] -= root[a, :2]
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R[sl]).as_quat()
    chans = sorted(J)
    meta = {"id": cid, "task": task, "dataset": f"CMU Graphics Lab Motion Capture Database, subject {subj}, trial {trial}",
            "licence": "CMU mocap terms: free for all uses incl. commercial; the data may not be resold",
            "citation": "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created "
                        "with funding from NSF EIA-0196217.",
            "subject": f"cmu-{subj}", "frames_100hz": [a, b], "fps": 100, "profile": "ansur2-male-p50",
            "channels": chans, "has_grf": False,
            "measured": {"leg_scale": scale, "peak_knee_deg": float(np.degrees(np.max(np.maximum(J['knee_flex_l'], J['knee_flex_r'])[sl])))},
            "assumptions": ["joint centres from ASF forward kinematics (bone ends); no marker-level retargeting",
                            "hip rotation from the knee plane above 25 deg of knee flexion, else 0",
                            "trunk: thorax relative to pelvis, split half and half between lumbar and thorax",
                            "arms hang still", "root path scaled by leg length; the floor is where the lowest ankle "
                            "is at its standing height, or a kneeling knee centre 50 mm up [est]",
                            ankle_note,
                            "nearest-frame resampling 120 -> 100 Hz"]}
    clip = Clip(meta, np.arange(b - a) / 100.0, root[sl], np.c_[q[:, 3], q[:, :3]], np.stack([J[c][sl] for c in chans], 1))
    p = clip.save(CLIPS / f"{cid}.npz")
    print(p, f"{task}: {b - a} frames, peak knee {meta['measured']['peak_knee_deg']:.0f} deg, scale {scale:.4f} m/unit")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("trial")
    ap.add_argument("task")
    ap.add_argument("id")
    ap.add_argument("--window", nargs=2, type=int)
    ap.add_argument("--auto", choices=("squat", "kneel"), help="6 s around the deepest knee flexion")
    a = ap.parse_args()
    convert(a.subject, a.trial, a.task, a.id, tuple(a.window) if a.window else None, a.auto)
