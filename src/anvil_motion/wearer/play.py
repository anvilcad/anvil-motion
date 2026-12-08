"""Playing a clip through the body, and the checks that prove the body against measurement (CR-motion-4 6.2).

`frames(body, clip)` poses a free-root body at every clip frame (kinematic: nothing is simulated).
`grf_check` compares the vertical ground reaction force implied by the body's own mass distribution,
m (a_com,z + g), with the force plates of the same trial. Both signals go through the same zero-lag
low-pass (kinematics need it before a double derivative; applying it to the plates too keeps the
comparison like for like, and is stated in the result).
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import mj as W
from .body import BodyDef
from .clips import Clip

G = 9.80665


class Player:
    def __init__(self, body: BodyDef):
        self.body = body
        self.m = W.model(body, root="free")
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(n))
        self.root_adr = m.jnt_qposadr[jid("root")]
        self.adr = {j.name: m.jnt_qposadr[jid(j.name)] for j in body.joints}
        self.coupled = [(self.adr[j.name], self.adr[j.coupled_to], np.asarray(j.polycoef)) for j in body.joints
                        if j.coupled_to]
        self.rng = {j.name: j.range for j in body.joints}
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, W.name("pelvis"))

    def pose(self, root_pos, root_quat, channels, q) -> dict:
        """Sets qpos; returns the joints that had to be clamped to their passive range {name: excess rad}."""
        d = self.d
        d.qpos[:] = 0
        a = self.root_adr
        d.qpos[a:a + 3] = root_pos
        d.qpos[a + 3:a + 7] = root_quat
        clamped = {}
        for c, v in (self.body.rest or {}).items():
            if c not in channels:
                d.qpos[self.adr[c]] = v
        for c, v in zip(channels, q):
            lo, hi = self.rng[c]
            vv = min(max(v, lo), hi)
            if vv != v:
                clamped[c] = float(v - vv)
            d.qpos[self.adr[c]] = vv
        for sa, ma, c in self.coupled:
            d.qpos[sa] = np.polynomial.polynomial.polyval(d.qpos[ma], c)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return clamped

    def com(self) -> np.ndarray:
        return self.d.subtree_com[self.pelvis].copy()

    def site(self, name: str) -> np.ndarray:
        return self.d.site_xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, W.name(name))].copy()


def frames(body: BodyDef, clip: Clip, sites=()) -> dict:
    p = Player(body)
    com, S, clamps = [], {s: [] for s in sites}, {}
    for i in range(len(clip.t)):
        c = p.pose(clip.root_pos[i], clip.root_quat[i], clip.channels, clip.q[i])
        for k, v in c.items():
            clamps[k] = max(clamps.get(k, 0.0), abs(v))
        com.append(p.com())
        for s in sites:
            S[s].append(p.site(s))
    return {"com": np.array(com), "sites": {k: np.array(v) for k, v in S.items()}, "clamped": clamps}


def lowpass(x: np.ndarray, fps: float, fc: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    b, a = butter(4, fc / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def grf_check(body: BodyDef, clip: Clip, fc: float = 6.0, trim: float = 0.5, com: np.ndarray | None = None) -> dict:
    """Ground reaction force in body weights, model against plates: per axis RMS (x fore-aft, y lateral,
    z vertical), the vertical step peaks, and the series. `com` replaces the body's centre of mass (to
    test an alternative mass model against the same plates)."""
    if clip.grf_bw is None:
        raise ValueError(f"clip {clip.id} has no force data")
    fps = float(clip.meta["fps"])
    f = frames(body, clip) if com is None else {"com": com, "clamped": {}}
    c = lowpass(f["com"], fps, fc)
    a = np.gradient(np.gradient(c, 1 / fps, axis=0), 1 / fps, axis=0) / G
    a[:, 2] += 1.0
    meas = lowpass(np.atleast_2d(clip.grf_bw.T).T, fps, fc)
    if meas.shape[1] == 1:  # vertical only
        meas = np.c_[np.full(len(meas), np.nan), np.full(len(meas), np.nan), meas[:, 0]]
    k = int(trim * fps)  # filter and derivative edges
    model, meas = a[k:-k], meas[k:-k]
    err = model - meas
    rms = np.sqrt(np.nanmean(err ** 2, axis=0))
    pk_model, pk_meas = _peaks(model[:, 2]), _peaks(meas[:, 2])
    return {"clip": clip.id, "rms_bw": float(rms[2]), "rms_bw_xyz": rms.tolist(),
            "signal_sd_bw_xyz": np.nanstd(meas, axis=0).tolist(), "max_abs_bw": float(np.abs(err[:, 2]).max()),
            "peak_model_bw": pk_model, "peak_measured_bw": pk_meas,
            "peak_error": float(pk_model / pk_meas - 1), "lowpass_hz": fc, "clamped": f["clamped"],
            "series": {"model": model, "measured": meas}}


def _peaks(x: np.ndarray) -> float:
    """Median of the per-step maxima (each double-hump's larger peak), so one stride cannot decide it."""
    from scipy.signal import find_peaks
    idx, _ = find_peaks(x, distance=30, prominence=0.05)
    return float(np.median(x[idx])) if len(idx) else float(x.max())


def retarget_check(body: BodyDef, clip: Clip) -> dict:
    """Where the body's hip, knee and ankle centres are, against the clip's own marker-derived centres."""
    sites = ("hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l")
    f = frames(body, clip, sites)
    out = {}
    for s in sites:
        key = {"hip": "HJC", "knee": "KJC", "ankle": "AJC"}[s[:-2]] + "_" + s[-1].upper()
        if key in clip.markers:
            e = np.linalg.norm(f["sites"][s] - clip.markers[key], axis=1)
            out[s] = {"rms_mm": float(np.sqrt(np.mean(e ** 2)) * 1000), "max_mm": float(e.max() * 1000)}
    return out
