"""Motion clips the wearer plays: recorded human motion converted to the body's own coordinates.

A clip is an .npz in data/clips/ (small: a few seconds at 100 Hz) with a JSON header:

  meta:   {id, task, dataset, licence, citation, subject, fps, profile: {...}, assumptions: [...],
           channels: [joint names], has_grf}
  t:          (N,) s
  root_pos:   (N, 3) pelvis origin (mid hip joint centres), world, m
  root_quat:  (N, 4) pelvis orientation, w x y z
  q:          (N, J) joint angles in the order of meta.channels, rad (body.py's signs)
  grf_bw:     (N, 3) optional: measured ground reaction force on the body, both feet, world frame, in
              body weights (z = vertical, x = fore-aft)
  markers:    optional {name: (N, 3)} for retargeting checks (world, m)

The conversion scripts (scripts/reznick_clip.py) keep the raw data outside git, under
/mnt/anvil/motion-data; only clips ship.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .profile import DATA

CLIPS = DATA / "clips"


@dataclass
class Clip:
    meta: dict
    t: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    q: np.ndarray
    grf_bw: np.ndarray | None = None
    markers: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def channels(self) -> list[str]:
        return list(self.meta["channels"])

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def summary(self) -> dict:
        m = self.meta
        return {"id": m["id"], "task": m["task"], "dataset": m["dataset"], "licence": m["licence"],
                "subject": m.get("subject"), "duration_s": self.duration, "fps": m["fps"], "has_grf": self.grf_bw is not None}

    def save(self, path: Path) -> Path:
        arrays = {"meta": np.frombuffer(json.dumps(self.meta).encode(), dtype=np.uint8), "t": self.t,
                  "root_pos": self.root_pos, "root_quat": self.root_quat, "q": self.q}
        if self.grf_bw is not None:
            arrays["grf_bw"] = self.grf_bw
        for k, v in self.markers.items():
            arrays[f"marker__{k}"] = v
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: (v.astype(np.float32) if v.dtype == np.float64 and k not in ("t",) else v)
                                     for k, v in arrays.items()})
        return path

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Root position, orientation and joint angles at time t (linear; quaternion nlerp), held at the ends."""
        t = min(max(t, self.t[0]), self.t[-1])
        i = int(np.searchsorted(self.t, t, side="right") - 1)
        i = min(max(i, 0), len(self.t) - 2)
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        p = (1 - a) * self.root_pos[i] + a * self.root_pos[i + 1]
        q0, q1 = self.root_quat[i], self.root_quat[i + 1]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        qq = (1 - a) * q0 + a * q1
        return p, qq / np.linalg.norm(qq), (1 - a) * self.q[i] + a * self.q[i + 1]


def load(clip_id_or_path: str | Path) -> Clip:
    p = Path(clip_id_or_path)
    if not p.suffix:
        p = CLIPS / f"{clip_id_or_path}.npz"
    if not p.exists():
        raise FileNotFoundError(f"no clip {clip_id_or_path!r}; clips: {', '.join(available())}")
    z = np.load(p)
    meta = json.loads(bytes(z["meta"]).decode())
    markers = {k[len("marker__"):]: z[k].astype(float) for k in z.files if k.startswith("marker__")}
    return Clip(meta, z["t"].astype(float), z["root_pos"].astype(float), z["root_quat"].astype(float),
                z["q"].astype(float), z["grf_bw"].astype(float) if "grf_bw" in z.files else None, markers)


def available() -> list[str]:
    return sorted(p.stem for p in CLIPS.glob("*.npz")) if CLIPS.exists() else []
