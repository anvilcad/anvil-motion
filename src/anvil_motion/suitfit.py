"""Suit parts worn on the wearer, posed with it, and their gap to the skin (CR-motion-4 3.1-3.3, M3a).

Kinematic fitting, the first step of M3: the suit's parts are placed where their carrier puts them; no
contact force is simulated. It answers "where does it touch, and by how much" per clip frame, which is
what a physical try-on can confirm or refute.

Carriers:
- "segment:<seg>": rigid on a body segment (the cuff on the thigh);
- "pin:<seg>:<child seg>": turns with the knee about the suit's own pin, fixed in <seg> at its rest
  position, by the angle of the body's knee. This is trial2's kinematics: a single-pin hinge on the
  anatomical axis at standing. The body's tibia meanwhile slides on its coupled knee, and that difference
  is the misalignment.

Gaps are signed distances from points on each part's surface to the skin of the body regions near it:
+ is a gap, - is the part inside the skin. Bands: |d| <= 5 mm is "touching" (the body model's accuracy,
trial2's band), below -5 mm is "interference".
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh

from .wearer import mj as W
from .wearer.body import BodyDef
from .wearer.loft import loft, section_sdf

TOUCH = 0.005


@dataclass
class SuitPart:
    name: str
    mesh: trimesh.Trimesh  # world coordinates, the body standing
    carrier: str  # "segment:thigh_l" | "pin:thigh_l:shank_l"
    samples: np.ndarray | None = None  # surface points, world, standing


def band(d: float) -> str:
    return "interference" if d < -TOUCH else "touching" if d <= TOUCH else "clear"


class Fit:
    def __init__(self, body: BodyDef, parts: list[SuitPart], regions: dict[str, tuple[str, float, float]],
                 n_samples: int = 3000):
        """regions: name -> (segment, z_lo, z_hi) in standing world height: which skin a gap is reported
        against (the knee band spans both thigh and shank)."""
        self.body = body
        self.m = W.model(body, root="free")
        self.d = mujoco.MjData(self.m)
        self.parts = parts
        self.regions = regions
        for p in parts:
            if p.samples is None:
                pts, _ = trimesh.sample.sample_surface_even(p.mesh, n_samples, seed=1)
                p.samples = np.vstack([p.mesh.vertices, pts])
        self.skin_local = {}
        for s in body.segments.values():
            if s.sections:
                V, F = loft(s.sections)
                self.skin_local[s.name] = (V - s.origin, F)
        m = self.m
        self._jadr = {j.name: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(j.name))])
                      for j in body.joints}
        self._coupled = [(self._jadr[j.name], self._jadr[j.coupled_to], np.asarray(j.polycoef))
                         for j in body.joints if j.coupled_to]
        self._root = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name("root"))])

    # ---------------------------------------------------------------- posing
    def pose(self, root_pos=None, root_quat=None, angles: dict | None = None) -> None:
        d = self.d
        d.qpos[:] = 0
        r = self._root
        d.qpos[r:r + 3] = self.body.segments["pelvis"].origin if root_pos is None else root_pos
        d.qpos[r + 3:r + 7] = [1, 0, 0, 0] if root_quat is None else root_quat
        for k, v in {**(self.body.rest or {}), **(angles or {})}.items():
            j = next(jt for jt in self.body.joints if jt.name == k)
            d.qpos[self._jadr[k]] = min(max(v, j.range[0]), j.range[1])
        for sa, ma, c in self._coupled:
            d.qpos[sa] = np.polynomial.polynomial.polyval(d.qpos[ma], c)
        mujoco.mj_kinematics(self.m, d)

    def T(self, seg: str) -> tuple[np.ndarray, np.ndarray]:
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, W.name(seg))
        return self.d.xmat[bid].reshape(3, 3).copy(), self.d.xpos[bid].copy()

    def angle(self, joint: str) -> float:
        return float(self.d.qpos[self._jadr[joint]])

    def place(self, part: SuitPart, pts: np.ndarray) -> np.ndarray:
        """Standing-world points of a part -> where its carrier has them now."""
        kind, *args = part.carrier.split(":")
        seg = args[0]
        R, p = self.T(seg)
        o = self.body.segments[seg].origin
        if kind == "segment":
            return (R @ (pts - o).T).T + p
        child = args[1]
        side = child[-1]
        pin = self.body.landmarks[f"kjc_{side}"]  # the suit's pin: the anatomical knee centre at standing
        a = self.angle(f"knee_flex_{side}")
        c, s = np.cos(a), np.sin(a)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # about +y: knee flexion's sign in body.py
        local = (Ry @ (pts - pin).T).T + pin
        return (R @ (local - o).T).T + p

    def skin(self, seg: str) -> trimesh.Trimesh:
        R, p = self.T(seg)
        V, F = self.skin_local[seg]
        return trimesh.Trimesh((R @ V.T).T + p, F, process=False)

    # ---------------------------------------------------------------- gaps
    def sdf(self, seg: str, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance from world points to a segment's skin, and the points' standing heights.

        The skin is an ellipse loft (body.py), so the distance is taken in the section plane at the point's own
        height: the ellipse there is interpolated between the rows, and the point's distance to that ellipse
        is solved exactly in the plane. The loft's slope is neglected (sub-mm near the skin; tested against
        trimesh). Above or below the loft, the vertical overshoot is combined in. Thousands of points per millisecond; trimesh's closest-point search took
        minutes per clip."""
        R, p = self.T(seg)
        o = self.body.segments[seg].origin
        local = (R.T @ (pts_world - p).T).T + o  # standing world coordinates
        z = local[:, 2]
        d = section_sdf(self.body.segments[seg].sections, local)
        return d, z

    def gaps(self) -> dict:
        """{part: {region: (min gap m, where on the part (standing world))}} for the pose now."""
        out = {}
        segs = sorted({seg for seg, _lo, _hi in self.regions.values()})
        for part in self.parts:
            pts = self.place(part, part.samples)
            per_seg = {seg: self.sdf(seg, pts) for seg in segs}
            res = {}
            for reg, (seg, zlo, zhi) in self.regions.items():
                sd, z = per_seg[seg]
                sel = (z >= zlo) & (z < zhi)
                if not sel.any():
                    continue
                k = int(np.argmin(np.where(sel, sd, np.inf)))
                res[reg] = (float(sd[k]), None, part.samples[k])
            out[part.name] = res
        return out


def load_stl_parts(specs: list[tuple[str, str, str]], origin: np.ndarray, mirror_y: bool = False) -> list[SuitPart]:
    """[(name, stl path (mm), carrier)] placed so the STL's origin lands on `origin` (world, standing)."""
    parts = []
    for name, path, carrier in specs:
        m = trimesh.load(path)
        V = np.asarray(m.vertices, float) / 1000.0
        F = np.asarray(m.faces)
        if mirror_y:
            V[:, 1] *= -1
            F = F[:, ::-1]
        parts.append(SuitPart(name, trimesh.Trimesh(V + origin, F, process=False), carrier))
    return parts
