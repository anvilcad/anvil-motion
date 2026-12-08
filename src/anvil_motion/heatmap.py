"""Per-vertex gap and pressure between the suit and the skin at one moment of a run (CR-motion-4 5.1, run.heatmap).

On request for one frame, not streamed. Poses are the run's own: a recorded frame of a finished run, or the current
state of a paused one. Values follow the vertex order of wearer.get's meshes (segment meshes, suit part meshes).

- A suit part's vertex: gap = signed distance to the nearest of the thigh and shank skin lofts (m, - inside), the
  same section SDF as the contact; pressure = the contact's tissue law at that depth (Pa, static: no ramp, no
  damping, so it is the elastic part of the streamed contact_pressure).
- A skin vertex: the nearest point of the suit (part vertices plus 1500 surface samples each). gap = the distance
  to it; where that suit point is inside this segment's skin and the vertex lies over it (within its depth +
  5 mm), gap = minus its depth and pressure = the tissue law at that depth, else pressure 0. The skin mesh is 32 vertices
  around and a ring every 10 mm (loft.densify), so a pad's patch is several vertices wide.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .suit_run import SKIN, layer_of, tissue_pressure
from .wearer.loft import densify, loft, section_sdf, section_table

CONTACT_SEGS = ("thigh_l", "shank_l")
SUIT_SAMPLES = 1500
OVER = 0.005  # m: a skin vertex takes a suit point's pressure when within its depth + this


def _R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class HeatMap:
    """Built once per run (meshes, samples, section tables); evaluate() per request."""

    def __init__(self, body, suit_info: dict):
        self.body = body
        self.sk = {**SKIN, **(suit_info.get("skin") or {})}
        foam = self.sk.get("foam") or {}
        self.foam_t, self.foam_E = float(foam.get("thickness", 0.0)), float(foam.get("E", 1.0))
        self.tables = {s: section_table(body.segments[s].sections) for s in CONTACT_SEGS}
        self.skin = {}  # segment -> vertices in its own frame (wearer.get's order)
        for name, s in body.segments.items():
            if s.sections:
                self.skin[name] = loft(densify(s.sections))[0] - s.origin
        self.suit = {}  # part -> (vertices in the part frame, dense points in the part frame)
        for pid, p in suit_info["parts"].items():
            mesh = p["mesh_world"]
            V = np.asarray(mesh.vertices, float) - p["frame_origin"]
            S = np.asarray(trimesh.sample.sample_surface_even(mesh, SUIT_SAMPLES, seed=1)[0], float) - p["frame_origin"]
            self.suit[pid] = (V, np.vstack([V, S]))

    def _world(self, poses: dict, name: str, X: np.ndarray) -> np.ndarray:
        pos, quat = poses[name]
        return X @ _R(quat).T + np.asarray(pos, float)

    def _sdf(self, poses: dict, seg: str, W: np.ndarray):
        """Signed distance (m) from world points to a segment's skin, the layer under each nearest skin point."""
        pos, quat = poses[f"wearer.{seg}"]
        loc = (W - np.asarray(pos, float)) @ _R(quat) + self.body.segments[seg].origin
        sd, n = section_sdf(self.tables[seg], loc, normals=True)
        return sd, layer_of(seg, n, self.sk)

    def _pressure(self, sd: np.ndarray, h: np.ndarray) -> np.ndarray:
        depth = np.maximum(-(sd - self.foam_t), 0.0)
        return np.where(depth > 0, tissue_pressure(depth, h, self.sk, self.foam_t, self.foam_E)[0], 0.0)

    def _suit_vs_skin(self, poses: dict, W: np.ndarray):
        """Per point: the smallest sdf over the contact segments, and the pressure there."""
        best = np.full(len(W), np.inf)
        pr = np.zeros(len(W))
        for seg in CONTACT_SEGS:
            sd, h = self._sdf(poses, seg, W)
            take = sd < best
            best = np.where(take, sd, best)
            pr = np.where(take, self._pressure(sd, h), pr)
        return best, pr

    def parts(self) -> list[str]:
        return [f"suit.{p}" for p in self.suit] + [f"wearer.{s}" for s in self.skin]

    def evaluate(self, poses: dict, part: str | None = None, quantity: str = "gap") -> list[dict]:
        if quantity not in ("gap", "pressure"):
            raise ValueError("quantity is gap or pressure")
        names = [part] if part else [f"suit.{p}" for p in self.suit] + [f"wearer.{s}" for s in CONTACT_SEGS]
        out = []
        dense = None
        for name in names:
            kind, _, key = name.partition(".")
            if kind == "suit" and key in self.suit:
                W = self._world(poses, name, self.suit[key][0])
                gap, pr = self._suit_vs_skin(poses, W)
            elif kind == "wearer" and key in self.skin:
                W = self._world(poses, name, self.skin[key])
                if dense is None:
                    pts = np.vstack([self._world(poses, f"suit.{p}", D) for p, (_, D) in self.suit.items()])
                    dense = (pts, cKDTree(pts))
                pts, tree = dense
                dist, idx = tree.query(W)
                Q = pts[idx]
                if key in self.tables:
                    sd, h = self._sdf(poses, key, Q)
                    over = (sd < 0) & (dist <= -sd + OVER)  # the suit point is in the skin, under this vertex
                    gap = np.where(over, sd, dist)
                    pr = np.where(over, self._pressure(sd, h), 0.0)
                else:  # a segment the suit does not touch in this model: the distance only
                    gap, pr = dist, np.zeros(len(W))
            else:
                raise KeyError(f"no part {name!r}; parts: {', '.join(self.parts())}")
            v = gap if quantity == "gap" else pr
            out.append({"id": name, "quantity": quantity, "unit": "m" if quantity == "gap" else "Pa",
                        "values": np.round(v, 6 if quantity == "gap" else 1).tolist(),
                        "range": [float(v.min()), float(v.max())]})
        return out
