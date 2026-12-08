"""Side job for suit-torso-7a (via manager-18): fit the cradle and back pod on the p50 wearer.

    uv run python scripts/torso_pods.py > report.md

Read only: /mnt/anvil/suit-torso/stl/{cradle,backpod,backpod-lid}.stl (mm). Part frames: X across the
body, Y up, Z out of the body, Z = 0 on the skin.
- Cradle: centred on the `chest` site, long axis horizontal.
- Back pod: on the back midline 100 mm above the `back` site, Z backwards, with the lid on top.
Both are rigid on the thorax segment; straps are not modelled.
Gaps are signed distances from the pod's skin-side surface to the body's surface (+ gap, - interference).
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from anvil_motion.wearer import build, load  # noqa: E402
from anvil_motion.wearer import mj as W  # noqa: E402
from anvil_motion.wearer.loft import loft  # noqa: E402

STL = Path("/mnt/anvil/suit-torso/stl")
D = np.pi / 180


def part(name: str) -> trimesh.Trimesh:
    return trimesh.load(STL / f"{name}.stl")  # mm


def place(mesh: trimesh.Trimesh, R: np.ndarray, p: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.vertices = (R @ (mesh.vertices / 1000.0).T).T + p
    return m


class Pose:
    def __init__(self, body):
        self.b = body
        self.m = W.model(body)
        self.d = mujoco.MjData(self.m)
        self.local = {}
        for s in body.segments.values():
            if s.sections:
                V, F = loft(s.sections)
                self.local[s.name] = (V - s.origin, F)

    def set(self, **angles_deg) -> None:
        d, m = self.d, self.m
        d.qpos[:] = 0
        for k, v in angles_deg.items():
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, W.name(k))]] = v * D
        mujoco.mj_kinematics(m, d)

    def T(self, seg: str):
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, W.name(seg))
        return self.d.xmat[bid].reshape(3, 3).copy(), self.d.xpos[bid].copy()

    def skin(self, seg: str) -> trimesh.Trimesh:
        R, p = self.T(seg)
        V, F = self.local[seg]
        return trimesh.Trimesh((R @ V.T).T + p, F, process=False)

    def on_thorax(self, mesh_world_standing: trimesh.Trimesh) -> trimesh.Trimesh:
        """A mesh placed in the standing pose, carried rigidly by the thorax into the current pose."""
        R, p = self.T("thorax")
        o = self.b.segments["thorax"].origin
        m = mesh_world_standing.copy()
        m.vertices = (R @ (mesh_world_standing.vertices - o).T).T + p
        return m


def gap(points: np.ndarray, skin: trimesh.Trimesh) -> np.ndarray:
    """+ outside the skin (a gap), - inside (interference), metres. trimesh: + inside."""
    return -trimesh.proximity.signed_distance(skin, points)


def min_gap(a: trimesh.Trimesh, skin: trimesh.Trimesh) -> float:
    pts = np.vstack([a.vertices, a.sample(2000, seed=1)])
    return float(gap(pts, skin).min())


def strip(mesh_part_mm, R, p, skin, xs, ys) -> np.ndarray:
    """Gap from the skin-side face (Z = 0) of the part at grid points (X across, Y up), mm."""
    pts = np.array([[x, y, 0.0] for y in ys for x in xs]) / 1000.0
    w = (R @ pts.T).T + p
    return (gap(w, skin) * 1000).reshape(len(ys), len(xs))


def main() -> None:
    body = build(load("ansur2-male-p50"))
    P = Pose(body)
    P.set()
    thorax = P.skin("thorax")
    S = body.sites
    out = ["# Torso pods on the p50 wearer (anvil-motion-e2, CR-motion-4 side job)", ""]
    out += ["**The trunk surface is a fitted ellipse loft from ANSUR chest/waist breadth and depth, not a scanned "
            "chest.** A real chest is flatter in front (pectorals) and has a spine groove and scapulae at the back; "
            "the loft has none of them, so the edge gaps below are upper bounds of what a flat part sees on a "
            "real chest, and the back numbers ignore the spine groove and the scapulae. Model accuracy is about "
            "+-5 mm (the band trial2 uses).", ""]

    # cradle: X -> left (+y), Y -> up, Z -> forward (+x)
    Rc = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    pc = S["chest"].pos.copy()
    cradle_mm = part("cradle")
    cradle = place(cradle_mm, Rc, pc)
    # back pod: X -> right (-y) so that Z -> backwards (-x)
    Rb = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    pb = S["back"].pos + np.array([0, 0, 0.100])
    # the back surface at that height: put Z = 0 on the skin
    sk = thorax
    hit = sk.ray.intersects_location([pb + np.array([-0.5, 0, 0])], [[1, 0, 0]])[0]
    pb[0] = hit[:, 0].min()
    back = place(part("backpod"), Rb, pb)
    lid = place(part("backpod-lid"), Rb, pb)
    hitc = sk.ray.intersects_location([pc + np.array([0.5, 0, 0])], [[-1, 0, 0]])[0]
    pc[0] = hitc[:, 0].max()
    cradle = place(cradle_mm, Rc, pc)

    xs_c = np.linspace(-92.5, 92.5, 9)
    ys_c = [-40.0, 0.0, 40.0]
    g = strip(cradle_mm, Rc, pc, thorax, xs_c, ys_c)
    out += ["## 1. Cradle against the chest (standing)", "",
            f"Placed with its centre on the `chest` site, at nipple height {pc[2] * 1000 - body.sole * 1000:.0f} mm "
            "(barefoot), Z = 0 touching the skin at the centre. Gap from the cradle's skin face to the chest, mm "
            "(+ gap, - into the body):", "",
            "| Y (mm, up) \\ X (mm, across) | " + " | ".join(f"{x:+.0f}" for x in xs_c) + " |",
            "|---|" + "---|" * len(xs_c)]
    for y, row in zip(ys_c, g):
        out.append(f"| {y:+.0f} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
    out += ["", f"Chest section used: {2 * body.profile.m('chestdepth') * 500:.0f} mm deep x "
            f"{body.profile.m('chestbreadth') * 1000:.0f} mm wide ellipse (ANSUR chest depth and breadth, p50).", ""]

    xs_b = np.linspace(-66.6, 66.6, 7)
    ys_b = [-45.0, 0.0, 45.0]
    g = strip(part("backpod"), Rb, pb, thorax, xs_b, ys_b)
    out += ["## 2. Back pod against the back", "",
            f"Placed on the midline 100 mm above the `back` site (xiphoid height), Z = 0 on the skin at the centre "
            f"(height {pb[2] * 1000 - body.sole * 1000:.0f} mm barefoot). Standing, mm:", "",
            "| Y \\ X | " + " | ".join(f"{x:+.0f}" for x in xs_b) + " |", "|---|" + "---|" * len(xs_b)]
    for y, row in zip(ys_b, g):
        out.append(f"| {y:+.0f} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
    out += ["",
            "**Forward bend does not change these numbers in this model**: the pod rides on the thorax segment and "
            "the thorax skin is rigid. A real back stretches and the scapulae move apart in a forward bend; the "
            "model has no scapula and no skin stretch, so that question waits. What bending does change is the "
            "pod against the NEXT segment down (the lumbar skin):", "",
            "| lumbar + thorax flexion (deg each) | min gap, back pod to lumbar skin (mm) | to pelvis skin (mm) |",
            "|---|---|---|"]
    for f in (0, 15, 30, 40, -20, -30):
        P.set(lumbar_flex=f, thorax_flex=max(-20, min(40, f)))
        bp = P.on_thorax(back)
        out.append(f"| {f:+d} / {max(-20, min(40, f)):+d} | {min_gap(bp, P.skin('lumbar')) * 1000:.1f} | "
                   f"{min_gap(bp, P.skin('pelvis')) * 1000:.1f} |")
    out += ["", "Ranges used: lumbar flexion -30..60, thorax -20..40 (both estimates in the body until M7 sources "
            "them).", ""]

    # 3. arms
    out += ["## 3. Arms against the pods", "",
            "Shoulder flexion swept with the arm hanging otherwise straight (elbow 0), and a crossed-arms pose. "
            "Minimum gap between the arm's skin (upper arm, forearm, hand) and each pod, mm:", "",
            "| pose | cradle | back pod + lid |", "|---|---|---|"]
    poses = [(f"shoulder flexion {a:+d} deg (both arms)", {"shoulder_flex_r": a, "shoulder_flex_l": a})
             for a in (-60, -30, 0, 30, 60, 90)]
    poses.append(("crossed arms: shoulder flexion 40, adduction 25 (abd -20 is the model's limit), internal "
                  "rotation 70, elbow 110", {f"shoulder_flex_{s}": 40 for s in "rl"} |
                  {f"shoulder_abd_{s}": -20 for s in "rl"} | {f"shoulder_rot_{s}": 70 for s in "rl"} |
                  {f"elbow_flex_{s}": 110 for s in "rl"}))
    for label, ang in poses:
        P.set(**ang)
        c, bp, ld = P.on_thorax(cradle), P.on_thorax(back), P.on_thorax(lid)
        arms = [P.skin(f"{seg}_{s}") for s in "rl" for seg in ("upperarm", "forearm", "hand")]
        gc = min(min_gap(c, a) for a in arms) * 1000
        gb = min(min(min_gap(bp, a), min_gap(ld, a)) for a in arms) * 1000
        out.append(f"| {label} | {gc:.0f} | {gb:.0f} |")
        if label.startswith("crossed"):
            fc = min(min_gap(P.skin(f"forearm_{s}"), P.skin("thorax")) for s in "rl") * 1000
            crossed_chest = fc
    out += ["", f"In the crossed-arms pose the forearms clear the bare chest by {crossed_chest:.0f} mm, and the "
            "cradle's -22 mm means it sits 22 mm into the forearms: with the cradle on, crossed forearms rest on "
            "it and are held about that much further out. How it feels depends on soft tissue the model lacks.",
            "", "**Waits for M7:** the arm-swing range during walking is not sourced yet (a quick search found "
            "clinical maxima only, no walking arc), so the table gives the gap at fixed shoulder angles and the "
            "reader can place the swing on it. The shoulder has no scapula and no clavicle motion, and its ranges "
            "are estimates; crossed arms are therefore an approximation of the posture, not a measured one.", ""]

    # 4. chair
    P.set(hip_flex_r=90, hip_flex_l=90, knee_flex_r=90, knee_flex_l=90)
    th = P.skin("thigh_r")
    seat = float(th.vertices[:, 2].min())
    bp = P.on_thorax(back)
    ld = P.on_thorax(lid)
    pod_rear = float(min(bp.vertices[:, 0].min(), ld.vertices[:, 0].min()))
    band_lo, band_hi = seat + 0.15, seat + 0.55
    rear = {}
    for seg in ("pelvis", "lumbar", "thorax", "head"):
        V = P.skin(seg).vertices
        sel = (V[:, 2] >= band_lo) & (V[:, 2] <= band_hi)
        if sel.any():
            rear[seg] = float(V[sel, 0].min())
    body_rear = min(rear.values())
    pod_z = (float(min(bp.vertices[:, 2].min(), ld.vertices[:, 2].min())) - seat,
             float(max(bp.vertices[:, 2].max(), ld.vertices[:, 2].max())) - seat)
    out += ["## 4. Back pod against a chair back (sitting upright)", "",
            "Chair block (an estimate of a typical office chair, not a standard): flat vertical backrest from "
            "150 to 550 mm above the seat surface, seat surface at the lowest point of the thigh with hips and "
            "knees at 90 deg, trunk upright.", "",
            f"- The back pod spans {pod_z[0] * 1000:.0f}-{pod_z[1] * 1000:.0f} mm above the seat, inside the "
            "backrest band.",
            f"- Its rearmost point sits {(body_rear - pod_rear) * 1000:.0f} mm behind the rearmost back surface in "
            "the band, so **leaning back, the pod touches the backrest first** and holds the back that far off "
            "it. The whole back load then goes through the pod (and its lid).",
            "- Contact pressure is not computed: it needs the lean force, which a kinematic body does not have.",
            ""]
    out += ["## What this cannot say yet", "",
            "- Anything about the scapulae, shoulder blades or spine groove (not modelled).",
            "- Soft tissue: the skin is rigid; a strap pulling the pods in would compress it, the model would "
            "report that as interference.",
            "- Arm swing amplitude in walking and upper-body ranges: estimates until M7.",
            "- One body (ANSUR II male p50)."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
