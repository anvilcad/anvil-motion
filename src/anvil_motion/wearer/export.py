"""Export the wearer's leg skin as separate STLs in a suit designer's frame, with the joints that move them.

    anvil-motion wearer export --profile ansur2-male-p50 --side right --frame knee \
        --segments thigh,shank,foot --out DIR [--units mm]

Frame "knee" (trial2's leg frame): origin on the knee joint centre with the knee straight, x forward, y LATERAL
(for a right leg that is the body's -y, so the right leg is mirrored into it), z up. One STL per segment, so the
knee and ankle can move; "foot" is the shoe envelope. Each is a closed loft (watertight).

joints.json next to them says how the segments move, in the same frame and units:
- the knee is NOT a plain hinge: the shank turns about the knee axis by the flexion angle phi and its origin
  translates by (tx(phi), tz(phi)) in the thigh frame, quartics from OpenSim gait2392 (Yamaguchi & Zajac 1989),
  scaled to this thigh. About 26 mm along the thigh and 7 mm forward over 0-120 deg.
- the ankle turns about the talocrural axis, the foot about the subtalar axis (gait2392's directions).
- contact_foundation: the skin under a pad as an elastic foundation, keyed by body patch (suit_run.foundation):
  kw/kt in Pa/m at small compression over E0's range, the depth to bone, and a pressure-depth table to it. SI,
  whatever --units says.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from .body import build
from .loft import loft
from .profile import load

SEGS = {"thigh": "thigh", "shank": "shank", "foot": "foot"}


def _frame(body, side: str, units: float):
    """world (standing) -> export frame."""
    o = body.landmarks[f"kjc_{side}"]
    s = -1.0 if side == "r" else 1.0  # y lateral: the right leg's lateral is the body's -y

    def pt(p):
        p = (np.asarray(p, float) - o) * [1, s, 1]
        return p / units

    def ax(a):  # axes are pseudovectors: a y-mirror flips x and z (keeps the positive sense anatomical)
        a = np.asarray(a, float)
        return a if s > 0 else np.array([-a[0], a[1], -a[2]])
    return pt, ax, s


def _foundation() -> dict:
    from ..suit_run import foundation
    f = foundation()
    f["cross_check"] = ("Sun 2023 measured whole-cuff stiffness on the leg (strap and pad included): 188-10835 N/m "
                        "per axis, about 3e3-1.5e5 Pa/m over trial2's cuff pad (707 cm2 [est]); softer than kw "
                        "here, as a strap in series would make it")
    return f


def export(profile="ansur2-male-p50", side: str = "r", segments=("thigh", "shank", "foot"), out: str | Path = ".",
           units: str = "mm") -> dict:
    side = {"right": "r", "left": "l"}.get(side, side)
    if side not in ("r", "l"):
        raise ValueError("side is right or left")
    u = {"mm": 1e-3, "m": 1.0}[units]
    body = build(load(profile))
    pt, ax, s = _frame(body, side, u)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in segments:
        seg = f"{SEGS[name]}_{side}"
        V, F = loft(body.segments[seg].sections)
        Vt = pt(V)
        if s < 0:
            F = F[:, ::-1]  # a mirror turns the faces inside out
        mesh = trimesh.Trimesh(Vt, F)
        f = out / f"wearer_{name}_{'right' if side == 'r' else 'left'}.stl"
        mesh.export(f)
        files[name] = {"stl": f.name, "watertight": bool(mesh.is_watertight), "volume": float(mesh.volume),
                       "segment": seg, "mass_kg": body.segments[seg].mass}
    J = {j.name: j for j in body.joints}
    kf = J[f"knee_flex_{side}"]
    tx, tz = J[f"knee_tx_{side}"], J[f"knee_tz_{side}"]
    info = {
        "profile": body.profile.summary(), "side": "right" if side == "r" else "left", "units": units,
        "frame": "origin on the knee joint centre with the knee straight; x forward, y lateral, z up",
        "files": files,
        "hip": {"centre": pt(body.landmarks[f"hjc_{side}"]).tolist()},
        "knee": {
            "centre": [0.0, 0.0, 0.0], "axis": ax(kf.axis).tolist(),
            "flexion_range_deg": [float(np.degrees(kf.range[0])), float(np.degrees(kf.range[1]))],
            "active_range_deg": [float(np.degrees(v)) for v in kf.range_active],
            "moves": ("the shank segment turns about 'axis' through 'centre' by the flexion angle phi (rad, + = flexed, "
                      "shank goes back), and its origin also translates in the thigh frame by tx(phi) along x and tz(phi) "
                      "along z: tx = sum(tx_coef[k] phi^k), tz likewise; apply the translation, then the rotation about the "
                      "translated centre. This is OpenSim gait2392's knee (Yamaguchi & Zajac 1989), not a plain hinge: a "
                      "suit's single pin on the axis at standing will not follow it."),
            "tx_coef": (np.asarray(tx.polycoef) / u).tolist(), "tz_coef": (np.asarray(tz.polycoef) / u).tolist(),
            "translation_at_deg": {str(dg): [float(np.polynomial.polynomial.polyval(np.radians(dg), tx.polycoef) / u),
                                             float(np.polynomial.polynomial.polyval(np.radians(dg), tz.polycoef) / u)]
                                   for dg in (0, 30, 60, 90, 120)},
            "source": kf.source},
        "ankle": {"centre": pt(body.landmarks[f"ajc_{side}"]).tolist(), "axis": ax(J[f"ankle_{side}"].axis).tolist(),
                  "moves": "the talus and foot turn about 'axis' through 'centre' (+ = dorsiflexion)",
                  "range_deg": [float(np.degrees(v)) for v in J[f"ankle_{side}"].range]},
        "subtalar": {"centre": pt(body.landmarks[f"sub_{side}"]).tolist(), "axis": ax(J[f"subtalar_{side}"].axis).tolist(),
                     "moves": "the foot (and shoe) turns about 'axis' through 'centre' (+ = inversion)",
                     "range_deg": [float(np.degrees(v)) for v in J[f"subtalar_{side}"].range]},
        "contact_foundation": _foundation(),
        "accuracy": "ellipse lofts fitted to ANSUR II circumferences at their handbook landmarks: about +-5 mm; no "
                    "kneecap, hamstring groove or calf asymmetry; the shoe is trial2's low-top trainer envelope, scaled",
        "assumptions": body.assumptions,
        "generated_by": "anvil-motion wearer export",
    }
    (out / "joints.json").write_text(json.dumps(info, indent=1) + "\n")
    return info
