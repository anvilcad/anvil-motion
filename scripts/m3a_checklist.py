"""M3a: predict the PLA fit mock-up's fit on the p50 wearer, as a checklist a try-on can confirm or refute.

    uv run python scripts/m3a_checklist.py > docs/M3A_CHECKLIST.md

Parts (trial2, option 2, as drawn, deployed; read only): o2_cuff on the thigh; o2_greave_u, o2_greave_l and
rear (calf shell) turning about the suit's knee pin with the knee. The STLs are in trial2's leg frame (origin
on the exo knee axis, knee straight, +y lateral), so they sit on the LEFT leg unmirrored, origin on the body's
left knee centre (trial2-db's registration). No foam (Bogdan's call for the first prototype): gaps are to bare
skin. The overshoe is not included (no complete mechanism yet).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from anvil_motion.suitfit import Fit, band, load_stl_parts
from anvil_motion.wearer import build, clips, load
from anvil_motion.wearer.play import lowpass

STL = Path("/home/bodas/data/trial2/mech/cad/stl")
PARTS = [("cuff", STL / "o2_cuff.stl", "segment:thigh_l"),
         ("greave_u", STL / "o2_greave_u.stl", "pin:thigh_l:shank_l"),
         ("greave_l", STL / "o2_greave_l.stl", "pin:thigh_l:shank_l"),
         ("rear_shell", STL / "rear.stl", "pin:thigh_l:shank_l")]


STOWED = Path("/mnt/anvil/motion-data/trial2/o2v3_stowed.npz")  # scripts/trial2_stowed_dump.py writes it


def stowed_parts(origin):
    """trial2's option-2 v3 stowed pack: their anim3.poses(0.0) applied to their anim3.load() meshes (leg frame, mm),
    dumped read-only (no writes in trial2's tree) by a helper; their body meshes (thigh, shank, shoe) left out."""
    import trimesh

    from anvil_motion.suitfit import SuitPart
    z = np.load(STOWED)
    names = sorted({k.split("__")[0] for k in z.files} - {"thigh", "shank", "shoe"})
    return [SuitPart(n, trimesh.Trimesh(z[n + "__V"] / 1000.0 + origin, z[n + "__F"], process=False), "segment:thigh_l")
            for n in names]


def pack_thickness(fit, parts, body, zlo=0.05, zhi=0.35):
    """How far the stowed pack stands proud of this body's thigh skin, front / back / medial / lateral, between
    zlo and zhi above the knee axis (m): the largest positive gap of any pack point in each quadrant."""
    K = body.landmarks["kjc_l"]
    pts = np.vstack([p.samples for p in parts])
    sd, _ = fit.sdf("thigh_l", fit.place(parts[0], pts))
    rel = pts - K
    sel = (rel[:, 2] > zlo) & (rel[:, 2] < zhi)
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))  # 0 = front, +90 = lateral (+y, left leg), -90 = medial
    out = {}
    for name, lo, hi in (("front", -45, 45), ("lateral", 45, 135), ("medial", -135, -45)):
        q = sel & (ang >= lo) & (ang < hi)
        out[name] = float(sd[q].max()) if q.any() else float("nan")
    q = sel & ((ang >= 135) | (ang < -135))
    out["back"] = float(sd[q].max()) if q.any() else float("nan")
    out["width"] = float(rel[sel, 1].max() - rel[sel, 1].min())
    return out


def trial2_thickness(parts, body, z_lo=-0.040, z_hi=0.420, band=0.020):
    """trial2's own measure (mech/cad/stow_exp.py `measure`): in 20 mm height bands, how far the pack's points reach
    forward of the thigh's front point on the midline (cx + a) and behind its back point (cx - a); the max over
    bands. Measured on whichever thigh `body` carries. Width: twice the largest |y| of the pack (their definition)."""
    K = body.landmarks["kjc_l"]
    pts = np.vstack([p.samples for p in parts]) - K
    rows = body.segments["thigh_l"].sections
    Z = np.array([r[1] for r in rows]) - K[2]
    o = np.argsort(Z)
    A = np.array([r[2] for r in rows])[o]
    CX = np.array([r[4] for r in rows])[o]
    Z = Z[o]
    front = back = -np.inf
    for z0 in np.arange(z_lo, z_hi, band):
        sel = (pts[:, 2] >= z0) & (pts[:, 2] < z0 + band)
        if not sel.any():
            continue
        zc = z0 + band / 2
        a, c = np.interp(zc, Z, A), np.interp(zc, Z, CX)
        front = max(front, pts[sel, 0].max() - (c + a))
        back = max(back, (c - a) - pts[sel, 0].min())
    return {"front": front, "back": back, "width": 2 * np.abs(pts[:, 1]).max()}


def regions(body):
    L = body.landmarks
    k, a, h = L["kjc_l"][2], L["ajc_l"][2], L["hjc_l"][2]
    return {"thigh": ("thigh_l", k + 0.06, h + 0.2),
            "knee (thigh side)": ("thigh_l", k - 0.2, k + 0.06),
            "knee (shin side)": ("shank_l", k - 0.08, k + 0.2),
            "shin and calf": ("shank_l", a + 0.06, k - 0.08),
            "ankle": ("shank_l", a - 0.2, a + 0.06)}


# trial2's own leg (mech/cad/geom.py, read only): sections (z, a, b, cx) in mm in its leg frame, plus the two
# end rows its kin.py adds. Used as the reference: the same parts on the leg they were drawn around.
T2_THIGH = [[0, 52, 52, 0], [70, 63, 67, 3], [150, 72, 75, 3], [250, 82, 85, 3], [350, 92, 98, 0], [408, 95, 104, 0],
            [470, 80, 95, -10]]
T2_SHANK = [[0, 52, 52, 0], [-60, 50, 48, -2], [-120, 60, 63, -12], [-200, 55, 58, -12], [-300, 45, 47, -8],
            [-380, 38, 36, -2], [-418, 36, 36, 0], [-440, 30, 28, -5]]


def trial2_leg(body):
    """The same body with trial2's thigh and shank surfaces on the left leg."""
    import copy
    b = copy.deepcopy(body)
    K = b.landmarks["kjc_l"]
    for seg, rows in (("thigh_l", T2_THIGH), ("shank_l", T2_SHANK)):
        b.segments[seg].sections = [("z", K[2] + z / 1000, a / 1000, bb / 1000, K[0] + cx / 1000, K[1])
                                    for z, a, bb, cx in rows]
    return b


def fmt(d):
    return f"{d * 1000:+.1f}"


def cuff_where(fit, cuff, body) -> str:
    sd, _z = fit.sdf("thigh_l", cuff.samples)
    k = int(np.argmin(sd))
    rel = (cuff.samples[k] - body.landmarks["kjc_l"]) * 1000
    side = "lateral" if rel[1] > 30 else "medial" if rel[1] < -30 else "front" if rel[0] > 0 else "back"
    return (f"{fmt(sd[k])} mm, {rel[2]:.0f} mm above the knee axis, on the {side} side. By height above the knee: "
            + ", ".join(f"{int(h * 1000)} mm: {fmt(sd[np.abs(cuff.samples[:, 2] - body.landmarks['kjc_l'][2] - h) < 0.012].min())}"
                        for h in (0.05, 0.1, 0.15, 0.2, 0.25)))


def main() -> None:
    body = build(load("ansur2-male-p50"))
    parts = load_stl_parts([(n, str(p), c) for n, p, c in PARTS], body.landmarks["kjc_l"])
    fit = Fit(body, parts, regions(body))
    out = ["# M3a: predicted fit of trial2's option-2 leg parts on the p50 wearer (no foam)", "",
           "Generated by `scripts/m3a_checklist.py` (anvil-motion). **A prediction for the PLA try-on to confirm or "
           "refute**, line by line. Gaps are to BARE skin (no EVA sleeve, no cuff lining). + is a gap, - is the part "
           "inside the body model's skin. |gap| <= 5 mm is 'touching': the body is an ellipse loft fitted to ANSUR "
           "circumferences, good to about +-5 mm; a real leg has a kneecap, a hamstring groove and an uneven calf "
           "that it lacks.", "",
           "Setup: ANSUR II male p50 (stature 1755 mm, 84.6 kg); suit on the LEFT leg, its knee pin on the body's "
           "knee centre with the knee straight (trial2-db's registration); cuff rigid on the thigh (no strap "
           "compliance); greaves and calf shell turning on the suit's pin with the body's knee angle while the "
           "body's tibia slides on its anatomical knee (gait2392 coupling). Overshoe and stowed poses: not in this "
           "checklist.", ""]

    # 0. the stowed pack on the upper thigh: where trial2's slimmer thigh matters most
    t2 = trial2_leg(body)
    if STOWED.exists():
        sp = stowed_parts(body.landmarks["kjc_l"])
        reg_thigh = {"thigh": ("thigh_l", body.landmarks["kjc_l"][2] - 0.05, body.landmarks["hjc_l"][2] + 0.2)}
        fs = Fit(body, sp, reg_thigh, n_samples=800)
        fs2 = Fit(t2, [type(p)(p.name, p.mesh, p.carrier, p.samples) for p in sp], reg_thigh)
        out += ["## 0. Stowed pack on the thigh (standing and seated)", "",
                "trial2's option-2 v3 stowed pack, rigid on the thigh. **trial2's own thigh is too slim above "
                "mid-thigh**: ANSUR II takes the 624 mm thigh circumference at the gluteal furrow (crotch height, 354 mm "
                "above the knee at p50), and trial2's leg puts it at the trochanter (408 mm). trial2-db agrees. So their "
                "stowed clearances and the 30 / 28 mm thickness were measured against a thigh that is too thin there.", "",
                "| part | this body, standing (mm) | this body, seated (mm) | trial2's leg (mm) | band (this body) |",
                "|---|---|---|---|---|"]
        fs.pose()
        g_st = fs.gaps()
        fs.pose(angles={"hip_flex_l": np.radians(90), "knee_flex_l": np.radians(90)})
        g_si = fs.gaps()
        fs2.pose()
        g_t2 = fs2.gaps()
        rows = sorted((g_st[n]["thigh"][0], n) for n in g_st if "thigh" in g_st[n])
        for d, n in rows:
            out.append(f"| {n} | {fmt(d)} | {fmt(g_si[n]['thigh'][0])} | {fmt(g_t2[n]['thigh'][0])} | {band(d)} |")
        m_me, m_t2 = trial2_thickness(sp, body), trial2_thickness(sp, t2)
        # If the pack rides out to clear the skin instead of pressing in: add the deepest overlap on that side.
        fs.pose()
        allp = np.vstack([p.samples for p in sp])
        sd_all, _ = fs.sdf("thigh_l", allp)
        rel = allp - body.landmarks["kjc_l"]
        ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
        push_f = max(0.0, -float(sd_all[np.abs(ang) < 45].min()))  # the front quadrant only (the flanks carry the soles)
        push_b = max(0.0, -float(sd_all[np.abs(ang) > 135].min()))
        out += ["", "**Stowed thickness by trial2's own method** (mech/cad/stow_exp.py `measure`: the pack's reach "
                "in front of and behind the thigh's midline surface, max over 20 mm bands from 40 mm below to 420 mm above "
                "the knee). On trial2's own leg this is their reported number; on this body it is the same pack against "
                "the ANSUR-placed thigh:", "",
                "| | trial2's leg (mm) | this body (mm) | trial2's limit |", "|---|---|---|---|",
                f"| front | {m_t2['front'] * 1000:.1f} | {m_me['front'] * 1000:.1f} | <= 35 |",
                f"| back | {m_t2['back'] * 1000:.1f} | {m_me['back'] * 1000:.1f} | <= 30 |",
                f"| width (2 x max abs y) | {m_t2['width'] * 1000:.0f} | {m_me['width'] * 1000:.0f} | 241 reported, under re-measurement |",
                f"| front, if the pack rides out to clear this skin | | {(m_me['front'] + push_f) * 1000:.1f} | <= 35 |",
                f"| back, likewise | | {(m_me['back'] + push_b) * 1000:.1f} | <= 30 |",
                "", "On trial2's own leg this reproduces their reported 28.6 / 28.3 mm and 242 mm width (rev 2), so the "
                "measure is validated. It reaches only beyond the thigh's front and back points and does not see the parts "
                "sitting inside the skin; the 'rides out' rows add the deepest overlap on each side (front: the greaves and "
                "lames; back: the rear shell), an upper estimate of the real pack: tissue gives, and some parts press in "
                "rather than lift the whole pack.", ""]
        out += ["", "How far the pack stands proud of the thigh skin, by height above the knee axis: the largest gap "
                "of any pack point in each quadrant within +-25 mm of the station (trial2's limits: front <= 35, "
                "back <= 30 mm). This is a max per station, so it reads higher than a typical section; on trial2's own "
                "leg it does not reproduce their reported 30 / 28 mm: it measures normal to the skin in each quadrant, theirs "
                "along the midline (above).", "",
                "| above knee (mm) | front: this body / trial2 leg | back | lateral | medial |", "|---|---|---|---|---|"]
        for zc in (0.075, 0.125, 0.175, 0.225, 0.275, 0.325):
            fs.pose()
            th = pack_thickness(fs, sp, body, zc - 0.025, zc + 0.025)
            fs2.pose()
            th2 = pack_thickness(fs2, sp, t2, zc - 0.025, zc + 0.025)
            cells = [f"{th[k] * 1000:.0f} / {th2[k] * 1000:.0f}" for k in ("front", "back", "lateral", "medial")]
            out.append(f"| {zc * 1000:.0f} | " + " | ".join(cells) + " |")
        fs.pose()
        out.append(f"\nPack width (y extent, 50-350 mm): {pack_thickness(fs, sp, body)['width'] * 1000:.0f} mm "
                   "(trial2 reported 241, under re-measurement).")
        out += ["", "A part with a negative gap overlaps the skin: on the real leg it would press in or the pack would "
                "sit further out, and the thickness would grow by about that much. Seated, the pack rides the thigh, "
                "so its gaps to the thigh do not change; the chair under the rear shell is M3 (contact).", ""]
        stow_neg = [(n, g_st[n]["thigh"][0]) for _d, n in rows if g_st[n]["thigh"][0] < -0.005]
    else:
        stow_neg = None
        out += ["## 0. Stowed pack", "", "(not run: the stowed-pose dump is missing)", ""]

    # 1. standing, on this body and on trial2's own leg (the reference: the leg the parts were drawn around)
    fit.pose()
    g = fit.gaps()
    fit2 = Fit(t2, [type(p)(p.name, p.mesh, p.carrier, p.samples) for p in parts], regions(t2))
    fit2.pose()
    g2 = fit2.gaps()
    out += ["## 1. Standing, deployed", "",
            "Two legs: this body (ANSUR p50 lofts), and **trial2's own leg** (the ellipse sections the parts were drawn "
            "around, mech/cad/geom.py), as the reference. Where they differ by more than 5 mm, the try-on decides "
            "which leg was right.", "",
            "| part | region | this body (mm) | trial2's leg (mm) | band (this body) |", "|---|---|---|---|---|"]
    for p, regs in g.items():
        for r, (d, _w, _pp) in sorted(regs.items(), key=lambda x: x[1][0]):
            d2 = g2.get(p, {}).get(r, (float("nan"),))[0]
            out.append(f"| {p} | {r} | {fmt(d)} | {fmt(d2)} | {band(d)} |")
    out += ["", "Where the cuff's worst point is, on this body: " + cuff_where(fit, parts[0], body) + ".", ""]
    # 2. knee sweep
    out += ["", "## 2. Knee bend, standing on the other leg (deployed)", "",
            "Minimum gap of each part to any skin, by knee flexion. trial2 measured option 1 to about 112 deg; "
            "deep squat and kneel are expected to fail (rear shell top).", "",
            "| knee (deg) | " + " | ".join(n for n, *_ in PARTS) + " | first contact |", "|---|" + "---|" * (len(PARTS) + 1)]
    first = {}
    standing_in = set()
    for kdeg in (0, 30, 60, 90, 100, 110, 120, 130, 140, 150, 160):
        fit.pose(angles={"knee_flex_l": np.radians(kdeg), "hip_flex_l": np.radians(min(kdeg, 90))})
        gg = fit.gaps()
        if kdeg == 0:
            standing_in = {n for n, *_ in PARTS if min((v[0] for v in gg[n].values()), default=1) < -0.005}
        row, worst = [], []
        for n, *_ in PARTS:
            dmin = min((v[0] for v in gg[n].values()), default=np.inf)
            reg = min(gg[n].items(), key=lambda x: x[1][0])[0] if gg[n] else "-"
            row.append(f"{fmt(dmin)} ({reg})")
            if dmin < -0.005 and n not in first and kdeg > 0:
                if n not in standing_in:
                    first[n] = kdeg
        out.append(f"| {kdeg} | " + " | ".join(row) + f" | {', '.join(f'{k} at {v}' for k, v in first.items()) or '-'} |")
    out += ["", "Hip flexion follows the knee up to 90 deg (a leg lifted to bend it); the hip does not change these "
            "gaps, since every part rides the thigh or turns about the knee.", ""]

    # 3. clips
    out += ["## 3. Clips (left leg)", "",
            "Over each clip at 20 Hz: each part's smallest gap per region, and when. Walk at 0.8 and 1.2 m/s, "
            "stairs up and down (25 deg), sit-to-stand (Reznick 2021, CC0); heels-up squat and half kneel (CMU).", "",
            "| clip | part | region | min gap (mm) | at t (s) | knee then (deg) | band |", "|---|---|---|---|---|---|---|"]
    summary = {}
    for cid in ("reznick-AB01-walk-0x8", "reznick-AB01-walk-1x2", "reznick-AB01-stairs25-up-1",
                "reznick-AB01-stairs25-down-1", "reznick-AB01-sit-stand-1", "cmu-13_29-squat", "cmu-23_03-kneel"):
        c = clips.load(cid)
        fps = float(c.meta["fps"])
        q = lowpass(c.q, fps, 6.0)
        idx = range(0, len(c.t), int(fps // 20))
        worst = {}
        for i in idx:
            ang = dict(zip(c.channels, q[i]))
            fit.pose(c.root_pos[i], c.root_quat[i], ang)
            for p, regs in fit.gaps().items():
                for r, (dd, _w, _pp) in regs.items():
                    if (p, r) not in worst or dd < worst[(p, r)][0]:
                        worst[(p, r)] = (dd, float(c.t[i]), float(np.degrees(fit.angle("knee_flex_l"))))
        for (p, r), (dd, t, kd) in sorted(worst.items(), key=lambda x: x[1][0])[:6]:
            out.append(f"| {cid} | {p} | {r} | {fmt(dd)} | {t:.2f} | {kd:.0f} | {band(dd)} |")
        summary[cid] = min(v[0] for v in worst.values())
    out += ["", "(The six smallest gaps per clip.)", ""]
    out += ["## 4. Checklist for the try-on", "",
            "Each line is a prediction; mark it confirmed or refuted on the person.", ""]
    fit.pose()
    g = fit.gaps()
    n = 1
    for p, regs in g.items():
        for r, (d, _w, _pp) in sorted(regs.items(), key=lambda x: x[1][0])[:2]:
            d2 = g2.get(p, {}).get(r, (float("nan"),))[0]
            ref = f"; on trial2's own leg {fmt(d2)} mm" if abs(d2 - d) > 0.005 else ""
            out.append(f"{n}. Standing, the {p} is {fmt(d)} mm from the skin at the {r} ({band(d)}{ref}).")
            n += 1
    for k, v in first.items():
        out.append(f"{n}. Bending the knee with the leg lifted, the {k} first presses into the leg at about {v} deg "
                   "(between the last clear and the first interfering row of section 2).")
        n += 1
    if stow_neg:
        out.append(f"{n}. Stowed, these pack parts sit inside this body's thigh skin (mm): "
                   + ", ".join(f"{k} {fmt(v)}" for k, v in stow_neg)
                   + ". On the real leg the pack either compresses the thigh there or rides further out.")
        n += 1
    out.append(f"{n}. The cuff's top lateral edge: on this body it presses {fmt(-g['cuff']['thigh'][0])} mm into the "
               f"thigh; on trial2's own leg it touches ({fmt(g2['cuff']['thigh'][0])} mm). The two legs differ above "
               "mid-thigh: this body puts ANSUR's 624 mm thigh circumference at "
               "crotch height (ANSUR's definition: the gluteal furrow) and centres it 13 mm laterally so the thighs "
               "do not cross (an estimate); trial2's puts it at the trochanter, 408 mm above the knee, which the "
               "definition does not support. The definition favours this body's thigh, so expect the cuff's top "
               "lateral edge to bite; how much rests on the 13 mm lateral shift, which is the uncertain part.")
    n += 1
    for cid, dmin in summary.items():
        out.append(f"{n}. During {cid}, the closest any part comes to the skin is {fmt(dmin)} mm ({band(dmin)}).")
        n += 1
    out += ["", "## Limits of this prediction", "",
            "- Arms are not checked against the suit: their swing in the clips is not data (the arms hang still at "
            "the rest pose, 6.5 deg out), and upper-body ranges are estimates until M7.",
            "- Gap resolution: the skin distance agrees with a mesh measurement to under 1 mm; the body itself is "
            "the +-5 mm.",
            "- Ellipse-loft leg (+-5 mm); no soft tissue: the model's skin does not give.",
            "- The cuff is rigid on the thigh: strap slip and tissue compliance would move it.",
            "- The shank parts follow the knee angle exactly; on the real leg they hang on the frame and can lag "
            "or swing.",
            "- p50 body only; Bogdan's own measurements replace it when they exist.",
            "- Clips have no upper-body motion; it does not affect the leg parts."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
