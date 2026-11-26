"""Swept clearance over a seat's range (exo-trial M18).

"Does the shin clear the thigh from 0 to 120 deg?" Knuckles that cleared a plate by 1 mm at rest
hit its edge after ~11 deg, and only a dynamic run found it, as an impact. Here the seat is set
kinematically to each value in [from, to], every other joint held where it is. At each value the
smallest distance is measured between the parts that move with the seat and every other part.

Distances come from MuJoCo's mj_geomDistance on the collision shapes: convex parts as they are,
concave parts as their CoACD pieces (or their hull, said in the result, if the pieces are not
ready). The pieces approximate the surface (CoACD's concavity threshold), so a clearance under
about 1 mm is at the shapes' own accuracy. Treat it as "touching or nearly", not as a margin.
Pairs a seat already joins (a shaft in its bore) are skipped: they touch by design.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .model import Built


def swept_clearance(built: Built, seat: dict, seats: list[dict], lo: float, hi: float, steps: int = 121,
                    distmax: float = 0.05) -> dict:
    from .run import SeatIO
    m = built.model
    d = mujoco.MjData(m)
    io = SeatIO(built, seat)
    if io.loop:
        raise ValueError(f"seat {seat['id']} closes a loop; its range cannot be swept on its own")
    slot = io.rot if seat["kind"] in ("hinge",) else (io.trans if seat["kind"] == "slider" else (io.rot or io.trans))
    if slot is None:
        raise ValueError(f"seat {seat['id']} is {seat['kind']}: it has no single coordinate to sweep")
    q_adr, _dof, sign = slot
    mujoco.mj_kinematics(m, d)
    q0 = float(d.qpos[q_adr])

    def set_value(v: float) -> None:
        d.qpos[q_adr] = v * sign  # the seat's value is sign * qpos
        mujoco.mj_kinematics(m, d)

    # the bodies that move with this seat: whatever changes pose when only this coordinate changes
    set_value(q0 * sign + 0.3)
    p1 = d.xpos.copy(); r1 = d.xquat.copy()
    set_value(q0 * sign - 0.3)
    moved = {b for b in range(m.nbody) if np.abs(d.xpos[b] - p1[b]).max() > 1e-9 or np.abs(d.xquat[b] - r1[b]).max() > 1e-9}
    name_of = {bid: i for i, bid in built.body_of.items()}
    joined = {frozenset((s["a"], s["b"])) for s in seats}
    mv_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in moved and int(m.geom_contype[g]) | int(m.geom_conaffinity[g])]
    st_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) not in moved and int(m.geom_bodyid[g]) != 0
                and int(m.geom_contype[g]) | int(m.geom_conaffinity[g])]
    pairs = []
    for g1 in mv_geoms:
        for g2 in st_geoms:
            a, b = name_of.get(int(m.geom_bodyid[g1])), name_of.get(int(m.geom_bodyid[g2]))
            if a is None or b is None or a == b or frozenset((a, b)) in joined:
                continue
            pairs.append((g1, g2, a, b))
    vals = np.linspace(lo, hi, max(2, int(steps)))
    samples, first_touch = [], None
    best = (np.inf, None, None)
    fromto = np.zeros(6)
    def measure(v: float):
        set_value(v)
        dmin, pair, pt = np.inf, None, None
        for g1, g2, a, b in pairs:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, distmax, fromto)
            if dist < dmin:
                dmin, pair, pt = dist, (a, b), fromto.copy()
        return dmin, pair, pt

    v_now = q0 * sign  # where the seat is now: contact is first met going OUT from here, each way
    for v in vals:
        dmin, pair, pt = measure(float(v))
        samples.append({"value": float(v), "min_mm": None if not np.isfinite(dmin) or dmin >= distmax else round(1e3 * dmin, 3),
                        "pair": list(pair) if pair and dmin < distmax else None})
        if dmin < best[0]:
            best = (dmin, float(v), (list(pair), [round(1e3 * float(x), 1) for x in pt[:3]]) if pair else None)

    def first_from(start: float, ordered) -> dict | None:
        """Walk the samples from `start` outward; bisect the first clear -> touching step."""
        prev_v = start
        d0 = measure(start)[0]
        if d0 <= 0:
            return {"value": start, "pair": list(measure(start)[1]), "at_mm": None, "already_touching": True}
        for v in ordered:
            dmin, pair, pt = measure(float(v))
            if dmin <= 0:
                lo_v, hi_v = prev_v, float(v)
                for _ in range(30):
                    mid = 0.5 * (lo_v + hi_v)
                    if measure(mid)[0] <= 0:
                        hi_v = mid
                    else:
                        lo_v = mid
                _, pair, pt = measure(hi_v)
                return {"value": hi_v, "pair": list(pair), "at_mm": [round(1e3 * float(x), 1) for x in pt[:3]]}
            prev_v = float(v)
        return None
    inside = min(lo, hi) - 1e-12 <= v_now <= max(lo, hi) + 1e-12
    start = v_now if inside else float(vals[0])
    up = first_from(start, [v for v in sorted(vals) if v > start])
    down = first_from(start, [v for v in sorted(vals, reverse=True) if v < start])
    cands = [c for c in (up, down) if c]
    first_touch = min(cands, key=lambda c: abs(c["value"] - start)) if cands else None
    set_value(q0 * sign)
    out = {"seat": seat["id"], "from": float(lo), "to": float(hi), "steps": len(vals), "pairs_checked": len(pairs),
           "moving_parts": sorted(name_of[b] for b in moved if b in name_of), "current": float(v_now),
           "samples": samples, "first_contact": first_touch, "first_contact_up": up, "first_contact_down": down}
    if best[2] is not None and best[0] < distmax:
        out["min"] = {"mm": round(1e3 * best[0], 3), "value": best[1], "pair": best[2][0], "at_mm": best[2][1]}
    else:
        out["min"] = None  # nothing within distmax over the whole range
    unit, k = ("deg", 180 / np.pi) if seat["kind"] in ("hinge", "cylindrical", "ball") and slot is io.rot else ("mm", 1e3)
    if first_touch:
        ways = []
        for name, c in (("up", up), ("down", down)):
            ways.append(f"going {name}: {c['pair'][0]} touches {c['pair'][1]} at {k * c['value']:.2f} {unit}" if c else
                        f"going {name}: clear to {k * (max(lo, hi) if name == 'up' else min(lo, hi)):.1f} {unit}")
        out["summary"] = (f"from {k * start:.2f} {unit} ({'where it is now' if inside else 'the start of the range'}): "
                          + "; ".join(ways))
    elif out["min"]:
        out["summary"] = (f"clear over {k * lo:.1f} to {k * hi:.1f} {unit}: closest {out['min']['mm']:.2f} mm, "
                          f"{out['min']['pair'][0]} to {out['min']['pair'][1]} at {k * out['min']['value']:.2f} {unit}")
    else:
        out["summary"] = f"clear over {k * lo:.1f} to {k * hi:.1f} {unit}: nothing within {1e3 * distmax:.0f} mm"
    return out
