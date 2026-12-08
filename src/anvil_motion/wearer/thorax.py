"""The chest under a blunt impact: Lobdell's lumped thorax model, with an optional plate between the impactor and
the skin (anvil-motion wearer impact).

    impactor m1 --[contact]-- plate mp --k12 (skin and flesh)-- sternum m2 --[k23 | c23 | kv23-cv23]-- spine m3

Lobdell, Kroell, Schneider, Hering, Nahum 1973, "Impact response of the human thorax", Human Impact Response,
DOI 10.1007/978-1-4757-1502-6_11. Parameters as tabulated by Thunnissen, Happee, Eummelen, Beusenberg (TNO),
IRCOBI 1994, "Scaling of adult to child responses applied to the thorax", Table 2:
  m2 0.45 kg (sternal effective mass), m3 27.2 kg (vertebral), k12 281 kN/m (skin and flesh, impactor to
  sternum), k23 26.3 kN/m rising to 78.8 kN/m past 31.8 mm (rib cage), c23 0.525 kN*s/m compressing and
  1.23 kN*s/m recovering, Maxwell kv23 13.2 kN/m in series with cv23 0.18 kN*s/m.
The model was tuned to the Kroell corridors at 19.5 kg / 4.92 m/s and 23.1 kg / 7.15 m/s (a 15 cm flat impactor
on the sternum). Thunnissen et al. warn that it may not hold for other masses and speeds; the tests here
reproduce their Figures 3 and 4 (read off the plot): plateau about 2.65 kN and 3.9 kN, maximum skeletal
deflection about 50 mm and 68 mm.

Not covered: a plate spread wider than the sternum loads the ribs too (stiffer, Kent: distributed loading much
stiffer than hub loading [unverified]); the model is a hub on the sternum. k12 can be scaled by area (Thunnissen
scale it by contact area over tissue thickness) but the rib cage cannot.

VC (Viano's viscous criterion) = V(t) C(t): deflection rate times deflection over the chest's depth (ANSUR chest
depth). Tolerance figures are not given here [the commonly quoted VC = 1 m/s is from memory, unverified].
"""

from __future__ import annotations

import numpy as np

LOBDELL = {"m2": 0.45, "m3": 27.2, "k12": 281e3, "k23": 26.3e3, "k23_2": 78.8e3, "d_2": 0.0318,
           "c23": 0.525e3, "c23_back": 1.23e3, "kv23": 13.2e3, "cv23": 0.18e3}
LOBDELL_SOURCE = ("Lobdell et al. 1973 (DOI 10.1007/978-1-4757-1502-6_11), values from Thunnissen et al. "
                  "IRCOBI 1994 Table 2")
VALID = [{"impactor_kg": 19.5, "speed_m_s": 4.92}, {"impactor_kg": 23.1, "speed_m_s": 7.15}]


def _k23(d: float, p: dict) -> float:
    if d <= p["d_2"]:
        return p["k23"] * d
    return p["k23"] * p["d_2"] + p["k23_2"] * (d - p["d_2"])


def impact(impactor_kg: float, speed: float, plate_kg: float = 0.0, contact_k: float | None = None,
           k12_scale: float = 1.0, chest_depth: float = 0.253, t_end: float = 0.06, dt: float = 2e-6,
           params: dict | None = None) -> dict:
    """One impact. contact_k (N/m) is the impactor-to-plate contact (a pad); None takes it rigid, so the impactor
    and the plate move as one mass from the first touch. Returns the time series and the summary: the peak
    force on the skin (k12), the skeletal deflection at that moment (the quasi-static load case for a plate FEA),
    the maximum deflection and VC_max."""
    p = {**LOBDELL, **(params or {})}
    k12 = p["k12"] * k12_scale
    rigid = contact_k is None or plate_kg <= 0
    m1 = impactor_kg + (plate_kg if rigid else 0.0)
    # state: x1 (impactor), xp (plate), x2 (sternum), x3 (spine), xm (Maxwell damper), and velocities; + = inward
    x = np.zeros(4)
    v = np.array([speed, 0.0 if not rigid else speed, 0.0, 0.0])
    xm = 0.0
    if rigid:
        v[1] = speed
    n = int(t_end / dt)
    out_t, out_f, out_d, out_v = [], [], [], []
    every = max(1, int(1e-4 / dt))

    def forces(x, v, xm):
        x1, xp, x2, x3 = x
        front = x1 if rigid else xp  # what presses on the skin
        f12 = k12 * max(front - x2, 0.0)  # skin and flesh: compression only
        fc = 0.0 if rigid else contact_k * max(x1 - xp, 0.0)
        d = x2 - x3
        dv = v[2] - v[3]
        fd = (p["c23"] if dv > 0 else p["c23_back"]) * dv
        fm = p["kv23"] * (d - xm)
        f23 = _k23(d, p) + fd + fm  # pushes the sternum back, the spine in
        a = np.zeros(4)
        if rigid:
            a[0] = -f12 / m1
            a[1] = a[0]
        else:
            a[0] = -fc / impactor_kg
            a[1] = (fc - f12) / plate_kg
        a[2] = (f12 - f23) / p["m2"]
        a[3] = f23 / p["m3"]
        xm_dot = fm / p["cv23"]
        return a, xm_dot, f12, d, dv

    for i in range(n):  # semi-implicit Euler at 2 us: the stiffest pair (k12 on the 0.45 kg sternum) has a 250 us period
        a, xm_dot, f12, d, dv = forces(x, v, xm)
        v = v + a * dt
        x = x + v * dt
        xm = xm + xm_dot * dt
        if rigid:
            x[1] = x[0]
        if i % every == 0:
            out_t.append(i * dt)
            out_f.append(f12)
            out_d.append(d)
            out_v.append(dv)
        if i * dt > 0.005 and f12 == 0.0 and v[0] < v[2]:  # the impactor has left
            break
    t, F, D, V = (np.array(a_) for a_ in (out_t, out_f, out_d, out_v))
    k = int(np.argmax(F))
    j = int(np.argmax(D))
    vc = V * D / chest_depth
    plateau = float(np.median(F[(D > 0.01) & (D < 0.03) & (V > 0)])) if np.any((D > 0.01) & (D < 0.03) & (V > 0)) else None
    return {"t": t, "force": F, "deflection": D, "rate": V, "vc": vc,
            "peak_force_N": float(F[k]), "deflection_at_peak_m": float(D[k]), "max_deflection_m": float(D[j]), "force_at_max_deflection_N": float(F[j]),
            "plateau_force_N": plateau, "vc_max_m_s": float(vc.max()), "duration_s": float(t[-1]),
            "valid_for": VALID, "source": LOBDELL_SOURCE,
            "notes": ["a hub impact on the sternum: a plate spread over the ribs is stiffer than this model",
                      "the model was tuned to two impactor conditions (valid_for); elsewhere it is an extrapolation"]}
