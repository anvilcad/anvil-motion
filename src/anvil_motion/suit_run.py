"""The suit in a run, step by step (CR-motion-4 M3; the bodies come from suit_model.py).

Each step:
- the bushing between the cuff and its body segment applies its spring-damper wrench, equal and opposite, at
  the cuff's origin (the suit's knee pin). Its force is the cuff's interaction force.
- a "pin" part's hinge is driven to the body joint it follows (exact landing, as the wearer's joints are).

Measured (series, all streamable through run.start's `stream`):
- wearer.cuff_force (N): the bushing force; wearer.cuff_force_radial (N): its part across the segment (what the
  pad presses into the thigh); wearer.cuff_pressure (Pa): radial force over the pad area; wearer.cuff_torque (N*m);
- wearer.clearance:<part> (m): the part's smallest signed gap to the skin of the thigh and shank lofts
  (+ gap, - inside), every 10 ms;
- wearer.misalign:<part> (m): for a pin part, how far a point 200 mm below the pin, carried by the suit, is from
  the same point carried by the body's shank: the single-pin hinge against the sliding anatomical knee.

Not modelled in this slice (said in the run's notes): suit-skin contact forces (clearance only), the overshoe and
sole (so in stance the cuff carries the pack, which overstates the cuff force), strap slip.
"""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh

from .suit_model import SUN2023, SUN2023_SOURCE
from .wearer import mj as W
from .wearer.loft import section_sdf, section_table

CLEAR_EVERY = 50  # steps: the clearance series at 20 Hz (it was 10 ms and cost 40 % of a suited step)
NEAR_EVERY = 10  # steps: which contact points are near the skin, refreshed this often

# Bare-skin contact (no foam on the first prototype). Pressure from depth d into the skin over a tissue layer h:
#   p = E0 (d/h) (1 + (d / (EPS0 h))^2)
# E0 20 kPa: relaxed lower-limb soft tissue, Zheng & Mak 1999 (IEEE TRE, in-vivo ultrasound indentation, 9 mm
# probe): 10.4-89.2 kPa over sites and postures; the standing calf is about 3.3x the sitting one. The stiffening
# term stands in for the strongly nonlinear fits (Ogden m about 4.8, Sengeh 2016) [form and EPS0 est].
# Layers: shin front 9.8 mm (Zheng & Mak, medial proximal tibia; the crest is likely thinner), calf 54 mm (same),
# thigh 38 mm (fat about 10 + muscle about 28, ultrasound, a snippet only) [est].
# Damping: half of critical for the contact's own stiffness and the part's mass [est]. Tissue relaxes with tau
# about 0.3 s (Sengeh 2016), but that as a dashpot (tau E0/h per area) was about 10^4 N*s/m on a 1.1 kg cuff and
# blew the explicit step up (c dt / m about 10). The contact ramps in over the first 0.3 s, so a part drawn
# inside the skin (the cuff on this thigh) settles against its bushing instead of firing at full depth on step 1.
# The stiffening factor is capped at 20 (beyond it the layer has bottomed out; the model would only go unstable).
SKIN = {"E0": 20e3, "eps0": 0.3, "n": 2.0, "zeta": 0.5, "ramp": 0.3, "stiffen_max": 20.0,
        "h_thigh": 0.038, "h_calf": 0.054, "h_shin": 0.0098}
SKIN_SOURCE = ("Zheng & Mak 1999 (E0 range 10-89 kPa, layer thicknesses); stiffening form, thigh layer, damping "
               "ratio and ramp [est]")
CONTACT_SAMPLES = 400
NEAR = 0.020  # m: points this close are checked every contact step
CONTACT_EVERY = 2  # steps: contact forces are recomputed every 2 ms and held in between (cost: 0.43x -> about 0.7x
                   # real time with trial2's cuff and pack; the held force is applied again on the step between)


SETTLE_S = 0.5  # s: the contact ramp (0.3 s) plus 0.2 s for the cuff to settle on its bushing; extremes before this
                # are settling, not wear (anvil-d6 saw -19 mm at 0.001 s)


def static_notes(cfg: dict) -> list[str]:
    """What a suited run simulates and what it does not, known before it starts (run.start's reply)."""
    from .suit_model import resolve
    cfg = resolve(cfg)
    sk = {**SKIN, **(cfg.get("skin") or {})}
    out = []
    for p in cfg.get("parts", []):
        kind = p["carrier"].split(":")[0]
        if kind == "bushing":
            st = p.get("stiffness", "low")
            out.append(f"suit {p['id']}: on a 6-DOF bushing to {p['carrier'].split(':')[1]}, "
                       f"{'Sun 2023 ' + st + ' end' if isinstance(st, str) else 'given'} stiffness")
        else:
            out.append(f"suit {p['id']}: on the suit's pin, following {p.get('follow')}")
    foam = sk.get("foam")
    out.append(f"suit-skin contact IS simulated: a penalty on the body's lofts, E0 {sk['E0'] / 1e3:g} kPa "
               f"({'over ' + str(float(foam['thickness']) * 1e3) + ' mm of foam' if foam else 'bare skin, no foam'})")
    out.append("not simulated: the overshoe and sole (in stance the cuff carries the pack: cuff force overstated), "
               "strap slip, arms against the suit, muscle activation stiffening the skin")
    out.append("wearer.clearance:<part> (m): the part's smallest signed gap to the thigh and shank lofts over its "
               "vertices and surface samples, sampled at 20 Hz from t = 0 (negative = inside the skin); its minimum can "
               "fall in the settling window or between samples")
    out.append("check suit_interference: after settling, every contact step (500 Hz) on the contact samples; it fails "
               "where a point's depth into the skin exceeds the tissue layer under it (thigh 38, calf 54, shin front "
               "9.8 mm) and names the point deepest RELATIVE to its layer; 'deepest' is the largest depth in mm, wherever")
    out.append(f"settling: the first {SETTLE_S} s (contact ramp-in, the cuff settling on its bushing) is not wear")
    return out


def tissue_pressure(depth, h, sk: dict, foam_t: float = 0.0, foam_E: float = 1.0):
    """Static contact pressure (Pa) at depth (m) into a tissue layer h (m): (p, series stiffness Pa/m or None,
    the tissue's stiffening factor). The one law the contact and the heat map (heatmap.py) both use."""
    depth, h = np.asarray(depth, float), np.asarray(h, float)
    stiff = np.minimum(1 + (depth / h / sk["eps0"]) ** sk["n"], sk["stiffen_max"])
    if foam_t > 0:
        # foam and tissue in series: the depth splits between them in proportion to their compliances (t/E for
        # the foam, h/(E0 stiff) for the tissue; the tissue's stiffening is taken at the whole depth, a
        # conservative simplification)
        k_ser = 1.0 / (foam_t / foam_E + h / (sk["E0"] * stiff))  # Pa per m of depth
        return k_ser * depth, k_ser, stiff
    return sk["E0"] * depth / h * stiff, None, stiff


E0_RANGE = {"low": 10.4e3, "default": SKIN["E0"], "high": 89.2e3}  # Zheng & Mak 1999, over sites and postures
RIGID = {"kind": "rigid", "note": "bone that does not give at these loads: the tissue bottoms out on it at d = h"}
TSITLIK = {"kind": "quasi_static", "law": "F = beta D + gamma D^2 (sternal force on the whole chest)",
           "beta_N_per_m": 5490.0, "beta_sd": 2940.0, "gamma_N_per_m2": 1.08e5, "gamma_sd": 0.41e5,
           "use": "strap and plate preload, fit, pressing (slow loads, CPR rate 1 Hz and slower)",
           "source": ("Tsitlik et al. 1983, Crit Care Med 11(9):685-692, PMID 6884048: 10 adults during CPR, "
                      "60/min, sternal hub")}
LOBDELL_ROW = {"kind": "impact", "model": "Lobdell lumped thorax (anvil-motion wearer impact; wearer/thorax.py)",
               "use": "kicks and blows: peak force and deflection come from the lumped run, and that peak is the "
                      "plate FEA's quasi-static load case",
               "valid_for": [{"impactor_kg": 19.5, "speed_m_s": 4.92}, {"impactor_kg": 23.1, "speed_m_s": 7.15}],
               "source": "Lobdell et al. 1973, values from Thunnissen et al. IRCOBI 1994 Table 2",
               "tissue_note": ("the lumped model has its own skin-and-flesh spring, k12 281 kN/m on a 15 cm impactor "
                               "(about 1.6e7 Pa/m, impact rate), about 14x this row's quasi-static kw: use this "
                               "row's law for slow loads and the lumped run for impacts, never both in series")}
TORSO_E0 = ("E0 borrowed from the leg (Zheng & Mak 1999): no in-vivo indentation modulus was found for the chest; "
            "paraspinal shear-wave stiffness lying, 22-24 kPa at T3/T7 in young men (Ma et al. 2020, Sensors "
            "20(24):7317; G or E not stated), sits inside the borrowed range")
PATCHES = {  # body patch -> tissue depth to bone (a SKIN key, metres, or None), what, what is under it, status
    "thigh_band": {"h": "h_thigh", "what": "thigh, the cuff band: fat about 10 + muscle about 28 mm over the femur [est]",
                   "under": {**RIGID, "bone": "femur"}},
    "calf": {"h": "h_calf", "what": "back of the shank: Zheng & Mak 1999", "under": {**RIGID, "bone": "tibia and fibula"}},
    "shin_front": {"h": "h_shin", "what": ("front of the shank, within 45 deg of forward: Zheng & Mak 1999 (medial "
                                           "proximal tibia; the crest is likely thinner)"),
                   "under": {**RIGID, "bone": "tibia"}},
    "chest_sternum": {
        "h": 0.0179, "status": "provisional: measured on the manubrium, not the sternal body",
        "what": ("front midline. 17.9 +- 8.9 mm skin to bone, men of BMI 18.5-25 (women 13.0 +- 6.0), CT, 1.5 cm "
                 "below the sternal notch, which is the MANUBRIUM, not the sternal body this patch is for (Lemon, "
                 "Kelly, Gappy, Meram, Paxton, Wayne State Medical Student Research Symposium 2021, "
                 "digitalcommons.wayne.edu/som_srs/70; not peer reviewed, no DOI). Over the sternal body: no source "
                 "found"),
        "e0_note": TORSO_E0,
        "under": {"kind": "compliant", "structure": "sternum on the rib cage", "sets": [TSITLIK, LOBDELL_ROW],
                  "note": "the tissue (this row's law) is in series with the chest wall: at d = h it does not stop"}},
    "chest_pectoral": {
        "h": 0.024, "status": "provisional, upper bound",
        "what": ("front, about 9 cm off the midline at nipple height (4th-5th intercostal space), pectoralis over "
                 "the ribs. Chest wall thickness, midclavicular line, skin to pleura, CT, men (n 382, mean BMI "
                 "24.5): mean 25.5 mm at the 4th intercostal space, 22.0 mm at the 5th; women 31.0 / 29.9 (Hsu, "
                 "Lin, Ou, Ong, Ma 2020, Emerg Med Int, DOI 10.1155/2020/2070157, Table 1; no SDs). Through the "
                 "intercostal space it includes the intercostal muscle, so over a rib the tissue is thinner: an "
                 "upper bound"),
        "e0_note": TORSO_E0,
        "under": {"kind": "compliant", "structure": "ribs and costal cartilage",
                  "sets": [{**TSITLIK, "note": "measured on the sternum; a rib off the midline is likely softer "
                                               "locally [est, no source found]"},
                           {**LOBDELL_ROW, "note": "a sternal hub model; off the midline it is an extrapolation"}]}},
    "back_scapular": {
        "h": None, "status": "no tissue-depth source",
        "what": ("over the scapulae and the paraspinal band. No source found for the tissue depth over the scapula "
                 "or the paraspinal band; no row law until there is one"),
        "e0_note": TORSO_E0,
        "under": {"kind": "compliant", "structure": "scapula sliding on the ribs",
                  "note": "first pass: the scapula is rigid and slides on compliant ribs; no source found for the "
                          "posterior chest wall's stiffness or the scapula's sliding resistance",
                  "sets": []}},
}


def foundation(sk: dict | None = None, n_table: int = 12) -> dict:
    """The skin under a pad as an elastic foundation, from the same law as the contact (tissue_pressure), for an
    FEA that rests a part on the body (anvil wearer export, "contact_foundation"). Keyed by body patch: a patch is a
    later data row, not a schema change. A patch with no tissue-depth source carries h None and no law values."""
    sk = {**SKIN, **(sk or {})}
    out = {
        "law": "p = E0 (d/h) (1 + (d / (eps0 h))^n), the stiffening factor capped at stiffen_max; d = compression "
               "(m), h = the patch's tissue depth to bone (m). What happens at d = h is the patch's 'under': "
               "rigid = a stop on bone, not more spring; compliant = the tissue in series with that structure's "
               "own stiffness (e.g. the chest wall), which keeps moving.",
        "eps0": sk["eps0"], "n": sk["n"], "stiffen_max": sk["stiffen_max"],
        "E0_Pa": dict(E0_RANGE),
        "kt_basis": "tangential Winkler k = G/h with G = E0/3 (nearly incompressible tissue) [est]; the suit sim "
                    "carries shear in the cuff's bushing (Sun 2023), not in this law",
        "source": SKIN_SOURCE,
        "patches": {},
    }
    for name, P in PATCHES.items():
        h = P["h"]
        h = float(sk[h]) if isinstance(h, str) else h
        row = {"what": P["what"], "tissue_depth_to_bone_m": h, "under": P["under"],
               **({"status": P["status"]} if "status" in P else {}),
               **({"e0_note": P["e0_note"]} if "e0_note" in P else {})}
        if h is not None:
            rows = []
            for di in np.linspace(0.0, h, n_table):
                ps = [float(tissue_pressure(di, h, {**sk, "E0": e})[0]) for e in E0_RANGE.values()]
                st = min(1 + (di / h / sk["eps0"]) ** sk["n"], sk["stiffen_max"])
                tang = sk["E0"] / h * (st + (sk["n"] * (di / h / sk["eps0"]) ** sk["n"] if st < sk["stiffen_max"] else 0))
                rows.append([round(float(di), 5)] + [round(x, 1) for x in ps] + [round(float(tang), 0)])
            row.update({"kw_Pa_per_m": {k: e / h for k, e in E0_RANGE.items()},
                        "kt_Pa_per_m": {k: e / 3 / h for k, e in E0_RANGE.items()},
                        "table_columns": ["d_m", "p_Pa_E0_low", "p_Pa_E0_default", "p_Pa_E0_high",
                                          "dp_dd_Pa_per_m_E0_default"],
                        "table": rows})
        out["patches"][name] = row
    return out


def layer_of(seg: str, n_loc: np.ndarray, sk: dict) -> np.ndarray:
    """The tissue layer under contact points on a segment's loft: thigh; shin front (within 45 deg of forward
    from the section's centre, a thin layer on bone) or calf."""
    if seg.startswith("thigh"):
        return np.full(len(n_loc), sk["h_thigh"])
    return np.where(n_loc[:, 0] > np.cos(np.radians(45)), sk["h_shin"], sk["h_calf"])


def _rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class SuitDriver:
    def __init__(self, built, m, d, dt: float, joint_qadr: dict):
        self.b, self.m, self.d, self.dt = built, m, d, dt
        info = built.suit
        body = built.wearer
        self.body = body
        self.parts = info["parts"]
        self.notes = []
        self.bush = []  # (pid, bid, seg bid, seg name, r_rest (seg frame), K (6), C (6), jadr, dadr)
        self.pins = []  # (pid, bid, qadr, dadr, eid, follow qadr)
        tc = 2 * float(m.opt.timestep)
        total_mass = sum(p["mass"] for p in self.parts.values())
        for pid, p in self.parts.items():
            cfg = p["cfg"]
            kind, arg = cfg["carrier"].split(":", 1)
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"suit.{pid}")
            if kind == "bushing":
                seg = arg
                sbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, W.name(seg))
                st = cfg.get("stiffness", "low")
                K = SUN2023[st] if isinstance(st, str) else st
                K = np.array(list(K["trans"]) + list(K["rot"]), float)
                z = float(cfg.get("damping_ratio", 0.3))
                I_eff = total_mass * 0.15 ** 2  # [est] the suit's mass at 150 mm from the pin
                C = 2 * z * np.sqrt(K * np.array([total_mass] * 3 + [I_eff] * 3))
                r_rest = p["frame_origin"] - body.segments[seg].origin
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"suit.{pid}__free")
                self.bush.append((pid, bid, sbid, seg, r_rest, K, C, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])))
                self.notes.append(f"suit {pid}: bushing to {seg}, stiffness {st if isinstance(st, str) else 'given'} "
                                  f"(trans {K[:3].round(0).tolist()} N/m, rot {K[3:].round(2).tolist()} N*m/rad; "
                                  f"{SUN2023_SOURCE if isinstance(st, str) else 'from the study'}), damping ratio {z} [est]")
                self.pad_area = self._pad_area(p, seg)
            else:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"suit.{pid}__pin")
                eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"suit.{pid}__pin__drive")
                d.eq_active[eid] = 1
                m.eq_solref[eid] = [-1.0 / tc ** 2, -2.0 / tc]
                m.eq_solimp[eid] = [0.9999, 0.9999, 0.001, 0.5, 2.0]
                follow = cfg.get("follow", "knee_flex_l")
                self.pins.append((pid, bid, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]), eid, joint_qadr[follow],
                                  follow))
            p["samples"] = np.array(np.vstack([p["mesh_world"].vertices,
                                               trimesh.sample.sample_surface_even(p["mesh_world"], 1500, seed=1)[0]]),
                                    dtype=float).view(np.ndarray)
        self.segs = [s for s in ("thigh_l", "shank_l", "thigh_r", "shank_r")
                     if any(s.endswith(x) for x in ("_l",)) or True]
        self.seg_bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, W.name(s)) for s in self.segs}
        self.F = np.zeros(6)
        self.skin = {**SKIN, **(info.get("skin") or {})}
        self.contact = {}  # pid -> (points standing world, area each)
        for pid, p in self.parts.items():
            mesh = p["mesh_world"]
            pts = np.array(trimesh.sample.sample_surface_even(mesh, CONTACT_SAMPLES, seed=2)[0], dtype=float)
            self.contact[pid] = (pts.view(np.ndarray), float(mesh.area) / max(len(pts), 1))
        self.tables = {seg: section_table(self.body.segments[seg].sections) for seg in ("thigh_l", "shank_l")}
        self.near = {(pid, seg): np.arange(0) for pid in self.parts for seg in ("thigh_l", "shank_l")}
        self.cf = {pid: np.zeros(3) for pid in self.parts}
        self.softened: dict = {}  # part -> contact steps where the patch was softened for stability
        self.softened_late: dict = {}  # the same, after SETTLE_S only (the interference check)
        self.deep: dict = {}  # part -> deepest overlap after SETTLE_S, as a fraction of the tissue layer (check())
        self.deepest: dict = {}  # part -> largest overlap after SETTLE_S in metres, whatever the layer (check())
        self.cp = {pid: 0.0 for pid in self.parts}
        foam = self.skin.get("foam")
        if foam:
            self.notes.append(f"foam layer: {float(foam['thickness']) * 1e3:g} mm at E {float(foam['E']) / 1e3:g} kPa "
                              f"({foam.get('source', 'no source given')}), in series with the tissue")
        self.notes.append(f"suit-skin contact on {'foam over skin' if foam else 'bare skin'}: p = E0 (d/h)(1 + (d/({self.skin['eps0']} h))^2), "
                          f"E0 {self.skin['E0'] / 1e3:g} kPa, h thigh {self.skin['h_thigh'] * 1e3:g} / calf "
                          f"{self.skin['h_calf'] * 1e3:g} / shin front {self.skin['h_shin'] * 1e3:g} mm, damping "
                          f"{self.skin['zeta']} of critical, ramped in over {self.skin['ramp']} s ({SKIN_SOURCE})")
        self.clear = {pid: np.nan for pid in self.parts}
        self.step_no = 0
        self.names = (["wearer.cuff_force", "wearer.cuff_force_radial", "wearer.cuff_pressure", "wearer.cuff_torque"]
                      + [f"wearer.clearance:{pid}" for pid in self.parts]
                      + [f"wearer.contact_force:{pid}" for pid in self.parts]
                      + [f"wearer.contact_pressure:{pid}" for pid in self.parts]
                      + [f"wearer.misalign:{pid}" for pid, *_ in self.pins])
        self.units = {"wearer.cuff_force": "N", "wearer.cuff_force_radial": "N", "wearer.cuff_pressure": "Pa",
                      "wearer.cuff_torque": "N*m", **{f"wearer.clearance:{pid}": "m" for pid in self.parts},
                      **{f"wearer.misalign:{pid}": "m" for pid, *_ in self.pins},
                      **{f"wearer.contact_force:{pid}": "N" for pid in self.parts},
                      **{f"wearer.contact_pressure:{pid}": "Pa" for pid in self.parts}}
        self.notes.append("suit: no overshoe or sole yet: in stance the cuff carries the pack, which overstates the "
                          "cuff force; arms are not checked against the suit (until M7).")

    def _pad_area(self, p, seg) -> float:
        """The cuff's inner surface within 15 mm of the segment's skin at standing (its pad)."""
        mesh = p["mesh_world"]
        c = mesh.triangles_center
        sd = section_sdf(self.body.segments[seg].sections, c)
        sel = sd < 0.015
        area = float(mesh.area_faces[sel].sum()) / 2.0  # an open shell's faces come in pairs (inside and outside)
        self.notes.append(f"suit pad area {area * 1e4:.0f} cm2: the cuff surface within 15 mm of the bare thigh, "
                          "halved for the shell's two faces [est]")
        return max(area, 1e-4)

    # ------------------------------------------------------------------ helpers
    def _seg_pose(self, bid):
        return self.d.xmat[bid].reshape(3, 3), self.d.xpos[bid]

    def init_state(self) -> None:
        """Cuffs start on their segment, moving with it; pins at the joint they follow."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        for pid, bid, sbid, seg, r_rest, K, C, qa, da in self.bush:
            R, p = self._seg_pose(sbid)
            pos = p + R @ r_rest
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.reshape(-1))
            d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos, q
            v = np.zeros(6)
            mujoco.mj_comPos(m, d)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sbid, v, 0)  # [ang, lin] at the body origin, world
            w, vlin = v[:3], v[3:] + np.cross(v[:3], pos - p)
            d.qvel[da:da + 3] = vlin
            d.qvel[da + 3:da + 6] = R.T @ w  # free joint angular velocity is local
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            d.qpos[qa] = d.qpos[fq]
            # moving with the joint it follows: started at rest, the pack was jerked into the swing (a 34 mm
            # misalignment at t = 0.04 s on walk-1x0, anvil-d6)
            jf = next(j for j in range(m.njnt) if int(m.jnt_qposadr[j]) == fq)
            d.qvel[da] = d.qvel[m.jnt_dofadr[jf]]
        mujoco.mj_forward(m, d)

    def before_step(self, follow_targets: dict) -> None:
        m, d, dt = self.m, self.d, self.dt
        mujoco.mj_comPos(m, d)
        for pid, bid, sbid, seg, r_rest, K, C, qa, da in self.bush:
            R, p = self._seg_pose(sbid)
            Rc, pc = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            anchor = p + R @ r_rest
            e_pos = R.T @ (pc - anchor)
            e_rot = _rotvec(R.T @ Rc)
            vs, vc = np.zeros(6), np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sbid, vs, 0)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, vc, 0)
            v_anchor = vs[3:] + np.cross(vs[:3], anchor - p)
            v_cuff = vc[3:]
            ev = R.T @ (v_cuff - v_anchor)
            ew = R.T @ (vc[:3] - vs[:3])
            f_loc = -K[:3] * e_pos - C[:3] * ev
            t_loc = -K[3:] * e_rot - C[3:] * ew
            F, T = R @ f_loc, R @ t_loc
            mujoco.mj_applyFT(m, d, F, T, pc, bid, d.qfrc_applied)
            mujoco.mj_applyFT(m, d, -F, -T, pc, sbid, d.qfrc_applied)
            self.F = np.r_[f_loc, t_loc]
        self._contact()
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            tgt = follow_targets.get(fname, float(d.qpos[fq]))
            q_n, v_n = float(d.qpos[qa]), float(d.qvel[da])
            a_des = (tgt - q_n) / dt ** 2 - v_n / dt
            k_, b_ = -float(m.eq_solref[eid, 0]), -float(m.eq_solref[eid, 1])
            m.eq_data[eid, 0] = q_n + (a_des + b_ * v_n) / k_

    def _contact(self) -> None:
        """Penalty contact between each suit part and the thigh and shank skin, on the lofts' exact distance."""
        m, d, sk = self.m, self.d, self.skin
        foam = sk.get("foam") or {}
        foam_t, foam_E = float(foam.get("thickness", 0.0)), float(foam.get("E", 1.0))
        if self.step_no % CONTACT_EVERY and getattr(self, "_held", None):
            for bid, sb, pos_unused, F, T in self._held:
                bid_pos = d.xpos[bid]
                mujoco.mj_applyFT(m, d, F, T, bid_pos, bid, d.qfrc_applied)
                mujoco.mj_applyFT(m, d, -F, -T, bid_pos, sb, d.qfrc_applied)
            return
        self._held = []
        refresh = self.step_no % NEAR_EVERY == 0
        for pid, (pts0, area) in self.contact.items():
            p = self.parts[pid]
            bid = self.b.body_of[f"suit.{pid}"]
            R, pos = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            Ftot, Ttot, pmax = np.zeros(3), np.zeros(3), 0.0
            vc = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, vc, 0)
            for seg in ("thigh_l", "shank_l"):
                key = (pid, seg)
                sb = self.seg_bid[seg]
                Rs, ps = self._seg_pose(sb)
                o = self.body.segments[seg].origin
                rows = self.tables[seg]
                if refresh:
                    allw = (R @ (pts0 - p["frame_origin"]).T).T + pos
                    loc = (Rs.T @ (allw - ps).T).T + o
                    self.near[key] = np.nonzero(section_sdf(rows, loc) < NEAR)[0]
                idx = self.near[key]
                if not len(idx):
                    continue
                w = (R @ (pts0[idx] - p["frame_origin"]).T).T + pos
                loc = (Rs.T @ (w - ps).T).T + o
                sd, n_all = section_sdf(rows, loc, normals=True)
                sd = sd - foam_t  # with a foam layer, contact starts at the foam's surface
                hit = sd < 0
                if not hit.any():
                    continue
                w, loc, depth, n_loc = w[hit], loc[hit], -sd[hit], n_all[hit]
                n = (Rs @ n_loc.T).T
                h = layer_of(seg, n_loc, sk)
                ramp = min(1.0, float(d.time) / sk["ramp"]) if sk["ramp"] > 0 else 1.0
                p_static, k_ser, stiff = tissue_pressure(depth, h, sk, foam_t, foam_E)
                pk = ramp * p_static
                # damping on the approach speed (suit point against skin point), along the normal
                vs = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sb, vs, 0)
                v_suit = vc[3:] + np.cross(vc[:3], w - pos)
                v_skin = vs[3:] + np.cross(vs[:3], w - ps)
                closing = -np.einsum("ij,ij->i", v_suit - v_skin, n)  # > 0: moving into the skin
                # critical damping for this patch: k = sum(dp/dd * area), m = the part's mass
                k_eff = float((ramp * (k_ser if foam_t > 0 else sk["E0"] / h * stiff) * area).sum())
                # Stability: an explicit penalty with the force held for CONTACT_EVERY steps diverges once
                # k dt_c^2 / m nears 1. Deep overlaps at 89 kPa did (a squat threw the pack 2.7 m). Above half of
                # that the patch is softened, and the run says so: the pressure there is then a lower bound.
                dt_c = self.dt * CONTACT_EVERY
                k_max = 0.5 * p["mass"] / dt_c ** 2
                if k_eff > k_max:
                    f_soft = k_max / k_eff
                    pk = pk * f_soft
                    k_eff = k_max
                    self.softened[pid] = self.softened.get(pid, 0) + 1
                    if d.time >= SETTLE_S:
                        self.softened_late[pid] = self.softened_late.get(pid, 0) + 1
                if d.time >= SETTLE_S:
                    eps_all = depth / h
                    i = int(np.argmax(eps_all))
                    j = int(np.argmax(depth))
                    if depth[j] > self.deepest.get(pid, {}).get("depth", 0.0):
                        self.deepest[pid] = {"depth": float(depth[j]), "t": float(d.time), "segment": seg}
                    if eps_all[i] > self.deep.get(pid, {}).get("ratio", 0.0):
                        self.deep[pid] = {"ratio": float(eps_all[i]), "depth": float(depth[i]), "layer": float(h[i]),
                                          "t": float(d.time), "segment": seg}
                c_eff = 2 * sk["zeta"] * np.sqrt(k_eff * p["mass"])
                pd = c_eff / (area * len(depth)) * closing
                ptot = np.maximum(pk + pd, 0.0)
                f = (ptot * area)[:, None] * n  # on the suit part, outward from the skin
                F = f.sum(0)
                T = np.cross(w - pos, f).sum(0)
                mujoco.mj_applyFT(m, d, F, T, pos, bid, d.qfrc_applied)
                mujoco.mj_applyFT(m, d, -F, -T, pos, sb, d.qfrc_applied)
                self._held.append((bid, sb, None, F, T))
                Ftot += F
                Ttot += T
                pmax = max(pmax, float(ptot.max()))
            self.cf[pid], self.cp[pid] = Ftot, pmax

    def check(self) -> dict:
        """The run check "suit_interference": fails when, after SETTLE_S, a part goes deeper into the leg than the
        soft-tissue layer under it (the model's tissue has bottomed out on bone: the suit is blocked, and its forces
        and pressures there are not a fit result), or its contact had to be softened for stability."""
        bad = {pid: v for pid, v in self.deep.items() if v["ratio"] > 1.0}
        parts = sorted(set(bad) | set(self.softened_late))
        if parts:
            msgs = []
            for pid in parts:
                v = self.deep.get(pid)
                m = (f"{pid} {v['depth'] * 1e3:.0f} mm into the {v['segment'].split('_')[0]} at t = {v['t']:.2f} s "
                     f"(tissue layer {v['layer'] * 1e3:.1f} mm)") if v else pid
                dd = self.deepest.get(pid)
                if dd and v and dd["depth"] > v["depth"] + 5e-4:
                    m += (f", deepest {dd['depth'] * 1e3:.0f} mm into the {dd['segment'].split('_')[0]} "
                          f"at t = {dd['t']:.2f} s")
                if pid in self.softened_late:
                    m += f", contact saturated in {self.softened_late[pid]} contact steps"
                msgs.append(m)
            return {"name": "suit_interference", "status": "fail",
                    "detail": "BLOCKED: the suit is driven into the leg past the soft tissue: " + "; ".join(msgs)
                              + f" (after the {SETTLE_S:g} s settling window)",
                    "parts": [{"part": pid, **({k: self.deep[pid][k] for k in ("depth", "t", "segment", "layer")}
                                               if pid in self.deep else {}),
                               **({"deepest": self.deepest[pid]} if pid in self.deepest else {}),
                               "saturated_steps": self.softened_late.get(pid, 0)} for pid in parts]}
        worst = max(self.deep.items(), key=lambda kv: kv[1]["ratio"], default=None)
        return {"name": "suit_interference", "status": "pass",
                "detail": ("no suit contact after settling" if worst is None else
                           f"deepest overlap after settling: {worst[0]} {worst[1]['depth'] * 1e3:.1f} mm into a "
                           f"{worst[1]['layer'] * 1e3:.1f} mm tissue layer at t = {worst[1]['t']:.2f} s (limit: the layer)")}

    def _clearance(self) -> None:
        d = self.d
        for pid, p in self.parts.items():
            bid = self.b.body_of[f"suit.{pid}"]
            R, pos = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            pts = (R @ (p["samples"] - p["frame_origin"]).T).T + pos
            best = np.inf
            for seg in ("thigh_l", "shank_l"):
                Rs, ps = self._seg_pose(self.seg_bid[seg])
                local = (Rs.T @ (pts - ps).T).T + self.body.segments[seg].origin
                best = min(best, float(section_sdf(self.tables[seg], local).min()))
            self.clear[pid] = best

    def after_step(self) -> list[float]:
        d = self.d
        if self.step_no % CLEAR_EVERY == 0:
            self._clearance()
        self.step_no += 1
        f, t = self.F[:3], self.F[3:]
        radial = float(np.hypot(f[0], f[1]))
        out = [float(np.linalg.norm(f)), radial, radial / self.pad_area if self.bush else 0.0, float(np.linalg.norm(t))]
        out += [self.clear[pid] for pid in self.parts]
        out += [float(np.linalg.norm(self.cf[pid])) for pid in self.parts]
        out += [self.cp[pid] for pid in self.parts]
        for pid, bid, qa, da, eid, fq, fname in self.pins:
            side = fname[-1]
            sb = self.seg_bid[f"shank_{side}"]
            P0 = self.body.landmarks[f"kjc_{side}"] + np.array([0.0, 0.0, -0.2])
            Rs, ps = self._seg_pose(sb)
            by_body = ps + Rs @ (P0 - self.body.segments[f"shank_{side}"].origin)
            R, pos = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            by_suit = pos + R @ (P0 - self.parts[pid]["frame_origin"])
            out.append(float(np.linalg.norm(by_suit - by_body)))
        return out
