"""The wearer's body: segments, joints, masses, surfaces and mount sites, built from a profile.

Frame: x forward, y to the wearer's left, z up, metres. The body is built standing, arms hanging,
feet shod, the sole of the shoe on z = 0 and the pelvis centred over the origin. Every segment frame
is world-aligned in that pose, with its origin at the joint centre that joins it to its parent.

Sources (CR-motion-4, section 1):
- landmarks and circumferences: the profile (ANSUR II column names);
- masses, centres of mass, radii of gyration: de Leva 1996 (data/deleva_male.json);
- knee coupling, ankle, subtalar and MTP axes, foot joint offsets: OpenSim gait2392 (data/gait2392.json,
  CC-BY 3.0);
- ranges: Soucie 2011 and AAOS (cited per joint below); the rest are marked "est".
Every estimate is listed in BodyDef.assumptions, so a result can carry them.

Signs: a positive angle is flexion, adduction, internal rotation, dorsiflexion, inversion and toe
extension, on both sides. The left side mirrors the right through y = 0: positions flip y; axes are
pseudovectors, so they flip x and z, which keeps the anatomical meaning of the sign.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .profile import DATA, Profile

D2R = math.pi / 180.0
SIDES = ("r", "l")


@functools.cache
def _data(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def deleva(seg: str, sex: str = "male") -> dict:
    return _data(f"deleva_{sex}.json")["segments"][seg]


def _os(v) -> np.ndarray:
    """OpenSim frame (x fwd, y up, z right) to ours (x fwd, y left, z up)."""
    x, y, z = v
    return np.array([x, -z, y], float)


@dataclass
class Joint:
    name: str
    segment: str  # the child segment it moves
    kind: str  # hinge | slide
    axis: np.ndarray  # world, standing
    range: tuple[float, float]  # rad or m (hard: the passive limit)
    range_active: tuple[float, float] | None = None
    source: str = ""
    coupled_to: str | None = None  # slide driven by a hinge (knee)
    polycoef: list[float] | None = None  # q = sum c_k * q_master^k

    def to_dict(self) -> dict:
        d = {"id": self.name, "segment": self.segment, "kind": self.kind, "axis": self.axis.tolist(),
             "range": list(self.range), "source": self.source}
        if self.range_active:
            d["range_active"] = list(self.range_active)
        if self.coupled_to:
            d["coupled_to"] = self.coupled_to
            d["polycoef"] = self.polycoef
        return d


@dataclass
class Segment:
    name: str
    parent: str | None
    origin: np.ndarray  # world, standing: the joint centre to its parent
    mass: float
    com: np.ndarray  # world, standing
    inertia: np.ndarray  # principal moments about the com, segment axes (= world at standing)
    sections: list = field(default_factory=list)  # loft rows (see loft.py), world coordinates
    source: str = ""

    def to_dict(self) -> dict:
        return {"id": self.name, "parent": self.parent, "origin": self.origin.tolist(), "mass": self.mass,
                "com": self.com.tolist(), "inertia": self.inertia.tolist(), "source": self.source}


@dataclass
class Site:
    name: str
    segment: str
    pos: np.ndarray  # world, standing
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    rule: str = ""

    def to_dict(self) -> dict:
        return {"id": self.name, "segment": self.segment, "pos": self.pos.tolist(), "quat": self.quat.tolist(),
                "rule": self.rule}


@dataclass
class BodyDef:
    profile: Profile
    segments: dict[str, Segment]
    joints: list[Joint]
    sites: dict[str, Site]
    landmarks: dict[str, np.ndarray]
    assumptions: list[str]
    sole: float  # shoe sole thickness, m
    rest: dict = field(default_factory=dict)  # joint -> angle of the rest pose (the arms clear the hips)

    @property
    def mass(self) -> float:
        return sum(s.mass for s in self.segments.values())


# ---------------------------------------------------------------------------------------- knee coupling

KNEE_HOLD = 120 * D2R  # gait2392's splines end at 120 deg of flexion
KNEE_FIT_TO = 165 * D2R
KNEE_TAIL_WEIGHT = 0.1


@functools.cache
def knee_coupling_generic() -> tuple[np.ndarray, np.ndarray, float]:
    """Quartic coefficients of the tibia's translation (x forward, z up; m, relative to the straight knee)
    against knee flexion (rad, + = flexed), for gait2392's own thigh, and that thigh's length.

    MuJoCo couples joints by a quartic at most. gait2392 has data to 120 deg only, so the translation is
    held at its 120-deg value beyond that, and the fit weights 0-120 ten times more than the held tail:
    worst error 0.83 mm (x) and 0.61 mm (z) on 0-120 deg, 2.6 mm on the tail (measured when written,
    asserted in tests/test_wearer.py)."""
    from scipy.interpolate import CubicSpline
    k = _data("gait2392.json")["knee_r"]
    sx = CubicSpline(k["translation1"]["x"], k["translation1"]["y"], bc_type="natural")
    sy = CubicSpline(k["translation2"]["x"], k["translation2"]["y"], bc_type="natural")
    phi = np.linspace(0, KNEE_FIT_TO, 400)
    held = -np.minimum(phi, KNEE_HOLD)  # OpenSim knee_angle is negative in flexion
    w = np.where(phi <= KNEE_HOLD, 1.0, KNEE_TAIL_WEIGHT)
    # No constant term: the tibia is exactly where the profile puts it with the knee straight.
    X = np.c_[phi, phi ** 2, phi ** 3, phi ** 4] * w[:, None]
    cx = np.r_[0.0, np.linalg.lstsq(X, (sx(held) - sx(0.0)) * w, rcond=None)[0]]
    cz = np.r_[0.0, np.linalg.lstsq(X, (sy(held) - sy(0.0)) * w, rcond=None)[0]]
    return cx, cz, float(-sy(0.0))


def knee_translation_reference(phi: np.ndarray, thigh_len: float) -> tuple[np.ndarray, np.ndarray]:
    """gait2392's own spline (held beyond 120 deg), scaled to a thigh length: what the fit approximates."""
    from scipy.interpolate import CubicSpline
    k = _data("gait2392.json")["knee_r"]
    sx = CubicSpline(k["translation1"]["x"], k["translation1"]["y"], bc_type="natural")
    sy = CubicSpline(k["translation2"]["x"], k["translation2"]["y"], bc_type="natural")
    L0 = float(-sy(0.0))
    held = -np.minimum(np.asarray(phi, float), KNEE_HOLD)
    s = thigh_len / L0
    return s * (sx(held) - sx(0.0)), s * (sy(held) - sy(0.0))


# ---------------------------------------------------------------------------------------- the build

def _ellipse_from_circ(circ: float, k: float) -> tuple[float, float]:
    """Semi-axes (a along x, b along y) of an ellipse with perimeter circ and a/b = k (Ramanujan II)."""
    # P = pi (a+b) (1 + 3h/(10+sqrt(4-3h))), h = ((a-b)/(a+b))^2; with a = k b, P is linear in b.
    h = ((k - 1) / (k + 1)) ** 2
    f = math.pi * (k + 1) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
    b = circ / f
    return k * b, b


def ellipse_perimeter(a: float, b: float) -> float:
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def _mirror_axis(a: np.ndarray) -> np.ndarray:
    return np.array([-a[0], a[1], -a[2]])


def _mirror_pos(p: np.ndarray) -> np.ndarray:
    return np.array([p[0], -p[1], p[2]])


def build(profile: Profile, sole: float = 0.030) -> BodyDef:
    P = profile
    M = P.mass
    A: list[str] = []  # assumptions
    s0 = sole
    z = lambda col: P.m(col) + s0  # a barefoot height, shod

    # ---- landmarks (standing, shod)
    L: dict[str, np.ndarray] = {}
    L["vertex"] = np.array([0, 0, z("stature")])
    L["tragion"] = np.array([0, 0, z("stature") - P.m("tragiontopofhead")])
    L["cerv"] = np.array([0, 0, z("cervicaleheight")])
    L["supr"] = np.array([0, 0, z("suprasternaleheight")])
    xyph = 0.5 * (z("chestheight") + z("tenthribheight"))
    L["xyph"] = np.array([0, 0, xyph])
    A.append("xiphoid height = midway between chest (nipple) height and tenth-rib height [est]")
    L["omph"] = np.array([0, 0, z("waistheightomphalion")])
    hjc_z = z("trochanterionheight")
    if "hjc_separation" in P.mm:
        hjc_y = P.m("hjc_separation") / 2
        A.append("hip joint centres at trochanterion height [est], their separation measured")
    else:
        hjc_y = 0.26 * P.m("hipbreadth")
        A.append("hip joint centres at trochanterion height, 0.26 x hip breadth either side of the midline [est]")
    L["midh"] = np.array([0, 0, hjc_z])
    kjc_z, ajc_z = z("lateralfemoralepicondyleheight"), z("lateralmalleolusheight")
    A.append("legs vertical in the standing pose: knee and ankle centres straight below the hip centres [est]")
    acro = z("acromialheight")
    sjc = np.array([0, P.m("biacromialbreadth") / 2 - 0.025, acro - 0.040])
    A.append("shoulder joint centre 40 mm below and 25 mm medial of the acromion [est]")
    ejc = sjc - np.array([0, 0, P.m("acromionradialelength")])
    wjc = ejc - np.array([0, 0, P.m("radialestylionlength")])
    A.append("arms hang straight down; elbow at acromion-radiale length, wrist at radiale-stylion length [est]")
    for side in SIDES:
        sg = 1 if side == "l" else -1
        L[f"hjc_{side}"] = np.array([0, sg * hjc_y, hjc_z])
        L[f"kjc_{side}"] = np.array([0, sg * hjc_y, kjc_z])
        L[f"ajc_{side}"] = np.array([0, sg * hjc_y, ajc_z])
        L[f"sjc_{side}"] = sjc * [1, sg, 1]
        L[f"ejc_{side}"] = ejc * [1, sg, 1]
        L[f"wjc_{side}"] = wjc * [1, sg, 1]

    thigh_len = hjc_z - kjc_z
    foot_len = P.m("footlength")
    heel_off = 0.23 * foot_len
    A.append("ankle axis to back of heel = 0.23 x foot length (trial2's estimate; no ANSUR measure)")

    segs: dict[str, Segment] = {}
    joints: list[Joint] = []

    sex = P.sex

    def inertia(name: str, length: float, mass: float, long_axis: str = "z") -> np.ndarray:
        r = deleva(name, sex)
        sag, trans, lng = (mass * (r[k] * length) ** 2 for k in ("r_sag", "r_trans", "r_long"))
        # de Leva: sagittal = about the antero-posterior axis, transverse = about the medio-lateral axis.
        if long_axis == "z":
            return np.array([sag, trans, lng])
        return np.array([lng, trans, sag])  # the foot: long axis forward

    def seg_line(name: str, parent: str | None, origin, p0, p1, table: str, long_axis="z") -> Segment:
        """A segment whose de Leva endpoints are p0 -> p1 (world)."""
        r = deleva(table, sex)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        Lg = float(np.linalg.norm(p1 - p0))
        m = r["mass"] * M
        s = Segment(name, parent, np.asarray(origin, float), m, p0 + r["com"] * (p1 - p0),
                    inertia(table, Lg, m, long_axis), source=f"de Leva 1996 {sex} {table} ({r['endpoints']})")
        segs[name] = s
        return s

    # ---- trunk and head
    seg_line("pelvis", None, L["midh"], L["omph"], L["midh"], "Lower trunk")
    seg_line("lumbar", "pelvis", L["omph"], L["xyph"], L["omph"], "Middle trunk")
    seg_line("thorax", "lumbar", L["xyph"], L["cerv"], L["xyph"], "Upper trunk 2")
    seg_line("head", "thorax", L["cerv"], L["vertex"], L["cerv"], "Head 2")
    A.append("spine joints (L-omphalion, xiphoid, C7) on the body's vertical midline; real centres lie "
             "forward of the surface landmarks [est]")

    est = "est"
    for name, parent, jc, axes in (
        ("lumbar", "pelvis", "omph", (("flex", (0, 1, 0), (-30, 60)), ("bend", (1, 0, 0), (-30, 30)), ("rot", (0, 0, 1), (-30, 30)))),
        ("thorax", "lumbar", "xyph", (("flex", (0, 1, 0), (-20, 40)), ("bend", (1, 0, 0), (-20, 20)), ("rot", (0, 0, 1), (-30, 30)))),
        ("head", "thorax", "cerv", (("flex", (0, 1, 0), (-60, 60)), ("bend", (1, 0, 0), (-40, 40)), ("rot", (0, 0, 1), (-70, 70)))),
    ):
        for dof, ax, rng in axes:
            joints.append(Joint(f"{name}_{dof}", name, "hinge", np.array(ax, float), (rng[0] * D2R, rng[1] * D2R),
                                source=est))
    A.append("trunk, neck and upper-limb ranges of motion are estimates (CR-motion-4 1.2; sourced by M7)")

    # ---- legs
    g = _data("gait2392.json")
    s_foot = foot_len / 0.26
    A.append("gait2392's foot joint offsets scaled by foot length / 0.26 m (its generic foot) [est]")
    talus_off = _os(g["talus_r_offset"]) * s_foot  # ankle -> subtalar
    calcn_off = _os(g["calcn_r_offset"]) * s_foot  # subtalar -> MTP
    fm = g["foot_mass"]
    fsum = fm["talus_r"] + fm["calcn_r"] + fm["toes_r"]
    cx, cz, L0 = knee_coupling_generic()
    ks = thigh_len / L0
    for side in SIDES:
        mir = side == "l"
        P_ = (lambda p: _mirror_pos(p)) if mir else (lambda p: np.asarray(p, float))
        Ax = (lambda a: _mirror_axis(np.asarray(a, float))) if mir else (lambda a: np.asarray(a, float))
        hjc, kjc, ajc = L[f"hjc_{side}"], L[f"kjc_{side}"], L[f"ajc_{side}"]
        seg_line(f"thigh_{side}", "pelvis", hjc, hjc, kjc, "Thigh")
        seg_line(f"shank_{side}", f"thigh_{side}", kjc, kjc, ajc, "Shank 2")
        # foot: de Leva's whole foot (heel -> toe tip), split over talus/calcaneus/toes by gait2392's masses
        heel = ajc + np.array([-heel_off, 0, 0])
        heel[2] = s0
        toe = heel + np.array([foot_len, 0, 0])
        fr = deleva("Foot", sex)
        m_foot = fr["mass"] * M
        com_foot = heel + fr["com"] * (toe - heel)
        sub = ajc + P_(talus_off)
        mtp = sub + P_(calcn_off)
        mtp[2] = s0 + 0.020
        A.append("MTP joint 20 mm above the sole plane [est]")
        m_t, m_toe = m_foot * fm["talus_r"] / fsum, m_foot * fm["toes_r"] / fsum
        m_c = m_foot - m_t - m_toe
        com_toe = mtp + np.array([0.4 * (toe[0] - mtp[0]), 0, -0.005])
        com_c = (m_foot * com_foot - m_t * ajc - m_toe * com_toe) / m_c  # keeps the foot's CoM de Leva's
        I_foot = inertia("Foot", foot_len, m_foot, long_axis="x")
        segs[f"talus_{side}"] = Segment(f"talus_{side}", f"shank_{side}", ajc, m_t, ajc.copy(),
                                        np.full(3, 0.4 * m_t * 0.02 ** 2),
                                        source="gait2392 foot mass split of de Leva's foot")
        segs[f"foot_{side}"] = Segment(f"foot_{side}", f"talus_{side}", sub, m_c, com_c, I_foot * m_c / m_foot,
                                       source="de Leva 1996 Foot, less the talus and toes (gait2392 split)")
        segs[f"toes_{side}"] = Segment(f"toes_{side}", f"foot_{side}", mtp, m_toe, com_toe,
                                       inertia("Foot", toe[0] - mtp[0], m_toe, long_axis="x"),
                                       source="gait2392 foot mass split of de Leva's foot")
        L[f"heel_{side}"], L[f"toe_{side}"], L[f"mtp_{side}"], L[f"sub_{side}"] = heel, toe, mtp, sub

        soucie = "Soucie 2011, males 20-44 (archive.cdc.gov ncbddd/jointrom)"
        aaos = "AAOS via Hendriks 2020 supplement (secondary copy, unverified)"
        joints += [
            Joint(f"hip_flex_{side}", f"thigh_{side}", "hinge", Ax([0, -1, 0]), (-17.4 * D2R, 130.4 * D2R), source=soucie),
            Joint(f"hip_add_{side}", f"thigh_{side}", "hinge", Ax([1, 0, 0]) if not mir else np.array([-1.0, 0, 0]),
                  (-40 * D2R, 20 * D2R), source=aaos),
            Joint(f"hip_rot_{side}", f"thigh_{side}", "hinge", np.array([0, 0, 1.0 if not mir else -1.0]),
                  (-45 * D2R, 45 * D2R), source=est),
        ]
        joints += [
            Joint(f"knee_tx_{side}", f"shank_{side}", "slide", np.array([1.0, 0, 0]), (-0.1, 0.1),
                  source="gait2392 (Yamaguchi & Zajac 1989), scaled by thigh length", coupled_to=f"knee_flex_{side}",
                  polycoef=(cx * ks).tolist()),
            Joint(f"knee_tz_{side}", f"shank_{side}", "slide", np.array([0, 0, 1.0]), (-0.1, 0.1),
                  source="gait2392 (Yamaguchi & Zajac 1989), scaled by thigh length", coupled_to=f"knee_flex_{side}",
                  polycoef=(cz * ks).tolist()),
            Joint(f"knee_flex_{side}", f"shank_{side}", "hinge", np.array([0, 1.0, 0]), (-5 * D2R, 161.3 * D2R),
                  range_active=(0.0, 137.7 * D2R),
                  source=f"active: {soucie}; passive: kneeling 161.3 deg (PMC8961915); 5 deg of hyperextension [est]"),
        ]
        a_ank = _os(g["ankle_r"]["rotation1"]["axis"])
        a_sub = _os(g["subtalar_r"]["rotation1"]["axis"])
        a_mtp = _os(g["mtp_r"]["rotation1"]["axis"])
        joints += [
            Joint(f"ankle_{side}", f"talus_{side}", "hinge", Ax(a_ank), (-60 * D2R, 40 * D2R),
                  range_active=(-54.6 * D2R, 12.7 * D2R),
                  source=f"axis gait2392; active {soucie}; passive -60/+40 [est: a heels-down deep squat needs "
                         "dorsiflexion past the active norm]"),
            Joint(f"subtalar_{side}", f"foot_{side}", "hinge", Ax(a_sub), (-20 * D2R, 20 * D2R),
                  source="axis gait2392; range Rajagopal 2016 +-0.349 rad (a model range, not a clinical norm)"),
            Joint(f"mtp_{side}", f"toes_{side}", "hinge", Ax(a_mtp), (-45 * D2R, 70 * D2R), source=f"axis gait2392; {aaos}"),
        ]

    # ---- arms
    for side in SIDES:
        mir = side == "l"
        sj, ej, wj = L[f"sjc_{side}"], L[f"ejc_{side}"], L[f"wjc_{side}"]
        seg_line(f"upperarm_{side}", "thorax", sj, sj, ej, "Upper arm")
        seg_line(f"forearm_{side}", f"upperarm_{side}", ej, ej, wj, "Forearm")
        tip = wj - np.array([0, 0, P.m("handlength")])
        seg_line(f"hand_{side}", f"forearm_{side}", wj, wj, tip, "Hand 2")
        L[f"fingertip_{side}"] = tip
        sx = 1.0 if mir else -1.0  # abduction moves the arm laterally
        joints += [
            Joint(f"shoulder_flex_{side}", f"upperarm_{side}", "hinge", np.array([0, -1.0, 0]), (-60 * D2R, 180 * D2R), source=est),
            Joint(f"shoulder_abd_{side}", f"upperarm_{side}", "hinge", np.array([sx, 0, 0]), (-20 * D2R, 180 * D2R), source=est),
            Joint(f"shoulder_rot_{side}", f"upperarm_{side}", "hinge", np.array([0, 0, -sx]), (-90 * D2R, 90 * D2R), source=est),
            Joint(f"elbow_flex_{side}", f"forearm_{side}", "hinge", np.array([0, -1.0, 0]), (-5 * D2R, 145 * D2R), source=est),
            Joint(f"pronation_{side}", f"forearm_{side}", "hinge", np.array([0, 0, -sx]), (-80 * D2R, 80 * D2R), source=est),
            Joint(f"wrist_flex_{side}", f"hand_{side}", "hinge", np.array([sx, 0, 0]), (-70 * D2R, 70 * D2R), source=est),
            Joint(f"wrist_dev_{side}", f"hand_{side}", "hinge", np.array([0, -1.0, 0]), (-20 * D2R, 30 * D2R), source=est),
        ]

    _lofts(P, L, segs, s0, A)
    sites = _sites(P, L, A)
    A = list(dict.fromkeys(A))
    body = BodyDef(P, segs, joints, sites, L, A, s0)
    body.rest = _rest_pose(body)
    A.append(f"rest pose: shoulders abducted {np.degrees(body.rest['shoulder_abd_r']):.1f} deg, the smallest angle "
             f"at which the hanging arm clears the hip, waist and thigh skin by {ARM_CLEAR * 1000:.0f} mm "
             "(geometric, not an anatomical norm)")
    vc = volume_check(body)
    if not vc["ok"]:
        body.assumptions.append(
            f"profile shape and mass disagree: the surfaces hold {vc['volume_l']:.1f} L, which at "
            f"{DENSITY / 1000:.2f} g/cm3 is {vc['mass_from_volume']:.1f} kg against {vc['mass']:.1f} kg "
            f"({100 * vc['error']:+.0f} %; checked to 10 %): the masses follow the profile's mass, the "
            "surfaces its circumferences")
    return body


ARM_CLEAR = 0.010  # m


def _rest_pose(body: BodyDef) -> dict:
    """The arms hang straight down in the built pose, and then the p50 hand sits 54 mm inside the thigh (both
    are ellipse lofts). The rest pose abducts each shoulder just enough to clear pelvis, lumbar and that side's
    thigh by ARM_CLEAR: 5.5 / 6 / 8 deg at p5 / p50 / p95 (measured when written). The upper arm's top 30 %
    is left out: it overlaps the thorax at any angle, which is the shoulder joint itself."""
    from .loft import loft, section_sdf
    rest = {}
    for side in SIDES:
        j = next(jt for jt in body.joints if jt.name == f"shoulder_abd_{side}")
        ax = j.axis / np.linalg.norm(j.axis)
        sj = body.landmarks[f"sjc_{side}"]
        pts = []
        for seg in (f"upperarm_{side}", f"forearm_{side}", f"hand_{side}"):
            V, _F = loft(body.segments[seg].sections)
            if seg.startswith("upperarm"):
                top = body.segments[seg].origin[2]
                V = V[V[:, 2] < top - 0.3 * (top - body.landmarks[f"ejc_{side}"][2])]
            pts.append(V)
        P = np.vstack(pts) - sj
        others = [body.segments[n].sections for n in ("pelvis", "lumbar", f"thigh_{side}")]
        angle = 0.0
        for deg in np.arange(0.0, 30.01, 0.5):
            a = np.radians(deg)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
            Q = (R @ P.T).T + sj
            if min(section_sdf(rows, Q).min() for rows in others) >= ARM_CLEAR:
                angle = a
                break
        else:
            angle = np.radians(30.0)
        rest[f"shoulder_abd_{side}"] = float(angle)
    return rest


DENSITY = 1060.0  # kg/m3, whole body [est: underwater-weighing range for adult men is about 1.03-1.09]


def volume_check(body: BodyDef, tol: float = 0.10) -> dict:
    """Loft volume x DENSITY against the mass of the same segments (feet excluded: the shoe is their
    surface). A screen for a profile whose circumferences and mass do not belong to one body."""
    from .loft import loft, signed_volume
    vol, mass = 0.0, 0.0
    for s in body.segments.values():
        if not s.sections or s.name.startswith(("foot_", "talus_", "toes_")):
            continue
        V, F = loft(s.sections)
        vol += signed_volume(V, F)
        mass += s.mass
    mv = vol * DENSITY
    err = mv / mass - 1
    return {"volume_l": vol * 1000, "mass": mass, "mass_from_volume": mv, "error": err, "ok": abs(err) <= tol}


# ---------------------------------------------------------------------------------------- surfaces

# AP/ML aspect ratios of limb sections, from trial2's fitted leg sections (trial2 mech/cad/geom.py:
# thigh 95/104, calf 60/63, ankle 38/36); the arm ratios are estimates.
ASPECT = {"thigh": 0.92, "knee": 1.0, "calf": 0.95, "ankle": 1.0, "arm": 1.0}


def _lofts(P: Profile, L: dict, segs: dict, s0: float, A: list) -> None:
    """Sections (z or x, a, b, cx, cy) in world coordinates. a: semi-axis along x, b: along y."""
    A.append("limb sections are ellipses fitted to ANSUR circumferences with aspect ratios from trial2's leg "
             "[est]; the knee circumference is 0.95 x the mean of lower thigh and calf [est]")
    c = P.m
    knee_circ = 0.95 * 0.5 * (c("lowerthighcircumference") + c("calfcircumference"))
    for side in SIDES:
        sg = 1 if side == "l" else -1
        hjc, kjc, ajc = L[f"hjc_{side}"], L[f"kjc_{side}"], L[f"ajc_{side}"]
        sl = kjc[2] - ajc[2]
        at, bt = _ellipse_from_circ(c("thighcircumference"), ASPECT["thigh"])
        # The thighs touch at the crotch: the top section sits lateral enough not to cross the midline.
        cy_top = sg * max(abs(hjc[1]), bt + 0.003)
        alt, blt = _ellipse_from_circ(c("lowerthighcircumference"), ASPECT["thigh"])
        ak, bk = _ellipse_from_circ(knee_circ, ASPECT["knee"])
        # ANSUR II (Gordon et al. 2014, NATICK/TR-15/007), where each circumference is taken:
        # - THIGH CIRCUMFERENCE (78): at the gluteal furrow point, "the lowest point of the lowest furrow or
        #   crease at the juncture of the right buttock and the thigh". Placed at crotch height, the nearest
        #   measured height (ANSUR has no furrow height).
        # - LOWER THIGH CIRCUMFERENCE (60): "at the level of the suprapatella landmark", the top of the kneecap.
        #   ANSUR measures mid-patella height; the top is half a patella above it [est: 23 mm, a 45 mm patella].
        #   Both trial2's leg and this one first put it 69-70 mm above the knee axis.
        crotch = c("crotchheight") + s0
        supra = c("kneeheightmidpatella") + s0 + 0.023
        segs[f"thigh_{side}"].sections = [
            ("z", hjc[2], at, bt, 0.0, cy_top), ("z", crotch, at, bt, 0.0, cy_top),
            ("z", max(supra, kjc[2] + 0.005), alt, blt, 0.0, hjc[1]), ("z", kjc[2], ak, bk, 0.0, hjc[1])]
        ac, bc = _ellipse_from_circ(c("calfcircumference"), ASPECT["calf"])
        aa, ba = _ellipse_from_circ(c("anklecircumference"), ASPECT["ankle"])
        segs[f"shank_{side}"].sections = [
            ("z", kjc[2], ak, bk, 0.0, hjc[1]), ("z", kjc[2] - 0.29 * sl, ac, bc, -0.03 * sl, hjc[1]),
            ("z", ajc[2] + 0.09 * sl, aa, ba, -0.005, hjc[1]),
            ("z", ajc[2], 0.5 * 0.8 * c("bimalleolarbreadth"), 0.5 * c("bimalleolarbreadth"), -0.005, hjc[1])]
        A.append("calf maximum 29 % of the shank below the knee, ankle minimum 9 % above the malleolus "
                 "(trial2's section heights) [est]")
        # Shoe: trial2's low-top trainer sections (est), scaled by foot length and breadth.
        heel = L[f"heel_{side}"]
        sl_x = c("footlength") / 0.271
        sl_y = c("footbreadthhorizontal") / 0.102
        ajc_x = ajc[0]
        rows = []
        for x, hw, top in ((-77, 30, -411), (-55, 50, -411), (-20, 56, -415), (0, 56, -425), (60, 57, -440),
                           (120, 57.5, -458), (180, 50, -473), (210, 38, -490), (223, 20, -505)):
            h = (top + 521) / 1000.0 * sl_x  # trial2: shoe underside at z = -521 (knee axis at 0)
            rows.append(("x", ajc_x + x / 1000.0 * sl_x, hw / 1000.0 * sl_y, h, 0.0, hjc[1]))
        segs[f"foot_{side}"].sections = rows  # the shoe: (x, half-width, height above the floor)
        _ = heel
    A.append("shoe: trial2's low-top trainer envelope (300 x 115 x 110 mm, 30 mm sole at p50) [est], scaled")
    # Trunk: buttock, waist, chest, shoulders; neck; head as an ellipsoid of revolution sections.
    hz = L["midh"][2]
    ab, bb = c("buttockdepth") / 2, c("hipbreadth") / 2
    aw, bw = c("waistdepth") / 2, c("waistbreadth") / 2
    ac_, bc_ = c("chestdepth") / 2, c("chestbreadth") / 2
    segs["pelvis"].sections = [("z", hz - 0.06, ab * 0.9, bb * 0.95, -0.02, 0.0), ("z", hz, ab, bb, -0.02, 0.0),
                               ("z", L["omph"][2], aw, bw, 0.0, 0.0)]
    chest_z = c("chestheight") + s0
    segs["lumbar"].sections = [("z", L["omph"][2], aw, bw, 0.0, 0.0), ("z", L["xyph"][2], ac_, bc_, 0.0, 0.0)]
    segs["thorax"].sections = [("z", L["xyph"][2], ac_, bc_, 0.0, 0.0), ("z", chest_z, ac_, bc_, 0.0, 0.0),
                               ("z", L["supr"][2], ac_ * 0.75, c("biacromialbreadth") / 2 - 0.01, -0.02, 0.0)]
    an, bn = _ellipse_from_circ(c("neckcircumference"), 1.0)
    hl, hb = c("headlength") / 2, c("headbreadth") / 2
    top = L["vertex"][2]
    hc = top - 0.115  # head centre [est]
    rows = [("z", L["cerv"][2], an, bn, 0.0, 0.0), ("z", hc - 0.10, an, bn, 0.0, 0.0)]
    for t in np.linspace(-0.85, 1.0, 9):
        rr = math.sqrt(max(1 - t * t, 0.02))
        rows.append(("z", hc + t * 0.115, hl * rr, hb * rr, 0.01, 0.0))
    segs["head"].sections = rows
    A.append("trunk and head sections from ANSUR depths and breadths; head height 230 mm [est]")
    for side in SIDES:
        sj, ej, wj, tip = L[f"sjc_{side}"], L[f"ejc_{side}"], L[f"wjc_{side}"], L[f"fingertip_{side}"]
        ua, _ub = _ellipse_from_circ(c("bicepscircumferenceflexed") * 0.93, ASPECT["arm"])
        fa, fb = _ellipse_from_circ(c("forearmcircumferenceflexed") * 0.95, ASPECT["arm"])
        wa, wb = _ellipse_from_circ(c("wristcircumference"), 0.7)
        ea = 0.5 * (ua + fa) * 0.9
        segs[f"upperarm_{side}"].sections = [("z", sj[2], ua, ua, 0, sj[1]), ("z", ej[2], ea, ea, 0, sj[1])]
        segs[f"forearm_{side}"].sections = [("z", ej[2], ea, ea, 0, sj[1]), ("z", ej[2] - 0.3 * (ej[2] - wj[2]), fa, fb, 0, sj[1]),
                                            ("z", wj[2], wa, wb, 0, sj[1])]
        hb2 = c("handbreadth") / 2
        segs[f"hand_{side}"].sections = [("z", wj[2], 0.02, hb2 * 0.8, 0, sj[1]), ("z", tip[2] + 0.08, 0.017, hb2, 0, sj[1]),
                                         ("z", tip[2], 0.01, hb2 * 0.6, 0, sj[1])]
    A.append("arm sections from flexed biceps and forearm circumferences scaled 0.93/0.95 to relaxed [est]")


def _sites(P: Profile, L: dict, A: list) -> dict[str, Site]:
    c = P.m
    S: dict[str, Site] = {}

    def add(name, seg, pos, rule):
        S[name] = Site(name, seg, np.asarray(pos, float), rule=rule)

    eye_z = L["tragion"][2] + 0.01
    add("head", "head", L["vertex"], "vertex (top of the head)")
    add("eyes", "head", [c("headlength") / 2 - 0.02, 0, eye_z], "midway between the eyes, 20 mm behind the "
        "forehead line, 10 mm above tragion [est]")
    add("ears", "head", L["tragion"], "midway between the tragions")
    for side, sg in (("l", 1), ("r", -1)):
        add(f"ear_{side}", "head", [0, sg * c("headbreadth") / 2, L["tragion"][2]], "tragion, on the head surface")
    add("neck", "thorax", L["cerv"], "C7 (cervicale)")
    add("chest", "thorax", [c("chestdepth") / 2, 0, L["midh"][2] - c("trochanterionheight") + c("chestheight")],
        "front of the chest at nipple height, on the midline")
    add("back", "thorax", [-c("chestdepth") / 2, 0, L["xyph"][2]], "back surface at xiphoid height")
    add("waist", "pelvis", [c("waistdepth") / 2, 0, L["omph"][2]], "front of the waist at the omphalion")
    for side, sg in (("l", 1), ("r", -1)):
        add(f"hip_{side}", "pelvis", L[f"hjc_{side}"], "hip joint centre")
        tz = 0.5 * (L[f"hjc_{side}"][2] + L[f"kjc_{side}"][2])
        add(f"thigh_{side}", f"thigh_{side}", [0, L[f"hjc_{side}"][1], tz], "mid-thigh on the thigh axis")
        add(f"knee_{side}", f"shank_{side}", L[f"kjc_{side}"], "knee joint centre (moves with the tibia)")
        add(f"knee_axis_{side}", f"thigh_{side}", L[f"kjc_{side}"],
            "anatomical knee axis at standing, on the thigh: where a suit's knee pin is registered")
        sz = 0.5 * (L[f"kjc_{side}"][2] + L[f"ajc_{side}"][2])
        add(f"shin_{side}", f"shank_{side}", [0, L[f"kjc_{side}"][1], sz], "mid-shank on the shank axis")
        add(f"ankle_{side}", f"talus_{side}", L[f"ajc_{side}"], "ankle joint centre")
        add(f"foot_{side}", f"foot_{side}", [L[f"ajc_{side}"][0] + 0.06, L[f"ajc_{side}"][1], 0.0],
            "under the foot, 60 mm ahead of the ankle, on the floor")
        add(f"forearm_{side}", f"forearm_{side}", 0.5 * (L[f"ejc_{side}"] + L[f"wjc_{side}"]), "mid-forearm")
        add(f"wrist_{side}", f"hand_{side}", L[f"wjc_{side}"], "wrist joint centre")
    A.append("mount sites follow suit-studio's anchors; their placement rules are in each site [est where marked]")
    return S
