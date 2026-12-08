"""Regenerate the wearer's shipped data from its public sources (not run by the tests).

    uv run python scripts/wearer_data.py --osim gait2392_thelen2003muscle.osim \
        --ansur ANSUR_II_MALE_Public.csv --deleva BSPmale_ZdeLeva.txt --deleva-female BSPfemale_ZdeLeva.txt

Writes src/anvil_motion/wearer/data/:
  gait2392.json         knee splines, foot axes and offsets (OpenSim gait2392, CC-BY 3.0)
  deleva_male.json      de Leva 1996 male table (BMClab CC-BY-4.0 transcription)
  deleva_female.json    the female table, from the same source
  profiles/ansur2-male-p{5,50,95}.json   percentiles of the ANSUR II measurements we use

Only derived numbers are shipped, never the ANSUR CSV: its licence is not stated on the public page.
"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "src" / "anvil_motion" / "wearer" / "data"

# ANSUR II columns used, all in mm except weightkg (0.1 kg units in the file).
ANSUR_COLS = [
    "stature", "weightkg", "cervicaleheight", "suprasternaleheight", "chestheight", "tenthribheight",
    "waistheightomphalion", "iliocristaleheight", "trochanterionheight", "crotchheight",
    "lateralfemoralepicondyleheight", "kneeheightmidpatella", "lateralmalleolusheight", "acromialheight",
    "tragiontopofhead", "acromionradialelength", "radialestylionlength", "handlength", "handbreadth",
    "footlength", "footbreadthhorizontal", "heelbreadth", "bimalleolarbreadth", "biacromialbreadth",
    "hipbreadth", "bicristalbreadth", "chestbreadth", "chestdepth", "waistbreadth", "waistdepth",
    "buttockdepth", "headlength", "headbreadth", "headcircumference", "neckcircumference",
    "chestcircumference", "waistcircumference", "buttockcircumference", "thighcircumference",
    "lowerthighcircumference", "calfcircumference", "anklecircumference", "bicepscircumferenceflexed",
    "forearmcircumferenceflexed", "wristcircumference",
]


def gait2392(osim: Path) -> dict:
    r = ET.parse(osim).getroot()
    out: dict = {"source": "OpenSim gait2392 (gait2392_thelen2003muscle.osim, opensim-org/opensim-models)",
                 "licence": "CC-BY 3.0",
                 "credit": ("Delp, Loan, Hoy, Zajac, Topp, Rosen, Thelen, Anderson, Seth. Planar knee model of "
                            "Yamaguchi and Zajac (1989). Anderson and Pandy (1999, 2001)."),
                 "frame": "OpenSim: x forward, y up, z right; right leg; metres and radians"}
    for j in r.iter("CustomJoint"):
        name = j.get("name")
        if name not in ("knee_r", "ankle_r", "subtalar_r", "mtp_r"):
            continue
        d: dict = {}
        for ta in j.iter("TransformAxis"):
            co = ta.find("coordinates")
            if co is None or not (co.text or "").strip():
                continue
            ax = [float(v) for v in ta.find("axis").text.split()]
            sp = ta.find(".//SimmSpline")
            e = {"axis": ax}
            if sp is not None:
                e["x"] = [float(v) for v in sp.find("x").text.split()]
                e["y"] = [float(v) for v in sp.find("y").text.split()]
            d[ta.get("name")] = e
        out[name] = d
    for f in r.iter("PhysicalOffsetFrame"):
        if f.get("name") in ("tibia_r_offset", "talus_r_offset", "calcn_r_offset"):
            t = [float(v) for v in f.find("translation").text.split()]
            if any(t):
                out[f.get("name")] = t
    for b in r.iter("Body"):
        if b.get("name") in ("talus_r", "calcn_r", "toes_r"):
            out.setdefault("foot_mass", {})[b.get("name")] = float(b.find("mass").text)
    return out


def deleva(txt: Path, sex: str = "male") -> dict:
    rows = {}
    with open(txt) as fh:
        hdr = fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            rows[p[0]] = {"endpoints": p[1].strip(), "mass": float(p[2]), "com": float(p[3]),
                          "r_sag": float(p[4]), "r_trans": float(p[5]), "r_long": float(p[6])}
    return {"source": f"de Leva 1996, J Biomech 29(9):1223-1230, Table 4 ({sex}), via the BMClab transcription "
                      f"github.com/demotu/BMC data/BSP{sex}_ZdeLeva.txt (CC-BY-4.0)",
            "columns": "mass: fraction of body mass; com: fraction of the endpoint length from the first "
                       "endpoint; r_*: radius of gyration as a fraction of the endpoint length",
            "header": hdr.strip(), "segments": rows}


def profiles(csv_path: Path) -> list[dict]:
    cols: dict[str, list[float]] = {c: [] for c in ANSUR_COLS}
    with open(csv_path, newline="", encoding="latin-1") as fh:
        for row in csv.DictReader(fh):
            for c in ANSUR_COLS:
                cols[c].append(float(row[c]))
    out = []
    for q in (5, 50, 95):
        v = {c: float(np.percentile(cols[c], q)) for c in ANSUR_COLS}
        mass = v.pop("weightkg") / 10.0
        out.append({
            "id": f"ansur2-male-p{q}",
            "label": f"ANSUR II male, {q}th percentile of each measurement",
            "source": f"ANSUR II MALE Public.csv (US Army 2012, n={len(cols['stature'])}), per-column percentile",
            "note": ("Each measurement is its own percentile: a p5 profile is not one real p5 person, "
                     "and its mass and lengths need not agree. Measured profiles replace these."),
            "mass": f"{mass:.1f} kg",
            "mm": {c: round(x, 1) for c, x in v.items()},
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--osim", type=Path, required=True)
    ap.add_argument("--ansur", type=Path, required=True)
    ap.add_argument("--deleva", type=Path, required=True)
    ap.add_argument("--deleva-female", type=Path, required=True)
    a = ap.parse_args()
    (OUT / "profiles").mkdir(parents=True, exist_ok=True)
    (OUT / "gait2392.json").write_text(json.dumps(gait2392(a.osim), indent=1) + "\n")
    (OUT / "deleva_male.json").write_text(json.dumps(deleva(a.deleva), indent=1) + "\n")
    (OUT / "deleva_female.json").write_text(json.dumps(deleva(a.deleva_female, "female"), indent=1) + "\n")
    for p in profiles(a.ansur):
        (OUT / "profiles" / f"{p['id']}.json").write_text(json.dumps(p, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
