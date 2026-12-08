"""Wearer profiles: the body measurements a wearer is built from.

A profile is {id, label, source, mass, mm: {ANSUR II column: value}}. The shipped presets are ANSUR II
male per-column percentiles (scripts/wearer_data.py). A measured person is the same shape: any column
they give overrides the preset named in "base" (default p50), so a profile can be partial.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
PRESETS = ("ansur2-male-p5", "ansur2-male-p50", "ansur2-male-p95")
# Measurements a profile may carry beyond ANSUR's columns (mm): a measured value replaces the estimate.
EXTRA = {"hjc_separation": "distance between the hip joint centres (else 0.52 x hip breadth, an estimate)"}


class ProfileError(ValueError):
    pass


@dataclass
class Profile:
    id: str
    label: str
    source: str
    mass: float  # kg
    mm: dict[str, float]
    based_on: str | None = None
    sex: str = "male"  # which de Leva table: "male" | "female"

    def m(self, col: str) -> float:
        """A measurement in metres."""
        try:
            return self.mm[col] / 1000.0
        except KeyError:
            raise ProfileError(f"profile {self.id}: no measurement {col!r}") from None

    def summary(self) -> dict:
        return {"id": self.id, "label": self.label, "source": self.source, "mass": self.mass, "sex": self.sex,
                "stature": self.mm.get("stature", 0) / 1000.0, "based_on": self.based_on}


def _mass(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    from anvil_lang import units as U
    try:
        return float(U.quantity(str(v)).to("kg").magnitude)
    except Exception as e:
        raise ProfileError(f"mass {v!r} is not a mass ({e})") from e


def _preset(pid: str) -> dict:
    f = DATA / "profiles" / f"{pid}.json"
    if not f.exists():
        raise ProfileError(f"no profile {pid!r}; presets: {', '.join(PRESETS)}")
    return json.loads(f.read_text())


def presets() -> list[Profile]:
    return [load(p) for p in PRESETS]


def load(p: str | dict) -> Profile:
    """A preset id, or a dict: {"id", "base"?: preset id, "mass"?, "mm"?: {column: mm}}."""
    if isinstance(p, str):
        d = _preset(p)
        return Profile(d["id"], d["label"], d["source"], _mass(d["mass"]), dict(d["mm"]))
    if not isinstance(p, dict):
        raise ProfileError("a profile is a preset id or {id, base?, mass?, mm?}")
    base_id = p.get("base", "ansur2-male-p50")
    base = _preset(base_id)
    mm = copy.deepcopy(base["mm"])
    for k, v in (p.get("mm") or {}).items():
        if k not in mm and k not in EXTRA:
            raise ProfileError(f"profile {p.get('id')}: unknown measurement {k!r} (ANSUR II column names)")
        try:
            mm[k] = float(v)
        except (TypeError, ValueError):
            raise ProfileError(f"profile {p.get('id')}: {k} = {v!r} is not a number of mm") from None
        if not mm[k] > 0:
            raise ProfileError(f"profile {p.get('id')}: {k} must be positive")
    mass = _mass(p["mass"]) if "mass" in p else _mass(base["mass"])
    if not 20 < mass < 300:
        raise ProfileError(f"profile {p.get('id')}: mass {mass} kg is outside 20-300 kg")
    sex = str(p.get("sex", "male"))
    if sex not in ("male", "female"):
        raise ProfileError(f"profile {p.get('id')}: sex is 'male' or 'female' (de Leva's two tables), not {sex!r}")
    given = sorted((p.get("mm") or {}).keys())
    return Profile(str(p.get("id", "custom")), str(p.get("label", p.get("id", "custom"))),
                   str(p.get("source", f"measured: {', '.join(given) or 'mass only'}; the rest from {base_id}")),
                   mass, mm, based_on=base_id, sex=sex)
