"""Surface conditions for the picker (CONTRACT 51.2, 51.5 surfaces.list).

Records of kind "surface" in the shared materials DB (anvil-lang) win. Until those
exist, three placeholder conditions are offered, labelled verified: false, as in
rev-vscode's constants.json. A placeholder is never presented as a citation.
"""

from __future__ import annotations

PLACEHOLDERS = [
    {"id": "dry", "label": "Dry", "mu_static": None, "mu_kinetic": None, "verified": False,
     "source": "the material pair's own mu from the materials DB; none recorded yet, so seats run frictionless and say so"},
    {"id": "greased", "label": "Greased", "mu_static": 0.1, "mu_kinetic": 0.08, "verified": False,
     "source": "placeholder: order-of-magnitude for greased steel on steel; no cited record yet"},
    {"id": "oiled", "label": "Oiled", "mu_static": 0.12, "mu_kinetic": 0.1, "verified": False,
     "source": "placeholder: order-of-magnitude for oiled steel on steel; no cited record yet"},
]


def surfaces_list() -> list[dict]:
    out = {p["id"]: dict(p) for p in PLACEHOLDERS}
    try:
        from anvil_lang.materials import MaterialsDB
        db = MaterialsDB()
        for r in db.search(""):
            if r.get("kind") != "surface":
                continue
            rec = db.get(r["id"]) or {}
            props = rec.get("properties", {})

            def val(k):
                v = props.get(k)
                if isinstance(v, list):
                    v = v[0] if v else None
                return (v or {}).get("value"), (v or {}).get("source")
            ms, src_s = val("mu_static")
            mk, src_k = val("mu_kinetic")
            out[r["id"]] = {"id": r["id"], "label": r.get("name") or r["id"], "mu_static": ms, "mu_kinetic": mk,
                            "verified": True, "source": src_k or src_s or "materials DB"}
    except Exception as e:  # the picker still works with placeholders
        out["_error"] = {"id": "_error", "label": "materials DB unavailable", "source": str(e), "verified": False}
    return list(out.values())


def resolve(surfaces: list[dict]) -> list[dict]:
    """Fill mu values into face conditions that name a record but carry no numbers (the engine's
    assembly.surfaces holds record ids). Unknown ids are left as they are."""
    recs = None
    out = []
    for e in surfaces or []:
        e = dict(e)
        if e.get("mu_kinetic") is None and e.get("mu_static") is None:
            if recs is None:
                recs = {r["id"]: r for r in surfaces_list()}
            r = recs.get(e.get("record") or e.get("condition"))
            if r:
                e.setdefault("mu_kinetic", r.get("mu_kinetic"))
                e.setdefault("mu_static", r.get("mu_static"))
                e.setdefault("source", r.get("source"))
        out.append(e)
    return out
