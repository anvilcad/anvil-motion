"""Fetch the assembly from the anvil engine (CONTRACT 51.2) into the spec motion builds from.

Needs E's assembly.get, part.mass_properties and geometry.faces. Until the engine
ships them, the error says which method is missing rather than guessing.
"""

from __future__ import annotations

import json
from typing import Any


def normalise_faces(faces: list[dict]) -> list[dict]:
    """The engine's face records (CONTRACT 51.2 as built, anvil 2facf67) -> seats.py's shape.

    Planes: x_dir -> u; extent [umin, vmin, umax, vmax] -> [[umin, umax], [vmin, vmax]].
    """
    out = []
    for f in faces:
        f = dict(f)
        if f.get("type") == "plane":
            if "u" not in f and "x_dir" in f:
                f["u"] = f["x_dir"]
            e = f.get("extent")
            if isinstance(e, list) and len(e) == 4 and not isinstance(e[0], list):
                f["extent"] = [[e[0], e[2]], [e[1], e[3]]]
        if "ref" not in f and "index" in f:
            f["ref"] = str(f["index"])
        out.append(f)
    return out


class EngineError(Exception):
    def __init__(self, message: str, kind: str = "runtime"):
        super().__init__(message)
        self.kind = kind


async def fetch_spec(url: str, project: str | None = None) -> tuple[dict, str | None]:
    from websockets.asyncio.client import connect
    try:
        ws = await connect(url, max_size=256 * 2 ** 20)
    except OSError as e:
        raise EngineError(f"the anvil engine is not reachable at {url}: {e}") from e
    n = 0

    async def call(method: str, **params) -> Any:
        nonlocal n
        n += 1
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("id") == n:
                if "error" in msg:
                    err = msg["error"]
                    kind = (err.get("data") or {}).get("kind", "runtime")
                    if err.get("code") == -32601 or "unknown method" in str(err.get("message", "")).lower():
                        raise EngineError(f"the engine has no {method} yet (CONTRACT 51.2, anvil-f8)", "not_supported")
                    raise EngineError(f"engine {method}: {err.get('message')}", kind)
                return msg.get("result")

    try:
        await call("engine.hello", client="anvil-motion")
        if project:
            await call("project.open", path=project)
        doc = await call("project.get")
        got = await call("assembly.get")
        asm = got.get("assembly", got) if isinstance(got, dict) else {}  # reply is {assembly, warnings?} (anvil-f8)
        engine_warnings = got.get("warnings", []) if isinstance(got, dict) else []
        parts: dict[str, dict] = {}
        # Instances a project suit wears (CONTRACT 57) are simulated as suit bodies, not as assembly instances: once
        # is enough, and a fresh suit part (an empty part with no material yet) must not fail the whole load
        # (anvil-d6's first real-engine load: "part 'pin' has no material").
        wb0 = got.get("wearer") if isinstance(got, dict) else None
        worn = {p.get("instance") for s_ in ((wb0 or {}).get("suits") or []) for p in (s_.get("parts") or [])
                if p.get("instance")}
        for inst in asm.get("instances", []):
            if inst["id"] in worn:
                continue
            pid = inst["part"]
            if pid not in parts:
                try:
                    mp = await call("part.mass_properties", part=pid)
                except EngineError as e:
                    if "no part" not in str(e):
                        raise
                    # trial2: an assembly kept placing a part deleted from the project, and motion said only
                    # "engine part.mass_properties: no part 'yoke'"; name the placement and the file
                    where = (doc or {}).get("path") or "the project the engine has open"
                    raise EngineError(f"the assembly places instance {inst['id']!r} of part {pid!r}, which {where} does "
                                      "not contain (deleted, or the assembly came from another project): remove the "
                                      "placement with assembly.instance_delete, or add the part", "validation") from e
                faces = await call("geometry.faces", part=pid)
                from .collision import from_tessellation
                tess = await call("geometry.tessellate", part=pid)
                col = from_tessellation(tess) if isinstance(tess, dict) else None
                parts[pid] = {"mass": mp["mass"], "com": mp["com"], "inertia": mp["inertia"],
                              "faces": normalise_faces(faces.get("faces", []) if isinstance(faces, dict) else faces),
                              **({"collision": col} if col else {})}
        # project.get answers {document, path}; the document lists study IDS, the bodies come from study.get
        # (trial2: a motion study stored with `anvil study put` never reached the spec: "0 motion studies")
        document = (doc or {}).get("document", doc) or {}
        studies = []
        for sref in document.get("studies") or []:
            if isinstance(sref, dict):
                body = sref
            else:
                try:
                    got_s = await call("study.get", id=sref)
                except EngineError:
                    continue
                body = (got_s or {}).get("study", got_s) or {}
            if body.get("kind") == "motion":
                studies.append(body)
        spec = {"name": document.get("name", "assembly"), "revision": asm.get("revision", 0),
                "instances": [{**{k: v for k, v in i.items()}, **parts[i["part"]]} for i in asm.get("instances", [])
                              if i["id"] not in worn],
                "surfaces": asm.get("surfaces", []),
                "bonds": asm.get("bonds", []),  # assembly.bond_set (exo-trial M20; engine half by anvil-f8)
                "studies": studies,
                "engine_warnings": engine_warnings}
        wb = got.get("wearer") if isinstance(got, dict) else None
        if wb:
            await _project_wearer(call, wb, asm, spec)
        return spec, (doc or {}).get("path")
    finally:
        await ws.close()


def _quat_mat(q):
    import numpy as np
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


async def _project_wearer(call, wb: dict, asm: dict, spec: dict) -> None:
    """The project's "wearer" block (CONTRACT 57): its profile, its suits resolved to meshes and mass properties
    through the engine, and the active suit. A suit part names a project "part" (placed in its part frame) or an
    assembly "instance" (placed at its pose); either way the coordinates are relative to the suit's origin landmark.
    Resolved suits go to spec["wearer_suits"]; the profile and the active suit become spec["wearer"]."""
    import numpy as np

    from .collision import from_tessellation
    insts = {i["id"]: i for i in asm.get("instances", [])}
    cache: dict = {}

    async def part_data(pid):
        """(mass properties or the reason there are none, mesh or None). Each fails on its own: a part with no
        material still has a shape, and a declared mass can stand in."""
        if pid not in cache:
            try:
                mp = await call("part.mass_properties", part=pid)
            except EngineError as e:
                mp = str(e)
            try:
                tess = await call("geometry.tessellate", part=pid)
                mesh = from_tessellation(tess) if isinstance(tess, dict) else None
            except EngineError:
                mesh = None
            cache[pid] = (mp, mesh)
        return cache[pid]
    resolved: dict = {}
    problems: list = []
    for suit in wb.get("suits") or []:
        parts = []
        for p in suit.get("parts") or []:
            if p.get("instance"):
                inst = insts.get(p["instance"])
                if inst is None:
                    problems.append({"suit": suit.get("id"), "part_id": p.get("id"),
                                     "message": f"names instance {p['instance']!r}, which the assembly does not place"})
                    continue
                pid = inst["part"]
                pose = inst.get("pose") or {}
                R, t = _quat_mat(pose.get("quat", [1, 0, 0, 0])), np.asarray(pose.get("pos", [0, 0, 0]), float)
            else:
                pid, R, t = p.get("part"), np.eye(3), np.zeros(3)
            mp, mesh = await part_data(pid)
            if not mesh:
                problems.append({"suit": suit.get("id"), "part_id": p.get("id"),
                                 "message": f"the engine gave no tessellation for part {pid!r}"})
                continue
            V = (R @ np.asarray(mesh["vertices"], float).T).T + t
            entry = {**{k: v for k, v in p.items() if k not in ("part", "instance")},
                     "mesh": {"vertices": V.tolist(), "triangles": mesh["triangles"]},
                     "ref": {"part": pid, **({"instance": p["instance"]} if p.get("instance") else {})}}
            if isinstance(mp, dict):
                I = R @ np.asarray(mp["inertia"], float) @ R.T
                com = R @ np.asarray(mp["com"], float) + t
                entry["mass_props"] = {"mass": float(mp["mass"]), "com": com.tolist(), "inertia": I.tolist()}
                entry["mass_source"] = f"engine part.mass_properties of {pid!r} ({mp.get('density_source', 'its material')})"
            elif p.get("mass") is None:
                problems.append({"suit": suit.get("id"), "part_id": p.get("id"),
                                 "message": f"left out: {mp}; give the part a material, or the suit part a \"mass\" (kg)"})
                continue
            else:
                entry["mass_source"] = p.get("mass_source") or f"declared in the suit ({mp})"
            parts.append(entry)
        resolved[suit.get("id")] = {"id": suit.get("id"), "label": suit.get("label", suit.get("id")),
                                    "origin": suit.get("origin", "kjc_l"), "units": "m", "parts": parts,
                                    "source": "project", "preset": False}
    spec["wearer_suits"] = resolved
    spec["wearer_project"] = {"profile": wb.get("profile"), "active_suit": wb.get("active_suit"),
                              "revision": wb.get("revision"), "problems": problems}
    if wb.get("profile") or wb.get("active_suit"):
        w = {"profile": wb.get("profile") or "ansur2-male-p50"}
        if wb.get("active_suit") in resolved:
            w["suit"] = resolved[wb["active_suit"]]
        spec["wearer"] = w
