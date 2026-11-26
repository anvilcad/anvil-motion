"""Recorded runs on disk: write, read, size, list, prune.

exo-trial batch 12: 24 recorded runs took 1.4 GB of a project directory (series.json up to 132 MB,
every physics step as JSON text) and filled the root disk. Since 3b5e0c5 a run stores at most
20k samples per series and per pose track. The arrays are binary here, so the text form's
~20 bytes per number goes away.

A run directory holds:
  result.json   the run's result without the arrays (checks, requirements, notes, inputs, ...)
  series.bin    [u32 header length][JSON header {names, units, n}][float64-le t, one column per series]
  poses.bin     [u32 header length][JSON header {instances, frames}][float32-le t, pos3 quat4 per instance]
Runs recorded before this module wrote everything into series.json; they still read.
Nothing here deletes anything except prune(), which the user runs and confirms.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

FORMAT = 1  # major version of series.bin / poses.bin (CONTRACT r77, 51.5); a reader refuses a newer one
PROJECT_RUNS_WARN = 1 << 30  # a project's recorded runs above this get a warning before each run


class RecordFormatError(ValueError):
    pass


def _write_block(path: Path, header: dict, arr: np.ndarray, dtype: str) -> None:
    hdr = json.dumps({"format": FORMAT, **header}).encode()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(len(hdr).to_bytes(4, "little"))
        f.write(hdr)
        if arr.size:
            f.write(np.ascontiguousarray(arr, dtype=dtype).tobytes())
    tmp.replace(path)


def _read_block(path: Path, dtype: str) -> tuple[dict, np.ndarray]:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:4], "little")
    hdr = json.loads(raw[4:4 + n])
    fmt = int(hdr.get("format", 1))  # files written before r77 carry no format: they are format 1
    if fmt > FORMAT:
        raise RecordFormatError(f"{path} is recording format {fmt}; this anvil-motion reads format {FORMAT} and older: "
                                "update anvil-motion (ownbox update anvil-motion)")
    return hdr, np.frombuffer(raw[4 + n:], dtype)


def write_run(dirpath: Path, result: dict) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    insts, poses, ts = result["_poses"]
    series = result.get("series") or {}
    names = list(series)
    body = {k: v for k, v in result.items() if not k.startswith("_") and k != "series"}
    if names:
        t = np.asarray(series[names[0]]["t"], float)
        cols = [t] + [np.asarray(series[k]["v"], float) if len(series[k]["v"]) == len(t) else np.full(len(t), np.nan)
                      for k in names]
        _write_block(dirpath / "series.bin", {"names": names, "units": [series[k]["unit"] for k in names], "n": len(t),
                                              "layout": "t, then one column per series", "dtype": "float64-le"},
                     np.column_stack(cols), "<f8")
    body["series_names"] = names
    (dirpath / "result.json").write_text(json.dumps(body))
    _write_block(dirpath / "poses.bin", {"instances": insts, "frames": int(len(ts)),
                                         "layout": "t, then pos[3] quat[4] per instance", "dtype": "float32-le"},
                 np.column_stack([ts, poses]) if len(ts) else np.zeros((0, 1 + 7 * len(insts))), "<f4")


def read_result(dirpath: Path) -> dict | None:
    """The recorded result with its series, from either format."""
    if (dirpath / "result.json").exists():
        body = json.loads((dirpath / "result.json").read_text())
        series = {}
        f = dirpath / "series.bin"
        if f.exists():
            hdr, flat = _read_block(f, "<f8")
            names = hdr["names"]
            arr = flat.reshape(-1, 1 + len(names)) if flat.size else np.zeros((0, 1 + len(names)))
            t = arr[:, 0].tolist()
            for k, (name, unit) in enumerate(zip(names, hdr["units"])):
                series[name] = {"unit": unit, "t": t, "v": arr[:, 1 + k].tolist()}
        body["series"] = series
        body.pop("series_names", None)
        return body
    if (dirpath / "series.json").exists():
        return json.loads((dirpath / "series.json").read_text())
    return None


def read_poses(dirpath: Path):
    """poses.bin -> (instances, poses float32 [n, 7*k], times float32 [n])."""
    hdr, flat = _read_block(dirpath / "poses.bin", "<f4")
    insts = hdr["instances"]
    data = flat.reshape(-1, 1 + 7 * len(insts)) if flat.size else np.zeros((0, 1 + 7 * len(insts)), np.float32)
    return insts, data[:, 1:], data[:, 0]


def write_shapes(dirpath: Path, instances: list[dict]) -> None:
    """shapes.bin: each part's mesh in its own frame, as the run saw it, so a render needs nothing else:
    [u32 header length][JSON header {format, instances: [{id, nv, nt, color?}]}][float32 xyz][int32 tri]."""
    from .assembly import expand_collision
    from .overlap import _world  # mesh triangles from a tessellation, or the hull of a point cloud
    from .spatial import Pose
    expand_collision(instances)
    rows, verts, tris = [], [], []
    for inst in instances:
        m = _world(inst, Pose())  # identity pose: the part's own frame
        if m is None:
            continue
        V, T = m
        rows.append({"id": inst["id"], "nv": int(len(V)), "nt": int(len(T)),
                     **({"color": [float(x) for x in list(inst["color"])[:4]]} if isinstance(inst.get("color"), (list, tuple)) else {}),
                     **({"context": True} if inst.get("context") is not None else {})})
        verts.append(np.asarray(V, "<f4"))
        tris.append(np.asarray(T, "<i4"))
    if not rows:
        return
    hdr = json.dumps({"format": FORMAT, "instances": rows, "layout": "all vertices (float32 xyz), then all "
                      "triangles (int32, indices into that part's vertices)"}).encode()
    tmp = dirpath / "shapes.tmp"
    with open(tmp, "wb") as f:
        f.write(len(hdr).to_bytes(4, "little"))
        f.write(hdr)
        f.write(np.concatenate(verts).tobytes())
        f.write(np.concatenate(tris).tobytes())
    tmp.replace(dirpath / "shapes.bin")


def read_shapes(dirpath: Path) -> list[dict]:
    f = dirpath / "shapes.bin"
    if not f.exists():
        raise FileNotFoundError(f"{dirpath} has no shapes.bin (runs recorded before anvil-motion 2026-11-26 carry "
                                "no shapes; run the study again to render it)")
    raw = f.read_bytes()
    n = int.from_bytes(raw[:4], "little")
    hdr = json.loads(raw[4:4 + n])
    if int(hdr.get("format", 1)) > FORMAT:
        raise RecordFormatError(f"{f} is recording format {hdr['format']}; update anvil-motion")
    rows = hdr["instances"]
    nv = sum(r["nv"] for r in rows)
    V = np.frombuffer(raw, "<f4", count=3 * nv, offset=4 + n).reshape(-1, 3)
    Tall = np.frombuffer(raw, "<i4", offset=4 + n + 12 * nv).reshape(-1, 3)
    out, iv, it = [], 0, 0
    for r in rows:
        out.append({**r, "vertices": V[iv:iv + r["nv"]].astype(float), "triangles": Tall[it:it + r["nt"]]})
        iv += r["nv"]
        it += r["nt"]
    return out


def dir_bytes(d: Path) -> int:
    try:
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    except OSError:
        return 0


def projected_bytes(steps: int, instances: int, series: int, store_max: int = 20000) -> int:
    n = min(max(steps, 1), store_max)
    return n * (1 + 7 * instances) * 4 + n * (1 + series) * 8 + 64 * 1024


def free_bytes(d: Path) -> int | None:
    p = Path(d)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def human(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def runs_dirs(target: Path) -> list[Path]:
    """Where recorded runs live for a project file, a project directory, or a runs directory."""
    target = Path(target).expanduser()
    if target.is_file() and target.name.endswith(".anvil.json"):
        return [target.parent / ".anvil-motion" / target.name[: -len(".anvil.json")] / "runs"]
    if (target / ".anvil-motion").is_dir():
        return sorted(p for p in (target / ".anvil-motion").glob("*/runs") if p.is_dir())
    return [target]


def list_runs(runs_dir: Path) -> list[dict]:
    out = []
    if not runs_dir.is_dir():
        return out
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir():
            continue
        meta: dict = {}
        for name in ("result.json", "series.json"):
            f = p / name
            if f.exists() and f.stat().st_size < 4 << 20:  # an old 100 MB series.json is not parsed for a listing
                try:
                    meta = json.loads(f.read_text())
                except ValueError:
                    pass
                break
        st = p.stat()
        out.append({"run_id": p.name, "path": str(p), "bytes": dir_bytes(p), "mtime": st.st_mtime,
                    "status": meta.get("status"), "study": meta.get("study"), "duration_s": meta.get("duration_s")})
    out.sort(key=lambda r: r["mtime"])
    return out


def prune_plan(runs: list[dict], keep: int | None = None, older_than_s: float | None = None,
               now: float | None = None) -> list[dict]:
    """The runs prune would delete: all but the newest `keep`, and/or those older than the age."""
    now = time.time() if now is None else now
    doomed = set()
    if keep is not None:
        doomed |= {r["run_id"] for r in runs[: max(0, len(runs) - keep)]}
    if older_than_s is not None:
        doomed |= {r["run_id"] for r in runs if now - r["mtime"] > older_than_s}
    return [r for r in runs if r["run_id"] in doomed]


def parse_age(text: str) -> float:
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}
    t = text.strip().lower()
    if not t or t[-1] not in units:
        raise ValueError(f"age {text!r}: write a number and a unit s, m, h, d or w (e.g. 7d)")
    return float(t[:-1]) * units[t[-1]]
