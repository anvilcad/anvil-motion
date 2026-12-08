"""anvil-motion CLI: serve | run | bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__

SPEC_HELP = """\
A SPEC is a JSON file describing an assembly: its parts as placed, their mass properties and the
faces motion recognises seats from (a shaft in a bore is a hinge; joints come from geometry).
Get one from an engine project rather than writing it by hand:

  anvil-motion spec --project design/robot.anvil.json --out robot.spec.json
  anvil-motion seats robot.spec.json             # what moves and how, in plain words
  anvil-motion suggest robot.spec.json arm       # every way the part "arm" fits, with the pose
  anvil-motion run robot.spec.json --study swing # runs it and prints "recorded: RUN_DIR"
  anvil-motion render RUN_DIR --mp4 swing.mp4 --speed 0.25   # that run as a video

A complete example (examples/servo-arm.json is a worked one; units are SI: m, kg, kg*m^2):

  {"instances": [
     {"id": "block", "grounded": true, "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
      "mass": 0.05, "com": [0, 0, 0], "inertia": [[1e-5,0,0],[0,1e-5,0],[0,0,1e-5]],
      "collision": {"box": [0.04, 0.02, 0.04]},
      "faces": [{"ref": "bore", "type": "cylinder", "origin": [0,0,0], "axis": [0,1,0],
                 "radius": 0.0041, "axial_range": [-0.01, 0.01], "inner": true},
                {"ref": "front", "type": "plane", "origin": [0,0.01,0], "normal": [0,1,0], "u": [1,0,0],
                 "extent": [[-0.02,0.02],[-0.02,0.02]]},
                {"ref": "back", "type": "plane", "origin": [0,-0.01,0], "normal": [0,-1,0], "u": [1,0,0],
                 "extent": [[-0.02,0.02],[-0.02,0.02]]}]},
     {"id": "arm", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
      "mass": 0.01, "com": [0.05, 0, 0], "inertia": [[1e-6,0,0],[0,2e-5,0],[0,0,2e-5]],
      "collision": {"box": [0.1, 0.02, 0.01], "centre": [0.05, 0.021, 0]},
      "faces": [{"ref": "pin", "type": "cylinder", "origin": [0,0,0], "axis": [0,1,0],
                 "radius": 0.004, "axial_range": [-0.012, 0.011], "inner": false},
                {"ref": "shoulder", "type": "plane", "origin": [0,0.01,0], "normal": [0,-1,0], "u": [1,0,0],
                 "extent": [[-0.01,0.01],[-0.01,0.01]]},
                {"ref": "collar", "type": "plane", "origin": [0,-0.01,0], "normal": [0,1,0], "u": [1,0,0],
                 "extent": [[-0.01,0.01],[-0.01,0.01]]}]}],
   "surfaces": [],
   "studies": [{"id": "swing", "kind": "motion", "time": {"end": "1 s"},
                "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
                "equations": [{"id": "a", "kind": "algebraic", "expr": "th = -angle(arm~block)"}]},
               {"id": "lift", "kind": "motion", "time": {"end": "1.2 s"},
                "tables": [{"name": "path", "unit": "deg", "t": [0, 0.5, 0.7, 1.2], "v": [0, 0, 30, 30], "interp": "minjerk"}],
                "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
                "equations": [{"id": "a", "kind": "algebraic", "expr": "th = -angle(arm~block)"}],
                "apply": [{"prescribe": "-table(\\"path\\")", "on": "arm~block", "name": "tau_lift"}]},
               {"id": "scene", "kind": "motion", "time": {"end": "1.2 s"},
                "tables": [{"name": "path", "unit": "deg", "t": [0, 0.5, 0.7, 1.2], "v": [0, 0, 30, 30], "interp": "minjerk"}],
                "apply": [{"prescribe": "-table(\\"path\\")", "on": "arm~block"}],
                "context": [{"id": "table", "box": ["200 mm", "100 mm", "20 mm"], "pose": {"pos": [0, 0, "-70 mm"]}},
                            {"id": "hand", "box": ["30 mm", "30 mm", "30 mm"], "color": [0.9, 0.75, 0.6],
                             "keyframes": [{"t": 0, "pos": ["120 mm", 0, "60 mm"]},
                                           {"t": 1.2, "pos": ["120 mm", 0, "20 mm"]}]}]}]}

Seat ids are the two parts sorted, joined by "~": angle(arm~block) is the block relative to the arm,
so the arm's own angle is -angle(arm~block).

Prescribed motion (choreography): {"prescribe": EXPR, "on": SEAT, "name": DRIVE} makes the seat follow
EXPR (an angle or a length); "tables" give keyframes, read as table("name"). The drive it took is the
series DRIVE. With the example above saved as arm.json:

  anvil-motion run arm.json --study lift
    -> th follows the table to 30 deg; "drive tau_lift: final 0.00425 N*m": the arm's weight moment
       m g x cos(30 deg) = 0.01 kg * 9.80665 m/s^2 * 0.05 m * 0.866; peak 0.00774 N*m at t = 0.656 s:
       m g x cos(th) - I th'' on the minimum-jerk path, I = 4.5e-5 kg m^2 about the pivot
  anvil-motion render RUN_DIR --mp4 lift.mp4 --speed 0.5 --title "Arm lift" --time --show th,tau_lift

Table interpolation: "linear" (default), "step", "minjerk" (rest at every keyframe), "pchip" (no overshoot),
"cubic". A linear table's velocity jumps at its keyframes; a drive meets an impulse there, so the run warns
and also reports the drive's peak away from those times.

Context bodies are scenery in a study's "context": a box, an STL ("stl": FILE, "unit": "mm") or a mesh,
at a pose or moving through "keyframes"; they collide only with "collide": true. The render floor is
auto (the lowest point reached), none, or a height in m:

  anvil-motion run arm.json --study scene        -> recorded: RUN_DIR (the arm, the table, the hand)
  anvil-motion render RUN_DIR --mp4 scene.mp4 --floor none --speed 0.5

Faces: "plane" (origin, normal, u, extent) | "cylinder" (origin, axis, radius, axial_range, inner)
| "sphere" (centre, radius, inner). Optional per part: "collision" {vertices, triangles} for contact.
Writing studies: docs/AUTHORING.md in this repository.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="anvil-motion", description="Assembly multibody simulation for anvil.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SPEC_HELP)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="JSON-RPC server on ws://127.0.0.1:7881")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7881)
    s.add_argument("--spec", help="engine-free: an assembly spec JSON loaded by default")
    r = sub.add_parser("run", help="run a motion study on a spec, print checks and requirements")
    r.add_argument("spec")
    r.add_argument("--study", help="study id inside the spec, or a study JSON file")
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    r.add_argument("--out", help="record the run under this runs directory (default: next to the spec, "
                                 "<spec dir>/.anvil-motion/<spec name>/runs/<run_id>)")
    r.add_argument("--no-record", action="store_true", help="do not record the run")
    sub.add_parser("seats", help="list the seats of a spec").add_argument("spec")
    sg = sub.add_parser("suggest", help="every way a part fits in or on the others, best first, with the pose to commit")
    sg.add_argument("spec")
    sg.add_argument("instance")
    sg.add_argument("--onto", help="only fits onto this instance")
    sg.add_argument("--json", action="store_true")
    ex = sub.add_parser("spec", help="write the motion spec of an engine project (what the other commands read)")
    ex.add_argument("--engine", default="ws://127.0.0.1:7878", help="engine URL (default the running engine)")
    ex.add_argument("--project", help="an .anvil.json project for the engine to open (default: the one it has open)")
    ex.add_argument("--out", help="write here (default stdout)")
    st = sub.add_parser("status", help="is the running service busy? exit 0 idle, 3 busy, 1 not reachable")
    st.add_argument("--url", default="ws://127.0.0.1:7881")
    st.add_argument("--json", action="store_true")
    rn = sub.add_parser("runs", help="recorded runs: list them with their size, or prune old ones")
    rsub = rn.add_subparsers(dest="runs_cmd", required=True)
    rl = rsub.add_parser("list", help="every recorded run, oldest first, with size and date")
    rl.add_argument("target", nargs="?", default=".", help="a .anvil.json project, its directory, or a runs directory")
    rl.add_argument("--json", action="store_true")
    rp = rsub.add_parser("prune", help="delete old recorded runs (shows what it would delete, then asks)")
    rp.add_argument("target", nargs="?", default=".")
    rp.add_argument("--keep", type=int, help="keep the newest N runs of each project")
    rp.add_argument("--older-than", help="delete runs older than this, e.g. 7d, 12h, 30m")
    rp.add_argument("--dry-run", action="store_true", help="only show what would be deleted")
    rp.add_argument("--yes", action="store_true", help="do not ask (needed without a terminal)")
    wr = sub.add_parser("wearer", help="the wearer's body: export its leg skin for a suit designer; a chest impact")
    wsub = wr.add_subparsers(dest="wearer_cmd", required=True)
    we = wsub.add_parser("export", help="separate watertight STLs (thigh, shank, foot/shoe) in the knee frame, plus "
                                        "joints.json with the knee coupling and the ankle and subtalar axes")
    we.add_argument("--profile", default="ansur2-male-p50", help="a preset id (p5/p50/p95) or a profile JSON file")
    we.add_argument("--side", default="right", choices=("right", "left"))
    we.add_argument("--frame", default="knee", choices=("knee",), help="origin on the knee centre, x forward, y lateral, z up")
    we.add_argument("--segments", default="thigh,shank,foot")
    we.add_argument("--units", default="mm", choices=("mm", "m"))
    we.add_argument("--out", required=True)
    wsub.add_parser("foundation", help="the skin as an elastic foundation per body patch, as JSON (the same "
                                       "contact_foundation that wearer export writes into joints.json)")
    wi = wsub.add_parser("impact", help="a blunt impact on the chest (Lobdell's lumped thorax): peak force, the "
                                        "deflection at it (a plate FEA's load case), VC")
    wi.add_argument("--impactor-mass", type=float, required=True, help="kg")
    wi.add_argument("--speed", type=float, required=True, help="m/s")
    wi.add_argument("--plate-mass", type=float, default=0.0, help="kg of plate between the impactor and the skin")
    wi.add_argument("--contact-k", type=float, help="N/m impactor-to-plate contact (a pad); default: rigid, the impactor and the plate move as "
                         "one mass from first touch (the stiffest case for the chest)")
    wi.add_argument("--k12-scale", type=float, default=1.0,
                    help="scale on the skin-and-flesh spring (contact area / the 15 cm impactor's, Thunnissen 1994)")
    wi.add_argument("--profile", default="ansur2-male-p50", help="for the chest depth in VC")
    wi.add_argument("--json", action="store_true", help="the summary and the series as JSON")
    rd = sub.add_parser("render", help="a recorded run as a video (mp4) and/or PNG frames")
    rd.add_argument("run", help="the run's directory (<project dir>/.anvil-motion/<project>/runs/<run_id>)")
    rd.add_argument("--mp4", help="write this video file")
    rd.add_argument("--out", help="write PNG frames into this directory")
    rd.add_argument("--fps", type=float, default=30.0)
    rd.add_argument("--size", default="1280x720")
    rd.add_argument("--camera", help='iso (default) | front | side | top | "az=135,el=-25,dist=0.4" (deg, deg, m)')
    rd.add_argument("--speed", type=float, default=1.0, help="0.1 = ten times slower than real time")
    rd.add_argument("--gl", choices=("auto", "gpu", "cpu"), default="auto",
                    help="auto: the GPU unless a game is running (then software rendering)")
    rd.add_argument("--floor", default="auto",
                    help="auto (the lowest point any part reaches, over every frame) | none | a height in m")
    rd.add_argument("--title", help="a caption at the top of every frame")
    rd.add_argument("--time", action="store_true", help="show the simulated time")
    rd.add_argument("--show", help="show these series' values, e.g. tau_lift,th")
    rd.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "wearer" and a.wearer_cmd == "foundation":
        from .wearer.export import _foundation
        print(json.dumps(_foundation(), indent=1))
        return 0
    if a.cmd == "wearer" and a.wearer_cmd == "impact":
        from .wearer import load as wload
        from .wearer.thorax import impact
        prof = wload(f"ansur2-male-{a.profile}" if a.profile in ("p5", "p50", "p95") else a.profile)
        r = impact(a.impactor_mass, a.speed, a.plate_mass, a.contact_k, a.k12_scale,
                   chest_depth=prof.mm["chestdepth"] / 1000.0)
        summ = {k: v for k, v in r.items() if not hasattr(v, "shape")}
        summ["chest_depth_m"] = prof.mm["chestdepth"] / 1000.0
        inside = any(abs(a.impactor_mass - c["impactor_kg"]) < 2 and abs(a.speed - c["speed_m_s"]) < 0.5
                     for c in r["valid_for"])
        summ["within_tuning"] = inside
        summ["contact"] = "rigid" if (a.contact_k is None or a.plate_mass <= 0) else {"pad_N_per_m": a.contact_k}
        if a.json:
            print(json.dumps({**summ, "series": {k: r[k][::5].round(6).tolist() for k in
                                                  ("t", "force", "deflection", "rate", "vc")}}))
            return 0
        rigid = a.contact_k is None or a.plate_mass <= 0
        print(f"impactor {a.impactor_mass:g} kg at {a.speed:g} m/s; "
              + (f"plate {a.plate_mass:g} kg, " if a.plate_mass > 0 else "no plate, ")
              + ("impactor-to-plate contact rigid (the default: they move as one mass)" if rigid and a.plate_mass > 0
                 else f"impactor-to-plate pad {a.contact_k:g} N/m" if not rigid else "impactor on the skin")
              + (f"; skin spring x{a.k12_scale:g}" if a.k12_scale != 1 else ""))
        print(f"peak force {r['peak_force_N']:.0f} N at {r['deflection_at_peak_m'] * 1e3:.1f} mm chest deflection; "
              f"max deflection {r['max_deflection_m'] * 1e3:.1f} mm; VC max {r['vc_max_m_s']:.2f} m/s "
              f"(chest depth {summ['chest_depth_m'] * 1e3:.0f} mm); contact {r['duration_s'] * 1e3:.0f} ms")
        print(f"plate FEA load cases: (1) {r['peak_force_N']:.0f} N on the impact patch, the chest supporting it at "
              f"{r['deflection_at_peak_m'] * 1e3:.1f} mm; (2) {r['force_at_max_deflection_N']:.0f} N at the deepest "
              f"{r['max_deflection_m'] * 1e3:.1f} mm")
        if not inside:
            print("note: outside the two conditions the model was tuned to (19.5 kg at 4.92 m/s, 23.1 kg at "
                  "7.15 m/s): an extrapolation")
        for n in r["notes"]:
            print("note:", n)
        print("source:", r["source"])
        return 0
    if a.cmd == "wearer":
        from .wearer.export import export
        prof = a.profile
        if prof.endswith(".json"):
            prof = json.loads(Path(prof).read_text())
        if prof in ("p5", "p50", "p95"):
            prof = f"ansur2-male-{prof}"
        info = export(prof, a.side, [x.strip() for x in a.segments.split(",") if x.strip()], a.out, a.units)
        for k, v in info["files"].items():
            print(f"{a.out}/{v['stl']}: {k}, watertight {v['watertight']}")
        print(f"{a.out}/joints.json: knee centre at the origin; the knee translates "
              f"{info['knee']['translation_at_deg']['120']} {a.units} (x, z) at 120 deg (gait2392 coupling)")
        return 0
    if a.cmd == "render":
        from .render import main_cli
        return main_cli(a)
    if a.cmd == "runs":
        return _runs(a)
    if a.cmd == "serve":
        from .server import run as serve
        try:
            asyncio.run(serve(a.host, a.port, a.spec))
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "status":
        return _status(a.url, a.json)
    if a.cmd == "spec":
        from .engine import EngineError, fetch_spec
        try:
            spec, _ = asyncio.run(fetch_spec(a.engine, str(Path(a.project).resolve()) if a.project else None))
        except EngineError as e:
            print(f"spec: {e}", file=sys.stderr)
            return 1
        text = json.dumps(spec)
        if a.out:
            Path(a.out).write_text(text)
            print(f"wrote {a.out}: {len(spec.get('instances', []))} parts, {len(spec.get('studies', []))} motion studies",
                  file=sys.stderr)
        else:
            print(text)
        return 0
    from .assembly import load
    spec = json.loads(Path(a.spec).read_text())
    if a.cmd == "run" and a.study:
        from .context import ContextError, with_context
        _p = Path(a.study)
        _st = json.loads(_p.read_text()) if _p.exists() else next((s for s in spec.get("studies", []) if s["id"] == a.study), None)
        try:
            spec = with_context(spec, _st, Path(a.spec).resolve().parent)
        except ContextError as e:
            print(f"context: {e}", file=sys.stderr)
            return 2
    if a.cmd == "run":
        # concave parts collide as their convex pieces; with their hull a part seated in a cut-out
        # starts inside it (exo-trial M26). Wait for the decompositions, as the service does.
        from .collision import Decomposer, prepare, typical_seconds
        _, pend = prepare(spec, Decomposer())
        if pend:
            names = ", ".join(i for i, _k, _f in pend)
            print(f"decomposing {names} for contact (typical {typical_seconds():.0f} s each, cached after) ...",
                  file=sys.stderr, flush=True)
            for _i, _k, f_ in pend:
                f_.result()
            prepare(spec, None)
    asm = load(spec)
    if a.cmd == "suggest":
        from .seats import suggest
        from .spatial import Pose
        insts = {i["id"]: i for i in spec.get("instances", [])}
        if a.instance not in insts:
            print(f"no instance {a.instance!r}; instances: {', '.join(insts) or 'none'}", file=sys.stderr)
            return 2
        faces = {k: v.get("faces") or [] for k, v in insts.items()}
        poses = {k: Pose.from_dict(v.get("pose")) for k, v in insts.items() if k != a.instance}
        coms = {k: Pose.from_dict(v.get("pose")).apply(v.get("com", [0, 0, 0])) for k, v in insts.items()}
        sug = suggest(a.instance, faces, poses, Pose.from_dict(insts[a.instance].get("pose")), a.onto, coms)
        if a.json:
            print(json.dumps(sug, default=float))
        elif not sug:
            print(f"nothing {a.instance} has fits anything: a seat needs a shaft in a bore (radial play 0-0.5 mm) "
                  "or a ball in a socket; check the two radii")
        else:
            for k, s_ in enumerate(sug):
                p = s_["pose"]
                print(f"{k + 1}. {s_['description']}\n   pose {json.dumps(p)}")
            print(f"commit one in the engine project with: anvil motion suggest {a.instance}"
                  f"{' --onto ' + a.onto if a.onto else ''} --apply N (N counts from 0)")
        return 0 if sug else 3
    if a.cmd == "seats":
        for st in asm.seats:
            print(f"{st['id']:24s} {st['kind']:12s} clearance {st['clearance'] * 1e3:.3f} mm  {'; '.join(st['notes'])}")
        for w in asm.warnings:
            print("warning:", w, file=sys.stderr)
        return 0
    from .run import Run, RunOptions
    from .study import compile_study
    study = None
    if a.study:
        p = Path(a.study)
        study = json.loads(p.read_text()) if p.exists() else next(s for s in spec.get("studies", []) if s["id"] == a.study)
    from anvil_lang.expr import StudyError
    try:
        c = compile_study(study, asm.seat_map, asm.instance_ids) if study else None
    except StudyError as e:
        print(f"study error ({e.kind}{', ' + e.where if e.where else ''}): {e}", file=sys.stderr)
        return 2
    last = [0.0]

    async def progress(method, params):  # a wait is never silent: percent, rate and ETA on stderr
        import time as _t
        if method == "motion.frame" and _t.monotonic() - last[0] > 1.0:
            last[0] = _t.monotonic()
            print(f"\r  {100 * params['progress']:5.1f} %  t = {params['t_sim']:.3f} s  ETA {params['eta_s']:.0f} s ",
                  end="", file=sys.stderr, flush=True)
    import time as _t
    import uuid as _uuid
    run_id = f"r{_t.strftime('%Y%m%d-%H%M%S')}-{_uuid.uuid4().hex[:4]}"
    res = asyncio.run(Run(run_id, asm.built, c, asm.seats, spec.get("surfaces", []),
                          RunOptions(realtime=False, frame_hz=2.0), progress, faces=asm.faces).execute())
    print("\r" + " " * 60 + "\r", end="", file=sys.stderr)
    rec_dir = None
    if not a.no_record and "_poses" in res:
        from .records import write_run, write_shapes
        sp = Path(a.spec).resolve()
        name = sp.name[: -len(".json")] if sp.name.endswith(".json") else sp.stem
        runs = Path(a.out) if a.out else sp.parent / ".anvil-motion" / name / "runs"
        rec_dir = runs / run_id
        write_run(rec_dir, res)
        write_shapes(rec_dir, spec.get("instances", []))
        res["recorded"] = str(rec_dir)
    if a.json:
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, default=float))
    else:
        print(f"status {res['status']}  {res['duration_s']:.3f} s simulated in {res['wall_s']:.2f} s")
        for ch in res["checks"] + res["requirements"]:
            print(f"  {ch['status']:5s} {ch['name']}: {ch['detail']}")
        for n in res["notes"]:
            print("  note:", n)
        for dr in res.get("drives", []):
            line = (f"  drive {dr['name']}: final {dr['final']:.3g} {dr['unit']}, peak {dr['peak']:.3g} {dr['unit']} "
                    f"at t = {dr['peak_t']:.3f} s")
            if dr.get("jumps"):
                line += (f"; away from its table's jumps: peak {dr['peak_away_from_jumps']:.3g} {dr['unit']} "
                         f"at t = {dr['peak_away_t']:.3f} s")
            print(line)
        if rec_dir:
            print(f"recorded: {rec_dir}")
            print(f"  video: anvil-motion render {rec_dir} --mp4 run.mp4 --speed 0.25")
    failed_req = any(r["status"] != "pass" for r in res["requirements"])
    return 0 if res["status"] == "ok" and not failed_req else 1


def _status(url: str, as_json: bool) -> int:
    async def ask():
        from websockets.asyncio.client import connect
        async with connect(url) as ws:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "motion.status", "params": {}}))
            return json.loads(await ws.recv())["result"]
    try:
        st = asyncio.run(ask())
    except OSError as e:
        print(f"anvil-motion is not reachable at {url}: {e}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(st))
    else:
        print(f"anvil-motion {st['version']}: {'BUSY' if st['busy'] else 'idle'}; {st['clients']} client(s)"
              + ("; draining" if st["draining"] else ""))
        for r in st["active_runs"]:
            print(f"  run {r['run_id']} ({r['study']}): {r['state']}, t {r['t_sim']:.3f}/{r['t_end'] or 0:.3f} s, "
                  f"{'interactive' if r['interactive'] else 'realtime' if r['realtime'] else 'batch'}, "
                  f"{'client attached' if r['client_connected'] else 'no client attached'}")
        for w in st["sweeps"]:
            print(f"  sweep {w['sweep_id']}: {w['done']}/{w['of']} points")
    return 3 if st["busy"] else 0




def _runs(a) -> int:
    """Exit codes: 0 done (or nothing to do), 1 refused or declined, 2 usage."""
    import shutil
    import time as _t

    from .records import human, list_runs, parse_age, prune_plan, runs_dirs
    dirs = [d for d in runs_dirs(Path(a.target)) if d.is_dir()]
    if not dirs:
        print(f"no recorded runs under {a.target}", file=sys.stderr)
        return 0
    if a.runs_cmd == "list":
        rows = []
        for d in dirs:
            runs = list_runs(d)
            rows += [{**r, "dir": str(d)} for r in runs]
            if not a.json:
                total = sum(r["bytes"] for r in runs)
                print(f"{d}: {len(runs)} runs, {human(total)}")
                for r in runs:
                    print(f"  {r['run_id']:28s} {_t.strftime('%Y-%m-%d %H:%M', _t.localtime(r['mtime']))}  "
                          f"{human(r['bytes']):>9s}  {r['status'] or '?':14s} {r['study'] or ''}")
        if a.json:
            print(json.dumps(rows))
        return 0
    if a.keep is None and a.older_than is None:
        print("prune: say what to remove: --keep N and/or --older-than AGE", file=sys.stderr)
        return 2
    try:
        age = parse_age(a.older_than) if a.older_than else None
    except ValueError as e:
        print(f"prune: {e}", file=sys.stderr)
        return 2
    plan = []
    for d in dirs:
        plan += prune_plan(list_runs(d), a.keep, age)
    if not plan:
        print("nothing to delete")
        return 0
    total = sum(r["bytes"] for r in plan)
    print(f"would delete {len(plan)} recorded runs, {human(total)}:")
    for r in plan:
        print(f"  {r['path']}  {human(r['bytes'])}  {_t.strftime('%Y-%m-%d %H:%M', _t.localtime(r['mtime']))}")
    if a.dry_run:
        return 0
    if not a.yes:
        if not sys.stdin.isatty():
            print("not deleting: no terminal to confirm on; run again with --yes", file=sys.stderr)
            return 1
        if input(f"delete these {len(plan)} runs? [y/N] ").strip().lower() not in ("y", "yes"):
            print("nothing deleted")
            return 1
    for r in plan:
        shutil.rmtree(r["path"])
    print(f"deleted {len(plan)} runs, freed {human(total)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
