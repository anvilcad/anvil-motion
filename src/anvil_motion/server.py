"""motiond: the JSON-RPC 2.0 server (WebSocket, ws://127.0.0.1:7881). CONTRACT section 51.5.

The conventions of anvil's engine and circuitsd: errors carry data.kind; state is
per connection (each client calls assembly.load after motion.hello and on reconnect);
connections loading the same assembly share the cached model.

The assembly comes from the engine (assembly.load {engine}) or, engine-free, from a
spec (assembly.load {spec} / {spec_file}, or `serve --spec FILE`).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import mujoco
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from . import __version__
from .assembly import Assembly, load, spec_hash
from .drag import Dragger
from .engine import EngineError, fetch_spec
from .model import AssemblyError
from .run import Run, RunError, RunOptions, write_run
from .seats import snap
from .spatial import Pose
from .study import compile_study
from .surfaces import surfaces_list

PORT = 7881


class RpcError(Exception):
    def __init__(self, kind: str, message: str, data: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.data = data or {}


class Session:
    def __init__(self, ws: ServerConnection | None):
        self.ws = ws
        self.client = "ui"
        self.asm: Assembly | None = None
        self.dragger: Dragger | None = None
        self.runs_dir: Path | None = None
        self.engine: str | None = None
        self.studies: dict[str, dict] = {}
        self.project: str | None = None
        self.wearer: dict | None = None  # {"profile": id | {...}, "root"?}: added to every assembly loaded


class Service:
    def __init__(self, default_spec: dict | None = None, runs_root: Path | None = None):
        self.default_spec = default_spec
        self.runs_root = runs_root
        self.cache: dict[str, Assembly] = {}
        from .collision import Decomposer
        self.decomposer = Decomposer()
        self.sessions: dict[ServerConnection, Session] = {}
        self.default = Session(None)
        self._cur: contextvars.ContextVar[Session] = contextvars.ContextVar("session", default=self.default)
        self.runs: dict[str, dict] = {}  # run_id -> {run, task, session, result}
        self.sweeps: dict[str, Any] = {}
        self.draining = False
        self._spare = None  # a warm child process (child.py) waiting for its job
        self.starting = 0  # run.start / sweep.start calls not yet registered (waiting for collision shapes)
        self.methods = {
            "motion.hello": self.hello,
            "motion.status": self.status,
            "assembly.load": self.assembly_load,
            "seats.list": self.seats_list,
            "surfaces.list": self.surfaces_list,
            "place.preview": self.place_preview,
            "seat.suggest": self.seat_suggest,
            "seat.clearance": self.seat_clearance,
            "run.render": self.run_render,
            "drag": self.drag,
            "wearer.profiles": self.wearer_profiles,
            "wearer.get": self.wearer_get,
            "wearer.set": self.wearer_set,
            "wearer.clips": self.wearer_clips,
            "wearer.suits": self.wearer_suits,
            "motion.study_validate": self.study_validate,
            "run.start": self.run_start,
            "run.pause": self.run_pause,
            "run.resume": self.run_resume,
            "run.stop": self.run_stop,
            "run.seek": self.run_seek,
            "run.heatmap": self.run_heatmap,
            "run.play": self.run_play,
            "run.input": self.run_input,
            "run.step": self.run_step,
            "run.result": self.run_result,
            "run.list": self.run_list,
            "run.delete": self.run_delete,
            "sweep.start": self.sweep_start,
            "sweep.stop": self.sweep_stop,
            "sweep.result": self.sweep_result,
            "sweep.rerun_point": self.sweep_rerun_point,
        }

    @property
    def s(self) -> Session:
        return self._cur.get()

    async def send(self, sess: Session, method: str, params: dict) -> None:
        if sess.ws is None:
            return
        try:
            await sess.ws.send(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}))
        except ConnectionClosed:
            pass

    # ------------------------------------------------------------ assembly
    async def hello(self, client: str = "ui") -> dict:
        """What this motiond implements, so a client (Ask, `anvil help`) can tell "documented" from "shipped"
        (manager-18's contract-status rule): the CONTRACT.md revision it implements for its sections, and
        the features it ships, including those ahead of the contract (FEATURES)."""
        self.s.client = client
        from anvil_lang import __version__ as lang_v  # type: ignore[attr-defined]
        return {"version": __version__, "mujoco": mujoco.__version__, "anvil_lang": lang_v,
                "contract": CONTRACT_REV, "features": sorted(FEATURES), "commit": _commit()}

    async def status(self) -> dict:
        """Is motiond busy? Active runs (live or computing ahead, with or without a client attached)
        and sweeps. Check it before restarting the service (F11: restarts killed runs that had no
        client connected)."""
        runs = []
        for rid, e in self.runs.items():
            if e["result"] is not None:
                continue
            r = e["run"]
            runs.append({"run_id": rid, "study": e.get("study"), "state": r.state, "interactive": r.opts.interactive,
                         "realtime": r.opts.realtime, "t_sim": getattr(r, "t_sim", 0.0), "t_end": getattr(r, "t_end_run", None),
                         "client_connected": e["session"].ws is not None and e["session"] in self.sessions.values()})
        sweeps = [{"sweep_id": sid, "done": e["sweep"].done, "of": e["sweep"].total}
                  for sid, e in self.sweeps.items() if e["result"] is None]
        # A start waiting for collision shapes (up to 180 s) is not a run yet, but restarting then would
        # lose it: `ownbox update anvil` reads this to decide whether motiond may restart.
        return {"version": __version__, "busy": bool(runs or sweeps or self.starting), "active_runs": runs,
                "sweeps": sweeps, "starting": self.starting, "clients": len(self.sessions), "draining": self.draining}

    async def drain(self, timeout: float = 60.0) -> None:
        """SIGTERM: refuse new work; let batch runs finish within `timeout`; stop live ones at once
        (they cannot be hurried); record whatever is still running as interrupted, never lose it."""
        self.draining = True
        for e in self.runs.values():
            if e["result"] is None and (e["run"].opts.realtime or e["run"].opts.interactive):
                await e["run"].stop("interrupted by a service restart")
        for e in self.sweeps.values():
            if e["result"] is None:
                e["sweep"].stopped = True
        t0 = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - t0 < timeout:
            if not any(e["result"] is None for e in self.runs.values()) and \
                    not any(e["result"] is None for e in self.sweeps.values()):
                break
            await asyncio.sleep(0.2)
        for e in self.runs.values():
            if e["result"] is None:
                await e["run"].stop("interrupted by a service restart")
        pending = [e["task"] for e in list(self.runs.values()) + list(self.sweeps.values())
                   if e.get("task") is not None and not e["task"].done()]
        if pending:
            done_, left = await asyncio.wait(pending, timeout=10)
            if left:
                print(f"anvil-motion: {len(left)} run tasks did not finish in 10 s", flush=True)

    async def assembly_load(self, spec: dict | None = None, spec_file: str | None = None, engine: str | None = None,
                            project: str | None = None, runs_dir: str | None = None) -> dict:
        sess = self.s
        proj_path = None
        if spec_file:
            spec = json.loads(Path(spec_file).read_text())
            if runs_dir is None:
                runs_dir = str(Path(spec_file).parent / ".anvil-motion" / Path(spec_file).stem / "runs")
        if spec is None and engine is None and project is None:
            spec = self.default_spec
        if spec is None:
            try:
                spec, proj_path = await fetch_spec(engine or "ws://127.0.0.1:7878", project)
            except EngineError as e:
                raise RpcError(e.kind, str(e)) from e
            sess.engine = engine or "ws://127.0.0.1:7878"
            sess.project = project
            if proj_path and runs_dir is None:
                pp = Path(proj_path)
                runs_dir = str(pp.parent / ".anvil-motion" / pp.name.split(".")[0] / "runs")
        if spec is None:
            raise RpcError("validation", "no assembly: pass spec, spec_file or engine")
        if sess.wearer:
            # the session's wearer.set overrides the project's wearer block (presets, trying a suit before saving it)
            w = dict(sess.wearer)
            if isinstance(w.get("suit"), str) and w["suit"] in (spec.get("wearer_suits") or {}):
                w["suit"] = spec["wearer_suits"][w["suit"]]
            spec = {**spec, "wearer": {**(spec.get("wearer") or {}), **w}}
        sess.raw_spec = spec
        # where relative paths in a study (a context body's STL) are read from
        sess.base_dir = (Path(spec_file).resolve().parent if spec_file else
                         Path(proj_path).resolve().parent if proj_path else getattr(sess, "base_dir", None))
        if self._spare is None:  # a warm run process before the first Play (cold: ~0.6 s)
            self._spare = self._spawn_child()
        spec, col_warnings = await self._collision(sess, spec)
        key = spec_hash(spec)
        asm = self.cache.get(key)
        if asm is None:
            try:
                asm = await asyncio.to_thread(load, spec)
            except AssemblyError as e:
                raise RpcError(e.kind, str(e), {"where": e.where}) from e
            self.cache = {key: asm, **{k: v for k, v in list(self.cache.items())[-7:]}}
        sess.asm = asm
        sess.dragger = Dragger(asm.built)
        sess.studies = {s["id"]: s for s in spec.get("studies", [])}
        sess.runs_dir = Path(runs_dir) if runs_dir else (self.runs_root / key if self.runs_root else None)
        return {"revision": asm.revision, "seats": asm.seats, "warnings": asm.warnings + col_warnings}

    async def _collision(self, sess: Session, spec: dict, notify: bool = True) -> tuple[dict, list[str]]:
        """Best collision shapes available now; concave parts decompose in the background and the
        session hears assembly.collision_ready when their pieces are cached."""
        import copy
        from .collision import prepare
        spec = copy.deepcopy(spec)
        warnings, started = await asyncio.to_thread(prepare, spec, self.decomposer)
        loop = asyncio.get_running_loop()
        for inst, key, fut in (started if notify else []):
            def done(f, inst=inst):
                ok = f.exception() is None
                loop.call_soon_threadsafe(asyncio.ensure_future, self.send(sess, "assembly.collision_ready", {
                    "instances": [inst], "ok": ok, "detail": "decomposed; the next run uses the pieces" if ok
                    else f"decomposition failed: {f.exception()}; it keeps colliding as its hull"}))
            fut.add_done_callback(done)
        return spec, warnings

    async def _reload_collision(self, sess: Session) -> None:
        """Rebuild with the best collision shapes now cached (a decomposition may have landed since
        the assembly was loaded; without this an engine session kept the hull until the next edit)."""
        if getattr(sess, "raw_spec", None) is None or sess.asm is None:
            return
        spec, _ = await self._collision(sess, sess.raw_spec, notify=False)
        key = spec_hash(spec)
        if key != spec_hash(sess.asm.spec):
            asm = self.cache.get(key) or await asyncio.to_thread(load, spec)
            self.cache = {key: asm, **{k: v for k, v in list(self.cache.items())[-7:]}}
            sess.asm, sess.dragger = asm, Dragger(asm.built)

    async def _await_collision(self, sess: Session, timeout: float = 180.0) -> list[str]:
        """exo-trial M26: a run started while a concave part was still decomposing collided with its
        convex hull, which fills the part's cut-outs. A hinge seated in hip_plate's cut-out started
        4 mm inside that hull, and the contact drove it against the applied torque. Runs now wait
        for the pieces (announced with motion.progress) and say so if they could not."""
        import copy
        import time as _time
        from .collision import prepare, typical_seconds
        if getattr(sess, "raw_spec", None) is None or self.decomposer is None:
            return []
        spec = copy.deepcopy(sess.raw_spec)
        _, pending = await asyncio.to_thread(prepare, spec, self.decomposer)
        notes: list[str] = []
        if pending:
            insts = [i for i, _k, _f in pending]
            t0 = _time.perf_counter()
            await self.send(sess, "motion.progress", {
                "op": "collision", "phase": "start", "instances": insts, "typical_s": round(typical_seconds(), 1),
                "message": f"decomposing {', '.join(insts)} into convex pieces for contact before the run starts"})
            done, left = await asyncio.wait([asyncio.wrap_future(f) for _i, _k, f in pending], timeout=timeout)
            el = _time.perf_counter() - t0
            await self.send(sess, "motion.progress", {"op": "collision", "phase": "done", "instances": insts,
                                                      "elapsed_s": round(el, 2)})
            failed = [i for (i, _k, f) in pending if f.done() and f.exception() is not None]
            late = [i for (i, _k, f) in pending if not f.done()]
            notes.append(f"waited {el:.1f} s for the collision shapes of {', '.join(insts)}")
            for i in failed + late:
                notes.append(f"{i} collides as its convex hull ({'its decomposition failed' if i in failed else f'decomposition not done after {timeout:.0f} s'}): "
                             "parts sitting in its cut-outs start inside that hull; contacts near them are wrong")
        await self._reload_collision(sess)
        return notes

    async def refresh(self, revision: int | None = None, always: bool = False) -> None:
        """Engine sessions follow the project: the user moves parts in the engine (one history
        entry each), so motion re-reads the assembly before a run, and whenever a call names a
        newer revision than the one loaded. Without this a run used the assembly as it was at
        load time: a pin snapped into its bore afterwards ran unseated and fell (anvil-19)."""
        sess = self.s
        if sess.asm is None:
            return
        if not sess.engine:
            # spec sessions: only collision shapes can have changed (a decomposition landed)
            if always and getattr(sess, "raw_spec", None) is not None:
                spec, _ = await self._collision(sess, sess.raw_spec)
                if spec_hash(spec) != spec_hash(sess.asm.spec):
                    asm = await asyncio.to_thread(load, spec)
                    sess.asm, sess.dragger = asm, Dragger(asm.built)
            return
        if not always and (revision is None or revision <= sess.asm.revision):
            return
        if always and revision is None:
            # ask the engine which revision it holds (one small call) and reload only if it moved
            current = await self._engine_revision(sess.engine)
            if current is not None and current == sess.asm.revision:
                return
        await self.assembly_load(engine=sess.engine, project=None, runs_dir=str(sess.runs_dir) if sess.runs_dir else None)

    async def _engine_revision(self, url: str) -> int | None:
        from websockets.asyncio.client import connect
        try:
            async with connect(url, max_size=64 * 2 ** 20) as ws:
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "assembly.get", "params": {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == 1:
                        got = msg.get("result") or {}
                        return int((got.get("assembly", got) or {}).get("revision", 0))
        except (OSError, ValueError, TypeError):
            return None

    def need(self) -> Assembly:
        if self.s.asm is None:
            raise RpcError("validation", "no assembly loaded: call assembly.load first")
        return self.s.asm

    def _stale(self, revision: int | None) -> bool:
        return revision is not None and revision < self.need().revision

    async def seats_list(self, revision: int | None = None) -> list:
        """The seats of the assembly as the engine holds it NOW (anvil-ba: right after a set_pose the
        loaded copy was stale); revision, if given, works as for place.preview."""
        self.need()
        await self.refresh(revision, always=revision is None)
        return self.need().seats

    async def surfaces_list(self) -> list:
        return surfaces_list()

    async def place_preview(self, instance: str, pose: dict, revision: int | None = None) -> dict:
        t0 = time.perf_counter()
        await self.refresh(revision)
        asm = self.need()
        insts = {i["id"]: i for i in asm.spec["instances"]}
        if instance not in insts:
            raise RpcError("validation", f"no instance {instance!r}")
        faces = {k: v.get("faces") or [] for k, v in insts.items()}
        poses = {k: Pose.from_dict(v.get("pose")) for k, v in insts.items() if k != instance}
        r = snap(instance, Pose.from_dict(pose), faces, poses)
        out: dict[str, Any] = {"snapped_pose": None, "seated_on": [], "freedoms": [], "revision": asm.revision,
                               "stale": self._stale(revision)}
        if r is not None:
            new, on = r
            from .seats import recognise
            all_poses = {**poses, instance: new}
            grounded = [k for k, v in insts.items() if v.get("grounded")] or [next(iter(insts))]
            coms = {k: all_poses[k].apply(insts[k].get("com", [0, 0, 0])) for k in all_poses}
            seats, _ = await asyncio.to_thread(recognise, all_poses, faces, grounded, coms)
            mine = [s for s in seats if instance in (s.a, s.b)]
            out.update(snapped_pose=new.to_dict(), seated_on=on,
                       freedoms=[f for s in mine for f in s.freedoms()],
                       seats=[s.to_dict() for s in mine])
        out["ms"] = 1e3 * (time.perf_counter() - t0)
        return out

    async def run_render(self, run_id: str, mp4: str | None = None, frames_dir: str | None = None, fps: float = 30.0,
                         size: str = "1280x720", camera: str | None = None, speed: float = 1.0, gl: str = "auto",
                         out: str | None = None, floor: str | float = "auto", title: str | None = None,
                         time: bool = False, show: list | str | None = None) -> dict:
        """A recorded run as a video (trial2: videos were their top deliverable). Renders in its own process
        (memory capped at ANVIL_MOTION_RENDER_MB, default 1024) with motion.progress {op: "render"}. The mp4
        goes to <run dir>/video.mp4 unless `mp4` names a path."""
        import sys as _sys
        from .child import rss_mb
        if out:  # the anvil CLI's form (`anvil motion render RUN --mp4 FILE` sends out): a video file, else frames
            if Path(out).suffix.lower() in (".mp4", ".mkv", ".mov", ".webm"):
                mp4 = mp4 or out
            else:
                frames_dir = frames_dir or out
        d = None
        e = self.runs.get(run_id)
        for base in ([e.get("runs_dir")] if e else []) + [self.s.runs_dir]:
            if base and (Path(base) / run_id / "poses.bin").exists():
                d = Path(base) / run_id
                break
        if d is None:
            raise RpcError("validation", f"no recorded run {run_id!r} in this session (still computing, or not recorded)")
        out = Path(mp4) if mp4 else (d / "video.mp4" if not frames_dir else None)
        args = [_sys.executable, "-m", "anvil_motion.cli", "render", str(d), "--fps", str(fps), "--size", size,
                "--speed", str(speed), "--gl", gl, "--floor", str(floor), "--json"]
        args += (["--mp4", str(out)] if out else []) + (["--out", frames_dir] if frames_dir else []) + \
                (["--camera", camera] if camera else []) + (["--title", title] if title else []) + \
                (["--time"] if time else []) + (["--show", show if isinstance(show, str) else ",".join(show)] if show else [])
        budget = float(os.environ.get("ANVIL_MOTION_RENDER_MB", "1024"))
        sess = self.s
        proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        await self.send(sess, "motion.progress", {"op": "render", "phase": "start", "run_id": run_id})
        killed = False

        async def watch():
            nonlocal killed
            while proc.returncode is None:
                await asyncio.sleep(0.5)
                mb = rss_mb(proc.pid)
                if mb is not None and mb > budget:
                    killed = True
                    proc.kill()
                    return

        async def relay():
            buf = b""
            while True:
                chunk = await proc.stderr.read(256)
                if not chunk:
                    return buf.decode(errors="replace")
                buf = (buf + chunk)[-4096:]
                m = re.findall(rb"frame (\d+)/(\d+)", chunk)
                if m:
                    i, n = (int(x) for x in m[-1])
                    await self.send(sess, "motion.progress", {"op": "render", "phase": "progress", "run_id": run_id,
                                                              "frame": i, "of": n})
        w = asyncio.create_task(watch())
        err, (stdout, _) = await asyncio.gather(relay(), asyncio.gather(proc.stdout.read(), proc.wait()))
        w.cancel()
        await self.send(sess, "motion.progress", {"op": "render", "phase": "done", "run_id": run_id})
        if killed:
            raise RpcError("runtime", f"rendering run {run_id} exceeded its memory budget ({budget / 1024:.1f} GB) and "
                                      "was stopped; try a smaller --size")
        if proc.returncode != 0:
            msg = [ln for ln in err.replace("\r", "\n").splitlines() if ln.startswith("render:")]
            raise RpcError("runtime", (msg[-1] if msg else err.strip()[-500:]) or f"render exited {proc.returncode}")
        return json.loads(stdout.decode().strip().splitlines()[-1])

    async def seat_clearance(self, seat: str, to: Any = None, steps: int = 121, revision: int | None = None,
                             **kw) -> dict:
        """exo-trial M18: the smallest clearance between the parts a seat moves and everything else, swept
        over [from, to] (SI numbers, or text with units: "120 deg"; default: the seat's limits)."""
        from .clearance import swept_clearance
        frm = kw.pop("from", None)
        if kw:
            raise RpcError("validation", f"seat.clearance: unknown parameters {sorted(kw)}")
        t0 = time.perf_counter()
        await self.refresh(revision)
        notes = await self._await_collision(self.s)
        asm = self.need()
        st = asm.seat_map.get(seat)
        if st is None:
            raise RpcError("validation", f"no seat {seat!r}; seats: {', '.join(s['id'] for s in asm.seats) or 'none'}")

        def si(v, what):
            if v is None:
                lim = st.get("limits") or {}
                if what in lim:
                    return float(lim[what])
                raise RpcError("validation", f"seat.clearance: give {'from' if what == 'min' else 'to'} "
                                             f"(seat {seat} has no {what} limit), e.g. \"0 deg\" .. \"120 deg\"")
            if isinstance(v, (int, float)):
                return float(v)
            from anvil_lang import units as U
            q = U.quantity(str(v))
            return float(q.to_base_units().magnitude)
        lo, hi = si(frm, "min"), si(to, "max")
        try:
            out = await asyncio.to_thread(swept_clearance, asm.built, st, asm.seats, lo, hi, int(steps))
        except ValueError as e:
            raise RpcError("validation", str(e)) from e
        out["notes"] = notes + [w for w in asm.warnings if "convex hull" in w]
        out["ms"] = round(1e3 * (time.perf_counter() - t0), 1)
        return out

    async def seat_suggest(self, instance: str, onto: str | None = None, revision: int | None = None) -> dict:
        """Every way `instance` can be seated in or on the others, wherever it is now (Ask and the app:
        "put the pin in the bore"). Each suggestion: {onto, pose, kind, clearance, description, flush,
        faces, seat, turn_deg, move_mm}; commit a chosen pose with the engine's assembly.instance_set_pose."""
        t0 = time.perf_counter()
        await self.refresh(revision)
        asm = self.need()
        insts = {i["id"]: i for i in asm.spec.get("instances", [])}
        if instance not in insts:
            raise RpcError("validation", f"no instance {instance!r}; instances: {', '.join(sorted(insts)) or 'none'}")
        if onto is not None and onto not in insts:
            raise RpcError("validation", f"no instance {onto!r} to seat onto")
        from .seats import suggest
        faces = {k: v.get("faces") or [] for k, v in insts.items()}
        poses = {k: Pose.from_dict(v.get("pose")) for k, v in insts.items() if k != instance}
        cur = Pose.from_dict(insts[instance].get("pose"))
        coms = {k: Pose.from_dict(v.get("pose")).apply(v.get("com", [0, 0, 0])) for k, v in insts.items()}
        sug = await asyncio.to_thread(suggest, instance, faces, poses, cur, onto, coms)
        out = {"instance": instance, "suggestions": sug, "revision": asm.revision, "ms": 1e3 * (time.perf_counter() - t0)}
        if not sug:
            out["detail"] = (f"nothing {instance} has fits anything{' on ' + onto if onto else ''}: a seat needs a shaft "
                             "in a bore (radial play 0-0.5 mm) or a ball in a socket; check the two radii")
        return out

    async def drag(self, instance: str, target_pose: dict, revision: int | None = None, grab: list | None = None,
                   run_id: str | None = None) -> dict:
        if run_id is not None:
            # A pull on a paused run acts on the run's own state, in its process (run.drag_paused).
            e = self.runs.get(run_id)
            if e is None or e["result"] is not None:
                raise RpcError("validation", f"no live run {run_id!r} to pull on")
            try:
                return await e["run"].cmd("drag", {"instance": instance, "target_pose": target_pose, "grab": grab})
            except RunError as err:
                raise RpcError(err.kind, str(err)) from err
        await self.refresh(revision)
        asm = self.need()
        if instance not in asm.built.body_of:
            raise RpcError("validation", f"no instance {instance!r}")
        r = self.s.dragger.drag(instance, target_pose, grab=grab)
        if asm.built.wearer is not None:
            r["joint_angles"] = self._wearer_angles(asm.built, self.s.dragger.d.qpos)
        r["revision"] = asm.revision
        r["stale"] = self._stale(revision)
        return r

    # ------------------------------------------------------------ the wearer (CR-motion-4)
    async def wearer_profiles(self) -> list:
        from .wearer import presets
        return [p.summary() for p in presets()]

    async def wearer_clips(self) -> list:
        """The motion clips a study's wearer can play: {id, task, dataset, licence, subject, duration_s, fps,
        has_grf}."""
        from .wearer import clips
        return [clips.load(c).summary() for c in clips.available()]

    async def wearer_suits(self) -> list:
        """The suits a wearer can wear: the open project's (CONTRACT 57; preset false, source "project", active
        marked) and motion's presets (preset true, labelled PRESET). Pass the id as "suit" in wearer.set, or in a
        study's wearer block."""
        from .suit_model import suits
        raw = getattr(self.s, "raw_spec", None) or {}
        active = (raw.get("wearer_project") or {}).get("active_suit")
        probs = (raw.get("wearer_project") or {}).get("problems") or []
        proj = [{"id": k, "label": v.get("label", k), "source": "project", "note": "", "preset": False,
                 "active": k == active, "parts": [p["id"] for p in v.get("parts", [])],
                 # parts left out (a dangling instance, no tessellation): a silently missing part reads as a lighter suit
                 "problems": [{"part_id": q["part_id"], "message": q["message"]} for q in probs if q.get("suit") == k]}
                for k, v in (raw.get("wearer_suits") or {}).items()]
        return proj + suits()

    async def wearer_get(self, profile: Any = None, meshes: bool = True, suit: Any = None) -> dict:
        """The body built from a profile (default: the session's, else ANSUR II male p50): segments with
        their meshes in the segment frame, joints with ranges and sources, mount sites, and the assumptions
        every result made with it carries."""
        from .wearer import ProfileError, build, load
        from .wearer.loft import densify, loft
        if profile is None:
            profile = (self.s.wearer or {}).get("profile", "ansur2-male-p50")
        try:
            body = await asyncio.to_thread(build, load(profile))
        except ProfileError as e:
            raise RpcError("validation", str(e)) from e
        segs = []
        for s in body.segments.values():
            d = s.to_dict()
            d["id"] = "wearer." + s.name
            d["parent"] = "wearer." + s.parent if s.parent else None
            if meshes and s.sections:
                V, F = loft(densify(s.sections))  # rings every 10 mm: run.heatmap colours these vertices
                d["mesh"] = {"vertices": (V - s.origin).round(5).tolist(), "triangles": F.tolist()}
            segs.append(d)
        suit_out = None
        raw = getattr(self.s, "raw_spec", None) or {}
        if suit is None:
            suit = (self.s.wearer or {}).get("suit") or (raw.get("wearer") or {}).get("suit")
        if isinstance(suit, str) and suit in (raw.get("wearer_suits") or {}):
            suit = raw["wearer_suits"][suit]  # a project suit, resolved through the engine at load
        if suit is not None:
            # The suit's meshes in each part's own frame: world-aligned with the body standing, origin on the suit's
            # origin landmark (the left knee centre for trial2): the frame motion.frame poses "suit.<id>" in.
            import numpy as np

            from .suit_model import SuitError, load_meshes, resolve
            try:
                sc = resolve(suit)
                origin = np.asarray(body.landmarks[sc.get("origin", "kjc_l")], float)
                scale = {"mm": 1e-3, "m": 1.0}[sc.get("units", "mm")]
                suit_out = []
                for p in sc.get("parts", []):
                    mesh = await asyncio.to_thread(load_meshes, p, origin, scale, None)
                    suit_out.append({"id": f"suit.{p['id']}", "carrier": p["carrier"], "follow": p.get("follow"),
                                     **({"mesh": {"vertices": (np.asarray(mesh.vertices) - origin).round(5).tolist(),
                                                  "triangles": np.asarray(mesh.faces).tolist()}} if meshes else {})})
            except (SuitError, KeyError) as e:
                raise RpcError("validation", f"suit: {e}") from e
        return {"profile": body.profile.summary(), "mass": body.mass, "segments": segs,
                **({"suit": suit_out} if suit_out is not None else {}),
                "joints": [{**j.to_dict(), "id": "wearer." + j.name, "segment": "wearer." + j.segment,
                            **({"coupled_to": "wearer." + j.coupled_to} if j.coupled_to else {})} for j in body.joints],
                "sites": [{**t.to_dict(), "id": "wearer." + t.name, "segment": "wearer." + t.segment}
                          for t in body.sites.values()],
                "assumptions": sorted(set(body.assumptions)), "frame": "x forward, y left, z up; metres; "
                "standing, shod, shoe sole on z = 0; segment frames world-aligned at standing"}

    async def wearer_set(self, profile: Any = "ansur2-male-p50", root: str = "fixed", suit: Any = None) -> dict:
        """Put a wearer into this session's assembly (null removes it). The assembly is rebuilt with the
        body; with no assembly loaded, the body alone is loaded."""
        from .wearer import ProfileError, load
        sess = self.s
        if root not in ("fixed", "free"):
            raise RpcError("validation", f"root is 'fixed' or 'free', not {root!r}")
        if profile is not None:
            try:
                load(profile)
            except ProfileError as e:
                raise RpcError("validation", str(e)) from e
        sess.wearer = None if profile is None else {"profile": profile, "root": root, **({"suit": suit} if suit else {})}
        base = getattr(sess, "raw_spec", None)
        spec = {k: v for k, v in (base or {"name": "wearer", "instances": []}).items() if k != "wearer"}
        if sess.wearer:
            spec["wearer"] = sess.wearer
        r = await self.assembly_load(spec=spec, runs_dir=str(sess.runs_dir) if sess.runs_dir else None)
        built = sess.asm.built
        if built.wearer is not None:
            r["wearer"] = {"profile": built.wearer.profile.summary(), "mass": built.wearer.mass,
                           "segments": ["wearer." + n for n in built.wearer.segments],
                           "poses": {k: v for k, v in sess.dragger.poses().items() if k.startswith(("wearer.", "suit."))}}
        return r

    @staticmethod
    def _wearer_angles(built, qpos) -> dict:
        m = built.model
        out = {}
        for jid, jm in built.joints.items():
            if jid.startswith("wearer.") and jm.mj_joints:
                out[jid] = float(qpos[m.jnt_qposadr[jm.mj_joints[0]]])
        return out

    # ------------------------------------------------------------ studies and runs
    def _study(self, study: Any) -> dict | None:
        if study is None or isinstance(study, dict):
            return study
        st = self.s.studies.get(study)
        if st is None:
            raise RpcError("validation", f"no motion study {study!r} in the assembly; pass the document")
        return st

    async def _study_async(self, study: Any) -> dict | None:
        """A study id resolves in the loaded spec, then (engine sessions) through the engine's study.get."""
        if study is None or isinstance(study, dict) or study in self.s.studies:
            return self._study(study)
        if self.s.engine:
            from websockets.asyncio.client import connect
            try:
                async with connect(self.s.engine, max_size=64 * 2 ** 20) as ws:
                    await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "study.get", "params": {"id": study}}))
                    while True:
                        msg = json.loads(await ws.recv())
                        if msg.get("id") == 1:
                            break
                st = (msg.get("result") or {}).get("study")
                if st and st.get("kind") == "motion":
                    self.s.studies[study] = st
                    return st
                if st:
                    raise RpcError("validation", f"study {study!r} is kind {st.get('kind')!r}, not motion")
            except OSError as e:
                raise RpcError("runtime", f"the engine is not reachable to look up study {study!r}: {e}") from e
        return self._study(study)

    def _compile(self, study: dict, overrides: dict | None = None):
        from anvil_lang.expr import StudyError
        asm = self.need()
        try:
            return compile_study(study, asm.seat_map, asm.instance_ids, overrides)
        except StudyError as e:
            raise RpcError(e.kind, str(e), {"where": e.where}) from e

    async def study_validate(self, study: Any) -> dict:
        from anvil_lang.expr import StudyError
        st = await self._study_async(study)
        try:
            c = compile_study(st, self.need().seat_map, self.need().instance_ids)
        except StudyError as e:
            return {"issues": [{"severity": "error", "message": str(e), "where": e.where, "kind": e.kind}]}
        from .study import migrate_study
        migrated, changes = migrate_study(st, self.need().seat_map)
        return {"issues": [{"severity": "warn", "message": w} for w in c.warnings], "series": c.series(),
                **({"migrated": migrated, "seat_ids_changed": [{"old": o, "new": n, "sign_flipped": f} for o, n, f in changes]}
                   if changes else {}),
                "controls": [{k: v for k, v in d.items() if not k.endswith("_si")} for d in c.controls.values()],
                "condition_parameters": _condition_parameters(st)}

    def _spawn_child(self):
        import multiprocessing as mp
        from .child import child_main
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=child_main, args=(child,), daemon=True)
        proc.start()
        child.close()
        return proc, parent

    async def _take_child(self):
        """A warm child for the next run, and a new spare starting behind it (imports cost ~1 s)."""
        spare, self._spare = self._spare, None
        if spare is None or not spare[0].is_alive():
            spare = self._spawn_child()
        proc, conn = spare
        msg = await asyncio.to_thread(conn.recv)  # ("ready",) once its imports are done
        if msg != ("ready",):
            raise RpcError("internal", f"a run process did not start: {msg!r}")
        self._spare = self._spawn_child()
        return proc, conn

    def _disk_check(self, runs_dir, c, spec: dict, duration: float | None) -> list[str]:
        """exo-trial batch 12: recorded runs filled the root disk with no warning. Refuse a run whose
        record cannot fit; warn when a project's runs pass PROJECT_RUNS_WARN."""
        from .records import PROJECT_RUNS_WARN, dir_bytes, free_bytes, human, projected_bytes
        if not runs_dir:
            return []
        if c is not None:
            steps = sum(int(round((t1 - t0) / dt)) for (t0, (t1, dt)) in
                        zip([0.0] + [g[0] for g in c.grid[:-1]], c.grid)) if c.grid else int(round(c.t_end / c.dt))
            nser = len(c.series())
        else:
            steps, nser = int((duration or 5.0) / 1e-3), 0
        need = projected_bytes(steps, len(spec.get("instances", [])), nser)
        free = free_bytes(Path(runs_dir))
        if free is not None and need > free:
            raise RpcError("runtime", f"not enough disk space to record this run: it needs about {human(need)}, "
                                      f"{human(free)} is free where runs are recorded ({runs_dir}). Free space, or "
                                      "remove old runs with: anvil-motion runs prune --keep N")
        total = dir_bytes(Path(runs_dir)) if Path(runs_dir).exists() else 0
        if total > PROJECT_RUNS_WARN:
            return [f"this project's recorded runs take {human(total)} ({runs_dir}); list them with "
                    "`anvil-motion runs list` and remove old ones with `anvil-motion runs prune`"]
        return []

    def _not_draining(self) -> None:
        if self.draining:
            raise RpcError("runtime", "motiond is restarting; try again in a few seconds")

    async def run_start(self, study: Any = None, overrides: dict | None = None, realtime: bool = True,
                        duration: float | None = None, couple: dict | None = None, time: dict | None = None,
                        conditions: list | None = None, interactive: bool = False,
                        replay_inputs: str | None = None, stream: list | None = None) -> dict:
        self.starting += 1
        try:
            return await self._run_start(study=study, overrides=overrides, realtime=realtime, duration=duration, couple=couple, time=time, conditions=conditions, interactive=interactive, replay_inputs=replay_inputs, stream=stream)
        finally:
            self.starting -= 1

    async def _run_start(self, study: Any = None, overrides: dict | None = None, realtime: bool = True,
                        duration: float | None = None, couple: dict | None = None, time: dict | None = None,
                        conditions: list | None = None, interactive: bool = False,
                        replay_inputs: str | None = None, stream: list | None = None) -> dict:
        """couple/time merge into the study's own blocks for this run only; a check's remedy
        (checks[].remedy.run_start) is exactly such a set of parameters."""
        if couple or time:
            st0 = self._study(study)
            if st0 is None:
                raise RpcError("validation", "couple/time overrides need a study")
            study = {**st0, **({"couple": {**(st0.get("couple") or {}), **couple}} if couple else {}),
                     **({"time": {**(st0.get("time") or {}), **time}} if time else {})}
        self._not_draining()
        sess = self.s
        self.need()
        await self.refresh(always=True)  # run what the project holds now, not what it held at load
        col_notes = await self._await_collision(sess)
        self._not_draining()  # a restart may have begun while it waited
        asm = self.need()
        st = await self._study_async(study)
        spec_run, model_opts = asm.spec, None
        if conditions:
            from .sweep import ConditionError, apply_conditions
            try:
                spec_run, st, model_opts = apply_conditions(asm.spec, st, conditions)
            except ConditionError as e:
                raise RpcError("validation", str(e)) from e
        c = self._compile(st, overrides) if st else None
        wmotion = ((st or {}).get("wearer") or {}).get("motion")
        if wmotion:
            # A study that plays a clip: the body is rebuilt for this run with a driven root (wearer_drive.py).
            from .wearer import ProfileError, clips as wclips, load as wload
            base_w = dict(spec_run.get("wearer") or {})
            prof = (st.get("wearer") or {}).get("profile") or base_w.get("profile") or "ansur2-male-p50"
            try:
                wload(prof)
                wclips.load(wmotion["clip"])
                if wmotion.get("blend_with"):
                    wclips.load(wmotion["blend_with"])
            except (ProfileError, FileNotFoundError, KeyError, TypeError) as e:
                raise RpcError("validation", f"wearer: {e}") from e
            suit_cfg = (st.get("wearer") or {}).get("suit") or base_w.get("suit")
            spec_run = {**spec_run, "wearer": {**base_w, "profile": prof, "root": "driven", "motion": wmotion,
                                               **({"suit": suit_cfg} if suit_cfg else {})}}
        import time as _time
        run_id = f"r{_time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        from .context import ContextError, with_context
        try:
            spec_run = with_context(spec_run, st, getattr(sess, "base_dir", None))
        except ContextError as e:
            raise RpcError("validation", str(e)) from e
        built = await asyncio.to_thread(load, spec_run, model_opts)  # a run mutates the model (friction bounds, dt): own copy

        async def notify(method: str, params: dict) -> None:
            await self.send(sess, method, params)

        replay = None
        if replay_inputs:
            src = self.runs.get(replay_inputs, {}).get("result") or self._load_recorded(replay_inputs)
            if src is None:
                raise RpcError("validation", f"no recorded run {replay_inputs!r} to replay inputs from")
            replay = [{**e, "value_si": e.get("value_si")} for e in src.get("inputs", [])]
        opts = RunOptions(realtime=realtime or interactive, t_end=duration if (duration and not c) else None,
                          interactive=interactive, replay=replay, stream=list(stream) if stream else None)
        runs_dir = sess.runs_dir or (self.runs_root / "unsaved" if self.runs_root else None)
        disk_warnings = await asyncio.to_thread(self._disk_check, runs_dir, c, built.spec, duration)
        job = {"run_id": run_id, "spec": spec_run, "model_opts": model_opts, "study": st, "overrides": overrides,
               "surfaces": spec_run.get("surfaces", []), "runs_dir": str(runs_dir) if runs_dir else None,
               "opts": {k: getattr(opts, k) for k in ("realtime", "frame_hz", "record_every", "dt", "t_end", "exchange",
                                                      "checks", "convergence", "interactive", "replay", "dt_scale", "stream")}}
        proc, conn = await self._take_child()
        conn.send(("job", job))
        handle = RunHandle(self, sess, run_id, proc, conn, opts)
        entry = {"run": handle, "session": sess, "result": None, "study": (st or {}).get("id"),
                 "conditions": conditions or [], "runs_dir": runs_dir}
        bb = getattr(built, "built", built)
        if getattr(bb, "wearer", None) is not None and getattr(bb, "suit", None):
            entry["heat_src"] = (bb.wearer, bb.suit)  # run.heatmap builds its tables from these on first use
        self.runs[run_id] = entry

        async def go():
            try:
                await _go()
            except BaseException:
                traceback.print_exc()
                raise

        async def _go():
            res = await handle.done
            print(f"anvil-motion: run {run_id} {res.get('status')}", flush=True)
            await handle.flushed()
            res["conditions"] = conditions or []
            res["notes"] = col_notes + res.get("notes", [])
            if handle.peak_mb:
                res.setdefault("notes", []).append(f"run process peak memory {handle.peak_mb:.0f} MB")
            entry["result"] = res
            try:
                conn.close()
            except OSError:
                pass
            await asyncio.to_thread(proc.join, 5)
            await self.send(sess, "motion.done", {"run_id": run_id, "status": res["status"], "checks": res.get("checks", []),
                                                  "requirements": res.get("requirements", []),
                                                  "duration_s": res.get("duration_s", 0), "frames": res.get("frames", 0),
                                                  "notes": res.get("notes", []),
                                                  "error": res.get("error")})

        entry["task"] = asyncio.create_task(go())
        t_end = (c.t_end if c else (duration or 5.0))
        controls = [{k: v for k, v in d.items() if not k.endswith("_si")} for d in (c.controls.values() if c else [])]
        board_inputs = await self._board_inputs(c.couple) if (c and c.couple and interactive) else []
        w_series = []
        wbody = getattr(getattr(built, "built", built), "wearer", None)
        if wmotion and wbody is not None:
            w_series = [{"name": f"wearer.moment:{j.name}", "unit": "N*m"} for j in wbody.joints
                        if not j.coupled_to and j.kind == "hinge"]
            w_series += [{"name": "wearer.support_force", "unit": "N"}, {"name": "wearer.support_force_z", "unit": "N"},
                         {"name": "wearer.clip_t", "unit": "s"}]
            suit = getattr(getattr(built, "built", built), "suit", None)
            if suit:
                w_series += [{"name": "wearer.cuff_force", "unit": "N"}, {"name": "wearer.cuff_force_radial", "unit": "N"},
                             {"name": "wearer.cuff_pressure", "unit": "Pa"}, {"name": "wearer.cuff_torque", "unit": "N*m"}]
                w_series += [{"name": f"wearer.clearance:{pid}", "unit": "m"} for pid in suit["parts"]]
                w_series += [{"name": f"wearer.contact_force:{pid}", "unit": "N"} for pid in suit["parts"]]
                w_series += [{"name": f"wearer.contact_pressure:{pid}", "unit": "Pa"} for pid in suit["parts"]]
                w_series += [{"name": f"wearer.misalign:{pid}", "unit": "m"} for pid, p in suit["parts"].items()
                             if p["cfg"]["carrier"].startswith("pin")]
        start_notes, settle = [], None
        wcfg = (spec_run.get("wearer") or {})
        if wcfg.get("suit"):
            from .suit_run import SETTLE_S, static_notes
            try:
                start_notes, settle = static_notes(wcfg["suit"]), SETTLE_S
            except Exception as e:  # the run itself reports a bad suit; the notes are a courtesy
                start_notes = [f"suit: {e}"]
        return {"run_id": run_id, "series": (c.series() if c else []) + w_series, "t_end": t_end, "controls": controls,
                "notes": start_notes, **({"settle_s": settle} if settle is not None else {}),
                "condition_parameters": _condition_parameters(st),
                "board_inputs": board_inputs,
                "replaying": replay_inputs, "inputs_replayed": len(replay or []), "warnings": disk_warnings}

    async def _board_inputs(self, couple: dict) -> list:
        """The emulated board's drivable parts (circuits sim.inputs), for the app's control panel."""
        from .run import CircuitsLink
        link = CircuitsLink(couple)
        try:
            from websockets.asyncio.client import connect
            link.ws = await connect(link.url, max_size=64 * 2 ** 20)
            if couple.get("project"):
                await link.call("project.open", path=couple["project"])
            return await link.call("sim.inputs", **({"wiring": couple["wiring"]} if couple.get("wiring") else {})) or []
        except Exception as e:  # the panel can still show study controls
            return [{"error": f"could not list the board's inputs: {e}"}]
        finally:
            if link.ws is not None:
                await link.ws.close()

    async def run_input(self, run_id: str, value: Any = None, control: str | None = None, part: str | None = None,
                        inputs: list | None = None, serial: str | None = None) -> dict:
        """Live inputs while a run plays (CONTRACT 55): {part, control, value} for a board part,
        {control, value} for a study control, {serial} for the board's UART, or {inputs: [...]} for
        several at once, applied atomically (a joystick's x and y; one gamepad poll)."""
        e = self._run(run_id)
        if e["result"] is not None:
            raise RpcError("validation", f"run {run_id} has finished")
        try:
            if inputs is not None:
                return await e["run"].submit_inputs(inputs)
            if serial is not None:
                return await e["run"].submit_input({"serial": serial})
            return await e["run"].submit_input({"part": part, "control": control, "value": value} if part
                                         else {"control": control, "value": value})
        except RunError as err:
            raise RpcError(err.kind, str(err)) from err

    async def run_step(self, run_id: str, exchanges: int = 1) -> dict:
        e = self._run(run_id)
        if e["result"] is not None:
            raise RpcError("validation", f"run {run_id} has finished")
        if e["run"].state != "paused":
            raise RpcError("validation", "run.step works on a paused run; pause it first")
        n = await e["run"].step_once(exchanges)
        return {"ok": True, "steps": n}

    def _run(self, run_id: str) -> dict:
        e = self.runs.get(run_id)
        if e is None:
            raise RpcError("validation", f"no run {run_id!r}")
        return e

    async def run_pause(self, run_id: str) -> dict:
        await self._run(run_id)["run"].pause()
        return {"ok": True}

    async def run_resume(self, run_id: str) -> dict:
        await self._run(run_id)["run"].resume()
        return {"ok": True}

    async def run_stop(self, run_id: str) -> dict:
        await self._run(run_id)["run"].stop()
        return {"ok": True}

    async def run_result(self, run_id: str) -> dict:
        e = self.runs.get(run_id)
        if e is None or e["result"] is None:
            res = self._load_recorded(run_id)
            if res is None:
                if e is not None:
                    raise RpcError("validation", f"run {run_id} is still running")
                raise RpcError("validation", f"no run {run_id!r}")
            return res
        out = {k: v for k, v in e["result"].items() if not k.startswith("_")}
        d = e.get("runs_dir")
        if d and (Path(d) / run_id).is_dir():
            from .records import dir_bytes
            out["disk"] = {"bytes": dir_bytes(Path(d) / run_id), "path": str(Path(d) / run_id)}
        return out

    def _load_recorded(self, run_id: str) -> dict | None:
        from .records import RecordFormatError, dir_bytes, read_result
        d = self.s.runs_dir
        if not d or not (d / run_id).is_dir():
            return None
        try:
            res = read_result(d / run_id)
        except RecordFormatError as e:
            raise RpcError("validation", str(e)) from e
        if res is not None:
            res["disk"] = {"bytes": dir_bytes(d / run_id), "path": str(d / run_id)}
        return res

    def _poses_of(self, run_id: str) -> dict | None:
        """The run's result with its poses, read from the recording (the run executed in a child)."""
        e = self.runs.get(run_id)
        res = e["result"] if e else None
        if res is None:
            return None
        if "_poses" not in res:
            d = e.get("runs_dir") or self.s.runs_dir
            f = Path(d) / run_id / "poses.bin" if d else None
            if f is None or not f.exists():
                return None
            res["_poses"] = load_poses(f)
        return res

    async def run_heatmap(self, run_id: str, t: float | None = None, part: str | None = None,
                          quantity: str = "gap") -> dict:
        """Per-vertex gap (m, - inside) or pressure (Pa) between the suit and the skin at one moment (CR-motion-4
        5.1), on request, not streamed. A finished run: the recorded frame run.seek would show for t. A paused run:
        its state now (t ignored). part: "suit.<id>" or "wearer.<segment>"; null gives every suit part and the
        segments it touches. Values follow wearer.get's mesh vertex order for that part. Definitions: heatmap.py."""
        import numpy as np
        e = self.runs.get(run_id)
        if e is None:
            raise RpcError("validation", f"no run {run_id!r} in this session")
        if "heat_src" not in e:
            raise RpcError("validation", f"run {run_id} has no wearer with a suit: nothing to map")
        if quantity not in ("gap", "pressure"):
            raise RpcError("validation", "quantity is gap or pressure")
        if e["result"] is None:
            try:
                cur = await e["run"].cmd("poses", {})
            except RunError as err:
                raise RpcError(err.kind, str(err)) from err
            t_used, poses = cur["t"], cur["poses"]
        else:
            res = self._poses_of(run_id)
            if res is None:
                raise RpcError("validation", f"run {run_id} has no recorded poses in this session")
            insts, P, ts = res["_poses"]
            k = int(np.clip(np.searchsorted(ts, t if t is not None else float(ts[-1])), 0, len(ts) - 1))
            row = np.asarray(P[k], float)
            t_used = float(ts[k])
            poses = {i: (row[7 * n:7 * n + 3], row[7 * n + 3:7 * n + 7]) for n, i in enumerate(insts)}

        def go():
            from .heatmap import HeatMap
            if "heat" not in e:
                e["heat"] = HeatMap(*e["heat_src"])
            return e["heat"].evaluate(poses, part, quantity)
        try:
            parts = await asyncio.to_thread(go)
        except KeyError as err:
            raise RpcError("validation", str(err.args[0])) from err
        return {"t": t_used, "parts": parts}

    async def run_seek(self, run_id: str, t: float) -> dict:
        import numpy as np
        res = self._poses_of(run_id)
        if res is None:
            raise RpcError("validation", f"run {run_id} has no recorded poses in this session")
        insts, poses, ts = res["_poses"]
        k = int(np.clip(np.searchsorted(ts, t), 0, len(ts) - 1))
        row = poses[k]
        frame = {"run_id": run_id, "frame": k + 1, "t_sim": float(ts[k]),
                 "poses": {i: {"pos": row[7 * n:7 * n + 3].tolist(), "quat": row[7 * n + 3:7 * n + 7].tolist()}
                           for n, i in enumerate(insts)},
                 "values": {name: s["v"][k] for name, s in res["series"].items() if k < len(s["v"])}}
        await self.send(self.s, "motion.frame", frame)
        return {"ok": True, "t": float(ts[k])}

    async def run_play(self, run_id: str, speed: float = 1.0, from_t: float = 0.0, frame_hz: float = 60.0) -> dict:
        """Replays a recorded run as motion.frame notifications paced to the wall clock: speed 1 is
        true speed, 0.01 is 100x slow motion (a 20 ms burn is a blink at true speed). Returns at once;
        a motion.played notification marks the end."""
        import numpy as np
        res = self._poses_of(run_id)
        if res is None:
            raise RpcError("validation", f"run {run_id} has no recorded poses in this session (still computing?)")
        if not (1e-4 <= speed <= 100):
            raise RpcError("validation", "speed must be within 0.0001 .. 100")
        sess = self.s
        insts, poses, ts = res["_poses"]
        series = res["series"]

        async def go():
            t0 = asyncio.get_running_loop().time()
            k = int(np.searchsorted(ts, from_t))
            n = 0
            while k < len(ts):
                due = float(ts[k] - from_t) / speed
                now = asyncio.get_running_loop().time() - t0
                if due > now:
                    await asyncio.sleep(min(due - now, 1.0 / frame_hz))
                    continue
                row = poses[k]
                n += 1
                await self.send(sess, "motion.frame", {
                    "run_id": run_id, "frame": n, "t_sim": float(ts[k]), "playback": True, "speed": speed,
                    "progress": float(ts[k]) / max(float(ts[-1]), 1e-12),
                    "poses": {i: {"pos": row[7 * m:7 * m + 3].tolist(), "quat": row[7 * m + 3:7 * m + 7].tolist()}
                              for m, i in enumerate(insts)},
                    "values": {name: s_["v"][k] for name, s_ in series.items() if k < len(s_["v"])}})
                # skip ahead to the next frame time
                nxt = from_t + (asyncio.get_running_loop().time() - t0 + 1.0 / frame_hz) * speed
                k = max(k + 1, int(np.searchsorted(ts, nxt)))
            await self.send(sess, "motion.played", {"run_id": run_id, "frames": n})
        asyncio.create_task(go())
        return {"ok": True, "duration_wall_s": float(ts[-1] - from_t) / speed if len(ts) else 0.0}

    async def run_list(self) -> list:
        from .records import list_runs
        out = {}
        d = self.s.runs_dir
        if d and d.exists():
            for r in await asyncio.to_thread(list_runs, d):
                out[r["run_id"]] = {"run_id": r["run_id"], "status": r["status"], "duration_s": r["duration_s"],
                                    "study": r["study"], "bytes": r["bytes"], "started": r["run_id"][1:16]}
        for rid, e in self.runs.items():
            if e["session"] is self.s:
                r = e["result"] or {}
                out[rid] = {"run_id": rid, "study": e["study"], "status": r.get("status", e["run"].state),
                            "duration_s": r.get("duration_s"), "frames": r.get("frames")}
        return list(out.values())

    async def run_delete(self, run_id: str) -> dict:
        """Deletes a recorded run. The app has confirmed with the user (CONTRACT 51.5)."""
        import shutil
        e = self.runs.pop(run_id, None)
        if e and e["result"] is None:
            await e["run"].stop()
        d = self.s.runs_dir
        if d and (d / run_id).is_dir() and (d / run_id).resolve().parent == d.resolve():
            shutil.rmtree(d / run_id)
        return {"ok": True}

    async def sweep_start(self, axes: list, study: Any = None, conditions: list | None = None,
                          metrics: list | None = None, mode: str = "grid", parallel: int | None = None) -> dict:
        self.starting += 1
        try:
            return await self._sweep_start(axes=axes, study=study, conditions=conditions, metrics=metrics, mode=mode, parallel=parallel)
        finally:
            self.starting -= 1

    async def _sweep_start(self, axes: list, study: Any = None, conditions: list | None = None,
                          metrics: list | None = None, mode: str = "grid", parallel: int | None = None) -> dict:
        from .sweep import ConditionError, Sweep, default_parallel
        self._not_draining()
        sess = self.s
        self.need()
        await self.refresh(always=True)
        col_notes = await self._await_collision(sess)
        self._not_draining()
        asm = self.need()
        st = await self._study_async(study)
        if st is not None and metrics:
            st = {**st, "metrics": list(st.get("metrics") or []) + list(metrics)}
        if st is not None:
            self._compile(st)  # fail fast on the study itself, before any worker starts
        import time as _time
        sid = f"s{_time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"

        async def notify(method: str, params: dict) -> None:
            await self.send(sess, method, params)
        from .context import ContextError, with_context
        try:
            sw_spec = with_context(asm.spec, st, getattr(sess, "base_dir", None))
        except ContextError as e:
            raise RpcError("validation", str(e)) from e
        try:
            sw = Sweep(sid, sw_spec, st, conditions or [], axes, mode, parallel or default_parallel(st), notify)
        except ConditionError as e:
            raise RpcError("validation", str(e)) from e
        entry = {"sweep": sw, "session": sess, "result": None}
        self.sweeps[sid] = entry

        async def go():
            try:
                entry["result"] = await sw.execute()
                if col_notes:
                    entry["result"]["notes"] = col_notes + list(entry["result"].get("notes") or [])
            except Exception as e:
                traceback.print_exc()
                entry["result"] = {**sw.result(), "status": "error", "error": f"{type(e).__name__}: {e}"}
                await self.send(sess, "sweep.done", {"sweep_id": sid, "status": "error", "error": entry["result"]["error"]})
            if sess.runs_dir:
                d = sess.runs_dir.parent / "sweeps" / sid
                try:
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "table.json").write_text(json.dumps(entry["result"], default=str))
                except OSError:
                    pass
        entry["task"] = asyncio.create_task(go())
        return {"sweep_id": sid, "points": sw.total, "parallel": sw.parallel,
                "estimate_s": round(sw.total * 0.4 / sw.parallel, 1)}

    async def sweep_rerun_point(self, sweep_id: str, index: int, realtime: bool = False) -> dict:
        """Run one sweep point again, recorded, so it can be watched (run.play) or inspected: the
        same study and conditions as the point. Returns what run.start returns."""
        e = self.sweeps.get(sweep_id)
        if e is None:
            raise RpcError("validation", f"no sweep {sweep_id!r}")
        res = e["result"] or e["sweep"].result()
        pts = res["points"]
        if not (0 <= index < len(pts)):
            raise RpcError("validation", f"index {index} is outside 0..{len(pts) - 1}")
        return await self.run_start(study=e["sweep"].study, realtime=realtime, conditions=pts[index]["conditions"])

    async def sweep_stop(self, sweep_id: str) -> dict:
        e = self.sweeps.get(sweep_id)
        if e is None:
            raise RpcError("validation", f"no sweep {sweep_id!r}")
        e["sweep"].stopped = True
        return {"ok": True}

    async def sweep_result(self, sweep_id: str) -> dict:
        e = self.sweeps.get(sweep_id)
        if e is None:
            raise RpcError("validation", f"no sweep {sweep_id!r}")
        return e["result"] or e["sweep"].result()

    # ------------------------------------------------------------ transport
    async def handle(self, ws: ServerConnection, raw: str) -> str | None:
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            return _error(None, -32700, "parse error", "validation")
        rid = req.get("id")
        fn = self.methods.get(req.get("method"))
        if fn is None:
            return _error(rid, -32601, f"unknown method {req.get('method')!r}", "not_supported")
        params = req.get("params") or {}
        self._cur.set(self.sessions.get(ws, self.default))
        try:
            result = await (fn(**params) if isinstance(params, dict) else fn(*params))
        except RpcError as e:
            return _error(rid, -32000, str(e), e.kind, e.data)
        except TypeError as e:
            return _error(rid, -32602, f"bad params: {e}", "validation")
        except Exception as e:
            traceback.print_exc()
            return _error(rid, -32603, f"{type(e).__name__}: {e}", "internal")
        if rid is None:
            return None
        return json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}, default=_json_default)

    async def connection(self, ws: ServerConnection) -> None:
        self.sessions[ws] = Session(ws)
        try:
            async for raw in ws:
                # Each request runs as its own task so a long call never blocks frames or pauses.
                asyncio.create_task(self._answer(ws, raw))
        except ConnectionClosed:
            pass
        finally:
            sess = self.sessions.pop(ws, None)
            for e in self.runs.values():  # a vanished client's LIVE runs stop; batch runs finish and record
                if e["session"] is sess and e["result"] is None and (e["run"].opts.realtime or e["run"].opts.interactive):
                    asyncio.create_task(e["run"].stop("the client disconnected"))

    async def _answer(self, ws: ServerConnection, raw: str) -> None:
        out = await self.handle(ws, raw)
        if out is not None:
            try:
                await ws.send(out)
            except ConnectionClosed:
                pass


class RunHandle:
    """The service's view of a run executing in a child process (child.py): relays frames to the
    client in order, commands to the child, and fails the run alone if the child dies or passes
    its memory budget."""

    def __init__(self, svc: "Service", sess: Session, run_id: str, proc, conn, opts: RunOptions):
        self.svc, self.sess, self.run_id, self.proc, self.conn, self.opts = svc, sess, run_id, proc, conn, opts
        self.state = "running"
        self.t_sim, self.t_end_run = 0.0, None
        self.loop = asyncio.get_running_loop()
        self.done: asyncio.Future = self.loop.create_future()
        self._futs: dict[int, asyncio.Future] = {}
        self._n = 0
        self._out: asyncio.Queue = asyncio.Queue()
        self.peak_mb = 0.0
        self.loop.add_reader(conn.fileno(), self._readable)
        self._sender = asyncio.create_task(self._send_loop())
        self._watch = asyncio.create_task(self._watchdog())

    def _readable(self) -> None:
        try:
            while self.conn.poll():
                msg = self.conn.recv()
                kind = msg[0]
                if kind == "notify":
                    _, method, params = msg
                    if method == "motion.frame":
                        self.t_sim = params.get("t_sim", self.t_sim)
                    self._out.put_nowait((method, params))
                elif kind == "reply":
                    _, rid, res, err = msg
                    fut = self._futs.pop(rid, None)
                    if fut and not fut.done():
                        fut.set_exception(RunError(err["message"], err["kind"])) if err else fut.set_result(res)
                elif kind == "done":
                    self._finish(msg[1])
        except (EOFError, OSError):
            self._died()

    async def _send_loop(self) -> None:
        while True:
            method, params = await self._out.get()
            await self.svc.send(self.sess, method, params)
            self._out.task_done()

    def _finish(self, res: dict) -> None:
        try:
            self.loop.remove_reader(self.conn.fileno())
        except (ValueError, OSError):
            pass
        self.state = res.get("status", "done")
        if not self.done.done():
            self.done.set_result(res)

    def _fail(self, message: str) -> None:
        self._finish({"run_id": self.run_id, "status": "error", "error": {"message": message, "kind": "runtime"},
                      "checks": [], "duration_s": self.t_sim, "frames": 0, "series": {}, "requirements": [], "notes": []})

    def _died(self) -> None:
        if not self.done.done():
            code = self.proc.exitcode
            self._fail(f"run {self.run_id}: its process ended unexpectedly (exit {code}"
                       f"{': killed, most likely out of memory' if code == -9 else ''}); other runs are unaffected")

    async def _watchdog(self) -> None:
        from .child import rss_mb, run_memory_mb
        budget = run_memory_mb()
        while not self.done.done():
            await asyncio.sleep(0.5)
            mb = rss_mb(self.proc.pid)
            if mb is not None:
                self.peak_mb = max(self.peak_mb, mb)
                if mb > budget:
                    self.proc.kill()
                    self._fail(f"run {self.run_id} exceeded its memory budget ({budget / 1024:.1f} GB) at t = "
                               f"{self.t_sim:.3f} s and was stopped; other runs are unaffected. Use a larger dt, a "
                               "shorter end or fewer quantities")
                    return
            elif not self.proc.is_alive():
                await asyncio.sleep(0.3)  # let a final "done" arrive first
                self._died()
                return

    async def cmd(self, name: str, args: dict | None = None):
        if self.done.done():
            raise RunError(f"run {self.run_id} has finished", "validation")
        self._n += 1
        fut = self.loop.create_future()
        self._futs[self._n] = fut
        self.conn.send(("cmd", self._n, name, args or {}))
        return await asyncio.wait_for(fut, 10)

    async def pause(self):
        r = await self.cmd("pause")
        self.state = "paused"
        return r

    async def resume(self):
        r = await self.cmd("resume")
        self.state = "running"
        return r

    async def stop(self, reason: str | None = None):
        try:
            return await self.cmd("stop", {"reason": reason})
        except (RunError, asyncio.TimeoutError):
            return {"ok": False}

    async def step_once(self, exchanges: int = 1):
        return (await self.cmd("step", {"exchanges": exchanges}))["steps"]

    async def submit_input(self, entry: dict):
        return await self.cmd("input", entry)

    async def submit_inputs(self, entries: list):
        return await self.cmd("inputs", {"inputs": entries})

    async def flushed(self) -> None:
        await self._out.join()
        self._sender.cancel()


def load_poses(path: Path):
    """poses.bin -> (instances, poses float32 [n, 7*k], times float32 [n])."""
    from .records import read_poses
    return read_poses(path.parent)


# The newest CONTRACT.md revision whose motion parts this motiond implements: r77 recorded runs, r78 stable
# seat ids, r79 bonds and thread tags, r82 section 51.11 (features shipped before a section described
# them; checked item by item). r80/r81 are engine-only. Ask warns under a section newer than this, so raise
# it in the commit that ships a newer motion section, and only then.
CONTRACT_REV = "r82"
# What this motiond ships, by name; a client checks a name here before presenting a feature as working.
# Some are ahead of the contract (a CR is with anvil-f8): add a name in the commit that ships it.
FEATURES = {
    "seats.stable_ids", "seat.suggest", "seat.clearance", "bonds", "threads", "fasteners", "end_play",
    "overlap_screen", "run.render", "render.captions", "render.floor", "prescribe", "tables",
    "wearer", "wearer.clips", "wearer.motion", "wearer.grab_paused", "wearer.stream", "wearer.suit", "wearer.suits", "wearer.heatmap", "tables.minjerk", "tables.pchip", "tables.cubic", "context", "requirement_literals", "seat_limits.stops",
    "runs.list", "runs.prune", "run.record_shapes", "motion.status.starting", "child_process_runs",
}


def _commit() -> str | None:
    """The git commit motiond runs from (the ownbox checkout), when it can be read."""
    try:
        import subprocess as _sp
        out = _sp.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
                      capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None
    except (OSError, _sp.TimeoutExpired):
        return None


def _condition_parameters(study: dict | None) -> list[dict]:
    """Study parameters marked "condition": true, for the app's condition sliders (CONTRACT 54.5):
    [{name, value, range, label, unit, source}]. range is required for a slider; without one the
    entry says so instead of the app guessing."""
    out = []
    for name, p in ((study or {}).get("parameters") or {}).items():
        if not isinstance(p, dict) or not p.get("condition"):
            continue
        e = {"name": name, "value": p.get("value"), "label": p.get("label", name), "source": p.get("source")}
        if p.get("range"):
            e["range"] = list(p["range"])
        else:
            e["note"] = "no range declared: give the parameter a range for a slider"
        out.append(e)
    return out


def _json_default(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o).__name__)


def _error(rid, code: int, message: str, kind: str, data: dict | None = None) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": rid,
                       "error": {"code": code, "message": message, "data": {"kind": kind, **(data or {})}}})


async def run(host: str = "127.0.0.1", port: int = PORT, spec_file: str | None = None) -> None:
    spec = json.loads(Path(spec_file).read_text()) if spec_file else None
    home = Path(os.environ.get("ANVIL_MOTION_HOME", Path.home() / ".local/share/anvil-motion"))
    svc = Service(spec, home / "runs")
    import signal
    stop = asyncio.get_running_loop().create_future()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, lambda: stop.done() or stop.set_result(True))
    svc._spare = svc._spawn_child()  # warm before the first run (imports cost ~1 s)
    async with serve(svc.connection, host, port, max_size=256 * 2 ** 20):
        print(f"anvil-motion {__version__} listening on ws://{host}:{port}", flush=True)
        await stop
        busy = (await svc.status())["busy"]
        print(f"anvil-motion: stopping{'; letting active runs finish (60 s at most)' if busy else ''}", flush=True)
        await svc.drain(float(os.environ.get("ANVIL_MOTION_DRAIN_S", "60")))
        print("anvil-motion: stopped", flush=True)
