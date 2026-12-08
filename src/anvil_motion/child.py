"""One run in its own process, so a run that runs out of memory (or crashes) fails alone.

exo-trial, 2026-11-25 21:52: one study's series grew to ~1 GB inside the service process,
the OOM killer took motiond, and every other user's runs died with it. Now the service keeps
one spare child warm (the imports cost ~1 s, which would break the 1 s first-frame bar), hands
it a job, relays its frames to the client and the client's commands to it, and watches its
memory: over budget, the child is killed and that run alone fails, with the budget in the message.

Protocol over a multiprocessing Pipe (pickled tuples):
  parent -> child: ("job", job_dict) once; then ("cmd", req_id, name, args)
  child -> parent: ("ready",), ("notify", method, params), ("reply", req_id, result, error),
                   ("done", result_without_poses)
"""

from __future__ import annotations

import asyncio
import os
from typing import Any


def oom_first() -> None:
    """Make this process the kernel's first OOM victim (raising the score needs no privilege), so a
    cgroup OOM takes a run or sweep point, never the service that holds everyone's sessions."""
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def child_main(conn) -> None:
    oom_first()
    # Import everything heavy BEFORE taking a job: this process waits warm, as the spare.
    from . import assembly, run, study  # noqa: F401
    import mujoco  # noqa: F401
    # The wearer's clip playback splines and filters with scipy: imported cold at the first frame, that
    # was 0.8 s of the 0.9 s from run.start to first frame (measured 2026-12-08).
    import scipy.interpolate  # noqa: F401
    import scipy.signal  # noqa: F401
    from . import wearer_drive  # noqa: F401
    import ruamel.yaml  # noqa: F401  (before cantera on CPython 3.14)
    try:
        import cantera  # noqa: F401
    except Exception:  # chemistry is optional for most runs
        pass
    try:
        conn.send(("ready",))
        msg = conn.recv()
    except (EOFError, OSError):  # the spare's service went away before giving it a job
        return
    if not msg or msg[0] != "job":
        return
    prof = os.environ.get("ANVIL_MOTION_PROFILE")  # a directory: write a cProfile of each run there
    if prof:
        import cProfile
        cProfile.runctx("asyncio.run(_run_job(conn, msg[1]))", globals(), {"conn": conn, "msg": msg, "asyncio": asyncio,
                                                                        "_run_job": _run_job},
                        os.path.join(prof, f"{msg[1]['run_id']}.prof"))
    else:
        asyncio.run(_run_job(conn, msg[1]))


async def _run_job(conn, job: dict) -> None:
    from .assembly import load
    from .run import Run, RunError, RunOptions, write_run
    from .study import compile_study
    from pathlib import Path
    loop = asyncio.get_running_loop()
    try:
        asm = load(job["spec"], job.get("model_opts"))
        c = compile_study(job["study"], asm.seat_map, asm.instance_ids, job.get("overrides")) if job.get("study") else None
    except Exception as e:  # the parent compiled it already; this is belt and braces
        conn.send(("done", {"run_id": job["run_id"], "status": "error", "error": {"message": str(e), "kind": "validation"},
                            "checks": [], "duration_s": 0, "frames": 0, "series": {}, "requirements": [], "notes": []}))
        return

    async def notify(method: str, params: dict) -> None:
        conn.send(("notify", method, params))

    r = Run(job["run_id"], asm.built, c, asm.seats, job.get("surfaces", []), RunOptions(**job["opts"]), notify,
            faces=asm.faces)

    def on_cmd() -> None:
        while conn.poll():
            try:
                kind, rid, name, args = conn.recv()
            except EOFError:
                r.stop("the service went away")
                return
            try:
                if name == "pause":
                    r.pause()
                    res: Any = {"ok": True}
                elif name == "resume":
                    r.resume()
                    res = {"ok": True}
                elif name == "stop":
                    r.stop(args.get("reason"))
                    res = {"ok": True}
                elif name == "step":
                    res = {"ok": True, "steps": r.step_once(args.get("exchanges", 1))}
                elif name == "input":
                    res = r.submit_input(args)
                elif name == "inputs":
                    res = r.submit_inputs(args["inputs"])
                elif name == "drag":
                    res = r.drag_paused(args)
                elif name == "poses":
                    res = r.current_poses()
                else:
                    raise RunError(f"unknown command {name!r}", "internal")
                conn.send(("reply", rid, res, None))
            except RunError as e:
                conn.send(("reply", rid, None, {"message": str(e), "kind": e.kind}))

    loop.add_reader(conn.fileno(), on_cmd)
    try:
        res = await r.execute()
    except RunError as e:
        res = {"run_id": job["run_id"], "status": "error", "error": {"message": str(e), "kind": e.kind},
               "checks": [], "duration_s": 0, "frames": 0, "series": {}, "requirements": [], "notes": []}
    except Exception as e:
        res = {"run_id": job["run_id"], "status": "error", "error": {"message": f"{type(e).__name__}: {e}", "kind": "internal"},
               "checks": [], "duration_s": 0, "frames": 0, "series": {}, "requirements": [], "notes": []}
    finally:
        loop.remove_reader(conn.fileno())
    if job.get("runs_dir") and "_poses" in res:
        try:
            write_run(Path(job["runs_dir"]) / job["run_id"], res)
            from .records import write_shapes
            write_shapes(Path(job["runs_dir"]) / job["run_id"], job["spec"].get("instances", []))
            res["recorded"] = True
        except OSError as e:
            res.setdefault("notes", []).append(f"could not record the run: {e}")
    conn.send(("done", {k: v for k, v in res.items() if not k.startswith("_")}))


def rss_mb(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def run_memory_mb() -> float:
    return float(os.environ.get("ANVIL_MOTION_RUN_MB", "1024"))
