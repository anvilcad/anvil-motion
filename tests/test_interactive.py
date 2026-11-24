"""Live control (CONTRACT 55): a study control changed mid-run, its latency, and a replay that
reproduces the run exactly from the recorded input timeline."""
import asyncio
import copy
import json
import time
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from anvil_motion.server import Service
from test_run import SERVO, arm_spec
from test_server import Client, free_port


def spec():
    st = copy.deepcopy(SERVO)
    st["id"] = "steer"
    st["constants"] = [{"name": "tau_stall", "value": "1.5 N*m", "source": "test"}]
    st["controls"] = [{"name": "target", "unit": "deg", "range": [-90, 90], "default": 0, "label": "Target"}]
    st["quantities"].append({"name": "ang", "kind": "scalar", "unit": "rad"})
    st["equations"] = [{"id": "pd", "kind": "algebraic",
                        "expr": "tau = clamp(Kp*(control(\"target\") - angle(arm/block)) - Kd*omega(arm/block), -tau_stall, tau_stall)"},
                       {"id": "a", "kind": "algebraic", "expr": "ang = angle(arm/block)"}]
    st["requirements"] = []
    st["time"] = {"end": "1.2 s", "dt": "1 ms"}
    return {**arm_spec(), "studies": [st]}


def test_live_control_latency_and_replay(tmp_path):
    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                c = Client(ws)
                await c.call("assembly.load", spec=spec(), runs_dir=str(tmp_path / "rec"))
                st = (await c.call("run.start", study="steer", interactive=True))["result"]
                assert st["controls"][0]["name"] == "target"
                await asyncio.sleep(0.3)
                t_send = time.perf_counter()
                r = await c.call("run.input", run_id=st["run_id"], control="target", value=-30)
                assert r["result"]["queued"], r
                seen = None
                while True:
                    m = await c.wait_any(("motion.frame", "motion.done"), timeout=10)
                    if m["method"] == "motion.done":
                        break
                    if seen is None and m["params"].get("inputs_applied"):
                        seen = time.perf_counter() - t_send
                res = (await c.call("run.result", run_id=st["run_id"]))["result"]
                ang = res["series"]["ang"]["v"]
                log = res["inputs"]
                print(f"\nlive control: applied at t_sim {log[0]['t_sim']:.3f} s, shown in a frame {seen * 1e3:.1f} ms "
                      f"(wall) after run.input; final angle {ang[-1]:.4f} rad")
                assert seen is not None and seen < 0.1  # the 100 ms bar
                assert abs(ang[-1] + 0.5236) < 0.09  # it swung to -30 deg (PD droop under gravity included)
                # replay: the same inputs at the same steps give the same run, exactly
                rp = (await c.call("run.start", study="steer", realtime=False, replay_inputs=st["run_id"]))["result"]
                assert rp["inputs_replayed"] == 1
                await c.wait_any(("motion.done",), timeout=30)
                res2 = (await c.call("run.result", run_id=rp["run_id"]))["result"]
                assert res2["series"]["ang"]["v"] == ang, "replay differs"
                assert res2["inputs"][0]["step"] == log[0]["step"]
    asyncio.run(main())


def test_batch_step_and_replay_after_a_change(tmp_path):
    sp = spec()
    sp["studies"][0]["controls"].append({"name": "gain", "unit": "1", "range": [0, 2], "default": 1})
    sp["studies"][0]["equations"][0]["expr"] = sp["studies"][0]["equations"][0]["expr"].replace(
        "Kp*(", "control(\"gain\")*Kp*(")

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec=sp, runs_dir=str(tmp_path / "rec"))
                st = (await c.call("run.start", study="steer", interactive=True))["result"]
                await asyncio.sleep(0.2)
                await c.call("run.pause", run_id=st["run_id"])
                await asyncio.sleep(0.05)
                # a batch lands as one: both controls at the same step
                r = (await c.call("run.input", run_id=st["run_id"],
                                  inputs=[{"control": "target", "value": 20}, {"control": "gain", "value": 5}]))["result"]
                assert r["count"] == 2 and r["clamped"] == ["gain"], r
                # step two exchanges (2 x 5 ms of physics) while paused
                before = None
                for m in c.notes[::-1]:
                    if m.get("method") == "motion.frame":
                        before = m["params"]["t_sim"]
                        break
                s = (await c.call("run.step", run_id=st["run_id"], exchanges=2))["result"]
                assert s["steps"] == 10
                m = await c.wait_any(("motion.frame",), timeout=5)
                while not m["params"].get("stepped"):
                    m = await c.wait_any(("motion.frame",), timeout=5)
                await c.call("run.resume", run_id=st["run_id"])
                await c.wait_any(("motion.done",), timeout=10)
                res = (await c.call("run.result", run_id=st["run_id"]))["result"]
                applied = res["inputs"]
                assert len(applied) == 2 and applied[0]["step"] == applied[1]["step"]
                assert applied[1]["value_si"] == 2.0  # clamped to the range
                # replay after a change (dt 1 ms -> 0.5 ms): same inputs at the same simulated time
                sp2 = copy.deepcopy(sp)
                sp2["studies"][0]["time"]["dt"] = "0.5 ms"
                await c.call("assembly.load", spec=sp2, runs_dir=str(tmp_path / "rec"))
                rp = (await c.call("run.start", study="steer", realtime=False, replay_inputs=st["run_id"]))["result"]
                await c.wait_any(("motion.done",), timeout=30)
                res2 = (await c.call("run.result", run_id=rp["run_id"]))["result"]
                t0 = applied[0]["t_sim"]
                assert all(abs(e["t_sim"] - t0) <= 0.0005 + 1e-9 for e in res2["inputs"]), (t0, res2["inputs"])
                print(f"\nbatch applied at step {applied[0]['step']} (t {t0:.3f} s); replay at dt 0.5 ms applied at "
                      f"t {res2['inputs'][0]['t_sim']:.4f} s; final angle {res['series']['ang']['v'][-1]:.4f} vs "
                      f"{res2['series']['ang']['v'][-1]:.4f} rad")
    asyncio.run(main())


def test_convergence_rerun_replays_the_live_inputs(tmp_path):
    """anvil-19: a live input in the first 0.5 s made exchange_convergence fail at 83.6 %, because
    the rerun did not have the input. The same happens with time_convergence on a study control."""
    sp = spec()
    sp["studies"][0]["checks"] = ["units", "energy_balance", "time_convergence"]

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec=sp, runs_dir=str(tmp_path / "rec"))
                st = (await c.call("run.start", study="steer", interactive=True))["result"]
                await asyncio.sleep(0.15)
                await c.call("run.input", run_id=st["run_id"], control="target", value=-40)
                done = await c.wait_any(("motion.done",), timeout=30)
                tc = next(x for x in done["params"]["checks"] if x["name"] == "time_convergence")
                print(f"\ntime_convergence with a live input: {tc['status']}: {tc['detail']}")
                assert tc["status"] == "pass", tc
    asyncio.run(main())
