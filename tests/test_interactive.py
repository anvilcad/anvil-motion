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
