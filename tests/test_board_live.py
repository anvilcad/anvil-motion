"""A pushbutton pressed live reaches the firmware within one exchange; the firmware's serial
line and the servo's new target come back in frames. Needs circuitsd on 7880 with arduino-cli."""
import asyncio
import json
import socket
import time
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from anvil_motion.server import Service
from test_server import Client, free_port

SPEC = Path(__file__).resolve().parents[1] / "examples" / "button-servo" / "button-servo.json"


def circuits_up():
    try:
        socket.create_connection(("127.0.0.1", 7880), 0.5).close()
        return SPEC.exists()
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not circuits_up(), reason="needs circuitsd on 7880 and examples/button_servo.py run once")


def test_button_reaches_firmware_and_back(tmp_path):
    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(SPEC), runs_dir=str(tmp_path / "rec"))
                st = (await c.call("run.start", study="button", interactive=True))["result"]
                assert st["board_inputs"][0]["part"] == "btn", st["board_inputs"]
                serial, t_press, seen_serial, seen_target = "", None, None, None
                while True:
                    m = await c.wait_any(("motion.frame", "motion.done"), timeout=30)
                    if m["method"] == "motion.done":
                        break
                    f = m["params"]
                    if t_press is None and f["t_sim"] > 0.5:
                        t_press = time.perf_counter()
                        r = await c.call("run.input", run_id=st["run_id"], part="btn", control="pressed", value=True)
                        assert r["result"]["queued"], r
                    serial += (f.get("firmware") or {}).get("serial", "")
                    if t_press and seen_serial is None and "pressed" in serial:
                        seen_serial = time.perf_counter() - t_press
                    if t_press and seen_target is None and f["values"].get("theta_t", 0) > 1.5:
                        seen_target = time.perf_counter() - t_press
                res = (await c.call("run.result", run_id=st["run_id"]))["result"]
                log = [e for e in res["inputs"] if e["kind"] == "board"]
                th = res["series"]["theta_t"]
                k = next(i for i, v in enumerate(th["v"]) if v > 1.5)
                lag_sim = th["t"][k] - log[0]["t_sim"]
                print(f"\nbutton: applied at t_sim {log[0]['t_sim']:.3f} s; the servo target moved {lag_sim * 1e3:.1f} ms "
                      f"(simulated) later; on screen: serial 'pressed' after {seen_serial * 1e3:.0f} ms, target after "
                      f"{seen_target * 1e3:.0f} ms (wall)")
                assert seen_serial is not None and seen_serial < 0.1
                assert seen_target is not None and seen_target < 0.1
    asyncio.run(main())
