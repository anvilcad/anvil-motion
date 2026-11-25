"""A run that passes its memory budget fails alone; the service and other runs carry on
(exo-trial 2026-11-25: one study's series OOM-killed the whole service)."""
import asyncio
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from websockets.asyncio.client import connect

from test_server import Client, free_port

SPEC = Path(__file__).resolve().parents[1] / "examples" / "servo-arm.json"


def test_over_budget_run_fails_alone(tmp_path):
    spec = json.loads(SPEC.read_text())
    big = copy.deepcopy(spec["studies"][0])
    big["id"] = "big"
    big["time"] = {"end": "120 s", "dt": "0.1 ms"}  # 1.2 M steps: ~100 MB of arrays, over a 150 MB child budget
    small = copy.deepcopy(spec["studies"][0])
    small["id"] = "small"
    small["time"] = {"end": "1 s", "dt": "1 ms"}
    spec["studies"] = [big, small]
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(spec))
    port = free_port()
    env = {**os.environ, "ANVIL_MOTION_HOME": str(tmp_path / "home"), "ANVIL_MOTION_RUN_MB": "150"}
    proc = subprocess.Popen([sys.executable, "-m", "anvil_motion.cli", "serve", "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

        async def main():
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(sp), runs_dir=str(tmp_path / "rec"))
                t0 = time.perf_counter()
                big_id = (await c.call("run.start", study="big", realtime=False))["result"]["run_id"]
                first = await c.wait_any(("motion.frame",), timeout=10)
                first_ms = 1e3 * (time.perf_counter() - t0)
                small_id = (await c.call("run.start", study="small", realtime=False))["result"]["run_id"]
                done = {}
                while len(done) < 2:
                    m = await c.wait_any(("motion.done",), timeout=120)
                    done[m["params"]["run_id"]] = m["params"]
                st = (await c.call("motion.status"))["result"]
                return big_id, small_id, done, st, first_ms
        big_id, small_id, done, st, first_ms = asyncio.run(main())
        assert done[big_id]["status"] == "error" and "exceeded its memory budget" in done[big_id]["error"]["message"], done[big_id]
        assert done[small_id]["status"] == "ok", done[small_id]
        assert proc.poll() is None and not st["busy"]  # the service is alive and idle
        print(f"\nisolation: big run stopped ({done[big_id]['error']['message'][:70]}...); small run ok; service alive; "
              f"first frame {first_ms:.0f} ms")
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
