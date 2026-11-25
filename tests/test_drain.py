"""F11: a service restart must not lose runs. SIGTERM lets batch runs finish, stops live ones,
records them as interrupted, refuses new work, and motion.status shows what is running."""
import asyncio
import copy
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from websockets.asyncio.client import connect

from test_server import Client, free_port

SPEC = Path(__file__).resolve().parents[1] / "examples" / "servo-arm.json"


def test_sigterm_drains(tmp_path):
    spec = json.loads(SPEC.read_text())
    st = copy.deepcopy(spec["studies"][0])
    st["time"] = {"end": "120 s", "dt": "1 ms"}  # a few s of work as a batch run, so the drain outlasts the checks below
    spec["studies"] = [st]
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(spec))
    port = free_port()
    env = {**os.environ, "ANVIL_MOTION_HOME": str(tmp_path / "home"), "ANVIL_MOTION_DRAIN_S": "20"}
    proc = subprocess.Popen([sys.executable, "-m", "anvil_motion.cli", "serve", "--port", str(port)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            try:
                import socket
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

        async def main():
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(sp), runs_dir=str(tmp_path / "rec"))
                batch = (await c.call("run.start", study="hold", realtime=False))["result"]["run_id"]
                live = (await c.call("run.start", study="hold", realtime=True))["result"]["run_id"]
                await asyncio.sleep(0.3)
                stt = (await c.call("motion.status"))["result"]
                assert stt["busy"] and {r["run_id"] for r in stt["active_runs"]} == {batch, live}, stt
                cli = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "status", "--url", f"ws://127.0.0.1:{port}"],
                                     capture_output=True, text=True)
                assert cli.returncode == 3 and "BUSY" in cli.stdout, cli
                proc.send_signal(signal.SIGTERM)
                await asyncio.sleep(0.3)
                refused = await c.call("run.start", study="hold", realtime=False)
                assert "restarting" in refused["error"]["message"], refused
                done = {}
                while len(done) < 2:
                    m = await c.wait_any(("motion.done",), timeout=30)
                    done[m["params"]["run_id"]] = m["params"]["status"]
                return batch, live, done
        batch, live, done = asyncio.run(main())
        assert done[batch] == "ok", done  # the batch run finished during the drain
        assert done[live] == "interrupted", done
        from anvil_motion.records import read_result
        rec = read_result(tmp_path / "rec" / live)
        assert rec["status"] == "interrupted" and any("service restart" in n for n in rec["notes"]), rec["notes"]
        assert proc.wait(30) == 0
        print("\ndrain: batch ok, live interrupted and recorded; new work refused while draining")
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        print("service output:\n" + (proc.stdout.read() or "")[-3000:])
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
