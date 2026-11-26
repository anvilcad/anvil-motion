"""trial2: render a recorded run to video (their top deliverable had no anvil route)."""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from shapes import ALU, box, bore_y, pin_y, stop_y  # noqa: E402

from test_server import Client, free_port  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def spec():
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    return {"instances": [block, arm], "surfaces": [],
            "studies": [{"id": "fall", "kind": "motion", "time": {"end": "0.3 s"}}]}


def test_run_render_makes_a_video(tmp_path):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    f = tmp_path / "s.json"
    f.write_text(json.dumps(spec()))

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec_file=str(f), runs_dir=str(tmp_path / "rec"))
                rid = (await c.call("run.start", study="fall", realtime=False))["result"]["run_id"]
                await c.wait_any(("motion.done",), timeout=60)
                task = asyncio.create_task(c.call("run.render", run_id=rid, speed=0.5, size="640x360"))
                r = await task
                # the anvil CLI's form: {run_id, out: <absolute .mp4 path>}
                r2 = await c.call("run.render", run_id=rid, out=str(tmp_path / "cli.mp4"), size="320x180")
                assert "result" in r2 and Path(r2["result"]["mp4"]) == tmp_path / "cli.mp4" and (tmp_path / "cli.mp4").exists(), r2
                return rid, r
    rid, r = asyncio.run(main())
    if "error" in r and "EGL" in r["error"]["message"]:
        pytest.skip(f"no EGL on this machine: {r['error']['message'][:120]}")
    assert "result" in r, r
    res = r["result"]
    mp4 = Path(res["mp4"])
    assert mp4 == tmp_path / "rec" / rid / "video.mp4" and mp4.exists()
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True)
    w, h, n = probe.stdout.strip().split(",")
    print(f"\nrender: {res['frames']} frames on the {res['gl']} in {res['wall_s']} s ({res['ms_per_frame']} ms/frame); "
          f"ffprobe {w}x{h}, {n} frames")
    assert (int(w), int(h)) == (640, 360) and int(n) == res["frames"] == 19  # 0.3 s at half speed, 30 fps, both ends


def test_old_runs_say_why_they_cannot_render(tmp_path):
    from anvil_motion.records import write_run
    import numpy as np
    t = np.linspace(0, 0.1, 5)
    write_run(tmp_path / "r", {"status": "ok", "series": {}, "_poses": (["a"], np.zeros((5, 7), np.float32), t.astype(np.float32))})
    out = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "render", str(tmp_path / "r"), "--mp4", str(tmp_path / "x.mp4")],
                         capture_output=True, text=True)
    assert out.returncode == 1 and "no shapes.bin" in out.stderr and "run the study again" in out.stderr, out


def test_a_coloured_context_body_is_opaque():
    """trial2: a context body given a colour still rendered translucent."""
    import numpy as np
    from anvil_motion.render import _scene_xml
    shp = lambda **kw: {"vertices": np.zeros((4, 3)) + np.eye(4, 3), "triangles": np.array([[0, 1, 2]]), **kw}
    xml = _scene_xml([shp(context=True, color=[1, 0, 0]), shp(context=True), shp(context=True, color=[0, 1, 0, 0.3])],
                     (64, 64), None, 0.1)
    assert 'rgba="1.0 0.0 0.0 1.0"' in xml or 'rgba="1 0 0 1.0"' in xml or 'rgba="1.0 0.0 0.0 1"' in xml, xml[:600]
    assert "0.55" in xml  # uncoloured scenery stays translucent
    assert " 0.3\"" in xml  # an explicit alpha is kept


def test_show_names_what_the_run_has(tmp_path):
    from anvil_motion.records import write_run, write_shapes
    import numpy as np
    sp = spec()
    t = np.linspace(0, 0.1, 5)
    write_run(tmp_path / "r", {"status": "ok", "series": {"th": {"unit": "rad", "t": t.tolist(), "v": [0.0] * 5}},
                               "_poses": (["block", "arm"], np.tile(np.array([0, 0, 0, 1, 0, 0, 0], np.float32), (5, 2)),
                                          t.astype(np.float32))})
    write_shapes(tmp_path / "r", sp["instances"])
    out = subprocess.run([sys.executable, "-m", "anvil_motion.cli", "render", str(tmp_path / "r"), "--mp4",
                          str(tmp_path / "x.mp4"), "--show", "nope"], capture_output=True, text=True)
    assert out.returncode == 1 and "no series nope" in out.stderr and "it has th" in out.stderr, out
