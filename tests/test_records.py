"""Recorded runs on disk (exo-trial batch 12: 24 runs took 1.4 GB and filled the root disk)."""
import json
import os
import subprocess
import sys
import time

import numpy as np

from anvil_motion.records import list_runs, prune_plan, read_poses, read_result, write_run


def fake_result(n=1000, k=3):
    t = np.linspace(0, 1, n)
    return {"run_id": "r", "status": "ok", "checks": [{"name": "x", "status": "pass"}], "notes": ["n"],
            "series": {f"q{i}": {"unit": "m", "t": t.tolist(), "v": (np.sin(t * (i + 1))).tolist()} for i in range(k)},
            "_poses": (["a", "b"], np.random.default_rng(0).random((n, 14)).astype(np.float32), t.astype(np.float32))}


def test_round_trip_and_old_format(tmp_path):
    r = fake_result()
    write_run(tmp_path / "r1", r)
    back = read_result(tmp_path / "r1")
    assert back["status"] == "ok" and back["checks"] == r["checks"]
    for name, s in r["series"].items():
        assert back["series"][name]["v"] == s["v"] and back["series"][name]["t"] == s["t"]  # float64: exact
    insts, P, T = read_poses(tmp_path / "r1")
    assert insts == ["a", "b"] and P.shape == (1000, 14) and np.allclose(T, r["_poses"][2])
    (tmp_path / "old").mkdir()  # before records.py: everything in series.json
    body = {k: v for k, v in r.items() if not k.startswith("_")}
    (tmp_path / "old" / "series.json").write_text(json.dumps(body))
    assert read_result(tmp_path / "old")["series"]["q1"]["v"] == r["series"]["q1"]["v"]
    old = (tmp_path / "old" / "series.json").stat().st_size
    new = (tmp_path / "r1" / "series.bin").stat().st_size + (tmp_path / "r1" / "result.json").stat().st_size
    print(f"\n1000 samples x 3 series: series.json {old // 1024} kB -> series.bin + result.json {new // 1024} kB")
    assert new < old / 1.5


def test_list_and_prune(tmp_path):
    runs = tmp_path / ".anvil-motion" / "p" / "runs"
    for i in range(5):
        write_run(runs / f"r{i}", fake_result(100))
        os.utime(runs / f"r{i}", (time.time() - (5 - i) * 86400,) * 2)
    rows = list_runs(runs)
    assert [r["run_id"] for r in rows] == [f"r{i}" for i in range(5)] and all(r["bytes"] > 0 for r in rows)
    assert [r["run_id"] for r in prune_plan(rows, keep=2)] == ["r0", "r1", "r2"]
    assert [r["run_id"] for r in prune_plan(rows, older_than_s=3.5 * 86400)] == ["r0", "r1"]
    cli = [sys.executable, "-m", "anvil_motion.cli", "runs"]
    out = subprocess.run(cli + ["list", str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0 and "5 runs" in out.stdout, out
    dry = subprocess.run(cli + ["prune", str(tmp_path), "--keep", "2", "--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and "would delete 3" in dry.stdout and (runs / "r0").exists(), dry
    no_tty = subprocess.run(cli + ["prune", str(tmp_path), "--keep", "2"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert no_tty.returncode == 1 and (runs / "r0").exists(), no_tty  # nothing deleted without a confirmation
    yes = subprocess.run(cli + ["prune", str(tmp_path), "--keep", "2", "--yes"], capture_output=True, text=True)
    assert yes.returncode == 0 and sorted(p.name for p in runs.iterdir()) == ["r3", "r4"], yes


def test_unknown_format_is_refused(tmp_path):
    import pytest
    from anvil_motion.records import RecordFormatError
    write_run(tmp_path / "r", fake_result(10))
    f = tmp_path / "r" / "series.bin"
    raw = f.read_bytes()
    n = int.from_bytes(raw[:4], "little")
    hdr = json.loads(raw[4:4 + n])
    assert hdr["format"] == 1
    hdr["format"] = 2
    h2 = json.dumps(hdr).encode()
    f.write_bytes(len(h2).to_bytes(4, "little") + h2 + raw[4 + n:])
    with pytest.raises(RecordFormatError, match="format 2"):
        read_result(tmp_path / "r")
