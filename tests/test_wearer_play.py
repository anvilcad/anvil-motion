"""Clip playback inside a run (CR-motion-4 M2): the body follows recorded walking and the run reports the
effort and the support it took."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from anvil_motion.assembly import load
from anvil_motion.run import Run, RunOptions
from anvil_motion.study import compile_study

G = 9.80665
CLIP = "reznick-AB01-walk-1x2"


def play(seconds: float, **motion):
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "root": "driven",
                                                          "motion": {"clip": CLIP, **motion}}})
    st = {"id": "walk", "kind": "motion", "time": {"end": f"{seconds} s", "dt": "1 ms"},
          "controls": [{"name": "speed", "unit": "1", "range": [0, 2], "default": 0.5}]}
    c = compile_study(st, a.seat_map, a.instance_ids)
    r = asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
    return a, r


@pytest.fixture(scope="module")
def walk12():
    return play(12.0)


def test_runs_clean_across_a_loop(walk12):
    """12 s crosses the loop point (the clip plays about 8 s per cycle). Without the crossfade the support
    force spiked to 179 kN at the wrap; without splining, the knee drive hit 700 N*m with no contact at all."""
    a, r = walk12
    assert r["status"] == "ok", [(k["name"], k["detail"]) for k in r["checks"] if k["status"] == "fail"]
    S = r["series"]
    t_clip = np.array(S["wearer.clip_t"]["v"])
    assert (np.diff(t_clip) < -1).any(), "no loop wrap in the run"
    bw = a.built.wearer.mass * G
    sz = np.array(S["wearer.support_force_z"]["v"])
    assert abs(np.median(sz) / bw - 1) < 0.03  # 0.99 measured
    assert sz.max() < 1.6 * bw and sz.min() > 0.5 * bw  # 1.27 and 0.79 measured
    for j in ("knee_flex_r", "hip_flex_r", "ankle_r", "knee_flex_l"):
        assert np.abs(S[f"wearer.moment:{j}"]["v"]).max() < 60.0, j  # swing leg only: no foot contact


def test_energy_balance_covers_the_suit_not_the_clip(walk12):
    _a, r = walk12
    assert any("energy_balance covers the suit" in n for n in r["notes"])
    assert any("plays reznick-AB01-walk-1x2 (CC0)" in n for n in r["notes"])


def test_speed_follows_a_study_control():
    _a, r = play(2.0, speed="control:speed", loop=False)
    t_clip = np.array(r["series"]["wearer.clip_t"]["v"])
    assert (t_clip[-1] - t_clip[0]) == pytest.approx(0.5 * 2.0, abs=0.01)


def test_playing_a_clip_needs_a_driven_root():
    from anvil_motion.run import RunError
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "motion": {"clip": CLIP}}})
    c = compile_study({"id": "w", "kind": "motion", "time": {"end": "0.1 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    with pytest.raises(RunError, match="driven"):
        asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
