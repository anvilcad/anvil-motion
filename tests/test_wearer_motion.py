"""The wearer against measurement (CR-motion-4 6.2): recorded walking played through the body has to
reproduce the force plates of the same trial, from the body's own mass distribution.

Data: Reznick et al. 2021 (CC0), 5 participants, 10 s of treadmill walking each, converted by
scripts/reznick_clip.py. No tuning: the body is ANSUR p50 scaled to each subject's thigh and shank.
"""

from __future__ import annotations

import numpy as np
import pytest

from anvil_motion.wearer import build, clips, load, play

WALKS = [c for c in clips.available() if c.startswith("reznick-") and "-walk-" in c]


def test_there_are_five_subjects():
    assert len({c.split("-")[1] for c in WALKS}) >= 5


@pytest.fixture(scope="module", params=WALKS)
def checked(request):
    c = clips.load(request.param)
    b = build(load(c.meta["profile"]))
    return c, b, play.grf_check(b, c), play.grf_check(b, c, com=c.root_pos)


def test_vertical_grf_matches_the_plates(checked):
    """Bars from the spec: vertical RMS < 0.10 BW, step peaks within 10 %. Measured when written:
    RMS 0.019-0.044 BW and peaks within 2.9 % over five subjects (6 Hz low-pass on both)."""
    c, _b, r, _p = checked
    assert r["rms_bw"] < 0.10, r["rms_bw"]
    assert abs(r["peak_error"]) < 0.10, r["peak_error"]


def test_mass_distribution_matters_fore_aft(checked):
    """The vertical check cannot tell a good mass distribution from a bad one: all the mass at the
    pelvis also passes it (pelvis bounce dominates). Fore-aft, the swinging legs move mass, so the body
    has to beat a pelvis point mass clearly. Measured: 0.42-0.59 of its error. The residual (about 70 %
    of the fore-aft signal's spread) is attributed to the missing upper body: this marker set has no
    arm or trunk markers."""
    _c, _b, r, p = checked
    assert r["rms_bw_xyz"][0] < 0.7 * p["rms_bw_xyz"][0], (r["rms_bw_xyz"], p["rms_bw_xyz"])


def test_retargeted_joint_centres_follow_the_markers(checked):
    """Knee and ankle centres of the posed body against the marker-derived centres. Measured when written:
    knee 8-15 mm, ankle 13-45 mm RMS (AB05's left ankle is the worst). The hips are placed from the same
    markers (Harrington centres, their separation in the profile), so they agree to 0 mm."""
    c, b, _r, _p = checked
    rt = play.retarget_check(b, c)
    for side in "rl":
        assert rt[f"hip_{side}"]["rms_mm"] < 2
        assert rt[f"knee_{side}"]["rms_mm"] < 20
        assert rt[f"ankle_{side}"]["rms_mm"] < 50


def test_clip_metadata_carries_licence_and_assumptions():
    for cid in WALKS:
        m = clips.load(cid).meta
        assert m["licence"] == "CC0"
        assert m["assumptions"] and m["citation"]


def test_sample_interpolates_and_holds():
    c = clips.load(WALKS[0])
    p, q, j = c.sample(c.t[3] + 0.005)
    assert np.allclose(p, 0.5 * (c.root_pos[3] + c.root_pos[4]), atol=1e-6)
    assert abs(np.linalg.norm(q) - 1) < 1e-12
    p_end, _, _ = c.sample(1e9)
    assert np.allclose(p_end, c.root_pos[-1])


def test_stair_and_sit_stand_clips_exist_with_their_rise():
    up, down = clips.load("reznick-AB01-stairs25-up-1"), clips.load("reznick-AB01-stairs25-down-1")
    assert up.root_pos[-1, 2] - up.root_pos[0, 2] > 0.4  # 0.55 m measured
    assert down.root_pos[-1, 2] - down.root_pos[0, 2] < -0.4
    assert up.grf_bw is None  # Reznick: no plates on the stairs
    assert up.meta["licence"] == "CC0"


def test_sit_stand_vertical_force_is_within_the_bars_but_proves_little():
    """Seat plus feet plates against the body: vertical RMS 0.034 BW and the peak -9.5 % (measured). A pelvis
    point mass does as well, because the trunk's forward lean, which dominates a sit-to-stand, is not in this
    marker set: the trunk is held upright. So this clip checks the pipeline, not the mass distribution."""
    c = clips.load("reznick-AB01-sit-stand-1")
    b = build(load(c.meta["profile"]))
    r = play.grf_check(b, c)
    assert r["rms_bw"] < 0.10
    assert abs(r["peak_error"]) < 0.10


def test_cmu_squat_reaches_hemmerichs_heels_up_depth():
    """CMU 13_29's squats are heels-up (the ankles rise about 45 mm and the ankle plantarflexes). Hemmerich
    et al. 2006: heels-up squat knee flexion 157 +- 6 deg (n = 30). The clip's peak (150 deg) lies within
    2 SD of it."""
    c = clips.load("cmu-13_29-squat")
    knee = np.degrees(np.maximum(c.q[:, c.channels.index("knee_flex_r")], c.q[:, c.channels.index("knee_flex_l")]))
    assert 157 - 2 * 6 <= knee.max() <= 157 + 2 * 6, knee.max()
    assert "resold" in c.meta["licence"] and c.grf_bw is None


def test_cmu_kneel_is_a_half_kneel_and_says_so():
    """CMU's only kneel (23_03, subject B, comforting a seated person) peaks at about 125 deg of knee flexion,
    not the 161 deg of a full kneel (PMC8961915): the full-depth test is a pose, not this clip."""
    c = clips.load("cmu-23_03-kneel")
    knee = np.degrees(np.maximum(c.q[:, c.channels.index("knee_flex_r")], c.q[:, c.channels.index("knee_flex_l")]))
    assert 110 < knee.max() < 140
    b = build(load("ansur2-male-p50"))
    f = play.frames(b, c, ("knee_r", "knee_l"))
    low = min(f["sites"]["knee_r"][:, 2].min(), f["sites"]["knee_l"][:, 2].min())
    assert low < 0.10  # a knee goes down to the floor (its centre 66 mm up, measured)
