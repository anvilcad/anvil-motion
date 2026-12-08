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
    assert (t_clip[-1] - t_clip[0]) == pytest.approx(0.5 * 2.0, abs=0.01)  # constant control: no filter lag


def test_playing_a_clip_needs_a_driven_root():
    from anvil_motion.run import RunError
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "motion": {"clip": CLIP}}})
    c = compile_study({"id": "w", "kind": "motion", "time": {"end": "0.1 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    with pytest.raises(RunError, match="driven"):
        asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())


def test_blend_two_speeds_by_gait_phase():
    """0.8 and 1.2 m/s walks of one subject, mixed half and half: the cadence lands between theirs (stride
    1.32 and 1.16 s measured from their heel strikes), and nothing kicks: the feet are at the same point of
    their stride in both clips."""
    a, r = play(8.0, clip="reznick-AB01-walk-0x8", blend_with="reznick-AB01-walk-1x2", blend="control:speed")
    # the speed control's default is 0.5, used here as the blend (and speed stays 1)
    assert r["status"] == "ok", [(k["name"], k["detail"]) for k in r["checks"] if k["status"] == "fail"]
    bw = a.built.wearer.mass * G
    sz = np.array(r["series"]["wearer.support_force_z"]["v"])
    assert sz.max() < 1.6 * bw and sz.min() > 0.5 * bw
    knee = np.array(r["series"]["wearer.moment:knee_flex_r"]["v"])
    assert np.abs(knee).max() < 60


def test_blend_refuses_clips_of_different_tasks():
    from anvil_motion.run import RunError
    with pytest.raises(RunError, match="one task"):
        play(0.2, blend_with="reznick-AB01-stairs25-up-1", blend=0.5)


def test_moving_the_blend_live_does_not_kick():
    """The blend control jumped from 0 to 1 mid-walk (a stick slammed over): the pose follows with a 0.3 s lag,
    so the support stays physiological. Driven directly, step by step, as run.py does."""
    import mujoco

    from anvil_motion.wearer_drive import WearerDriver
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "root": "driven"}})
    m = a.built.model
    m.opt.timestep = 1e-3
    d = mujoco.MjData(m)
    w = WearerDriver(a.built, m, d, {"clip": "reznick-AB01-walk-0x8", "blend_with": CLIP, "blend": "control:b"}, 1e-3)
    sup = []
    for i in range(4000):
        w.before_step({"b": 0.0 if i < 2000 else 1.0})
        mujoco.mj_step(m, d)
        sup.append(w.after_step()[-2])
    bw = a.built.wearer.mass * G
    assert max(sup) < 1.6 * bw and min(sup) > 0.5 * bw, (max(sup) / bw, min(sup) / bw)


def test_grab_a_joint_on_a_paused_run_and_resume():
    """Through the service and the run's own process: play, pause, pull the right ankle up and back (the
    knee bends), resume. The body holds the pull while paused; after resume the clip takes it back over
    0.5 s with no kick in the support force."""
    from anvil_motion.server import Service

    async def go():
        S = Service()
        await S.wearer_set("ansur2-male-p50")
        st = {"id": "walk", "kind": "motion", "time": {"end": "3 s", "dt": "1 ms"},
              "wearer": {"motion": {"clip": CLIP}}}
        r = await S.run_start(study=st, realtime=True, interactive=True)
        rid = r["run_id"]
        await asyncio.sleep(1.5)
        await S.run_pause(rid)
        # where the body is now (the clip's pelvis is wherever the treadmill had it): a pull with the pelvis
        # frozen reports every pose
        probe = await S.drag("wearer.pelvis", {"pos": [0, 0, 0]}, run_id=rid)
        p = np.array(probe["poses"]["wearer.pelvis"]["pos"])
        pulled = await S.drag("wearer.talus_r", {"pos": (p + [-0.35, -0.09, -0.48]).tolist()}, grab=[0, 0, 0],
                              run_id=rid)
        await S.run_resume(rid)
        while S.runs[rid]["result"] is None:
            await asyncio.sleep(0.1)
        return pulled, S.runs[rid]["result"]
    pulled, res = asyncio.run(go())
    assert pulled["residual"] < 0.05, pulled["residual"]
    assert pulled["joint_angles"]["wearer.knee_flex_r"] > 1.0  # the knee bent to reach (rad)
    assert res["status"] == "ok", [(k["name"], k["detail"]) for k in res["checks"] if k["status"] == "fail"]
    sz = np.array(res["series"]["wearer.support_force_z"]["v"])
    bw = 84.6 * G
    assert sz.max() < 2.0 * bw and sz.min() > 0.0, (sz.max() / bw, sz.min() / bw)


def test_a_wearer_without_a_clip_holds_its_pose():
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50"}})
    c = compile_study({"id": "s", "kind": "motion", "time": {"end": "1 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    run = Run("s", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces)
    r = asyncio.run(run.execute())
    assert r["status"] == "ok"
    knee = np.array(r["series"]["wearer.moment:knee_flex_r"]["v"])
    # holding a straight leg against gravity: the shank and foot hang, about no moment at the knee
    assert np.abs(knee).max() < 5.0
    assert any("holds its pose" in n for n in r["notes"])


def test_frames_carry_the_wearer_values():
    """anvil-d6: live plots read motion.frame values; the wearer's series were only in the result."""
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "root": "driven",
                                                          "motion": {"clip": CLIP}}})
    c = compile_study({"id": "w", "kind": "motion", "time": {"end": "0.5 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    frames = []

    async def notify(method, params):
        if method == "motion.frame":
            frames.append(params)
    asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), notify=notify, faces=a.faces).execute())
    v = frames[-1]["values"]
    assert {"wearer.clip_t", "wearer.support_force", "wearer.support_force_z"} == set(v)  # the cheap default
    frames.clear()
    asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False, stream=["wearer.moment:knee*"]),
                    notify=notify, faces=a.faces).execute())
    v = frames[-1]["values"]
    assert {"wearer.moment:knee_flex_r", "wearer.moment:knee_flex_l", "wearer.clip_t"} <= set(v)
    assert "wearer.moment:hip_flex_r" not in v


TRIAL2_STL = "/home/bodas/data/trial2/mech/cad/stl/"


def _suit(stiffness="high"):
    return {"origin": "kjc_l", "parts": [
        {"id": "cuff", "stl": TRIAL2_STL + "o2_cuff.stl", "carrier": "bushing:thigh_l", "mass": 1.145,
         "mass_source": "trial2 REPORT.md section 2", "stiffness": stiffness},
        {"id": "pack", "stl": [TRIAL2_STL + "o2_greave_u.stl", TRIAL2_STL + "o2_greave_l.stl", TRIAL2_STL + "rear.stl"],
         "carrier": "pin:cuff", "follow": "knee_flex_l"}]}


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_a_standing_wearer_holds_the_suits_weight_in_the_cuff():
    """Standing still, the bushing holds the suit's weight (cuff 1.145 kg declared + pack 1.493 kg from A356
    density x mesh volume) and the pin sits near the knee."""
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "suit": _suit()}})
    c = compile_study({"id": "s", "kind": "motion", "time": {"end": "2 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    r = asyncio.run(Run("s", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
    S = r["series"]
    mass = sum(p["mass"] for p in a.built.suit["parts"].values())
    assert S["wearer.cuff_force"]["unit"] == "N"
    # The bushing carries the weight and also balances the skin pushing the cuff out (it is drawn 19 mm into this
    # thigh), so its force lies between the weight and the weight plus that contact force.
    f, c = S["wearer.cuff_force"]["v"][-1], S["wearer.contact_force:cuff"]["v"][-1]
    assert mass * G * 0.98 <= f <= mass * G + c + 1.0, (f, mass * G, c)
    # standing, the only misalignment is the cuff's sag on its bushing: 2.4 mm down (weight / Kz) plus a small
    # pitch from the pack's moment, 4.1 mm at the shin point (measured)
    assert S["wearer.misalign:pack"]["v"][-1] < 0.006
    assert any("Sun, Bacek" in n for n in r["notes"])


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_suit_presets_and_meshes_through_the_service():
    from anvil_motion.server import Service

    async def go():
        S = Service()
        presets = await S.wearer_suits()
        g = await S.wearer_get(suit="trial2-o2")
        r = await S.wearer_set("ansur2-male-p50", suit="trial2-o2")
        return presets, g, r
    presets, g, r = asyncio.run(go())
    assert presets[0]["preset"] is True and "PRESET" in presets[0]["label"]
    ids = [p["id"] for p in g["suit"]]
    assert ids == ["suit.cuff", "suit.pack"]
    # the meshes are in the part frame: origin on the left knee centre, so the cuff spans the knee upwards
    V = np.array(g["suit"][0]["mesh"]["vertices"])
    assert V[:, 2].min() < 0.0 < V[:, 2].max() < 0.3
    assert "suit.cuff" in r["wearer"]["poses"]


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_suited_walk_has_stable_bare_skin_contact():
    """AB01 1.2 m/s, trial2-o2 at the high stiffness end, 3 s. The cuff is drawn 19 mm inside this thigh: the skin
    pushes it out against its bushing (clearance settles near -9 mm) at a few kPa, and nothing blows up. The first
    version, with the tissue's relaxation time as a dashpot, threw the cuff 2 m (c dt / m about 10)."""
    import json

    from anvil_motion.suit_model import SUITS
    suit = json.loads((SUITS / "trial2-o2.json").read_text())
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "root": "driven",
                                                          "motion": {"clip": CLIP}, "suit": suit}})
    c = compile_study({"id": "w", "kind": "motion", "time": {"end": "3 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    r = asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
    assert r["status"] == "ok", [(k["name"], k["detail"]) for k in r["checks"] if k["status"] == "fail"]
    S = r["series"]
    assert max(S["wearer.cuff_force"]["v"]) < 120  # 55 N measured
    cp = np.array(S["wearer.contact_pressure:cuff"]["v"])
    assert 1e3 < np.median(cp[len(cp) // 2:]) < 16e3  # 3.4 kPa measured, under the 16-34 kPa discomfort band
    cl = np.array(S["wearer.clearance:cuff"]["v"])
    assert -0.015 < np.median(cl[len(cl) // 2:]) < -0.003
    assert any("Zheng & Mak 1999" in n for n in r["notes"])


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_a_foam_layer_adds_thickness_inside_the_cuff():
    """Foam is optional (Bogdan: none on the first prototype). It sits between the shell and the skin, so a cuff drawn
    for bare skin (and already 19 mm into this thigh) gets TIGHTER with 10 mm of foam, even though the foam is softer
    than the tissue: the overlap grows by its thickness. Measured: 3.6 kPa bare, 25 kPa with the foam."""
    def peak(skin):
        a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50",
                                                              "suit": {**_suit(), "skin": skin}}})
        c = compile_study({"id": "s", "kind": "motion", "time": {"end": "1 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
        r = asyncio.run(Run("s", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
        return r["series"]["wearer.contact_pressure:cuff"]["v"][-1], r["notes"]
    bare, _ = peak(None)
    foamed, notes = peak({"foam": {"thickness": 0.010, "E": 100e3, "source": "test value"}})
    assert foamed > bare > 0
    assert any("foam layer: 10 mm" in n for n in notes)


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_run_start_says_what_a_suited_run_simulates():
    from anvil_motion.suit_run import SETTLE_S, static_notes
    notes = static_notes("trial2-o2")
    assert any("contact IS simulated" in n and "bare skin" in n for n in notes)
    assert any("not simulated" in n and "overshoe" in n for n in notes)
    assert any("high end" in n for n in notes) and SETTLE_S >= 0.3


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_run_start_declares_every_wearer_series_it_streams():
    """anvil-d6: contact_force/contact_pressure were streamed and stored but not in run.start's series list."""
    from anvil_motion.server import Service

    async def go():
        S = Service()
        await S.wearer_set("ansur2-male-p50", suit="trial2-o2")
        st = {"id": "walk", "kind": "motion", "time": {"end": "0.2 s", "dt": "1 ms"},
              "wearer": {"motion": {"clip": CLIP}}}
        r = await S.run_start(study=st, realtime=False)
        while S.runs[r["run_id"]]["result"] is None:
            await asyncio.sleep(0.1)
        return r, S.runs[r["run_id"]]["result"]
    r, res = asyncio.run(go())
    declared = {s["name"] for s in r["series"] if s["name"].startswith("wearer.")}
    stored = {k for k in res["series"] if k.startswith("wearer.")}
    assert stored <= declared, stored - declared
    assert "wearer.contact_pressure:pack" in declared


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
@pytest.mark.parametrize("stiffness", ["low", "high"])
def test_a_suit_driven_into_the_leg_fails_the_run(stiffness):
    """manager-18/anvil-d6: the squat drove the pack 76 mm into the thigh and the run said ok. Past the tissue layer
    (or with the contact saturated) after settling, the run check suit_interference fails, at either cuff stiffness.
    Measured: high end pack 68 mm at 2.60 s, low end 52 mm at 2.46 s, into a 38 mm thigh layer; walks pass (9 mm)."""
    a = load({"instances": [], "surfaces": [], "wearer": {"profile": "ansur2-male-p50", "root": "driven",
                                                          "motion": {"clip": "cmu-13_29-squat"}, "suit": _suit(stiffness)}})
    c = compile_study({"id": "w", "kind": "motion", "time": {"end": "3 s", "dt": "1 ms"}}, a.seat_map, a.instance_ids)
    r = asyncio.run(Run("w", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
    ch = next(k for k in r["checks"] if k["name"] == "suit_interference")
    assert r["status"] == "failed_checks" and ch["status"] == "fail", ch
    pack = next(p for p in ch["parts"] if p["part"] == "pack")
    assert pack["depth"] > pack["layer"] and 2.0 < pack["t"] < 3.0
    assert pack["deepest"]["depth"] >= pack["depth"]


@pytest.mark.skipif(not __import__("os").path.exists(TRIAL2_STL), reason="trial2's STLs are not on this machine")
def test_heatmap_at_one_moment_of_a_finished_and_a_paused_run(tmp_path):
    """anvil-d6 (CR 5.1): per-vertex gap and pressure on request for one frame, in wearer.get's vertex order."""
    import time as _t

    from anvil_motion.server import Service

    async def go():
        S = Service()
        await S.wearer_set("ansur2-male-p50", suit="trial2-o2")
        S.s.runs_dir = tmp_path  # recorded poses, as a project session has
        g = await S.wearer_get()
        st = {"id": "walk", "kind": "motion", "time": {"end": "1 s", "dt": "1 ms"}, "wearer": {"motion": {"clip": CLIP}}}
        r = await S.run_start(study=st, realtime=False)
        rid = r["run_id"]
        while S.runs[rid]["result"] is None:
            await asyncio.sleep(0.1)
        t0 = _t.perf_counter()
        gap = await S.run_heatmap(rid, t=0.8)
        cold = _t.perf_counter() - t0
        t0 = _t.perf_counter()
        pr = await S.run_heatmap(rid, t=0.8, quantity="pressure")
        warm = _t.perf_counter() - t0
        one = await S.run_heatmap(rid, t=0.8, part="wearer.thigh_l", quantity="pressure")
        # a paused run: its state now
        r2 = await S.run_start(study={**st, "time": {"end": "3 s", "dt": "1 ms"}}, realtime=True, interactive=True)
        await asyncio.sleep(1.2)
        await S.run_pause(r2["run_id"])
        paused = await S.run_heatmap(r2["run_id"], quantity="pressure")
        await S.run_stop(r2["run_id"])
        return g, gap, pr, one, paused, cold, warm
    g, gap, pr, one, paused, cold, warm = asyncio.run(go())
    nverts = {p["id"]: len(p["mesh"]["vertices"]) for p in g["suit"]}
    nverts.update({s["id"]: len(s["mesh"]["vertices"]) for s in g["segments"] if "mesh" in s})
    for p in gap["parts"] + pr["parts"]:
        assert len(p["values"]) == nverts[p["id"]], p["id"]
    G = {p["id"]: np.array(p["values"]) for p in gap["parts"]}
    P = {p["id"]: np.array(p["values"]) for p in pr["parts"]}
    assert abs(gap["t"] - 0.8) < 0.01
    assert -0.020 < G["suit.cuff"].min() < -0.003  # the cuff sits about 9 mm into this thigh (the walk test)
    assert 1e3 < P["suit.cuff"].max() < 60e3 and P["wearer.thigh_l"].max() > 0
    assert (P["suit.cuff"][G["suit.cuff"] > 0] == 0).all()
    assert G["wearer.thigh_l"].min() > -0.030  # negative only where the suit is in the skin (a hip vertex was -188 mm)
    assert abs(G["wearer.thigh_l"].min() - G["suit.cuff"].min()) < 0.002  # one contact, one depth (was -5 vs -7.9 mm)
    assert [p["id"] for p in one["parts"]] == ["wearer.thigh_l"]
    assert paused["t"] > 0.5 and any(np.max(p["values"]) > 0 for p in paused["parts"])
    assert warm < 0.5, (cold, warm)
