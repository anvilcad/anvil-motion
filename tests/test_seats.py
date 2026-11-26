import math

import numpy as np

from anvil_motion.seats import recognise
from anvil_motion.spatial import Pose, axis_angle_quat


def bore_block(r=0.0051):
    return [{"ref": "bore", "type": "cylinder", "origin": [0, 0, 0], "axis": [0, 1, 0], "radius": r,
             "axial_range": [-0.01, 0.01], "inner": True},
            {"ref": "front", "type": "plane", "origin": [0, 0.01, 0], "normal": [0, 1, 0], "u": [1, 0, 0],
             "extent": [[-0.02, 0.02], [-0.02, 0.02]]},
            {"ref": "back", "type": "plane", "origin": [0, -0.01, 0], "normal": [0, -1, 0], "u": [1, 0, 0],
             "extent": [[-0.02, 0.02], [-0.02, 0.02]]}]


def pin_arm(r=0.005, collar=False, shoulder=False):
    f = [{"ref": "pin", "type": "cylinder", "origin": [0, 0, 0], "axis": [0, 1, 0], "radius": r,
          "axial_range": [-0.013, 0.012], "inner": False}]
    if shoulder:  # arm face against the block's front face
        f.append({"ref": "shoulder", "type": "plane", "origin": [0, 0.01, 0], "normal": [0, -1, 0], "u": [1, 0, 0],
                  "extent": [[-0.006, 0.006], [-0.1, 0.006]]})
    if collar:
        f.append({"ref": "collar", "type": "plane", "origin": [0, -0.01, 0], "normal": [0, 1, 0], "u": [1, 0, 0],
                  "extent": [[-0.007, 0.007], [-0.007, 0.007]]})
    return f


def test_pin_with_play_is_cylindrical():
    seats, _ = recognise({"block": Pose(), "arm": Pose()}, {"block": bore_block(), "arm": pin_arm()}, ["block"])
    assert len(seats) == 1
    s = seats[0]
    assert (s.id, s.old_id, s.kind, s.moving, s.other) == ("arm~block", "arm/block", "cylindrical", "arm", "block")
    assert abs(s.clearance - 1e-4) < 1e-9
    assert np.allclose(np.abs(s.frame.rot([0, 0, 1])), [0, 1, 0])


def test_pin_with_shoulder_and_collar_is_hinge():
    seats, _ = recognise({"block": Pose(), "arm": Pose()},
                         {"block": bore_block(), "arm": pin_arm(collar=True, shoulder=True)}, ["block"])
    assert [s.kind for s in seats] == ["hinge"]


def test_press_fit_is_fixed():
    seats, _ = recognise({"block": Pose(), "arm": Pose()}, {"block": bore_block(0.00498), "arm": pin_arm()}, ["block"])
    assert seats[0].kind == "fixed" and seats[0].fit == "press"


def test_too_loose_does_not_seat():
    seats, _ = recognise({"block": Pose(), "arm": Pose()}, {"block": bore_block(0.0060), "arm": pin_arm()}, ["block"])
    assert seats == []


def test_rotated_instances_still_seat():
    q = axis_angle_quat([1, 1, 0], 0.7)
    p = Pose([0.3, -0.2, 0.1], q)
    seats, _ = recognise({"block": p, "arm": p * Pose([0, 0, 0], axis_angle_quat([0, 1, 0], 1.0))},
                         {"block": bore_block(), "arm": pin_arm()}, ["block"])
    assert len(seats) == 1


def test_ball_in_socket():
    seats, _ = recognise({"cup": Pose(), "ball": Pose([0, 0, 1e-5])},
                         {"cup": [{"ref": "s", "type": "sphere", "centre": [0, 0, 0], "radius": 0.0061, "inner": True}],
                          "ball": [{"ref": "b", "type": "sphere", "centre": [0, 0, 0], "radius": 0.006, "inner": False}]},
                         ["cup"])
    assert [s.kind for s in seats] == ["ball"]


def test_bar_in_channel_is_slider_with_travel():
    # Channel along x, 0.5 m long: floor (normal +z) and two walls (+-y). Bar 0.04 long, 20 mm square.
    ch = [{"ref": "floor", "type": "plane", "origin": [0, 0, 0], "normal": [0, 0, 1], "u": [1, 0, 0], "extent": [[-0.25, 0.25], [-0.01, 0.01]]},
          {"ref": "wl", "type": "plane", "origin": [0, 0.01, 0.01], "normal": [0, -1, 0], "u": [1, 0, 0], "extent": [[-0.25, 0.25], [-0.01, 0.01]]},
          {"ref": "wr", "type": "plane", "origin": [0, -0.01, 0.01], "normal": [0, 1, 0], "u": [1, 0, 0], "extent": [[-0.25, 0.25], [-0.01, 0.01]]}]
    bar = [{"ref": "bottom", "type": "plane", "origin": [0, 0, -0.01], "normal": [0, 0, -1], "u": [1, 0, 0], "extent": [[-0.02, 0.02], [-0.01, 0.01]]},
           {"ref": "left", "type": "plane", "origin": [0, 0.01, 0], "normal": [0, 1, 0], "u": [1, 0, 0], "extent": [[-0.02, 0.02], [-0.01, 0.01]]},
           {"ref": "right", "type": "plane", "origin": [0, -0.01, 0], "normal": [0, -1, 0], "u": [1, 0, 0], "extent": [[-0.02, 0.02], [-0.01, 0.01]]}]
    seats, _ = recognise({"chan": Pose(), "bar": Pose([0.1, 0, 0.01])}, {"chan": ch, "bar": bar}, ["chan"])
    assert [s.kind for s in seats] == ["slider"]
    s = seats[0]
    d = s.frame.rot([0, 0, 1])
    assert abs(abs(d[0]) - 1) < 1e-9
    # The bar centre at x = 0.1 can travel to x = -0.23 .. 0.23 (half-length 0.02 inside +-0.25).
    lo, hi = sorted([s.limits["min"] * np.sign(d[0]), s.limits["max"] * np.sign(d[0])])
    assert math.isclose(hi - lo, 0.46, abs_tol=1e-9)


def test_snap_pin_into_bore():
    from anvil_motion.seats import snap
    faces = {"block": bore_block(), "arm": pin_arm()}
    poses = {"block": Pose()}
    dropped = Pose([0.002, 0.004, -0.001], axis_angle_quat([1, 0, 0], math.radians(4)))
    r = snap("arm", dropped, faces, poses)
    assert r is not None
    new, on = r
    seats, _ = recognise({"block": Pose(), "arm": new}, faces, ["block"])
    assert seats and seats[0].kind in ("hinge", "cylindrical")
    assert {"instance": "block", "face": "bore"} in on


def test_no_snap_far_away():
    from anvil_motion.seats import snap
    assert snap("arm", Pose([0.05, 0, 0]), {"block": bore_block(), "arm": pin_arm()}, {"block": Pose()}) is None


def test_engine_plane_format_is_normalised():
    from anvil_motion.engine import normalise_faces
    f = normalise_faces([{"ref": "p", "index": 3, "type": "plane", "origin": [0, 0, 0], "normal": [0, 0, 1],
                          "x_dir": [1, 0, 0], "extent": [-1, -2, 1, 2]}])[0]
    assert f["u"] == [1, 0, 0] and f["extent"] == [[-1, 1], [-2, 2]]


# The engine's own records for anvil-19's block (10 mm bore) and 9.9 mm headed pin (anvil 2facf67),
# cylinders exactly as fetched; the two flat faces reconstructed from their names and the geometry.
ENGINE_BLOCK = [
    {"ref": "h1.wall", "type": "cylinder", "origin": [0, 0, 0.02006], "axis": [0, 0, 1], "radius": 0.005,
     "axial_range": [-0.02006, -6e-05], "inner": True},
    {"ref": "e1.top", "type": "plane", "origin": [0, 0, 0.02], "normal": [0, 0, 1], "x_dir": [1, 0, 0],
     "extent": [-0.02, -0.02, 0.02, 0.02]},
]
ENGINE_PIN = [
    {"ref": "e2.side.0", "type": "cylinder", "origin": [0, 0, 0.03], "axis": [0, 0, -1], "radius": 0.008,
     "axial_range": [-0.003, 0.0], "inner": False},
    {"ref": "e1.side.0", "type": "cylinder", "origin": [0, 0, 0], "axis": [0, 0, -1], "radius": 0.00495,
     "axial_range": [-0.03, 0.0], "inner": False},
    {"ref": "e2.bottom", "type": "plane", "origin": [0, 0, 0.03], "normal": [0, 0, -1], "x_dir": [1, 0, 0],
     "extent": [-0.008, -0.008, 0.008, 0.008]},
]


def test_snap_prefers_the_bore_then_seats_the_head():
    from anvil_motion.engine import normalise_faces
    from anvil_motion.seats import snap
    faces = {"block": normalise_faces(ENGINE_BLOCK), "pin": normalise_faces(ENGINE_PIN)}
    new, on = snap("pin", Pose([0.002, 0.001, -0.007]), faces, {"block": Pose()})
    assert np.allclose(new.p, [0, 0, -0.01], atol=1e-9), new.p  # on the axis, head flush on the top face
    assert {"instance": "block", "face": "h1.wall"} in on and {"instance": "block", "face": "e1.top"} in on
    seats, _ = recognise({"block": Pose(), "pin": new}, faces, ["block"])
    assert [s.kind for s in seats] == ["cylindrical"]  # the head stops it going down; it can lift out
    lim = seats[0].limits
    assert min(abs(lim["min"]), abs(lim["max"])) < 1e-9


def test_headed_pin_rests_on_its_head_and_stays_in_the_bore():
    """anvil-19's end-to-end repro: the pin seated in the bore must not fall through it."""
    import asyncio
    from anvil_motion.assembly import load
    from anvil_motion.engine import normalise_faces
    from anvil_motion.run import Run, RunOptions
    blk = {"id": "block", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}, "mass": 0.0822, "com": [0, 0, 0.01],
           "inertia": [[1.4e-5, 0, 0], [0, 1.4e-5, 0], [0, 0, 2.2e-5]], "grounded": True, "faces": normalise_faces(ENGINE_BLOCK)}
    pin = {"id": "pin", "pose": {"pos": [0, 0, -0.01], "quat": [1, 0, 0, 0]}, "mass": 0.0233, "com": [0, 0, 0.016],
           "inertia": [[2e-6, 0, 0], [0, 2e-6, 0], [0, 0, 4e-7]], "faces": normalise_faces(ENGINE_PIN)}
    asm = load({"instances": [blk, pin], "surfaces": []})
    assert [s["kind"] for s in asm.seats] == ["cylindrical"]
    frames = []

    async def note(m, p):
        if m == "motion.frame":
            frames.append(p)
    res = asyncio.run(Run("t", asm.built, None, asm.seats, [], RunOptions(realtime=False, t_end=0.2, frame_hz=1e9), note, faces=asm.faces).execute())
    insts, poses, ts = res["_poses"]
    z = poses[:, 7 * insts.index("pin") + 2]
    assert abs(z.max() - z.min()) < 1e-4, (z.min(), z.max())  # it rests on its head
    # what was streamed is what was simulated, at the same times
    for f in frames:
        if "pin" in f["poses"]:
            k = int(np.argmin(np.abs(ts - f["t_sim"] + 1e-3)))  # frames are sent after the step: state at t_sim
            assert abs(f["poses"]["pin"]["pos"][2] - z[min(k + 1, len(z) - 1)]) < 1e-4 or abs(f["poses"]["pin"]["pos"][2] - z[k]) < 1e-4
    assert next(c for c in res["checks"] if c["name"] == "seat_kept")["status"] == "pass"


def test_an_unseated_part_that_falls_is_asked_about():
    import asyncio
    from anvil_motion.assembly import load
    from anvil_motion.engine import normalise_faces
    from anvil_motion.run import Run, RunOptions
    blk = {"id": "block", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}, "mass": 0.0822, "com": [0, 0, 0.01],
           "inertia": [[1.4e-5, 0, 0], [0, 1.4e-5, 0], [0, 0, 2.2e-5]], "grounded": True, "faces": normalise_faces(ENGINE_BLOCK)}
    pin = {"id": "pin", "pose": {"pos": [0.04, 0, -0.01], "quat": [1, 0, 0, 0]}, "mass": 0.0233, "com": [0, 0, 0.016],
           "inertia": [[2e-6, 0, 0], [0, 2e-6, 0], [0, 0, 4e-7]], "faces": normalise_faces(ENGINE_PIN)}
    asm = load({"instances": [blk, pin], "surfaces": []})
    res = asyncio.run(Run("t", asm.built, None, asm.seats, [], RunOptions(realtime=False, t_end=0.5), faces=asm.faces).execute())
    fp = next(c for c in res["checks"] if c["name"] == "free_parts")
    assert fp["status"] == "warn" and "pin isn't seated in anything and fell 1.2" in fp["detail"], fp


def test_suggest_seats_a_pin_from_anywhere():
    """Ask's case: the pin is nowhere near the block (and tilted); suggest finds the seat anyway."""
    from anvil_motion.engine import normalise_faces
    from anvil_motion.seats import suggest
    faces = {"block": normalise_faces(ENGINE_BLOCK), "pin": normalise_faces(ENGINE_PIN)}
    far = Pose([0.3, -0.2, 0.1], axis_angle_quat([1, 0, 0], math.radians(70)))
    sug = suggest("pin", faces, {"block": Pose()}, far)
    assert sug, "no suggestion"
    best = sug[0]
    print("\\nsuggestions:", [(c["description"], c["turn_deg"], c["move_mm"]) for c in sug])
    assert best["kind"] == "cylindrical" and "bore" in best["description"]
    # one of them is the head-down, flush seat we know: z = -0.010, upright
    assert any(abs(c["pose"]["pos"][2] + 0.010) < 1e-9 and abs(c["pose"]["pos"][0]) < 1e-9 for c in sug), sug


def test_flush_contact_across_a_hinge_axis_does_not_brake():
    """exo-trial F12/M16: a grounded plate touching a hinged arm flush across the hinge axis held it
    still (0.001 rad against 0.57 rad without the plate) through friction at an indeterminate load."""
    import asyncio
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import ALU, box, bore_y, pin_y, stop_y
    from anvil_motion.assembly import load
    from anvil_motion.run import Run, RunOptions
    from anvil_motion.study import compile_study

    def spec(with_plate):
        q = list(axis_angle_quat([1, 0, 0], math.pi / 2))  # the y-axis fixtures turned so the hinge axis is z
        block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
        block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
        arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU, friction=None)
        arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
        for i in (block, arm):
            i["pose"]["quat"] = q
        insts = [block, arm]
        if with_plate:
            zmin = min(Pose(arm["pose"]["pos"], q).apply(v)[2] for v in arm["collision"]["vertices"])
            plate = box("plate", (0.3, 0.3, 0.01), pos=(0.1, 0, zmin - 0.005 + 1e-5), grounded=True, rho=ALU, friction=0.8)
            insts.append(plate)
        return {"instances": insts, "surfaces": []}

    study = {"id": "p", "kind": "motion", "constants": [{"name": "T1", "value": "0.05 N*m", "source": "probe"}],
             "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
             "equations": [{"id": "a", "kind": "algebraic", "expr": "th = angle(arm/block)"}],
             "apply": [{"torque": "T1", "on": "arm/block"}], "time": {"end": "0.3 s", "dt": "1 ms"}}
    out = {}
    for wp in (True, False):
        a = load(spec(wp))
        c = compile_study(study, a.seat_map, a.instance_ids)
        r = asyncio.run(Run("t", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
        out[wp] = (r["series"]["th"]["v"][-1], a.warnings)
    print(f"\nflush plate across the axis: {out[True][0]:.5f} rad with, {out[False][0]:.5f} without")
    assert abs(out[True][0] - out[False][0]) < 1e-3 * abs(out[False][0]), out
    assert any("across the axis of seat arm~block" in w for w in out[True][1]), out[True][1]


def test_a_seat_between_two_grounded_parts_is_flagged():
    from anvil_motion.assembly import load
    from anvil_motion.engine import normalise_faces
    blk = {"id": "block", "pose": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}, "mass": 0.08, "com": [0, 0, 0.01],
           "inertia": [[1e-5, 0, 0], [0, 1e-5, 0], [0, 0, 1e-5]], "grounded": True, "faces": normalise_faces(ENGINE_BLOCK)}
    pin = {"id": "pin", "pose": {"pos": [0, 0, -0.01], "quat": [1, 0, 0, 0]}, "mass": 0.02, "com": [0, 0, 0.016],
           "inertia": [[2e-6, 0, 0], [0, 2e-6, 0], [0, 0, 4e-7]], "grounded": True, "faces": normalise_faces(ENGINE_PIN)}
    a = load({"instances": [blk, pin], "surfaces": []})
    assert any("both parts are held in place" in w for w in a.warnings), a.warnings
    assert "both parts are held in place" in " ".join(a.seats[0]["notes"])
    # and a run on it works (it crashed: the seat has no joint), while a study naming it says why it can't
    import asyncio
    import pytest
    from anvil_lang.expr import StudyError
    from anvil_motion.run import Run, RunOptions
    from anvil_motion.study import compile_study
    r = asyncio.run(Run("t", a.built, None, a.seats, [], RunOptions(realtime=False, t_end=0.05), faces=a.faces).execute())
    assert r["status"] in ("ok", "failed_checks"), r.get("error")
    sid = a.seats[0]["id"]
    with pytest.raises(StudyError, match="cannot move"):
        compile_study({"id": "s", "kind": "motion", "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
                       "equations": [{"id": "a", "kind": "algebraic", "expr": f"th = angle({sid})"}],
                       "time": {"end": "0.1 s"}}, a.seat_map, a.instance_ids)


def test_end_play_keeps_a_hinge_and_says_so():
    """exo-trial M15: 0.5 mm end play made a hinge cylindrical; real hinges always have some."""
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import ALU, box, bore_y, pin_y, stop_y
    from anvil_motion.assembly import load

    def seat_with(play):
        block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
        block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"),
                           stop_y(-0.01, -1, half=0.02, ref="back")]
        arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU, collide=False)
        arm["faces"] += [pin_y(0.004, -0.012 - play, 0.011), stop_y(0.01, -1, ref="shoulder"),
                         stop_y(-0.01 - play, 1, ref="collar")]
        a = load({"instances": [block, arm], "surfaces": []})
        return a.seats[0]
    out = {p: seat_with(p) for p in (0.0, 0.5e-3, 3e-3, 20e-3)}
    for p, st in out.items():
        print(f"\nend play {p * 1e3:.1f} mm: {st['kind']}: {st['description']}")
    assert out[0.0]["kind"] == "hinge" and out[0.0]["end_play"] == 0
    assert out[0.5e-3]["kind"] == "hinge" and abs(out[0.5e-3]["end_play"] - 0.5e-3) < 1e-6
    assert "0.5 mm end play" in out[0.5e-3]["description"]
    assert out[3e-3]["kind"] == "cylindrical"
    assert abs((out[3e-3]["limits"]["max"] - out[3e-3]["limits"]["min"]) - 3e-3) < 1e-6, out[3e-3]["limits"]
    assert any("between its stops" in n for n in out[3e-3]["notes"])
    assert out[20e-3]["kind"] == "cylindrical"  # a stop too far away to count: slides until it disengages


def test_overlapping_solids_are_reported_first():
    """exo-trial M15: overlapping solids surfaced as a message about loops."""
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import box
    from anvil_motion.assembly import load
    a = box("a", (0.02, 0.02, 0.02), grounded=True)
    for gap, expect in ((0.0, False), (0.001, False), (-0.002, True)):
        b = box("b", (0.02, 0.02, 0.02), pos=(0.02 + gap, 0.005, 0))
        w = load({"instances": [a, b], "surfaces": []}).warnings
        assert any("a and b overlap" in x for x in w) == expect, (gap, w)


def test_seat_ids_survive_grounding_and_old_ids_still_work():
    """exo-trial batch 10: thigh_strut/hip_shaft became hip_link/hip_shaft when the grounding changed."""
    import asyncio
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import ALU, box, bore_y, pin_y, stop_y
    from anvil_motion.assembly import load
    from anvil_motion.run import Run, RunOptions
    from anvil_motion.study import compile_study, migrate_study

    def asm(ground_block):
        block = box("block", (0.04, 0.02, 0.04), grounded=ground_block, rho=ALU, collide=False)
        block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"),
                           stop_y(-0.01, -1, half=0.02, ref="back")]
        arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU, collide=False, grounded=not ground_block)
        arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
        return load({"instances": [block, arm], "surfaces": []})

    def study(sid, T="0.001 N*m"):
        return {"id": "s", "kind": "motion", "constants": [{"name": "T1", "value": T, "source": "test"}],
                "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
                "equations": [{"id": "a", "kind": "algebraic", "expr": f"th = angle({sid})"}],
                "apply": [{"torque": "T1", "on": sid}], "time": {"end": "0.05 s", "dt": "1 ms"}}

    def run(a, st):
        c = compile_study(st, a.seat_map, a.instance_ids)
        r = asyncio.run(Run("t", a.built, c, a.seats, [], RunOptions(realtime=False, checks=False), faces=a.faces).execute())
        return r["series"]["th"]["v"], c.warnings

    g_block, g_arm = asm(True), asm(False)
    assert [s["id"] for s in g_block.seats] == [s["id"] for s in g_arm.seats] == ["arm~block"]
    assert g_block.seats[0]["old_id"] == "arm/block" and g_arm.seats[0]["old_id"] == "block/arm"
    old, w = run(g_block, study("arm/block"))  # written before stable ids
    assert any("old id form" in x and "arm~block" in x for x in w), w
    migrated, changes = migrate_study(study("arm/block"), g_block.seat_map)
    new, w2 = run(g_block, migrated)
    assert not any("old id form" in x for x in w2)
    assert np.allclose(old, new, rtol=0, atol=1e-12), (old[-1], new[-1], changes)  # same numbers after migration
    # gravity turns the arm too; the difference between +T and -T is the torque's own effect
    d_b = run(g_block, study("arm~block", "0.01 N*m"))[0][-1] - run(g_block, study("arm~block", "-0.01 N*m"))[0][-1]
    d_a = run(g_arm, study("arm~block", "0.01 N*m"))[0][-1] - run(g_arm, study("arm~block", "-0.01 N*m"))[0][-1]
    print(f"\nstable id arm~block, angle(+T) - angle(-T): {d_b:+.4f} rad with block grounded, {d_a:+.4f} rad with arm "
          f"grounded; old study {old[-1]:+.4f}, migrated {new[-1]:+.4f} ({changes})")
    assert d_b > 0 and d_a > 0  # a + torque drives a + angle, whichever part is grounded


def test_a_bolt_clamps_its_stack_and_a_shoulder_screw_does_not():
    """exo-trial M20: a bolted cuff had to be deleted for motion runs. A bolt threaded into a tapped
    hole (tap-drill size, smaller than the shaft) with its head flush on the plate it passes through
    fastens that plate; a gap under the head (a shoulder screw) leaves the plate turning."""
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import ALU, STEEL, box, bore_y, pin_y, stop_y
    from anvil_motion.assembly import load

    def asm(head_gap, nominal=False):
        base = box("base", (0.04, 0.01, 0.04), centre=(0, -0.005, 0), grounded=True, rho=ALU, collide=False)
        hole = bore_y(0.002 if nominal else 0.00165, -0.01, 0.0, ref="tapped")
        if nominal:
            hole["thread"] = "M4x0.7"
        base["faces"] += [hole, stop_y(0.0, 1, half=0.02, ref="top")]
        plate = box("plate", (0.03, 0.005, 0.03), centre=(0, 0.0025, 0), rho=ALU, collide=False)
        plate["faces"] += [bore_y(0.0022, 0.0, 0.005, ref="hole"), stop_y(0.0, -1, half=0.015, ref="bottom"),
                           stop_y(0.005, 1, half=0.015, ref="top")]
        bolt = box("m4", (0.007, 0.003, 0.007), centre=(0, 0.0065 + head_gap, 0), rho=STEEL, collide=False)
        bolt["faces"] += [pin_y(0.002, -0.008, 0.005 + head_gap), stop_y(0.005 + head_gap, -1, half=0.0035, ref="head")]
        return load({"instances": [base, plate, bolt], "surfaces": []})

    tight = {s["id"]: s for s in asm(0.0).seats}
    tagged = {s["id"]: s for s in asm(0.0, nominal=True).seats}  # tapped hole drawn at M4 size, tagged
    assert tagged["base~m4"]["fit"] == "thread" and "tagged M4x0.7" in " ".join(tagged["base~m4"]["notes"])
    assert tagged["m4~plate"]["kind"] == "fixed"
    loose = {s["id"]: s for s in asm(0.5e-3).seats}
    print("\nbolted:", {k: (v["kind"], v["description"]) for k, v in tight.items()})
    print("shoulder gap:", {k: (v["kind"], v["description"]) for k, v in loose.items()})
    assert tight["base~m4"]["kind"] == "fixed" and tight["base~m4"]["fit"] == "thread"
    assert tight["m4~plate"]["kind"] == "fixed"
    assert tight["m4~plate"]["description"] == "bolted: m4 clamps plate to base"
    assert loose["base~m4"]["kind"] == "fixed"  # still screwed in
    # not clamped: it turns on the bolt, held between the base below (a THIRD part, tied to the bolt by
    # its thread) and the head 0.5 mm above: a hinge with end play, not a part sliding off the bolt
    assert loose["m4~plate"]["kind"] == "hinge" and abs(loose["m4~plate"]["end_play"] - 0.5e-3) < 1e-6, loose["m4~plate"]
    assert "0.5 mm end play" in loose["m4~plate"]["description"]


def test_bonded_faces_fix_two_parts():
    """exo-trial M20: parts of different materials joined rigidly by a bond (glue, weld) on a flush face pair."""
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "examples"))
    from shapes import ALU, box, stop_y
    from anvil_motion.assembly import load
    base = box("base", (0.04, 0.01, 0.04), centre=(0, -0.005, 0), grounded=True, rho=ALU, collide=False)
    base["faces"] += [stop_y(0.0, 1, half=0.02, ref="top")]
    cuff = box("cuff", (0.02, 0.01, 0.02), centre=(0, 0.005, 0), collide=False)
    cuff["faces"] += [stop_y(0.0, -1, half=0.01, ref="bottom")]
    plain = load({"instances": [base, cuff], "surfaces": []})
    assert plain.seats == []  # a flat resting contact is not a seat
    bond = {"instance_a": "cuff", "faces_a": ["bottom"], "instance_b": "base", "faces_b": ["top"], "kind": "welded"}
    b = load({"instances": [base, cuff], "surfaces": [], "bonds": [bond]})
    assert [(s["id"], s["kind"], s["description"]) for s in b.seats] == [("base~cuff", "fixed", "welded: cuff's bottom to base's top")]
    far = {**bond, "faces_b": ["nonexistent"]}
    w = load({"instances": [base, cuff], "surfaces": [], "bonds": [far]}).warnings
    assert any("do not touch flush; ignored" in x for x in w), w


def test_drafted_faces_meet_flush_once_the_engine_reports_them_as_planes():
    """f8/fillet (engine 05292b0): drafted straight-edged extrusions report their side faces as PLANES
    (they were B-spline 'other'). Real geometry.faces output for trial2's pat_o2_lug_l from both engines:
    two lugs placed face to face on a drafted side are a flush contact for motion after, and nothing
    before (motion recognises only plane, cylinder and sphere faces)."""
    import json as _json
    from pathlib import Path as _P
    from anvil_motion.engine import normalise_faces
    from anvil_motion.seats import _plane_contact, world_faces
    from anvil_motion.spatial import quat_to_mat
    fx = _P(__file__).parent / "fixtures"
    out = {}
    for v in ("before", "after"):
        faces = normalise_faces(_json.loads((fx / f"drafted-lug-faces-{v}.json").read_text()))
        ref = "e2.side.0"  # a drafted side: 'other' before, 'plane' after (same ref on both engines)
        after_face = next(f for f in normalise_faces(_json.loads((fx / "drafted-lug-faces-after.json").read_text()))
                          if f["ref"] == ref)
        # B: the lug turned 180 deg about that face's own x axis through its origin: the face maps onto
        # itself with its normal reversed, i.e. the two lugs touch flush on it
        o = np.asarray(after_face["origin"], float)
        q = axis_angle_quat(after_face["u"], math.pi)
        pos = o - quat_to_mat(q) @ o
        A = world_faces("a", Pose([0, 0, 0]), faces)
        B = world_faces("b", Pose(pos, q), faces)
        fa = [f for f in A if f.ref == ref]
        fb = [f for f in B if f.ref == ref]
        out[v] = bool(fa and fb and _plane_contact(fa[0], fb[0]))
    print(f"\ndrafted side e2.side.0 face to face: flush contact before {out['before']}, after {out['after']}")
    assert out == {"before": False, "after": True}, out
