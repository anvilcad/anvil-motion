"""exo-trial M18: swept clearance over a seat's range."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from shapes import ALU, box, bore_y, pin_y, stop_y  # noqa: E402

from anvil_motion.assembly import load  # noqa: E402
from anvil_motion.clearance import swept_clearance  # noqa: E402


def test_arm_hits_an_obstacle_where_geometry_says():
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    # grounded obstacle above the arm: lower face z = 20 mm, from x = 80 mm outward, wide in y
    obst = box("roof", (0.06, 0.1, 0.01), pos=(0.11, 0.0, 0.025), grounded=True, rho=ALU)
    a = load({"instances": [block, arm, obst], "surfaces": []})
    seat = a.seat_map["arm~block"]
    r = swept_clearance(a.built, seat, a.seats, math.radians(-60), math.radians(60), steps=241)
    at0 = min(r["samples"], key=lambda s: abs(s["value"]))
    fc = r["first_contact"]
    # the arm's top face (5 mm above its axis) meets a lower corner (x, 20 mm) of the roof when
    # hypot(x, 20 mm) sin(atan(20 mm / x) - th) = 5 mm; the far corner (140 mm) comes first, at 6.10 deg
    expect = min(math.degrees(math.atan2(0.02, x) - math.asin(0.005 / math.hypot(x, 0.02))) for x in (0.08, 0.14))
    print(f"\nclearance at 0: {at0['min_mm']} mm (expect 15); first contact at {math.degrees(fc['value']):+.2f} deg "
          f"(expect +-{expect:.2f}), pair {fc['pair']}; min {r['min']}; {r['pairs_checked']} pairs, moving {r['moving_parts']}")
    assert abs(at0["min_mm"] - 15.0) < 0.05
    assert fc is not None and abs(abs(math.degrees(fc["value"])) - expect) < 0.05  # bisected between samples
    print(r["summary"])
    assert sorted(fc["pair"]) == ["arm", "roof"] and r["moving_parts"] == ["arm"]


def test_rpc_takes_units_and_names_bad_seats(tmp_path):
    import asyncio
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from anvil_motion.server import Service
    sys.path.insert(0, str(Path(__file__).parent))
    from test_server import Client, free_port
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    obst = box("roof", (0.06, 0.1, 0.01), pos=(0.11, 0.0, 0.025), grounded=True, rho=ALU)

    async def main():
        svc = Service(None, tmp_path / "runs")
        port = free_port()
        async with serve(svc.connection, "127.0.0.1", port, max_size=2 ** 28):
            async with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 28) as ws:
                c = Client(ws)
                await c.call("assembly.load", spec={"instances": [block, arm, obst], "surfaces": []})
                ok = (await c.call("seat.clearance", seat="arm/block", **{"from": "-60 deg"}, to="60 deg", steps=61))["result"]
                bad = await c.call("seat.clearance", seat="nope~x", to="1 deg")
                return ok, bad
    ok, bad = asyncio.run(main())
    assert "touches" in ok["summary"] and ok["seat"] == "arm/block", ok["summary"]  # an old id resolves too
    assert "no seat 'nope~x'" in bad["error"]["message"] and "arm~block" in bad["error"]["message"]


def test_a_stop_on_a_third_part_is_reported_with_its_angle():
    """anvil-ba, trial2: an arm swinging into a post; seat_limits reported only the slide's end stop
    ("at its end stop for 1.500 s"), not the post. The run's first-touch angle must agree with the
    clearance sweep's first contact."""
    import asyncio
    from anvil_motion.run import Run, RunOptions
    from anvil_motion.study import compile_study
    block = box("block", (0.04, 0.02, 0.04), grounded=True, rho=ALU, collide=False)
    block["faces"] += [bore_y(0.0041, -0.01, 0.01), stop_y(0.01, 1, half=0.02, ref="front"), stop_y(-0.01, -1, half=0.02, ref="back")]
    arm = box("arm", (0.15, 0.02, 0.01), centre=(0.075, 0.021, 0), rho=ALU)
    arm["faces"] += [pin_y(0.004, -0.012, 0.011), stop_y(0.01, -1, ref="shoulder"), stop_y(-0.01, 1, ref="collar")]
    post = box("post", (0.02, 0.1, 0.02), pos=(0.12, 0.0, -0.04), grounded=True, rho=ALU)  # top at z = -30 mm
    a = load({"instances": [block, arm, post], "surfaces": []})
    sid = "arm~block"
    sw = swept_clearance(a.built, a.seat_map[sid], a.seats, math.radians(-60), math.radians(60), steps=121)
    st = {"id": "fall", "kind": "motion", "quantities": [{"name": "th", "kind": "scalar", "unit": "rad"}],
          "equations": [{"id": "a", "kind": "algebraic", "expr": f"th = angle({sid})"}], "time": {"end": "0.4 s", "dt": "0.25 ms"}}
    c = compile_study(st, a.seat_map, a.instance_ids)
    r = asyncio.run(Run("t", a.built, c, a.seats, [], RunOptions(realtime=False), faces=a.faces).execute())
    lim = next(k for k in r["checks"] if k["name"] == "seat_limits")
    touch = [s for s in lim["stops"] if s["by"] == "contact arm / post"]
    print(f"\n{lim['detail']}\nclearance: {sw['summary']}")
    assert touch, lim
    # by hand: the arm's underside (5 mm below its axis) meets the post's FAR top corner (130 mm, -30 mm) first:
    # atan(30/130) - asin(5/133.4) = 10.85 deg below level. The sweep starts where the arm is (0 deg); scanning
    # from -60 deg it once reported -26.8 deg, the far side of a post the arm hangs past.
    hand = -math.degrees(math.atan2(0.03, 0.13) - math.asin(0.005 / math.hypot(0.13, 0.03)))
    assert abs(math.degrees(sw["first_contact"]["value"]) - hand) < 0.05, (sw["first_contact"], hand)
    assert abs(touch[0]["value"] - sw["first_contact"]["value"]) < math.radians(0.5), (touch[0], sw["first_contact"])
    assert 0 < touch[0]["first_t"] < 0.4
