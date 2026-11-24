import math

import numpy as np

from anvil_motion.drag import Dragger
from anvil_motion.model import build
from fourbar import fourbar_asm, rocker_angle
from helpers import box, hinge, rod_x


def test_hinge_drag_projects_onto_circle():
    asm = {"instances": [box("base", (0, 0, 0), (0.02, 0.02, 0.02), 1, grounded=True), rod_x("arm", 0, 0.4)],
           "joints": [hinge("j", "base", "arm", (0, 0, 0))]}
    dr = Dragger(build(asm))
    # arm centre starts at (0.2, 0, 0); drag it towards (0, 0, 1): it can only swing to (0, 0, 0.2).
    r = dr.drag("arm", {"pos": [0, 0.5, 1.0]})
    p = np.array(r["poses"]["arm"]["pos"])
    assert np.allclose(p, [0, 0, 0.2], atol=1e-4), p
    assert r["ms"] < 30


def test_limits_clamp_and_report():
    j = hinge("j", "base", "arm", (0, 0, 0), limits={"min": -0.5, "max": 0.5})
    asm = {"instances": [box("base", (0, 0, 0), (0.02, 0.02, 0.02), 1, grounded=True), rod_x("arm", 0, 0.4)],
           "joints": [j]}
    dr = Dragger(build(asm))
    r = dr.drag("arm", {"pos": [0, 0, 1.0]})
    assert r["at_limit"] == ["j"]


def test_four_bar_drag_keeps_loop_closed():
    b = build(fourbar_asm())
    dr = Dragger(b)
    worst = 0.0
    for k in range(30):  # sweep the coupler around in a circle of targets, like a hand would
        a = 2 * math.pi * k / 30
        r = dr.drag("coupler", {"pos": [0.15 + 0.05 * math.cos(a), 0, 0.12 + 0.05 * math.sin(a)]})
        assert r["loop_gap"] < 1e-5, r["loop_gap"]
        assert r["ms"] < 30, r["ms"]
        d = dr.d
        def ang(bid):
            x = d.xmat[bid].reshape(3, 3)[:, 0]
            return math.atan2(x[2], x[0])
        err = (ang(b.body_of["rocker"]) - rocker_angle(ang(b.body_of["crank"])) + math.pi) % (2 * math.pi) - math.pi
        worst = max(worst, abs(err))
    assert math.degrees(worst) < 0.01
