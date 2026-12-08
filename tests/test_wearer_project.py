"""The project's wearer block (CONTRACT 57): motion resolves its suits through the engine (fake engine here)."""

from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest

from anvil_motion import engine as E
from anvil_motion.model import build

STL = "/home/bodas/data/trial2/mech/cad/stl/"
pytestmark = pytest.mark.skipif(not os.path.exists(STL), reason="trial2's STLs are not on this machine")


def _fake_engine():
    import trimesh
    meshes = {"o2_cuff": trimesh.load(STL + "o2_cuff.stl"), "rear": trimesh.load(STL + "rear.stl")}

    async def call(method, **p):
        m = meshes[p["part"]]
        if method == "part.mass_properties":
            return {"mass": 0.9, "com": (m.centroid / 1000).tolist(), "inertia": (np.eye(3) * 0.01).tolist(),
                    "density_source": "materials:aluminium-a356-t6-sand#rho"}
        if method == "geometry.tessellate":
            return {"positions": (np.asarray(m.vertices) / 1000).ravel().tolist(),
                    "indices": np.asarray(m.faces).ravel().tolist()}
        raise AssertionError(method)
    return call


def test_project_suits_resolve_and_build():
    asm = {"instances": [{"id": "rear1", "part": "rear", "pose": {"pos": [0.0, 0.0, 0.01], "quat": [1, 0, 0, 0]}}]}
    wb = {"profile": "ansur2-male-p50", "active_suit": "o2",
          "suits": [{"id": "o2", "label": "option 2", "origin": "kjc_l", "parts": [
              {"id": "cuff", "part": "o2_cuff", "carrier": "bushing:thigh_l", "stiffness": "high"},
              {"id": "pack", "instance": "rear1", "carrier": "pin:cuff", "follow": "knee_flex_l"},
              {"id": "ghost", "instance": "nope", "carrier": "pin:cuff"}]}]}
    spec: dict = {}
    asyncio.run(E._project_wearer(_fake_engine(), wb, asm, spec))
    assert spec["wearer"]["profile"] == "ansur2-male-p50"
    suit = spec["wearer"]["suit"]
    assert [p["id"] for p in suit["parts"]] == ["cuff", "pack"]
    pr = spec["wearer_project"]["problems"]  # a dangling instance is reported, not fatal
    assert pr == [{"suit": "o2", "part_id": "ghost", "message": pr[0]["message"]}] and "nope" in pr[0]["message"]
    # the instance's pose is applied: the rear shell sits 10 mm higher than its part frame says
    v_inst = np.asarray(suit["parts"][1]["mesh"]["vertices"])
    assert v_inst[:, 2].min() == pytest.approx(-0.330 + 0.010, abs=1e-6)
    B = build({"instances": [], "wearer": {**spec["wearer"], "root": "driven"}})
    assert B.suit["parts"]["cuff"]["mass"] == pytest.approx(0.9)
    assert "engine part.mass_properties" in B.suit["parts"]["pack"]["mass_source"]


def test_a_suit_part_without_material_is_a_problem_not_a_failed_load():
    """anvil-d6's first real-engine load: an empty part with no material failed the whole assembly.load. Now it is
    left out of that suit with the reason, or takes the suit part's declared mass."""
    base = _fake_engine()

    async def call(method, **p):
        if method == "part.mass_properties":
            raise E.EngineError("engine part.mass_properties: part 'o2_cuff' has no material, so it has no density")
        return await base(method, **p)
    wb = {"active_suit": "a", "suits": [
        {"id": "a", "parts": [{"id": "cuff", "part": "o2_cuff", "carrier": "bushing:thigh_l"}]},
        {"id": "b", "parts": [{"id": "cuff", "part": "o2_cuff", "carrier": "bushing:thigh_l", "mass": 1.1,
                               "mass_source": "declared"}]}]}
    spec: dict = {}
    asyncio.run(E._project_wearer(call, wb, {"instances": []}, spec))
    assert spec["wearer_suits"]["a"]["parts"] == []
    assert "no material" in spec["wearer_project"]["problems"][0]["message"]
    assert spec["wearer_suits"]["b"]["parts"][0]["mass"] == 1.1
    B = build({"instances": [], "wearer": {"profile": "ansur2-male-p50", "suit": spec["wearer_suits"]["b"]}})
    assert B.suit["parts"]["cuff"]["mass"] == pytest.approx(1.1)
