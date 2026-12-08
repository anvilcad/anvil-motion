"""The chest under a blunt impact (wearer/thorax.py) and the torso rows of the contact foundation."""

import pytest

from anvil_motion.suit_run import foundation
from anvil_motion.wearer.thorax import impact


@pytest.mark.parametrize("m,v,plateau,peak,dmax", [
    (19.5, 4.92, 2650, 2800, 0.050),  # Thunnissen 1994 Fig. 3, Lobdell's original model, read off the plot
    (23.1, 7.15, 3900, 4800, 0.068),  # Fig. 4
])
def test_lobdell_reproduces_the_published_curves(m, v, plateau, peak, dmax):
    r = impact(m, v)
    assert r["plateau_force_N"] == pytest.approx(plateau, rel=0.05)
    assert r["peak_force_N"] == pytest.approx(peak, rel=0.06)
    assert r["max_deflection_m"] == pytest.approx(dmax, rel=0.08)
    assert 0.2 < r["vc_max_m_s"] < 1.0


def test_impact_converges_and_a_massless_plate_is_no_plate():
    a, b = impact(23.1, 7.15), impact(23.1, 7.15, dt=1e-6)
    assert a["peak_force_N"] == pytest.approx(b["peak_force_N"], rel=0.01)
    assert a["max_deflection_m"] == pytest.approx(b["max_deflection_m"], rel=0.01)
    c = impact(23.1, 7.15, plate_kg=0.0, contact_k=1e6)
    assert c["peak_force_N"] == pytest.approx(a["peak_force_N"], rel=1e-6)


def test_a_light_fast_hit_through_a_plate_peaks_before_the_chest_moves():
    r = impact(5.0, 8.0, plate_kg=1.5, contact_k=2e6)
    assert r["deflection_at_peak_m"] < 0.5 * r["max_deflection_m"]
    assert r["force_at_max_deflection_N"] < r["peak_force_N"]


def test_torso_rows_carry_what_is_under_the_tissue():
    """manager-18/suit-torso-7a: the chest wall is compliant (no rigid stop at d = h), with a quasi-static set and
    an impact set, each sourced; the back has no depth source and says so instead of a number."""
    P = foundation()["patches"]
    assert P["thigh_band"]["under"]["kind"] == "rigid"
    st = P["chest_sternum"]
    assert st["under"]["kind"] == "compliant" and st["tissue_depth_to_bone_m"] == pytest.approx(0.0179)
    assert "MANUBRIUM" in st["what"] and P["chest_pectoral"]["tissue_depth_to_bone_m"] == pytest.approx(0.024)
    kinds = {s["kind"]: s for s in st["under"]["sets"]}
    assert kinds["quasi_static"]["beta_N_per_m"] == 5490.0 and "Tsitlik" in kinds["quasi_static"]["source"]
    assert "Lobdell" in kinds["impact"]["source"] and len(kinds["impact"]["valid_for"]) == 2
    assert P["chest_pectoral"]["status"].startswith("provisional")
    back = P["back_scapular"]
    assert back["tissue_depth_to_bone_m"] is None and "kw_Pa_per_m" not in back
