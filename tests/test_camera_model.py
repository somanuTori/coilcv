"""Camera model of the setup planner (system_params.py)."""
import math

import pytest

from src.utils.system_params import (CAMERAS, camera_by_id, distance_for_k, k_for, k_thin_lens, plan_setup)


def test_thin_lens_tends_to_pinhole():
    p, f = 3.1, 25.0
    d = 1e5
    assert math.isclose(k_thin_lens(p, f, d), p * 1e-3 * d / f, rel_tol=1e-3)
    with pytest.raises(ValueError):
        k_thin_lens(p, f, f)


def test_phone_reproduces_measured_k():
    r = plan_setup("iphone15", 0, 0, 150)
    assert math.isclose(r["k_mm_per_px"], 0.115)
    assert r["k_source"] == "calibrated"
    assert r["N_D_px_per_wire"] < 2.0 and not r["gap_ok"]          # lab recordings: 1.7-2.0 px per wire
    assert math.isclose(r["frames_per_rev"], 60 * 60 / 300)          # eq. (62)


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.id)
def test_distance_for_k_inverts_k_for(cam):
    for mode in cam.modes:
        for lens in cam.lenses:
            d = distance_for_k(cam, mode, lens, 0.02)
            assert math.isclose(k_for(cam, mode, lens, d)[0], 0.02, rel_tol=1e-12)


def test_recommended_pi_hq_meets_gap_target():
    cam = camera_by_id("pi_hq")
    d = distance_for_k(cam, cam.modes[0], cam.lenses[1], 0.02)       # 25 mm lens, binned 3.1 um
    assert 180 < d < 190
    r = plan_setup("pi_hq", 0, 1, d)
    assert r["gap_ok"] and r["slot_fits"] and r["speed_ok"]
    assert math.isclose(r["N_D_px_per_wire"], 10.0)
