"""Event classification and the end-to-end demo on a synthetic video with a known stall."""
from pathlib import Path

import pandas as pd

from src.tracking.wire_tracker import classify_event, track_video, TrackerParams
from src.synthetic.winding_sim import SimConfig, write_outputs


def _ev(flags, dur=1.0, inside=True, pos=0.5):
    return pd.Series({"flags": flags, "duration_s": dur, "in_winding_layer": inside, "pos_norm": pos})


def test_classify_event():
    # regression: e.flags is pandas' Series.flags, the column must be read as e["flags"]
    assert classify_event(_ev("linear+speed+lag")) == "displacement_defect"
    assert classify_event(_ev("jump+residual")) == "tracking_artifact"
    assert classify_event(_ev("lag", inside=False)) == "tracking_artifact"
    assert classify_event(_ev("speed")) == "minor"
    assert classify_event(_ev("lag", dur=0.1)) == "minor"
    assert classify_event(_ev("linear+lag", pos=0.01)) == "flange_turnaround"
    assert classify_event(_ev("linear+lag", pos=0.97)) == "flange_turnaround"


def test_synthetic_stall_detected(tmp_path: Path):
    cfg = SimConfig(k_mm_per_px=0.05, turns_per_layer=30, layers=2, stalls=[(6.0, 1.2)], seed=1)
    meta = write_outputs(cfg, tmp_path)
    g = meta["tracker"]
    res = track_video(tmp_path / "video.mp4", "t", tuple(g["band_y"]), tuple(g["nozzle_band_y"]), None,
                      TrackerParams.from_mm(0.05), tables_dir=None, figures_dir=None, verbose=False)
    ev = res["events"]
    hits = ev[(ev["class"] == "displacement_defect") & (ev.t_start_s < 7.7) & (ev.t_end_s > 5.5)]
    assert len(hits) >= 1
    assert (ev["class"] == "displacement_defect").sum() == len(hits)   # no false defects


def test_still_jitter_ignores_parking_offsets():
    # regression: two parked positions 30 px apart must not count as 30 px of jitter
    import numpy as np
    from src.analysis.assess import still_jitter
    rng = np.random.default_rng(0)
    x = np.r_[100 + 0.1 * rng.standard_normal(120), np.linspace(100, 130, 60), 130 + 0.1 * rng.standard_normal(120)]
    assert abs(still_jitter(pd.Series(x), fps=30) - 0.1) < 0.03


def test_still_jitter_ignores_slow_traverse():
    # regression: a slow traverse (0.08 px/frame) must not be treated as a parked wire
    import numpy as np
    from src.analysis.assess import still_jitter
    rng = np.random.default_rng(1)
    x = np.r_[100 + 0.1 * rng.standard_normal(120), 100 + 0.08 * np.arange(300), 124 + 0.1 * rng.standard_normal(120)]
    assert abs(still_jitter(pd.Series(x), fps=60) - 0.1) < 0.03
