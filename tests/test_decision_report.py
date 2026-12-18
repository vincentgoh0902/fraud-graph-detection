"""Phase 8 tables and figures, built from artefacts shaped like the decision run's."""

import numpy as np
import pandas as pd
import pytest

from fraudgraph.analysis import decision_report as dr
from fraudgraph.analysis.calibration import METHODS, calibration_table, fit_calibrator, reliability
from fraudgraph.analysis.costs import cost_sweep
from fraudgraph.evaluation.plots import cost_sweep_figure, reliability_figure


@pytest.fixture(scope="module")
def artefacts():
    rng = np.random.default_rng(0)

    def period(n, share):
        y = (rng.uniform(size=n) < share).astype(int)
        s = np.clip(0.5 * y + rng.uniform(size=n) * 0.5, 0, 1)
        return y, s

    data = {"val": period(1500, 0.2), "before": period(1600, 0.1), "after": period(1400, 0.03)}
    steps = {
        "before": np.repeat(np.arange(35, 43), 200),
        "after": np.repeat(np.arange(43, 50), 200),
    }
    calib, rel, sweep = [], [], []
    for seed in (0, 1):
        y_val, s_val = data["val"]
        calib.append(calibration_table(y_val, s_val, data, 10).assign(seed=seed))
        for m in METHODS:
            f = fit_calibrator(m, y_val, s_val)
            for p, (y, s) in data.items():
                rel.append(reliability(y, f(s), 10).assign(seed=seed, method=m, period=p))
        y_t = np.r_[data["before"][0], data["after"][0]]
        s_t = np.r_[data["before"][1], data["after"][1]]
        st = np.r_[steps["before"], steps["after"]]
        for p, (y, s, stp) in {"test": (y_t, s_t, st), "before": (*data["before"], steps["before"]),
                               "after": (*data["after"], steps["after"])}.items():  # fmt: skip
            sweep.append(cost_sweep(y_val, s_val, y, s, stp, [1, 2, 10, 50], 20)
                         .assign(seed=seed, period=p))  # fmt: skip
    return (pd.concat(calib, ignore_index=True), pd.concat(rel, ignore_index=True),
            pd.concat(sweep, ignore_index=True))  # fmt: skip


def test_calibration_table_has_a_row_per_period_and_method(artefacts):
    calib, _, _ = artefacts
    text = dr.calibration_table(calib)
    assert text.count("\n") == 1 + 3 * 3
    assert "calibrators fitted here" in text


def test_middle_band_pools_only_the_middle_bins(artefacts):
    _, rel, _ = artefacts
    mb = dr.middle_band(rel, "before")
    assert set(mb.index) == set(METHODS)
    assert ((mb["mean_score"] >= 0.1) & (mb["mean_score"] <= 0.9)).all()
    assert (mb["share_of_transactions"] < 1).all()
    assert "Overstatement" in dr.middle_band_table(rel)


def test_cost_tables(artefacts):
    _, _, sweep = artefacts
    text = dr.cost_sweep_table(sweep, 20)
    assert text.count("\n") == 1 + 4  # one row per ratio
    assert "Top 20 per step" in dr.period_cost_table(sweep, 10, 20)
    assert dr.readme_table(sweep, 20).count("\n") == 1 + 4


def test_figures_are_written(artefacts, tmp_path):
    _, rel, sweep = artefacts
    reliability_figure(rel, 0, tmp_path / "rel.png")
    cost_sweep_figure(sweep, 20, tmp_path / "cost.png")
    assert (tmp_path / "rel.png").stat().st_size > 10_000
    assert (tmp_path / "cost.png").stat().st_size > 10_000
