"""Calibration measures and calibrators (D-048)."""

import numpy as np
import pytest

from fraudgraph.analysis.calibration import (
    brier,
    calibration_table,
    ece,
    fit_calibrator,
    reliability,
)


def test_brier_is_mean_squared_error_of_the_probability():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.0, 0.5])
    assert brier(y, p) == pytest.approx((0.01 + 0.04 + 0 + 0.25) / 4)


def test_reliability_bins_are_equal_width_and_skip_empty_bins():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.05, 0.05, 0.05, 0.95, 0.85])
    r = reliability(y, p, n_bins=10)
    assert list(r["bin_lo"]) == pytest.approx([0.0, 0.8, 0.9])  # empty bins are not rows
    assert list(r["n"]) == [3, 1, 1]
    assert r["frac_illicit"].iloc[0] == pytest.approx(1 / 3)
    assert r["mean_pred"].iloc[0] == pytest.approx(0.05)


def test_a_score_of_one_falls_in_the_top_bin():
    r = reliability(np.array([1]), np.array([1.0]), n_bins=10)
    assert r["bin_lo"].iloc[0] == pytest.approx(0.9)


def test_ece_is_zero_when_every_bin_matches_its_frequency():
    # Ten transactions at 0.3, three illicit; ten at 0.8, eight illicit.
    p = np.r_[np.full(10, 0.3), np.full(10, 0.8)]
    y = np.r_[np.ones(3), np.zeros(7), np.ones(8), np.zeros(2)]
    assert ece(y, p) == pytest.approx(0.0)


def test_ece_weights_each_bin_by_its_size():
    # Bin at 0.9 holds 1 transaction (licit: gap 0.9); bin at 0.05 holds 9 (licit: gap 0.05).
    p = np.r_[0.9, np.full(9, 0.05)]
    y = np.zeros(10)
    assert ece(y, p) == pytest.approx((1 * 0.9 + 9 * 0.05) / 10)


def test_raw_calibrator_changes_nothing():
    p = np.array([0.1, 0.7, 0.99])
    f = fit_calibrator("raw", np.array([0, 1, 1]), p)
    assert np.array_equal(f(p), p)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_fix_overconfident_scores(method):
    # True probability is 0.2 wherever the model says 0.6, and 0.5 wherever it says 0.99.
    rng = np.random.default_rng(0)
    p = np.r_[np.full(5000, 0.6), np.full(5000, 0.99)]
    y = np.r_[rng.uniform(size=5000) < 0.2, rng.uniform(size=5000) < 0.5].astype(int)
    f = fit_calibrator(method, y, p)
    assert ece(y, f(p)) < 0.02 < ece(y, p)
    # Monotone: calibration must not reorder transactions.
    out = f(np.array([0.6, 0.99]))
    assert out[0] <= out[1]


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_handle_scores_of_exactly_zero_and_one(method):
    p = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5])
    y = np.array([0, 0, 1, 1, 0, 1])
    out = fit_calibrator(method, y, p)(np.array([0.0, 1.0, 0.25]))
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()


def test_unknown_calibrator_is_rejected():
    with pytest.raises(ValueError):
        fit_calibrator("beta", np.array([0, 1]), np.array([0.1, 0.9]))


def test_calibration_table_fits_on_one_period_and_reports_every_period():
    rng = np.random.default_rng(1)
    p_fit = rng.uniform(size=2000)
    y_fit = (rng.uniform(size=2000) < p_fit**2).astype(int)  # raw scores overstate risk
    p_new = rng.uniform(size=1000)
    y_new = (rng.uniform(size=1000) < p_new**2 / 2).astype(int)  # and the illicit share halves
    t = calibration_table(y_fit, p_fit, {"fit": (y_fit, p_fit), "new": (y_new, p_new)}, 10)
    assert set(t["method"]) == {"raw", "platt", "isotonic"}
    assert set(t["period"]) == {"fit", "new"}
    row = t.set_index(["method", "period"])
    assert row.loc[("raw", "new"), "share"] == pytest.approx(y_new.mean())
    assert row.loc[("raw", "new"), "mean_pred"] == pytest.approx(p_new.mean())
    # Calibrating on the fit period helps there...
    assert row.loc[("isotonic", "fit"), "ece"] < row.loc[("raw", "fit"), "ece"]
    # ...but when the illicit share falls, it still overstates risk on the new period.
    assert row.loc[("isotonic", "new"), "mean_pred"] > row.loc[("isotonic", "new"), "share"]
