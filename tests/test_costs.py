"""Decision costs, the cost-ratio sweep and the capacity policy (D-049)."""

import numpy as np
import pytest

from fraudgraph.analysis.costs import bayes_threshold, capacity_cost, cost_sweep, decision_cost


def test_bayes_threshold_flags_when_expected_miss_cost_exceeds_false_alarm_cost():
    # Flag if p * fn_cost > (1 - p) * fp_cost, i.e. p > fp / (fn + fp).
    assert bayes_threshold(10, 1) == pytest.approx(1 / 11)
    assert bayes_threshold(1, 1) == pytest.approx(0.5)


def test_decision_cost_counts_misses_and_false_alarms():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    d = decision_cost(y, s, threshold=0.5, fn_cost=10, fp_cost=1)
    assert (d["tp"], d["fp"], d["fn"], d["n_flagged"]) == (1, 1, 1, 2)
    assert d["cost"] == 10 * 1 + 1 * 1
    assert d["precision"] == pytest.approx(0.5) and d["recall"] == pytest.approx(0.5)


def test_an_infinite_threshold_flags_nothing():
    y = np.array([1, 0])
    d = decision_cost(y, np.array([0.9, 0.1]), threshold=float("inf"), fn_cost=5, fp_cost=1)
    assert d["n_flagged"] == 0 and d["cost"] == 5 and d["precision"] == 0


def test_capacity_reviews_the_top_k_of_each_step():
    steps = np.array([1, 1, 1, 2, 2, 2])
    y = np.array([1, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.5, 0.1, 0.9, 0.5, 0.1])
    d = capacity_cost(y, s, steps, k=1, fn_cost=10, fp_cost=1)
    # Step 1: catches its illicit. Step 2: reviews a licit one, misses the illicit.
    assert (d["tp"], d["fp"], d["fn"], d["n_flagged"]) == (1, 1, 1, 2)
    assert d["cost"] == 11


def test_capacity_scores_ties_at_the_cutoff_by_expectation():
    steps = np.array([1, 1])
    d = capacity_cost(np.array([1, 0]), np.array([0.5, 0.5]), steps, k=1, fn_cost=10, fp_cost=1)
    assert d["tp"] == pytest.approx(0.5) and d["fp"] == pytest.approx(0.5)


def _toy():
    rng = np.random.default_rng(0)

    def period(n, share):
        y = (rng.uniform(size=n) < share).astype(int)
        s = np.clip(0.3 * y + rng.uniform(size=n) * 0.7, 0, 1)
        return y, s

    y_val, s_val = period(2000, 0.2)
    y_test, s_test = period(3000, 0.1)
    return y_val, s_val, y_test, s_test, np.repeat(np.arange(35, 50), 200)


def test_cost_sweep_has_one_row_per_ratio_and_policy():
    y_val, s_val, y_test, s_test, steps = _toy()
    t = cost_sweep(y_val, s_val, y_test, s_test, steps, ratios=[1, 10, 100], k=20)
    assert len(t) == 3 * 4
    assert set(t["policy"]) == {"validation threshold", "bayes on calibrated", "top k", "nothing"}
    nothing = t[t["policy"] == "nothing"].set_index("ratio")
    assert (nothing["saved"] == 0).all() and (nothing["recall"] == 0).all()
    assert nothing.loc[10, "cost"] == 10 * y_test.sum()
    assert np.allclose(t["alerts_per_step"], t["n_flagged"] / 15)


def test_higher_miss_costs_flag_more_and_catch_more():
    y_val, s_val, y_test, s_test, steps = _toy()
    t = cost_sweep(y_val, s_val, y_test, s_test, steps, ratios=[1, 10, 100], k=20)
    v = t[t["policy"] == "validation threshold"].set_index("ratio")
    assert v.loc[1, "threshold"] >= v.loc[10, "threshold"] >= v.loc[100, "threshold"]
    assert v.loc[1, "recall"] <= v.loc[10, "recall"] <= v.loc[100, "recall"]


def test_thresholds_come_from_validation_only():
    y_val, s_val, y_test, s_test, steps = _toy()
    a = cost_sweep(y_val, s_val, y_test, s_test, steps, ratios=[10], k=20)
    flipped = cost_sweep(y_val, s_val, 1 - y_test, s_test, steps, ratios=[10], k=20)
    pick = ["validation threshold", "bayes on calibrated"]
    ta = a[a["policy"].isin(pick)]["threshold"].to_numpy()
    tf = flipped[flipped["policy"].isin(pick)]["threshold"].to_numpy()
    assert np.array_equal(ta, tf)  # test labels never move a threshold
