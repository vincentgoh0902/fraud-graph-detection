"""What the model's decisions cost, and how that depends on the assumed costs (D-049).

The decision: an investigator reviews flagged transactions. A false alarm costs review time
(fp_cost); a missed illicit transaction costs whatever the laundering costs (fn_cost). Only
the ratio matters for which threshold is best, and the ratio is an assumption (10x in the
brief), not a measured figure, so this module sweeps it.

Four policies, each turned into flags and costed on test:
- validation threshold: the threshold minimising cost on validation, picked from counts
  (metrics.cost_threshold), the way the main results do it.
- bayes on calibrated: calibrate the scores on validation (isotonic), then flag when the
  probability exceeds fp / (fn + fp). Correct only if the probabilities are calibrated on the
  period being scored, which a change in the illicit share breaks.
- top k: review the k highest scores of every step, whatever the costs: a fixed capacity.
- nothing: flag nothing. The cost every other policy is measured against.

Counts cover labelled transactions only, as in all metrics here (D-015). A real queue would
also hold unknown-label transactions, so alerts per step is a lower bound.
"""

import numpy as np
import pandas as pd

from fraudgraph.analysis.calibration import fit_calibrator
from fraudgraph.evaluation.metrics import cost_threshold, precision_recall_at_k

POLICIES = ("validation threshold", "bayes on calibrated", "top k", "nothing")


def bayes_threshold(fn_cost: float, fp_cost: float) -> float:
    """Flag when p * fn_cost > (1 - p) * fp_cost, i.e. when p > fp / (fn + fp)."""
    return fp_cost / (fn_cost + fp_cost)


def _summary(tp, fp, n_pos, fn_cost, fp_cost) -> dict[str, float]:
    fn = n_pos - tp
    n_flagged = tp + fp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_flagged": n_flagged,
        "precision": tp / n_flagged if n_flagged else 0.0,
        "recall": tp / n_pos if n_pos else 0.0,
        "cost": fn_cost * fn + fp_cost * fp,
    }


def decision_cost(
    y: np.ndarray, score: np.ndarray, threshold: float, fn_cost: float, fp_cost: float
) -> dict[str, float]:
    """Flag score >= threshold; an infinite threshold flags nothing."""
    flagged = score >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    return _summary(tp, fp, int(y.sum()), fn_cost, fp_cost)


def capacity_cost(
    y: np.ndarray, score: np.ndarray, steps: np.ndarray, k: int, fn_cost: float, fp_cost: float
) -> dict[str, float]:
    """Review the top k of each step. Ties at the cut-off count by expectation (D-015)."""
    tp = fp = 0.0
    for step in np.unique(steps):
        m = steps == step
        reviewed = min(k, int(m.sum()))
        precision, _ = precision_recall_at_k(y[m], score[m], k)
        tp += precision * reviewed
        fp += (1 - precision) * reviewed
    return _summary(tp, fp, int(y.sum()), fn_cost, fp_cost)


def cost_sweep(
    y_val: np.ndarray,
    s_val: np.ndarray,
    y_test: np.ndarray,
    s_test: np.ndarray,
    steps_test: np.ndarray,
    ratios: list[float],
    k: int,
    fp_cost: float = 1.0,
) -> pd.DataFrame:
    """One row per (cost ratio, policy). Thresholds use validation only; test is only costed.

    saved: the share of the flag-nothing cost the policy avoids (1 = no cost at all,
    0 = no better than flagging nothing, negative = worse).
    """
    n_steps = len(np.unique(steps_test))
    calibrate = fit_calibrator("isotonic", y_val, s_val)
    s_test_cal = calibrate(s_test)
    rows = []
    for ratio in ratios:
        fn_cost = ratio * fp_cost
        t_val = cost_threshold(y_val, s_val, fn_cost, fp_cost)
        t_bayes = bayes_threshold(fn_cost, fp_cost)
        results = {
            "validation threshold": (t_val, decision_cost(y_test, s_test, t_val, fn_cost, fp_cost)),
            "bayes on calibrated": (
                t_bayes, decision_cost(y_test, s_test_cal, t_bayes, fn_cost, fp_cost)
            ),
            "top k": (np.nan, capacity_cost(y_test, s_test, steps_test, k, fn_cost, fp_cost)),
            "nothing": (np.inf, decision_cost(y_test, s_test, np.inf, fn_cost, fp_cost)),
        }  # fmt: skip
        nothing = results["nothing"][1]["cost"]
        for policy, (threshold, d) in results.items():
            rows.append({
                "ratio": ratio,
                "policy": policy,
                "threshold": threshold,
                **d,
                "alerts_per_step": d["n_flagged"] / n_steps,
                "saved": 1 - d["cost"] / nothing if nothing else 0.0,
            })  # fmt: skip
    return pd.DataFrame(rows)
