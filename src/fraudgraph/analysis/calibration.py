"""Calibration: does a score of 0.8 mean an 80% chance of being illicit? (D-048)

Measures:
- Brier score: mean squared error of the score as a probability. Lower is better. It mixes
  calibration with ranking quality, so it is read next to ECE, not alone.
- ECE (expected calibration error): put scores into equal-width bins; in each, compare the
  mean score with the share that is actually illicit; average the gaps, weighted by bin size.
- Calibration in the large: the mean score against the period's illicit share. The quickest
  check, and the one a change in the illicit share breaks first.

Calibrators, both monotone, so they never reorder transactions (PR-AUC barely moves; isotonic
can merge near-equal scores into ties):
- platt: a logistic regression on the logit of the score (two parameters).
- isotonic: a non-decreasing step function, fitted to the observed frequencies.

All probabilities here are P(illicit | labelled): unknown-label transactions have no ground
truth, so they cannot be checked.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Calibrator = Callable[[np.ndarray], np.ndarray]
METHODS = ("raw", "platt", "isotonic")

# XGBoost gives many scores of exactly 0.0 or 1.0 in float32; the logit of those is
# infinite, so scores are clipped this far inside (0, 1) before Platt scaling.
LOGIT_EPS = 1e-6


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """One row per non-empty equal-width bin: its edges, size, mean score and illicit share.

    Equal-width, not equal-count: the scores sit almost entirely near 0 or 1, so equal-count
    bins would put nearly every bin at about 0 and leave the high scores, where alerts are
    raised, in one bin. The size column shows how much each point rests on.
    """
    # A score of exactly 1.0 belongs in the top bin, not a bin of its own.
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": idx, "y": y, "p": p})
    g = df.groupby("bin")
    out = pd.DataFrame({"n": g.size(), "mean_pred": g["p"].mean(), "frac_illicit": g["y"].mean()})
    out.insert(0, "bin_lo", out.index / n_bins)
    out.insert(1, "bin_hi", (out.index + 1) / n_bins)
    return out.reset_index(drop=True)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    r = reliability(y, p, n_bins)
    return float((r["n"] * (r["mean_pred"] - r["frac_illicit"]).abs()).sum() / r["n"].sum())


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method: str, y: np.ndarray, p: np.ndarray) -> Calibrator:
    """Fit a calibrator on (y, p) and return the function that maps scores to probabilities."""
    if method == "raw":
        return lambda q: q
    if method == "platt":
        # Effectively unregularised: two parameters fitted on thousands of rows need no
        # shrinkage, and the default C=1 would pull the slope towards zero.
        lr = LogisticRegression(C=1e6).fit(_logit(p), y)
        return lambda q: lr.predict_proba(_logit(q))[:, 1]
    if method == "isotonic":
        # out_of_bounds="clip": a score outside the fitted range gets the nearest end value.
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return lambda q: iso.predict(q)
    raise ValueError(f"Unknown calibrator {method!r}; expected one of {METHODS}")


def calibration_table(
    y_fit: np.ndarray,
    p_fit: np.ndarray,
    periods: dict[str, tuple[np.ndarray, np.ndarray]],
    n_bins: int,
) -> pd.DataFrame:
    """Fit each calibrator on (y_fit, p_fit), then measure it on every period.

    A period that is the fit data itself is in-sample for the calibrator, and reads as
    better than it is; the caller labels it so.
    """
    rows = []
    for method in METHODS:
        f = fit_calibrator(method, y_fit, p_fit)
        for name, (y, p) in periods.items():
            q = f(p)
            rows.append({
                "method": method,
                "period": name,
                "n": len(y),
                "share": float(y.mean()),
                "mean_pred": float(q.mean()),
                "brier": brier(y, q),
                "ece": ece(y, q, n_bins),
            })  # fmt: skip
    return pd.DataFrame(rows)
