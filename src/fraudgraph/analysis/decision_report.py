"""Calibration and decision-cost tables (Phase 8), from the decision run's artefacts.

Every function takes a table exactly as scripts/run_decision_analysis.py logged it and
averages over seeds, so no number in these blocks is typed by hand.
"""

import pandas as pd

from fraudgraph.analysis.report import PERIOD_NAMES, _lines

METHOD_NAMES = {"raw": "Raw score", "platt": "Platt scaling", "isotonic": "Isotonic"}
POLICY_NAMES = {
    "validation threshold": "Threshold from validation counts",
    "bayes on calibrated": "Calibrated, flag above 1/(1+ratio)",
    "top k": "Top {k} per step",
    "nothing": "Flag nothing",
}
CAL_PERIODS = ("val", "before", "after")
# Scores between these values are the "middle band": few transactions, but it is where a
# threshold decides between flagging and not (D-048).
MIDDLE = (0.1, 0.9)


def _period(p: str) -> str:
    return PERIOD_NAMES[p] + (" (calibrators fitted here)" if p == "val" else "")


def calibration_table(calib: pd.DataFrame) -> str:
    """Per period: the actual illicit share, then each method's mean score, ECE and Brier."""
    m = calib.groupby(["period", "method"])[["share", "mean_pred", "ece", "brier"]].mean()
    rows = []
    for p in CAL_PERIODS:
        share = m.loc[(p, "raw"), "share"]
        for method, name in METHOD_NAMES.items():
            r = m.loc[(p, method)]
            rows.append([_period(p), f"{share:.3f}", name, f"{r['mean_pred']:.3f}",
                         f"{r['ece']:.3f}", f"{r['brier']:.4f}"])  # fmt: skip
    return _lines(["Period", "Illicit share", "Method", "Mean score", "ECE", "Brier"], rows)


def middle_band(rel: pd.DataFrame, period: str) -> pd.DataFrame:
    """Per method: share of transactions scored in the middle band, their mean score and
    their actual illicit share (bins pooled, weighted by size; then mean over seeds)."""
    lo, hi = MIDDLE
    r = rel[(rel["period"] == period) & (rel["bin_lo"] >= lo - 1e-9)
            & (rel["bin_hi"] <= hi + 1e-9)]  # fmt: skip
    totals = rel[rel["period"] == period].groupby(["method", "seed"])["n"].sum()
    w = r.assign(sp=r["n"] * r["mean_pred"], sy=r["n"] * r["frac_illicit"])
    g = w.groupby(["method", "seed"])[["n", "sp", "sy"]].sum()
    out = pd.DataFrame({
        "share_of_transactions": g["n"] / totals.loc[g.index],
        "mean_score": g["sp"] / g["n"],
        "illicit_share": g["sy"] / g["n"],
    })  # fmt: skip
    return out.groupby("method").mean()


def middle_band_table(rel: pd.DataFrame) -> str:
    rows = []
    for p in ("before", "after"):
        mb = middle_band(rel, p)
        for method in ("raw", "isotonic"):
            r = mb.loc[method]
            ratio = r["mean_score"] / r["illicit_share"] if r["illicit_share"] else float("inf")
            rows.append([PERIOD_NAMES[p], METHOD_NAMES[method],
                         f"{r['share_of_transactions']:.1%}", f"{r['mean_score']:.3f}",
                         f"{r['illicit_share']:.3f}", f"{ratio:.1f}×"])  # fmt: skip
    lo, hi = MIDDLE
    header = ["Period", "Method", f"Transactions scored {lo}–{hi}", "Their mean score",
              "Actually illicit", "Overstatement"]  # fmt: skip
    return _lines(header, rows)


def _mean(sweep: pd.DataFrame, period: str) -> pd.DataFrame:
    cols = ["threshold", "precision", "recall", "alerts_per_step", "saved"]
    return sweep[sweep["period"] == period].groupby(["ratio", "policy"])[cols].mean()


def cost_sweep_table(sweep: pd.DataFrame, k: int) -> str:
    """Test steps 35-49, one row per cost ratio: the validation-count threshold's decisions,
    the calibrated Bayes threshold's, and the fixed top-k queue's cost saving."""
    m = _mean(sweep, "test")
    rows = []
    for ratio in sorted(sweep["ratio"].unique()):
        v, b, t = (m.loc[(ratio, p)] for p in ("validation threshold", "bayes on calibrated",
                                               "top k"))  # fmt: skip
        rows.append([f"{ratio:g}×", f"{v['threshold']:.3f}", f"{v['precision']:.3f}",
                     f"{v['recall']:.3f}", f"{v['alerts_per_step']:.0f}", f"{v['saved']:.0%}",
                     f"{b['precision']:.3f} / {b['recall']:.3f}",
                     f"{t['saved']:.0%}"])  # fmt: skip
    header = ["Miss costs", "Threshold", "Precision", "Recall", "Alerts per step",
              "Cost saved", "Calibrated 1/(1+ratio): precision / recall",
              f"Top {k} per step: cost saved"]  # fmt: skip
    return _lines(header, rows)


def period_cost_table(sweep: pd.DataFrame, ratio: float, k: int) -> str:
    rows = []
    for p in ("before", "after"):
        m = _mean(sweep, p)
        for policy, name in POLICY_NAMES.items():
            if policy == "nothing":
                continue
            r = m.loc[(ratio, policy)]
            rows.append([PERIOD_NAMES[p], name.format(k=k), f"{r['precision']:.3f}",
                         f"{r['recall']:.3f}", f"{r['alerts_per_step']:.0f}",
                         f"{r['saved']:.0%}"])  # fmt: skip
    return _lines(["Period", "Policy", "Precision", "Recall", "Alerts per step", "Cost saved"],
                  rows)  # fmt: skip


def readme_table(sweep: pd.DataFrame, k: int, ratios=(2, 10, 50)) -> str:
    """The README's short version: three cost ratios against the fixed top-k queue."""
    m = _mean(sweep, "test")
    rows = []
    for ratio in ratios:
        v = m.loc[(ratio, "validation threshold")]
        rows.append([f"{ratio:g}×", f"{v['alerts_per_step']:.0f}", f"{v['precision']:.2f}",
                     f"{v['recall']:.2f}"])  # fmt: skip
    t = m.loc[(ratios[0], "top k")]
    rows.append([f"Top {k} per step (any ratio)", f"{k}", f"{t['precision']:.2f}",
                 f"{t['recall']:.2f}"])  # fmt: skip
    return _lines(["A miss costs", "Alerts per step", "Precision", "Recall"], rows)
