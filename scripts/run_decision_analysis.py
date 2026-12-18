"""Calibration and decision costs of the selected model (Phase 8, D-048 and D-049).

Reads the validation and test scores that the latest analysis run logged (shift/scores.csv:
the validation-selected XGBoost, refitted and checked against its logged test scores, every
labelled transaction of steps 30-49, three seeds). Needs no data download, no retraining and
no Neo4j.

    uv run python scripts/run_decision_analysis.py

Logs one MLflow run (experiment "analysis", tag role=decision) with:
    decision/calibration.csv   Brier, ECE and mean score vs illicit share, per method/period
    decision/reliability.csv   the reliability bins behind the figure
    decision/cost_sweep.csv    cost, precision, recall and alerts per cost ratio and policy
Then: uv run python scripts/make_results_table.py
"""

import sys
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from fraudgraph.analysis.calibration import METHODS, calibration_table, fit_calibrator, reliability
from fraudgraph.analysis.costs import cost_sweep
from fraudgraph.config import load_config, load_experiment_config
from fraudgraph.tracking import setup_tracking


def latest_analysis_run(experiment: str) -> pd.Series:
    runs = mlflow.search_runs(experiment_names=[experiment],
                              filter_string="tags.role = 'analysis'")  # fmt: skip
    if runs.empty:
        raise SystemExit("No analysis run found; run scripts/run_analysis.py first")
    return runs.sort_values("tags.run_group").iloc[-1]


def main() -> int:
    cfg = load_config("analysis")
    dcfg = cfg["decision"]
    k = load_experiment_config("baselines")["evaluation"]["k"]
    periods = {p: tuple(cfg["periods"][p]) for p in ("val", "before", "after")}
    periods["test"] = (periods["before"][0], periods["after"][1])

    setup_tracking(cfg["experiment"])
    source = latest_analysis_run(cfg["experiment"])
    path = mlflow.artifacts.download_artifacts(
        run_id=source["run_id"], artifact_path="shift/scores.csv"
    )
    scores = pd.read_csv(path, index_col=0)
    steps = scores["time_step"].to_numpy()
    y = scores["label"].to_numpy()
    seeds = sorted(int(c.removeprefix("score_s")) for c in scores if c.startswith("score_s"))

    def in_period(name):
        lo, hi = periods[name]
        return (steps >= lo) & (steps <= hi)

    val = in_period("val")
    calib, rel, sweep = [], [], []
    for seed in seeds:
        s = scores[f"score_s{seed}"].to_numpy()
        # Calibrators are fitted on validation, as thresholds are; test only measures them.
        by_period = {p: (y[in_period(p)], s[in_period(p)]) for p in periods}
        calib.append(calibration_table(y[val], s[val], by_period, dcfg["n_bins"])
                     .assign(seed=seed))  # fmt: skip
        for method in METHODS:
            f = fit_calibrator(method, y[val], s[val])
            for p, (yp, sp) in by_period.items():
                rel.append(reliability(yp, f(sp), dcfg["n_bins"])
                           .assign(seed=seed, method=method, period=p))  # fmt: skip
        for p in ("test", "before", "after"):
            m = in_period(p)
            t = cost_sweep(y[val], s[val], y[m], s[m], steps[m], dcfg["cost_ratios"], k,
                           dcfg["fp_cost"])  # fmt: skip
            sweep.append(t.assign(seed=seed, period=p))
    tables = {
        "decision/calibration.csv": pd.concat(calib, ignore_index=True),
        "decision/reliability.csv": pd.concat(rel, ignore_index=True),
        "decision/cost_sweep.csv": pd.concat(sweep, ignore_index=True),
    }

    c = (
        tables["decision/calibration.csv"]
        .groupby(["method", "period"])[["share", "mean_pred", "brier", "ece"]]
        .mean()
    )
    print(c.round(4).to_string())
    sw = tables["decision/cost_sweep.csv"]
    print(sw[sw["period"] == "test"].groupby(["ratio", "policy"])[
        ["threshold", "precision", "recall", "alerts_per_step", "saved"]
    ].mean().round(3).to_string())  # fmt: skip

    run_group = datetime.now().strftime("%Y%m%d-%H%M%S")
    tags = {"phase": "8", "role": "decision", "model": source["tags.model"],
            "feature_set": source["tags.feature_set"], "run_group": run_group}  # fmt: skip
    with mlflow.start_run(run_name=f"decision/{source['tags.feature_set']}", tags=tags):
        mlflow.log_params({
            "source_analysis_run_group": source["tags.run_group"],
            "n_bins": dcfg["n_bins"],
            "cost_ratios": ",".join(str(r) for r in dcfg["cost_ratios"]),
            "fp_cost": dcfg["fp_cost"],
            "k": k,
        })  # fmt: skip
        for (method, period), r in c.iterrows():
            mlflow.log_metric(f"ece_{method}_{period}", r["ece"])
            mlflow.log_metric(f"brier_{method}_{period}", r["brier"])
        with tempfile.TemporaryDirectory() as tmp:
            for name, table in tables.items():
                out = Path(tmp) / name
                out.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(out)
            mlflow.log_artifacts(tmp)
    n = int(np.isfinite(scores["score_s0"]).sum())
    print(f"\nrun_group {run_group}, from analysis {source['tags.run_group']} ({n} scores)")
    print("Write the tables with: uv run python scripts/make_results_table.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
