"""The two reference points of D-047: random ranking and the best one-feature rule."""

import mlflow
import numpy as np
import pandas as pd
import pytest

from fraudgraph.data.split import temporal_split
from fraudgraph.evaluation.report import simple_baselines_table
from fraudgraph.models.baselines import best_single_feature, run_baselines, simple_fit_fn


def test_rule_picks_its_feature_from_training_rows_only():
    # Column 0 separates the classes perfectly outside the mask (validation/test) but is
    # noise inside it; column 1 separates them inside the mask. The rule must pick column 1.
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    mask = np.array([True, True, True, True, False, False, False, False])
    X = np.array(
        [[0, 9], [1, 1], [1, 8], [0, 2],  # in the mask: column 1 is high for illicit
         [9, 0], [0, 0], [9, 0], [0, 0]],  # outside: column 0 is high for illicit
        dtype=np.float32,
    )  # fmt: skip
    assert best_single_feature(X, y, mask) == (1, 1)


def test_rule_can_flag_low_values():
    y = np.array([1, 0, 1, 0])
    X = np.array([[0.1], [0.9], [0.2], [0.8]], dtype=np.float32)  # low = illicit
    assert best_single_feature(X, y, np.ones(4, dtype=bool)) == (0, -1)


def test_random_scores_are_reproducible_per_seed(data, split_cfg):
    split = temporal_split(data.nodes, split_cfg)
    y = data.nodes["label"].to_numpy()
    fit = simple_fit_fn("random", np.zeros((len(y), 1)), y, split)
    a, b, other = fit({}, 0), fit({}, 0), fit({}, 1)
    assert np.array_equal(a("val"), a("val"))  # scoring twice: same scores
    assert np.array_equal(a("test"), b("test"))  # same seed: same scores
    assert not np.array_equal(a("test"), other("test"))
    assert ((a("test") >= 0) & (a("test") < 1)).all()


def test_simple_baselines_run_through_the_protocol(data, split_cfg, tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("simple")
    cfg = {
        "feature_sets": ["all"],
        "seeds": [0, 1],
        "evaluation": {"k": 2, "extra_ks": [5], "fn_cost": 10, "fp_cost": 1, "n_bootstrap": 10},
        "models": {
            "random": {"grid": {}},
            "one_feature_rule": {"deterministic": True, "grid": {}},
        },
    }
    try:
        run_baselines(data, split_cfg, cfg, run_group="g")
        final = mlflow.search_runs(filter_string="tags.role = 'final'")
    finally:
        mlflow.end_run()
    assert sorted(final["tags.model"]) == ["one_feature_rule", "random", "random"]
    assert final["metrics.test_pr_auc"].between(0, 1).all()
    rule = final[final["tags.model"] == "one_feature_rule"].iloc[0]
    assert rule["params.rule_feature"] in data.local_cols + data.agg_cols
    assert rule["params.rule_sign"] in {"1", "-1"}


def _finals(rows):
    df = pd.DataFrame(rows, columns=["tags.model", "tags.feature_set", "p", "pr"])
    df["metrics.test_precision_at_20"] = df["p"]
    df["metrics.test_pr_auc"] = df["pr"]
    return df


def test_simple_baselines_table_shows_counts_and_lift():
    finals = _finals([
        ("random", "all", 0.10, 0.09), ("random", "all", 0.10, 0.11),
        ("one_feature_rule", "all", 0.30, 0.40),
        ("xgboost", "all", 0.55, 0.79), ("xgboost", "all", 0.55, 0.79),
        ("xgboost", "local", 0.99, 0.99),  # other feature sets are not in this table
    ])  # fmt: skip
    out = simple_baselines_table(finals, k=20)
    assert out.splitlines()[0] == (
        "| Model | Test PR-AUC | Precision@20 | Illicit in the top 20 | × random |"
    )
    assert "| Random ranking | 0.100 ± 0.014 | 0.100 ± 0.000 | 2.0 | 1.0× |" in out
    assert "| One-feature rule (b) | 0.400 | 0.300 | 6.0 | 3.0× |" in out
    assert "| XGBoost (b) | 0.790 ± 0.000 | 0.550 ± 0.000 | 11.0 | 5.5× |" in out
    assert "0.99" not in out
    assert "Logistic regression" not in out  # no runs: row skipped


def test_simple_baselines_table_needs_random_runs():
    with pytest.raises(ValueError, match="random"):
        simple_baselines_table(_finals([("xgboost", "all", 0.5, 0.8)]), k=20)
