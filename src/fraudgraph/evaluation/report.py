"""Build README results tables from logged MLflow runs, so no number is typed by hand."""

import re

import pandas as pd

MODEL_NAMES = {
    "random": "Random ranking",
    "one_feature_rule": "One-feature rule",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "gcn": "GCN",
    "sage": "GraphSAGE",
}
FEATURE_NAMES = {
    "local": "(a) local",
    "all": "(b) local + aggregated",
    "local+graph": "(c) local + graph",
    "all+graph": "(b) + graph",
    "local+structure": "local + structure only",
    "local+emb": "(a) + GNN embeddings (hybrid)",
    "all+emb": "(b) + GNN embeddings (hybrid)",
}
# The comparisons that answer the research question (D-003, D-021), as (from, to).
COMPARISONS = [
    ("local", "all"),
    ("local", "local+graph"),
    ("local", "local+structure"),
    ("all", "all+graph"),
]


def latest_finals(runs: pd.DataFrame) -> pd.DataFrame:
    """Final runs from the most recent run_group of each (model, feature set).

    Re-running an experiment adds a new run_group (a timestamp); older ones stay in
    MLflow for the record but don't enter the table.
    """
    final = runs[runs["tags.role"] == "final"]
    latest = final.groupby(["tags.model", "tags.feature_set"])["tags.run_group"].transform("max")
    return final[final["tags.run_group"] == latest]


def mean_std(values: pd.Series) -> str:
    v = values.to_numpy(dtype=float)
    if len(v) == 1:
        return f"{v[0]:.3f}"  # deterministic model: one run, no spread (D-006)
    # ddof=1: sample standard deviation across seeds.
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


LOSS_NAMES = {"weighted_ce": "weighted CE", "focal": "focal"}

# Row order of the all-model table (Phase 4): tabular models, then graph features, then
# GNNs, then the hybrids, each on (a) before (b).
ALL_MODELS_ORDER = [
    *[(m, fs) for fs in ("local", "all") for m in ("logreg", "random_forest", "xgboost")],
    ("xgboost", "local+graph"),
    ("xgboost", "local+structure"),
    ("xgboost", "all+graph"),
    *[(m, fs) for m in ("gcn", "sage") for fs in ("local", "all")],
    ("xgboost", "local+emb"),
    ("xgboost", "all+emb"),
]


def model_label(model: str, feature_set: str) -> str:
    return f"{MODEL_NAMES[model]}, {FEATURE_NAMES[feature_set]}"


def _table(
    finals: pd.DataFrame,
    columns: dict[str, str],
    order: list[tuple[str, str]] | None = None,
) -> str:
    header = ["Model", "Features", "Seeds", *columns.values()]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    order = order or [(m, f) for f in FEATURE_NAMES for m in MODEL_NAMES]
    for model, fs in order:
        g = finals[(finals["tags.model"] == model) & (finals["tags.feature_set"] == fs)]
        if g.empty:
            continue
        cells = [MODEL_NAMES[model], FEATURE_NAMES[fs], str(len(g))]
        cells += [mean_std(g[f"metrics.{c}"]) for c in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def results_tables(runs: pd.DataFrame, k: int, leads: tuple[str, str] = ("", "")) -> str:
    """Ranking and decision tables; each lead sentence, if given, goes before its table."""
    finals = latest_finals(runs)
    ranking_lead, decision_lead = (f"{lead}\n\n" if lead else "" for lead in leads)
    ranking = {
        "val_pr_auc": "Val PR-AUC",
        "test_pr_auc": "Test PR-AUC",
        f"test_precision_at_{k}": f"Precision@{k}",
        f"test_recall_at_{k}": f"Recall@{k}",
    }
    decisions = {
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_cost_precision": "Precision (cost)",
        "test_cost_recall": "Recall (cost)",
        "test_cost_f1": "F1 (cost)",
    }
    return (
        ranking_lead
        + "**Ranking quality** (test steps 35–49; precision/recall@K are per-step means)\n\n"
        + _table(finals, ranking)
        + "\n\n"
        + decision_lead
        + "**Decisions at the validation-tuned threshold** (left: max-F1 threshold; "
        "right: cost threshold, a miss costs 10× a false alarm)\n\n"
        + _table(finals, decisions)
        + "\n\nMean ± sample standard deviation over seeds."
    )


def replace_between_markers(text: str, block: str, name: str) -> str:
    """Replace the content between <!-- name:start --> and <!-- name:end -->."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), flags=re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"Markers {start} ... {end} not found")
    # A function replacement, so backslashes in the block are not read as escapes.
    return pattern.sub(lambda _: f"{start}\n{block}\n{end}", text)


def comparison_table(finals: pd.DataFrame, model: str, k: int) -> str:
    """Change in each metric along each planned comparison, for one model.

    The change is the difference of the seed means. Seeds are not paired across feature
    sets, so no spread is given for it; the per-set spreads are in the main tables.
    """
    metrics = {
        "test_pr_auc": "test PR-AUC",
        f"test_precision_at_{k}": f"precision@{k}",
        "test_f1": "F1 (max-F1 threshold)",
    }
    header = ["From", "To", *[f"{name}: from → to (change)" for name in metrics.values()]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    m = finals[finals["tags.model"] == model]
    for src, dst in COMPARISONS:
        a, b = m[m["tags.feature_set"] == src], m[m["tags.feature_set"] == dst]
        if a.empty or b.empty:
            continue
        cells = [FEATURE_NAMES[src], FEATURE_NAMES[dst]]
        for col in metrics:
            x, y = a[f"metrics.{col}"].mean(), b[f"metrics.{col}"].mean()
            change = round(y - x, 3) + 0.0  # + 0.0 turns -0.0 into 0.0, so no "-0.000"
            cells.append(f"{x:.3f} → {y:.3f} ({change:+.3f})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def signed(v: float) -> str:
    return f"{round(v, 3) + 0.0:+.3f}"  # + 0.0 turns -0.0 into 0.0


def _interval(r: dict[str, float], metric: str) -> str:
    """'change [lo, hi]' for one metric of a bootstrap result."""
    change, lo, hi = (signed(r[f"{metric}_{part}"]) for part in ("change", "lo", "hi"))
    return f"{change} [{lo}, {hi}]"


def interval_table(intervals: dict[tuple[str, str], dict[str, float]], k: int) -> str:
    """The paired step bootstrap (D-024) for each comparison, in COMPARISONS order."""
    rows = [
        (FEATURE_NAMES[src], FEATURE_NAMES[dst], intervals[(src, dst)])
        for src, dst in COMPARISONS
        if (src, dst) in intervals
    ]
    return pair_interval_table(rows, k)


def all_models_table(finals: pd.DataFrame, k: int) -> str:
    """Every model and feature set in one table (the Phase 4 acceptance criterion)."""
    columns = {
        "val_pr_auc": "Val PR-AUC",
        "test_pr_auc": "Test PR-AUC",
        f"test_precision_at_{k}": f"Precision@{k}",
        f"test_recall_at_{k}": f"Recall@{k}",
        "test_f1": "F1",
        "test_cost_f1": "F1 (cost)",
    }
    return _table(finals, columns, ALL_MODELS_ORDER)


def loss_table(runs: pd.DataFrame) -> str:
    """Weighted cross-entropy vs focal loss for each GNN, on validation only (D-029).

    For each loss, the best grid setting's mean validation PR-AUC over seeds. Only the
    overall winner was scored on test, so this comparison never uses test data.
    """
    header = ["Model", "Features", "Weighted CE: best val PR-AUC", "Focal: best val PR-AUC",
              "Selected"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    f = latest_finals(runs)
    c = runs[runs["tags.role"] == "candidate"]
    latest = c.groupby(["tags.model", "tags.feature_set"])["tags.run_group"].transform("max")
    c = c[c["tags.run_group"] == latest]
    for model, fs in ALL_MODELS_ORDER:
        g = c[(c["tags.model"] == model) & (c["tags.feature_set"] == fs)]
        if g.empty or "params.loss" not in g:
            continue
        per_config = g.groupby(["tags.config_id", "params.loss"])["metrics.val_pr_auc"].mean()
        best = per_config.groupby("params.loss").max()
        cells = [MODEL_NAMES[model], FEATURE_NAMES[fs]]
        cells += [f"{best.get(loss, float('nan')):.3f}" for loss in ("weighted_ce", "focal")]
        # The loss the protocol actually selected, read from its final runs.
        chosen = f[(f["tags.model"] == model) & (f["tags.feature_set"] == fs)]["params.loss"]
        cells.append(", ".join(sorted(LOSS_NAMES[x] for x in set(chosen))) or "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def checkpoint_table(finals: pd.DataFrame) -> str:
    """The kept GNN checkpoints: epoch, and PR-AUC on training vs validation nodes.

    A training PR-AUC far above validation means the embeddings the hybrid trains on are
    much cleaner than the ones it is scored on (D-028).
    """
    header = ["Model", "Features", "Seeds", "Kept epoch", "Train PR-AUC", "Val PR-AUC"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model, fs in ALL_MODELS_ORDER:
        if model not in ("gcn", "sage"):
            continue
        g = finals[(finals["tags.model"] == model) & (finals["tags.feature_set"] == fs)]
        if g.empty:
            continue
        epochs = ", ".join(str(int(e)) for e in g.sort_values("tags.seed")["metrics.best_epoch"])
        cells = [MODEL_NAMES[model], FEATURE_NAMES[fs], str(len(g)), epochs]
        cells += [mean_std(g[f"metrics.{c}"]) for c in ("train_pr_auc", "val_pr_auc")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pair_interval_table(rows: list[tuple[str, str, dict[str, float]]], k: int) -> str:
    """Paired step bootstrap (D-024) rows, given as (from label, to label, result)."""
    header = [
        "From",
        "To",
        "test PR-AUC change [95% interval]",
        f"precision@{k} change [95% interval]",
        "share of resamples where To has higher PR-AUC",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for src, dst, r in rows:
        cells = [
            src,
            dst,
            _interval(r, "pr_auc"),
            _interval(r, "precision_at_k"),
            f"{r['share_positive']:.0%}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def headline_table(
    finals: pd.DataFrame,
    reference: tuple[str, str],
    intervals: dict[tuple[str, str], dict[str, float]],
    labels: dict[tuple[str, str], str],
) -> str:
    """The README's summary: test PR-AUC of the reference and of each challenger, with the
    paired-bootstrap change against the reference. Rows follow the order of `intervals`."""
    header = ["Model", "Test PR-AUC", f"Change vs {labels[reference]} [95% interval]",
              "Resamples where it wins"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key in [reference, *intervals]:
        model, fs = key
        g = finals[(finals["tags.model"] == model) & (finals["tags.feature_set"] == fs)]
        cells = [labels[key], mean_std(g["metrics.test_pr_auc"])]
        if key == reference:
            cells += ["–", "–"]
        else:
            cells += [
                _interval(intervals[key], "pr_auc"),
                f"{intervals[key]['share_positive']:.0%}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# The README's "against simple baselines" rows, weakest first, all on feature set (b).
SIMPLE_BASELINES_LABELS = {
    ("random", "all"): "Random ranking",  # uses no features at all
    ("one_feature_rule", "all"): "One-feature rule (b)",
    ("logreg", "all"): "Logistic regression (b)",
    ("xgboost", "all"): "XGBoost (b)",
}


def simple_baselines_table(finals: pd.DataFrame, k: int) -> str:
    """Trained models against random ranking and the best one-feature rule (D-047).

    "Illicit in the top K" is precision@K times K: the average number of real cases among an
    investigator's K alerts per time step. "× random" divides each model's precision@K by
    random ranking's, both as means over seeds.
    """

    def rows(key):
        model, fs = key
        return finals[(finals["tags.model"] == model) & (finals["tags.feature_set"] == fs)]

    random_rows = rows(("random", "all"))
    if random_rows.empty:
        raise ValueError("No random-ranking runs on feature set (b); run the baselines first")
    random_pk = random_rows[f"metrics.test_precision_at_{k}"].mean()
    header = ["Model", "Test PR-AUC", f"Precision@{k}", f"Illicit in the top {k}", "× random"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key, label in SIMPLE_BASELINES_LABELS.items():
        g = rows(key)
        if g.empty:
            continue
        pk = g[f"metrics.test_precision_at_{k}"]
        cells = [
            label,
            mean_std(g["metrics.test_pr_auc"]),
            mean_std(pk),
            f"{pk.mean() * k:.1f}",
            f"{pk.mean() / random_pk:.1f}×",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_step_table(series: dict[str, list[pd.DataFrame]]) -> str:
    """The per-step figure's numbers: illicit F1 per test step, mean over seeds."""
    first = next(iter(series.values()))[0]
    header = ["Step", "Illicit", *series]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    means = {k: pd.concat([t["f1"] for t in v], axis=1).mean(axis=1) for k, v in series.items()}
    for step in first.index:
        cells = [str(step), str(int(first.loc[step, "n_illicit"]))]
        cells += [f"{means[k].loc[step]:.3f}" for k in series]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
