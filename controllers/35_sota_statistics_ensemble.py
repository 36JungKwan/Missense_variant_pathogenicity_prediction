"""D2 - notebook 22's statistical comparison, recomputed on the five-seed ensemble.

Notebook 22 ran every test against a single checkpoint: the seed with the highest
validation MCC (seed 37, validation threshold 0.479132). Notebook 21 and every
controller of this journal round instead report the five-seed ensemble (mean
probability, validation threshold 0.687626). Two tables of the same paper therefore
described two different models - recorded as bug B5.

Decision D2 (23 December 2026) settles this on the ensemble. This controller
repeats notebook 22's primary analysis with that model and nothing else changed:
the same cohorts, the same 20 comparator tools, the same score columns and binary
rules from ``core.module05_fusion_classifier.sota_benchmark``, the same tests
(DeLong for AUROC, paired stratified bootstrap for MCC, exact McNemar), and the
same Holm families - 16 primary hypotheses (2 pre-registered tools x 2 metrics x
4 cohorts), the remaining tools corrected separately.

Annotations come from the local post-VEP Parquet files rather than ``F:/variant_data``,
so this runs without the training machine.

Outputs: ``docs/sota_statistics_ensemble.csv``,
``docs/statistical_comparison_main_ensemble.csv`` and
``experiments/journal_dec2026/D2_ensemble_statistics/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.module05_fusion_classifier.sota_benchmark import (  # noqa: E402
    SOTA_MODEL_COLUMNS_FULL, SOTA_SCORE_DIRECTION, SOTA_SCORE_PRED_RULES,
    SOTA_THRESHOLDS, _first_existing, _to_binary_pred,
)
from tools import journal_data as J  # noqa: E402
from tools.stats_utils import (  # noqa: E402
    exact_mcnemar, holm_adjust, paired_binary_bootstrap, paired_delong,
)

MODELS = (
    "REVEL", "AlphaMissense", "MutPred2", "MetaSVM", "MVP", "MetaLR", "gMVP",
    "MutFormer", "Polyphen2_HVAR", "MisFit_D", "SIFT4G", "Polyphen2_HDIV",
    "SIFT", "CADD", "LIST-S2", "M-CAP", "PrimateAI", "DANN", "MPC", "popEVE",
)
PRIMARY = {"REVEL", "AlphaMissense"}
N_BOOTSTRAP = 10_000
MIN_PAIRED = 50


def _numeric(frame: pd.DataFrame, name: str | None) -> pd.Series:
    if name is None:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan)


def sota_columns(model: str) -> tuple[str, ...]:
    spec = SOTA_MODEL_COLUMNS_FULL[model]
    return tuple(dict.fromkeys(
        list(spec["rankscore"]) + list(spec["score"]) + list(spec["pred"])))


def get_sota(frame: pd.DataFrame, model: str):
    """Score, binary call, source column and decision rule - as in notebook 22."""
    spec = SOTA_MODEL_COLUMNS_FULL[model]
    rank_col = _first_existing(frame, spec["rankscore"])
    raw_col = _first_existing(frame, spec["score"])
    pred_col = _first_existing(frame, spec["pred"])
    score_col = raw_col if model in PRIMARY else rank_col or raw_col
    score = _numeric(frame, score_col)
    lower = SOTA_SCORE_DIRECTION.get(model) == "lower_is_pathogenic"
    if score_col == raw_col and lower:
        score = -score

    if model in PRIMARY:
        cutoff, operator = (0.5, ">=") if model == "REVEL" else (0.564, ">")
        call = score.ge(cutoff) if operator == ">=" else score.gt(cutoff)
        return (score, call.astype(float).where(score.notna()), score_col,
                f"{score_col} {operator} {cutoff}")

    prediction = (pd.Series(_to_binary_pred(frame[pred_col], model), index=frame.index)
                  if pred_col else _numeric(frame, None))
    rule_col, cutoff = SOTA_SCORE_PRED_RULES.get(model, (None, None))
    rule = f"{pred_col} label" if pred_col else ""
    if rule_col is not None and rule_col in frame and cutoff is not None:
        fallback = _numeric(frame, rule_col).ge(cutoff).astype(float)
        prediction = prediction.fillna(fallback)
        rule = (rule + " | " if rule else "") + f"{rule_col} >= {cutoff}"
    elif model in SOTA_THRESHOLDS and score_col is not None:
        threshold = SOTA_THRESHOLDS[model].get("rankscore")
        if threshold is not None:
            fallback = score.ge(threshold).astype(float)
            prediction = prediction.fillna(fallback)
            rule = (rule + " | " if rule else "") + f"{score_col} >= {threshold}"
    return score, prediction.where(score.notna()), score_col, rule


def main() -> None:
    out = J.output_dir("D2_ensemble_statistics")
    full = J.full_predictions()

    rows = []
    for dataset in J.DATASETS:
        reference = (J.ensemble(full.loc[full["Dataset"].eq(dataset)])
                     .rename(columns={"score": "tri_score"}))
        reference["tri_call"] = reference["tri_score"].ge(J.ENSEMBLE_THRESHOLD).astype(float)
        wanted = {"Variant_ID", "SYMBOL"}
        for model in MODELS:
            wanted.update(sota_columns(model))
        available = set(J.annotations(dataset).columns)
        annotation = J.annotations(dataset, tuple(sorted(wanted & available)))
        frame = reference.merge(annotation, on="Variant_ID", validate="one_to_one")
        if len(frame) != len(reference):
            raise ValueError(f"{dataset}: annotation join lost rows")

        base = dict(study="sota_ensemble", dataset=dataset, model_a="TriMVPP 5-seed ensemble",
                    n_seeds=len(J.SEEDS), threshold_a=J.ENSEMBLE_THRESHOLD,
                    n_available=len(frame))
        for model in MODELS:
            if not (set(sota_columns(model)) & available):
                rows.append(dict(base, model_b=model, metric="", method="", family="unavailable",
                                 status="no score column in this cohort"))
                continue
            score, call, score_column, rule = get_sota(frame, model)
            paired = frame.assign(sota_score=score, sota_call=call).dropna(
                subset=["sota_score", "sota_call"])
            family = "sota_primary" if model in PRIMARY else "sota_other"
            shared = dict(base, model_b=model, family=family, score_column_b=score_column,
                          decision_rule_b=rule, n=len(paired),
                          n_positive=int(paired["Label"].sum()),
                          n_negative=int(paired["Label"].eq(0).sum()),
                          coverage=len(paired) / len(frame))
            if paired["Label"].nunique() < 2 or len(paired) < MIN_PAIRED:
                rows.append(dict(shared, metric="", method="", status="too few paired variants"))
                continue
            rows.append(dict(shared, metric="AUROC", method="paired_delong", status="ok",
                             **paired_delong(paired["Label"], paired["tri_score"],
                                             paired["sota_score"])))
            rows.append(dict(shared, metric="MCC", method="paired_stratified_bootstrap",
                             status="ok", n_resamples=N_BOOTSTRAP,
                             **paired_binary_bootstrap(paired["Label"], paired["tri_call"],
                                                       paired["sota_call"],
                                                       n_resamples=N_BOOTSTRAP)))
            if model in PRIMARY:
                rows.append(dict(shared, metric="accuracy", method="exact_mcnemar",
                                 family="sota_primary_mcnemar", status="ok",
                                 **exact_mcnemar(paired["Label"], paired["tri_call"],
                                                 paired["sota_call"])))

    results = pd.DataFrame(rows)
    for family in results["family"].dropna().unique():
        mask = results["family"].eq(family) & results["p_value"].notna()
        if mask.any():
            results.loc[mask, "p_holm"] = holm_adjust(results.loc[mask, "p_value"].to_numpy())

    reports = J.REPO / "docs"
    results.round(8).to_csv(reports / "sota_statistics_ensemble.csv", index=False)
    results.round(8).to_csv(out / "sota_statistics_ensemble.csv", index=False)

    main_columns = [c for c in (
        "study", "dataset", "model_a", "model_b", "metric", "method", "estimate_a",
        "estimate_b", "delta", "ci_low", "ci_high", "p_value", "p_holm", "n", "n_positive",
        "n_negative", "n_available", "coverage", "n_seeds", "threshold_a", "score_column_b",
        "decision_rule_b", "family", "n_resamples", "status") if c in results.columns]
    primary = results.loc[results["family"].isin(["sota_primary", "sota_primary_mcnemar"])]
    primary[main_columns].round(8).to_csv(
        reports / "statistical_comparison_main_ensemble.csv", index=False)

    _figure(results, out / "ensemble_vs_sota.png")

    previous = reports / "statistical_comparison_main.csv"
    comparison = ""
    if previous.is_file():
        old = pd.read_csv(previous).query("family == 'sota_primary'")
        merged = (primary.query("family == 'sota_primary'")
                  .merge(old, on=["dataset", "model_b", "metric"], suffixes=("_ens", "_seed37")))
        if not merged.empty:
            merged["sign_changed"] = (np.sign(merged["delta_ens"])
                                      != np.sign(merged["delta_seed37"]))
            merged["significance_changed"] = (merged["p_holm_ens"].lt(0.05)
                                              != merged["p_holm_seed37"].lt(0.05))
            merged.round(6).to_csv(out / "ensemble_vs_seed37.csv", index=False)
            comparison = "\n".join([
                "## Ensemble versus the seed-37 tables of notebook 22", "",
                merged[["dataset", "model_b", "metric", "delta_seed37", "delta_ens",
                        "p_holm_seed37", "p_holm_ens", "sign_changed",
                        "significance_changed"]].round(4).to_markdown(index=False), "",
                f"Sign of the difference changed in {int(merged['sign_changed'].sum())} of "
                f"{len(merged)} primary comparisons; whether the comparison passes Holm at 0.05 "
                f"changed in {int(merged['significance_changed'].sum())}.", ""])

    lines = [
        "# D2 - primary statistical comparison on the five-seed ensemble", "",
        f"TriMVPP = mean probability over seeds {', '.join(map(str, J.SEEDS))}, threshold "
        f"{J.ENSEMBLE_THRESHOLD} (validation only). Holm is applied within each family: "
        "16 primary hypotheses (REVEL, AlphaMissense x AUROC, MCC x 4 cohorts), the other "
        "18 tools separately, McNemar separately.", "",
        "## Pre-registered tools", "",
        primary.loc[primary["family"].eq("sota_primary"),
                    ["dataset", "model_b", "metric", "n", "estimate_a", "estimate_b", "delta",
                     "ci_low", "ci_high", "p_value", "p_holm"]].round(4).to_markdown(index=False),
        "", "## Exact McNemar", "",
        primary.loc[primary["family"].eq("sota_primary_mcnemar"),
                    ["dataset", "model_b", "n", "estimate_a", "estimate_b", "delta",
                     "p_value", "p_holm"]].round(4).to_markdown(index=False), "",
        "## All other tools", "",
        results.loc[results["family"].eq("sota_other"),
                    ["dataset", "model_b", "metric", "n", "coverage", "delta", "ci_low",
                     "ci_high", "p_holm"]].round(4).to_markdown(index=False), "",
        comparison,
    ]
    (out / "D2_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"D2 written to {out} and to {reports}")


def _figure(results: pd.DataFrame, path: Path) -> None:
    """ΔMCC against each pre-registered tool, with its bootstrap CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = results.loc[results["family"].eq("sota_primary") & results["metric"].eq("MCC")]
    frame = frame.sort_values(["model_b", "dataset"])
    figure, axis = plt.subplots(figsize=(8, 4))
    colors = {"REVEL": "#c1666b", "AlphaMissense": "#e0a458"}
    positions = np.arange(len(frame))
    axis.errorbar(frame["delta"], positions,
                  xerr=[frame["delta"] - frame["ci_low"], frame["ci_high"] - frame["delta"]],
                  fmt="none", ecolor="#8aa6b8", capsize=3, elinewidth=1.2)
    for model, colour in colors.items():
        mask = frame["model_b"].eq(model).to_numpy()
        axis.plot(frame.loc[mask, "delta"], positions[mask], "o", color=colour,
                  markersize=7, linestyle="none", label=model)
    axis.legend(fontsize=8, frameon=False)
    axis.axvline(0, color="#444", linewidth=0.8)
    axis.set_yticks(positions)
    axis.set_yticklabels([f"{row.dataset} vs {row.model_b}" for row in frame.itertuples()],
                         fontsize=8)
    axis.set_xlabel("ΔMCC (TriMVPP 5-seed ensemble − tool), 95% bootstrap CI")
    axis.grid(alpha=0.25, axis="x", linewidth=0.5)
    axis.set_title("Primary comparison on the five-seed ensemble", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
