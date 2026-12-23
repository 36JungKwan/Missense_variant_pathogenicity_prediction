"""T3 - TriMVPP against REVEL and AlphaMissense inside allele-frequency strata.

The capstone already showed that sensitivity and specificity of TriMVPP change
with allele frequency. What it never showed is whether the published tools move
the same way: if TriMVPP only wins where gnomAD exome frequency is informative,
the headline MCC is a frequency prior rather than a variant-effect model.

This controller recomputes, inside the four frequency strata used by
``cross_attention_interpretability_v2`` (gnomADe_AF of 0 or missing,
(0, 1e-5], (1e-5, 1e-4], > 1e-4):

* TriMVPP with observed AF, with both AF inputs set to raw zero and with both
  set to the Train3 median (saved AF-intervention runs);
* TriMVPP retrained without the two AF features (LOGO ``Drop_AF``);
* REVEL (score >= 0.50) and AlphaMissense (score > 0.564), the two pre-registered
  comparators of notebook 22.

Every TriMVPP row is reported as mean +/- SD over the five planned seeds with
each run's own stored validation threshold, so no test information enters the
decision rule. A separate table repeats the five-seed ensemble and adds a
paired stratified bootstrap of the MCC difference inside each stratum.

Outputs: ``experiments/journal_dec2026/T3_af_strata/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J
from tools.stats_utils import holm_adjust, paired_binary_bootstrap

STRATA = ("0", "(0,1e-5]", "(1e-5,1e-4]", ">1e-4")
BINS = [-np.inf, 0.0, 1e-5, 1e-4, np.inf]
SOTA = {"REVEL": ("REVEL_score", 0.50, "ge"), "AlphaMissense": ("AlphaMissense_score", 0.564, "gt")}
N_BOOTSTRAP = 10_000


def af_strata(dataset: str) -> pd.DataFrame:
    """Variant-level gnomAD exome frequency and its stratum, as in the capstone."""
    frame = J.annotations(dataset, ("Variant_ID", "gnomADe_AF", "Label",
                                    "REVEL_score", "AlphaMissense_score", "SYMBOL"))
    frame = frame.copy()
    frame["gnomADe_AF"] = pd.to_numeric(frame["gnomADe_AF"], errors="coerce").fillna(0.0)
    frame["Stratum"] = pd.cut(frame["gnomADe_AF"], bins=BINS, labels=list(STRATA),
                              include_lowest=True, right=True).astype(str)
    return frame


def sota_calls(frame: pd.DataFrame, model: str) -> tuple[pd.Series, pd.Series]:
    column, cutoff, operator = SOTA[model]
    score = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    call = score.ge(cutoff) if operator == "ge" else score.gt(cutoff)
    return score, call.astype(float).where(score.notna())


def per_seed_rows(predictions: pd.DataFrame, strata: pd.DataFrame,
                  dataset: str, condition: str) -> list[dict]:
    """One row per seed and stratum for a TriMVPP condition with stored calls."""
    merged = predictions.merge(strata[["Variant_ID", "Stratum"]], on="Variant_ID", validate="many_to_one")
    if len(merged) != len(predictions):
        raise ValueError(f"{dataset}/{condition}: variants missing from the annotation table")
    rows = []
    for (seed, stratum), group in merged.groupby(["Seed", "Stratum"]):
        metrics = J.classification_metrics(group["Label"], group["Probability_Pathogenic"], threshold=np.nan)
        metrics["MCC"] = J.mcc(group["Label"], group["Prediction"])
        positives = group["Label"].eq(1)
        negatives = group["Label"].eq(0)
        metrics["Sensitivity"] = float(group.loc[positives, "Prediction"].mean()) if positives.any() else np.nan
        metrics["Specificity"] = float(1 - group.loc[negatives, "Prediction"].mean()) if negatives.any() else np.nan
        rows.append(dict(dataset=dataset, condition=condition, stratum=stratum, seed=seed, **metrics))
    return rows


def main() -> None:
    out = J.output_dir("T3_af_strata")
    full = J.full_predictions()
    drop_af = J.ablation_predictions(J.DROP_AF)
    scenarios = J.af_scenarios()

    seed_rows: list[dict] = []
    ensemble_rows: list[dict] = []
    test_rows: list[dict] = []

    for dataset in J.DATASETS:
        strata = af_strata(dataset)

        # --- TriMVPP conditions, per seed -------------------------------------------------
        conditions = {
            "TriMVPP": full.loc[full["Dataset"].eq(dataset)],
            "TriMVPP Drop_AF (retrained)": drop_af.loc[drop_af["Dataset"].eq(dataset)],
        }
        for scenario, label in (("af_zero", "TriMVPP AF=0 (inference)"),
                                ("af_median", "TriMVPP AF=median (inference)")):
            part = scenarios.loc[scenarios["Dataset"].eq(dataset) & scenarios["Scenario"].eq(scenario)]
            if not part.empty:
                conditions[label] = part
        for condition, frame in conditions.items():
            seed_rows.extend(per_seed_rows(frame, strata, dataset, condition))

        # --- Ensemble TriMVPP and the two published tools --------------------------------
        ensemble = J.ensemble(full.loc[full["Dataset"].eq(dataset)])
        merged = ensemble.merge(strata.drop(columns="Label"), on="Variant_ID", validate="one_to_one")
        merged["tri_pred"] = merged["score"].ge(J.ENSEMBLE_THRESHOLD).astype(float)
        for model in SOTA:
            score, call = sota_calls(merged, model)
            merged[f"{model}_score_value"] = score
            merged[f"{model}_call"] = call

        for stratum in STRATA:
            group = merged.loc[merged["Stratum"].eq(stratum)]
            if group.empty:
                continue
            base = dict(dataset=dataset, stratum=stratum, n=len(group),
                        n_positive=int(group["Label"].sum()),
                        n_negative=int(group["Label"].eq(0).sum()))
            ensemble_rows.append(dict(base, model="TriMVPP (5-seed ensemble)",
                                      **_metrics(group["Label"], group["score"], group["tri_pred"])))
            for model in SOTA:
                usable = group.dropna(subset=[f"{model}_score_value", f"{model}_call"])
                ensemble_rows.append(dict(
                    base, model=model, n_scored=len(usable),
                    **_metrics(usable["Label"], usable[f"{model}_score_value"], usable[f"{model}_call"])))

                paired = group.dropna(subset=[f"{model}_call"])
                if paired["Label"].nunique() < 2 or len(paired) < 20:
                    continue
                result = paired_binary_bootstrap(paired["Label"], paired["tri_pred"],
                                                 paired[f"{model}_call"], n_resamples=N_BOOTSTRAP)
                test_rows.append(dict(dataset=dataset, stratum=stratum, model_b=model,
                                      metric="MCC", method="paired_stratified_bootstrap",
                                      n=len(paired), n_positive=int(paired["Label"].sum()),
                                      n_negative=int(paired["Label"].eq(0).sum()), **result))

    seed_frame = pd.DataFrame(seed_rows)
    summary = (seed_frame.groupby(["dataset", "condition", "stratum"])
               [["n", "n_positive", "n_negative", "MCC", "Sensitivity", "Specificity", "AUROC", "AUPRC"]]
               .agg(["mean", "std"]))
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.drop(columns=[c for c in summary.columns
                                    if c.startswith(("n_std", "n_positive_std", "n_negative_std"))])
    ensemble_frame = pd.DataFrame(ensemble_rows)
    test_frame = pd.DataFrame(test_rows)
    if not test_frame.empty:
        test_frame["p_holm"] = holm_adjust(test_frame["p_value"])

    seed_frame.to_csv(out / "af_strata_by_seed.csv", index=False)
    summary.round(6).to_csv(out / "af_strata_summary_mean_sd.csv")
    ensemble_frame.round(6).to_csv(out / "af_strata_ensemble_vs_sota.csv", index=False)
    test_frame.round(6).to_csv(out / "af_strata_mcc_tests.csv", index=False)

    _figure(ensemble_frame, seed_frame, out / "af_strata_mcc.png")
    _report(summary, ensemble_frame, test_frame, out / "T3_summary.md")
    print(f"T3 written to {out}")


def _metrics(y, score, call) -> dict:
    metrics = J.classification_metrics(y, score, threshold=np.nan)
    metrics["MCC"] = J.mcc(y, call)
    positives, negatives = np.asarray(y) == 1, np.asarray(y) == 0
    metrics["Sensitivity"] = float(np.asarray(call)[positives].mean()) if positives.any() else np.nan
    metrics["Specificity"] = float(1 - np.asarray(call)[negatives].mean()) if negatives.any() else np.nan
    return metrics


def _figure(ensemble: pd.DataFrame, seed_frame: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drop_af = (seed_frame.loc[seed_frame["condition"].eq("TriMVPP Drop_AF (retrained)")]
               .groupby(["dataset", "stratum"])["MCC"].mean().rename("MCC").reset_index()
               .assign(model="TriMVPP Drop_AF"))
    af_zero = (seed_frame.loc[seed_frame["condition"].eq("TriMVPP AF=0 (inference)")]
               .groupby(["dataset", "stratum"])["MCC"].mean().rename("MCC").reset_index()
               .assign(model="TriMVPP AF=0"))
    frame = pd.concat([ensemble[["dataset", "stratum", "model", "MCC"]], drop_af, af_zero],
                      ignore_index=True)
    models = ["TriMVPP (5-seed ensemble)", "TriMVPP AF=0", "TriMVPP Drop_AF", "REVEL", "AlphaMissense"]
    colors = {"TriMVPP (5-seed ensemble)": "#1b4965", "TriMVPP AF=0": "#5fa8d3",
              "TriMVPP Drop_AF": "#9ec5ab", "REVEL": "#c1666b", "AlphaMissense": "#e0a458"}

    figure, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for axis, dataset in zip(axes, J.DATASETS):
        part = frame.loc[frame["dataset"].eq(dataset)]
        for model in models:
            series = part.loc[part["model"].eq(model)].set_index("stratum")["MCC"].reindex(STRATA)
            axis.plot(range(len(STRATA)), series.to_numpy(), marker="o", label=model,
                      color=colors[model], linewidth=1.6, markersize=4)
        axis.set_title(dataset)
        axis.set_xticks(range(len(STRATA)))
        axis.set_xticklabels(STRATA, rotation=30, ha="right")
        axis.grid(alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("MCC")
    axes[-1].legend(fontsize=7, frameon=False, loc="lower left")
    figure.suptitle("MCC by gnomAD exome allele-frequency stratum", y=1.02)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _report(summary: pd.DataFrame, ensemble: pd.DataFrame, tests: pd.DataFrame, path: Path) -> None:
    lines = ["# T3 - performance inside allele-frequency strata", ""]
    pivot = (ensemble.pivot_table(index=["dataset", "stratum"], columns="model",
                                  values="MCC", observed=True)
             .reindex(pd.MultiIndex.from_product([J.DATASETS, STRATA], names=["dataset", "stratum"])))
    lines += ["## Ensemble TriMVPP vs published tools (MCC)", "", pivot.round(4).to_markdown(), ""]
    lines += ["MCC is undefined where a stratum holds a single class (ClinVarHQ has only",
              "pathogenic variants at gnomADe_AF = 0). The next table reports sensitivity and",
              "specificity for every stratum, which stay defined in that case.", ""]
    for metric in ("Sensitivity", "Specificity"):
        wide = (ensemble.pivot_table(index=["dataset", "stratum"], columns="model",
                                     values=metric, observed=True)
                .reindex(pd.MultiIndex.from_product([J.DATASETS, STRATA],
                                                    names=["dataset", "stratum"])))
        lines += [f"## Ensemble TriMVPP vs published tools ({metric.lower()})", "",
                  wide.round(4).to_markdown(), ""]
    lines += ["## Paired bootstrap of Delta MCC inside strata (Holm over all strata)", "",
              tests[["dataset", "stratum", "model_b", "n", "estimate_a", "estimate_b", "delta",
                     "ci_low", "ci_high", "p_value", "p_holm"]].round(4).to_markdown(index=False), ""]
    lines += ["## TriMVPP conditions, mean over five seeds (MCC)", "",
              summary["MCC_mean"].unstack("condition").round(4).to_markdown(), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
