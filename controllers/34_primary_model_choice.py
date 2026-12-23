"""D3 - the full comparison needed to choose the primary model of the paper.

The decision is between three candidates for the model the abstract recommends:

* **Full TriMVPP** - best on ClinVar-derived cohorts, but its advantage there comes
  from the two gnomAD allele-frequency features (controllers 26, 27, 33);
* **Drop_AF** - the LOGO model retrained without either AF feature, i.e. the
  frequency-free comparison a reviewer will ask for;
* **AF-dropout p = 0.8 / 0.9** - trained with the two AF tokens masked at random,
  so the model keeps AF when it is informative but does not collapse without it.

Everything that can be recomputed from the per-variant predictions stored in this
clone is recomputed here with confidence intervals. The AF-dropout runs only
published aggregate MCC in notebook 23 (per-variant predictions stayed on the
training machine), so those rows are carried over from that notebook, marked
``source = notebook 23``, and are the one part of the table without a CI.

Outputs: ``experiments/journal_dec2026/D3_model_choice/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J

SOTA = {"REVEL": ("REVEL_score", 0.50, "ge"), "AlphaMissense": ("AlphaMissense_score", 0.564, "gt")}
N_BOOTSTRAP = 2_000
SEED = 20261223
AF_COMMON = 1e-4

#: notebook 23, table "Kết quả" - MCC of the AF-dropout grid. Per-variant
#: predictions are on the training machine, so these cannot be given a CI here.
NOTEBOOK_23 = pd.DataFrame([
    ("Test", "observed AF", 0.8343, 0.8221, 0.8219, 0.7456),
    ("Test", "AF set to 0", 0.6465, 0.6969, 0.7040, 0.7456),
    ("ProteinGym", "observed AF", 0.6820, 0.6977, 0.7028, 0.6958),
    ("ProteinGym", "AF set to 0", 0.6161, 0.6709, 0.6707, 0.6958),
    ("ClinVarHQ", "observed AF", 0.8845, 0.8404, 0.8503, 0.7189),
], columns=["dataset", "scenario", "Full", "AF-dropout 0.8", "AF-dropout 0.9", "Drop_AF"])


def drop_af_threshold() -> float:
    thresholds = []
    for seed in J.SEEDS:
        run = f"cross_attention_ablation_{J.DROP_AF}_seed_{seed}"
        path = (J.EXPERIMENTS / "cross_attention_ablation_20261121_155305"
                / "module06_architecture_experiments" / run / f"{run}_validation_metrics.csv")
        frame = pd.read_csv(path)
        thresholds.append(float(frame.loc[frame["Target_Config"].eq("B_with_geometry"),
                                          "Decision_Threshold"].iloc[0]))
    return float(np.mean(thresholds))


def _bootstrap_ci(labels: np.ndarray, calls: np.ndarray, statistic) -> tuple[float, float]:
    """Stratified percentile CI: resample positives and negatives separately."""
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if len(positive) < 2 or len(negative) < 2:
        return float("nan"), float("nan")
    values = []
    for _ in range(N_BOOTSTRAP):
        index = np.concatenate([rng.choice(positive, len(positive), replace=True),
                                rng.choice(negative, len(negative), replace=True)])
        value = statistic(labels[index], calls[index])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _sensitivity(labels: np.ndarray, calls: np.ndarray) -> float:
    positives = labels == 1
    return float(calls[positives].mean()) if positives.any() else float("nan")


def _frame(dataset: str, full: pd.DataFrame, drop_af: pd.DataFrame,
           threshold_drop_af: float) -> pd.DataFrame:
    annotation = J.annotations(dataset, ("Variant_ID", "REVEL_score", "AlphaMissense_score",
                                         "gnomADe_AF"))
    frame = (J.ensemble(full.loc[full["Dataset"].eq(dataset)])
             .rename(columns={"score": "Full_score"})
             .merge(J.ensemble(drop_af.loc[drop_af["Dataset"].eq(dataset)])
                    [["Variant_ID", "score"]].rename(columns={"score": "Drop_AF_score"}),
                    on="Variant_ID", validate="one_to_one")
             .merge(annotation, on="Variant_ID", validate="one_to_one"))
    frame["Full_call"] = frame["Full_score"].ge(J.ENSEMBLE_THRESHOLD).astype(float)
    frame["Drop_AF_call"] = frame["Drop_AF_score"].ge(threshold_drop_af).astype(float)
    for model, (column, cutoff, operator) in SOTA.items():
        score = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        frame[f"{model}_score"] = score
        call = score.ge(cutoff) if operator == "ge" else score.gt(cutoff)
        frame[f"{model}_call"] = call.astype(float).where(score.notna())
    frame["AF"] = pd.to_numeric(frame["gnomADe_AF"], errors="coerce").fillna(0.0)
    return frame


MODELS = ("Full", "Drop_AF", "REVEL", "AlphaMissense")


def _metric_rows(dataset: str, subset_name: str, subset: pd.DataFrame) -> list[dict]:
    rows = []
    for model in MODELS:
        usable = subset.dropna(subset=[f"{model}_score", f"{model}_call"])
        if usable["Label"].nunique() < 2 or len(usable) < 50:
            continue
        labels = usable["Label"].to_numpy()
        calls = usable[f"{model}_call"].to_numpy()
        low, high = _bootstrap_ci(labels, calls, J.mcc)
        metrics = J.classification_metrics(labels, usable[f"{model}_score"], threshold=np.nan)
        rows.append(dict(dataset=dataset, subset=subset_name, model=model, n=len(usable),
                         n_positive=int(labels.sum()), MCC=J.mcc(labels, calls),
                         MCC_ci_low=low, MCC_ci_high=high,
                         Sensitivity=_sensitivity(labels, calls),
                         Specificity=float(1 - calls[labels == 0].mean()),
                         AUROC=metrics["AUROC"], AUPRC=metrics["AUPRC"], source="recomputed"))
    return rows


def _pten_spearman() -> pd.DataFrame:
    """The PTEN DMS benchmark is the only cohort with experimentally measured labels."""
    path = J.EXPERIMENTS / "pten_dms_benchmark" / "expanded" / "pten_spearman_summary.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[frame["Cohort"].eq("Expanded") & frame["Subset"].eq("All matched SNVs")]
    return (frame[["Assay", "N_SNVs", "Model", "Spearman_Rho", "CI_Low", "CI_High"]]
            .rename(columns={"Spearman_Rho": "rho", "CI_Low": "ci_low", "CI_High": "ci_high"})
            .reset_index(drop=True))


def main() -> None:
    out = J.output_dir("D3_model_choice")
    full = J.full_predictions()
    drop_af = J.ablation_predictions(J.DROP_AF)
    threshold_drop_af = drop_af_threshold()
    test_ids = set(J.annotations("Test", ("Variant_ID",))["Variant_ID"])

    metric_rows, af_rows = [], []
    for dataset in J.DATASETS:
        frame = _frame(dataset, full, drop_af, threshold_drop_af)
        subsets = {"all": frame}
        if dataset != "Test":
            subsets["disjoint_from_test"] = frame.loc[~frame["Variant_ID"].isin(test_ids)]
        for subset_name, subset in subsets.items():
            metric_rows.extend(_metric_rows(dataset, subset_name, subset))

        # Sensitivity on common pathogenic variants: the clinically decisive number.
        common = frame.loc[frame["AF"].gt(AF_COMMON) & frame["Label"].eq(1)]
        if len(common) >= 10:
            for model in MODELS:
                calls = common[f"{model}_call"].dropna()
                af_rows.append(dict(dataset=dataset, model=model, n_pathogenic=len(calls),
                                    sensitivity=float(calls.mean())))

    metrics = pd.DataFrame(metric_rows)
    metrics.round(6).to_csv(out / "model_choice_metrics.csv", index=False)
    af_sensitivity = pd.DataFrame(af_rows)
    af_sensitivity.round(6).to_csv(out / "sensitivity_common_pathogenic.csv", index=False)
    pten = _pten_spearman()
    pten.round(6).to_csv(out / "pten_dms_spearman.csv", index=False)
    NOTEBOOK_23.to_csv(out / "af_dropout_from_notebook23.csv", index=False)

    _figure(metrics, af_sensitivity, out / "primary_model_choice.png")

    headline = (metrics.loc[metrics["subset"].eq("all")]
                .pivot(index="model", columns="dataset", values="MCC")
                .reindex(index=list(MODELS), columns=list(J.DATASETS)))
    disjoint = (metrics.loc[metrics["subset"].eq("disjoint_from_test")]
                .pivot(index="model", columns="dataset", values="MCC")
                .reindex(index=list(MODELS)))

    lines = [
        "# D3 - choosing the primary model", "",
        f"Thresholds: Full ensemble {J.ENSEMBLE_THRESHOLD}, Drop_AF "
        f"{threshold_drop_af:.6f} (mean of the five stored validation thresholds), "
        "REVEL >= 0.50, AlphaMissense > 0.564. CIs are 2,000-resample stratified "
        "percentile intervals.", "",
        "## MCC on the full cohorts", "", headline.round(4).to_markdown(), "",
        "## MCC on the subsets disjoint from Held-out Test", "", disjoint.round(4).to_markdown(), "",
        "## Every metric, with CI on MCC", "",
        metrics.round(4).to_markdown(index=False), "",
        f"## Sensitivity on pathogenic variants with gnomADe AF > {AF_COMMON:g}", "",
        "Group sizes: "
        + ", ".join(f"{dataset} n = {count}" for dataset, count in
                    af_sensitivity.groupby("dataset")["n_pathogenic"].first().items())
        + ". The two ten-variant groups are indicative only.", "",
        af_sensitivity.pivot(index="model", columns="dataset", values="sensitivity")
        .reindex(index=list(MODELS)).round(4).to_markdown(), "",
        "## PTEN DMS (expanded cohort, experimentally measured labels)", "",
        pten.round(4).to_markdown(index=False), "",
        "## AF-dropout grid - carried over from notebook 23, not recomputed here", "",
        NOTEBOOK_23.round(4).to_markdown(index=False), "",
        "Per-variant AF-dropout predictions are on the training machine "
        "(`23_af_dropout_study` output `test_predictions.csv`). Copy that file to fill the "
        "AF-dropout rows of the tables above with the same CIs and paired tests.", "",
    ]
    (out / "D3_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"D3 written to {out}")


def _figure(metrics: pd.DataFrame, af_sensitivity: pd.DataFrame, path: Path) -> None:
    """Left: MCC per cohort. Right: the trade-off that decides the choice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Full": "#1b4965", "Drop_AF": "#9ec5ab",
              "REVEL": "#c1666b", "AlphaMissense": "#e0a458"}
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    groups = (metrics[["dataset", "subset"]].drop_duplicates()
              .sort_values(["dataset", "subset"]).to_records(index=False))
    positions = np.arange(len(groups))
    for offset, model in enumerate(colors):
        values = [metrics.loc[metrics["dataset"].eq(dataset) & metrics["subset"].eq(subset)
                              & metrics["model"].eq(model), "MCC"].astype(float).mean()
                  for dataset, subset in groups]
        left.bar(positions + (offset - 1.5) * 0.2, values, 0.2, color=colors[model], label=model)
    left.set_xticks(positions)
    left.set_xticklabels([f"{d}\n{s.replace('_', ' ')}" for d, s in groups], fontsize=7)
    left.set_ylabel("MCC")
    left.set_ylim(0, 1.15)
    left.grid(alpha=0.25, axis="y", linewidth=0.5)
    left.legend(fontsize=7, frameon=False, ncol=4)
    left.set_title("MCC by cohort and subset", fontsize=10)

    datasets = list(af_sensitivity["dataset"].unique())
    positions = np.arange(len(datasets))
    for offset, model in enumerate(colors):
        values = [af_sensitivity.loc[af_sensitivity["dataset"].eq(dataset)
                                     & af_sensitivity["model"].eq(model),
                                     "sensitivity"].astype(float).mean()
                  for dataset in datasets]
        right.bar(positions + (offset - 1.5) * 0.2, values, 0.2, color=colors[model], label=model)
    right.set_xticks(positions)
    right.set_xticklabels(datasets, fontsize=8)
    right.set_ylabel("Sensitivity")
    right.set_ylim(0, 1.15)
    right.grid(alpha=0.25, axis="y", linewidth=0.5)
    right.legend(fontsize=7, frameon=False, ncol=4)
    right.set_title(f"Sensitivity on pathogenic variants with AF > {AF_COMMON:g}", fontsize=10)

    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
