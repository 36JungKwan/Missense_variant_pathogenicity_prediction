"""New task - a comparison that does not use allele frequency on either side.

REVEL and the AlphaMissense release deliberately exclude population frequency,
and the ClinGen SVI recommends frequency-free tools precisely so that PP3/BP4
can be combined with PM2/BS1 without double counting. TriMVPP uses gnomAD exome
frequency as two of its 28 tabular features. Any headline comparison between
them therefore confounds "better variant-effect model" with "has access to
frequency", which is exactly the objection raised against this work.

This controller repeats the primary statistical comparison of notebook 22 with
the frequency-free TriMVPP variant (the retrained LOGO ``Drop_AF`` model) in
place of the full model, on all four cohorts and, in addition, on the subset of
each cohort that is disjoint from the held-out test set (see controller 32).
Tests: DeLong for AUROC, paired stratified bootstrap for MCC, Holm correction
over the whole family.

The full model is kept in the table as a reference row so the cost of removing
frequency and the remaining gap to the published tools can be read together.

Outputs: ``experiments/journal_dec2026/R4_frequency_free/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J
from tools.stats_utils import holm_adjust, paired_binary_bootstrap, paired_delong

SOTA = {"REVEL": ("REVEL_score", 0.50, "ge"), "AlphaMissense": ("AlphaMissense_score", 0.564, "gt")}
N_BOOTSTRAP = 10_000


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


def main() -> None:
    out = J.output_dir("R4_frequency_free")
    full = J.full_predictions()
    drop_af = J.ablation_predictions(J.DROP_AF)
    threshold_drop_af = drop_af_threshold()
    test_ids = set(J.annotations("Test", ("Variant_ID",))["Variant_ID"])

    rows, metric_rows = [], []
    for dataset in J.DATASETS:
        annotation = J.annotations(dataset, ("Variant_ID", "REVEL_score", "AlphaMissense_score",
                                             "SYMBOL", "gnomADe_AF"))
        frame = (J.ensemble(full.loc[full["Dataset"].eq(dataset)])
                 .rename(columns={"score": "full_score"})
                 .merge(J.ensemble(drop_af.loc[drop_af["Dataset"].eq(dataset)])
                        [["Variant_ID", "score"]].rename(columns={"score": "dropaf_score"}),
                        on="Variant_ID", validate="one_to_one")
                 .merge(annotation, on="Variant_ID", validate="one_to_one"))
        frame["full_call"] = frame["full_score"].ge(J.ENSEMBLE_THRESHOLD).astype(float)
        frame["dropaf_call"] = frame["dropaf_score"].ge(threshold_drop_af).astype(float)
        for model, (column, cutoff, operator) in SOTA.items():
            score = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            frame[f"{model}_score"] = score
            call = score.ge(cutoff) if operator == "ge" else score.gt(cutoff)
            frame[f"{model}_call"] = call.astype(float).where(score.notna())

        subsets = {"all": frame}
        if dataset != "Test":
            subsets["disjoint_from_test"] = frame.loc[~frame["Variant_ID"].isin(test_ids)]

        for subset_name, subset in subsets.items():
            if subset["Label"].nunique() < 2 or len(subset) < 50:
                continue
            for name, score_column, call_column in (
                ("TriMVPP (full)", "full_score", "full_call"),
                ("TriMVPP Drop_AF", "dropaf_score", "dropaf_call"),
                ("REVEL", "REVEL_score", "REVEL_call"),
                ("AlphaMissense", "AlphaMissense_score", "AlphaMissense_call"),
            ):
                usable = subset.dropna(subset=[score_column, call_column])
                metric_rows.append(dict(
                    dataset=dataset, subset=subset_name, model=name, n=len(usable),
                    n_positive=int(usable["Label"].sum()),
                    **{key: value for key, value in
                       J.classification_metrics(usable["Label"], usable[score_column],
                                                threshold=np.nan).items()
                       if key in ("AUROC", "AUPRC")},
                    MCC=J.mcc(usable["Label"], usable[call_column]),
                ))

            for model in SOTA:
                paired = subset.dropna(subset=[f"{model}_score", f"{model}_call"])
                if paired["Label"].nunique() < 2 or len(paired) < 50:
                    continue
                for ours, label in (("dropaf", "TriMVPP Drop_AF"), ("full", "TriMVPP (full)")):
                    auroc = paired_delong(paired["Label"], paired[f"{ours}_score"],
                                          paired[f"{model}_score"])
                    rows.append(dict(dataset=dataset, subset=subset_name, model_a=label,
                                     model_b=model, metric="AUROC", method="paired_delong",
                                     n=len(paired), n_positive=int(paired["Label"].sum()),
                                     **auroc))
                    mcc_result = paired_binary_bootstrap(paired["Label"], paired[f"{ours}_call"],
                                                         paired[f"{model}_call"],
                                                         n_resamples=N_BOOTSTRAP)
                    rows.append(dict(dataset=dataset, subset=subset_name, model_a=label,
                                     model_b=model, metric="MCC",
                                     method="paired_stratified_bootstrap", n=len(paired),
                                     n_positive=int(paired["Label"].sum()), **mcc_result))

    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm_adjust(tests["p_value"])
    metrics = pd.DataFrame(metric_rows)
    tests.round(6).to_csv(out / "frequency_free_tests.csv", index=False)
    metrics.round(6).to_csv(out / "frequency_free_metrics.csv", index=False)

    _figure(metrics, out / "frequency_free_mcc.png")

    lines = ["# R4 - comparison without allele frequency on either side", "",
             f"TriMVPP Drop_AF uses the mean of the five stored validation thresholds "
             f"({drop_af_threshold():.4f}); the full model uses the validation ensemble threshold "
             f"({J.ENSEMBLE_THRESHOLD}). Holm correction covers all "
             f"{len(tests)} tests in this table.", "",
             "## Metrics", "",
             metrics.pivot_table(index=["dataset", "subset", "model"],
                                 values=["MCC", "AUROC", "AUPRC", "n"])
             .round(4).to_markdown(), "",
             "## Paired tests against the published tools", "",
             tests[["dataset", "subset", "model_a", "model_b", "metric", "n", "estimate_a",
                    "estimate_b", "delta", "ci_low", "ci_high", "p_value", "p_holm"]]
             .round(4).to_markdown(index=False), ""]
    (out / "R4_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"R4 written to {out}")


def _figure(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"TriMVPP (full)": "#1b4965", "TriMVPP Drop_AF": "#9ec5ab",
              "REVEL": "#c1666b", "AlphaMissense": "#e0a458"}
    groups = (metrics[["dataset", "subset"]].drop_duplicates()
              .sort_values(["dataset", "subset"]).itertuples(index=False))
    labels = [f"{dataset}\n{subset.replace('_', ' ')}" for dataset, subset in groups]
    keys = (metrics[["dataset", "subset"]].drop_duplicates()
            .sort_values(["dataset", "subset"]).to_records(index=False))
    figure, axis = plt.subplots(figsize=(11, 4))
    positions = np.arange(len(keys))
    for offset, model in enumerate(colors):
        values = [
            metrics.loc[metrics["dataset"].eq(dataset) & metrics["subset"].eq(subset)
                        & metrics["model"].eq(model), "MCC"].astype(float).mean()
            for dataset, subset in keys
        ]
        axis.bar(positions + (offset - 1.5) * 0.2, values, 0.2, color=colors[model], label=model)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("MCC")
    axis.grid(alpha=0.25, axis="y", linewidth=0.5)
    axis.legend(fontsize=7, frameon=False, ncol=4)
    axis.set_title("MCC with and without allele frequency, including Test-disjoint subsets",
                   fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
