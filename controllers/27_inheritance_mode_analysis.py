"""T9 - error profile in dominant, recessive and X-linked disease genes.

A frequency prior is correct for dominant disease and wrong for recessive
disease: a pathogenic allele in a recessive gene can be carried by thousands of
healthy heterozygotes and still reach gnomAD exome frequencies above 1e-4. If
TriMVPP leans on allele frequency, its missed pathogenic variants should
concentrate in recessive genes and at higher frequencies.

Gene-level inheritance comes from the GenCC submission export. A gene is kept
only when every submission at Definitive, Strong or Moderate evidence agrees on
one mode (autosomal dominant, autosomal recessive or X-linked); genes with
conflicting modes, or supported only by weaker evidence, are reported as
``ambiguous`` and excluded from the comparison.

Reported per cohort and mode: cohort sizes, MCC, sensitivity and specificity of
the TriMVPP ensemble and of the retrained ``Drop_AF`` model, plus the share of
pathogenic variants with gnomADe_AF > 1e-4 that each model misses.

Outputs: ``experiments/journal_dec2026/T9_inheritance/``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J
from tools.stats_utils import holm_adjust, paired_binary_bootstrap

GENCC = Path(os.getenv(
    "TRIMVPP_GENCC_TSV",
    J.ANNOTATION_DIR / "gencc" / "gencc-submissions-20261222.tsv",
))
EVIDENCE = ("Definitive", "Strong", "Moderate")
MODES = {
    "Autosomal dominant": "AD",
    "Autosomal recessive": "AR",
    "X-linked": "XL",
    "X-linked recessive": "XL",
}
COMMON_AF = 1e-4
N_BOOTSTRAP = 10_000


def gene_modes() -> pd.DataFrame:
    frame = pd.read_csv(GENCC, sep="\t", dtype=str,
                        usecols=["gene_symbol", "classification_title", "moi_title"])
    frame = frame.loc[frame["classification_title"].isin(EVIDENCE)].copy()
    frame["mode"] = frame["moi_title"].map(MODES)
    frame = frame.dropna(subset=["gene_symbol", "mode"])
    grouped = frame.groupby("gene_symbol")["mode"].agg(["nunique", "first", "size"])
    grouped["Inheritance"] = np.where(grouped["nunique"].eq(1), grouped["first"], "ambiguous")
    return grouped.rename(columns={"size": "n_submissions"})[["Inheritance", "n_submissions"]]


def cohort_frame(dataset: str, modes: pd.DataFrame) -> pd.DataFrame:
    annotation = J.annotations(dataset, ("Variant_ID", "SYMBOL", "gnomADe_AF", "Label"))
    frame = annotation.copy()
    frame["gnomADe_AF"] = pd.to_numeric(frame["gnomADe_AF"], errors="coerce").fillna(0.0)
    frame = frame.merge(modes, left_on="SYMBOL", right_index=True, how="left")
    frame["Inheritance"] = frame["Inheritance"].fillna("not_in_gencc")
    return frame


def main() -> None:
    out = J.output_dir("T9_inheritance")
    modes = gene_modes()
    modes.to_csv(out / "gencc_gene_modes.csv")

    full = J.full_predictions()
    drop_af = J.ablation_predictions(J.DROP_AF)

    coverage_rows, metric_rows, miss_rows, test_rows = [], [], [], []
    for dataset in J.DATASETS:
        cohort = cohort_frame(dataset, modes)
        scores = {
            "TriMVPP": J.ensemble(full.loc[full["Dataset"].eq(dataset)]),
            "TriMVPP Drop_AF": J.ensemble(drop_af.loc[drop_af["Dataset"].eq(dataset)]),
        }
        merged = cohort.copy()
        for name, frame in scores.items():
            merged = merged.merge(frame[["Variant_ID", "score"]].rename(columns={"score": name}),
                                  on="Variant_ID", validate="one_to_one")
        # The Drop_AF ensemble has no stored ensemble threshold; its per-seed calls use the
        # per-run validation thresholds, so compare both models at their own operating point.
        merged["TriMVPP_call"] = merged["TriMVPP"].ge(J.ENSEMBLE_THRESHOLD).astype(int)
        merged["TriMVPP Drop_AF_call"] = merged["TriMVPP Drop_AF"].ge(_drop_af_threshold()).astype(int)

        coverage_rows.append(dict(
            dataset=dataset, n=len(merged),
            **merged["Inheritance"].value_counts().to_dict(),
            n_genes=int(merged["SYMBOL"].nunique()),
        ))

        for mode, group in merged.groupby("Inheritance"):
            if mode == "ambiguous":
                continue
            base = dict(dataset=dataset, inheritance=mode, n=len(group),
                        n_positive=int(group["Label"].sum()),
                        n_negative=int(group["Label"].eq(0).sum()),
                        n_genes=int(group["SYMBOL"].nunique()))
            for model in scores:
                call = group[f"{model}_call"]
                metric_rows.append(dict(
                    base, model=model,
                    MCC=J.mcc(group["Label"], call),
                    Sensitivity=_rate(group, call, label=1, value=1),
                    Specificity=_rate(group, call, label=0, value=0),
                    AUROC=_auroc(group["Label"], group[model]),
                ))
                common = group.loc[group["Label"].eq(1) & group["gnomADe_AF"].gt(COMMON_AF)]
                rare = group.loc[group["Label"].eq(1) & group["gnomADe_AF"].le(COMMON_AF)]
                miss_rows.append(dict(
                    base, model=model,
                    n_pathogenic_common=len(common), n_pathogenic_rare=len(rare),
                    miss_rate_common=float(1 - common[f"{model}_call"].mean()) if len(common) else np.nan,
                    miss_rate_rare=float(1 - rare[f"{model}_call"].mean()) if len(rare) else np.nan,
                ))
            if group["Label"].nunique() == 2 and len(group) >= 20:
                result = paired_binary_bootstrap(group["Label"], group["TriMVPP_call"],
                                                 group["TriMVPP Drop_AF_call"], n_resamples=N_BOOTSTRAP)
                test_rows.append(dict(base, metric="MCC", model_a="TriMVPP",
                                      model_b="TriMVPP Drop_AF", **result))

    coverage = pd.DataFrame(coverage_rows).fillna(0)
    metrics = pd.DataFrame(metric_rows)
    misses = pd.DataFrame(miss_rows)
    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["p_holm"] = holm_adjust(tests["p_value"])

    coverage.to_csv(out / "cohort_coverage.csv", index=False)
    metrics.round(6).to_csv(out / "metrics_by_inheritance.csv", index=False)
    misses.round(6).to_csv(out / "pathogenic_miss_rates.csv", index=False)
    tests.round(6).to_csv(out / "mcc_tests_full_vs_dropaf.csv", index=False)
    _figure(misses, out / "miss_rate_by_inheritance.png")

    lines = ["# T9 - inheritance mode and the frequency prior", "",
             "## Cohort coverage by GenCC mode", "", coverage.to_markdown(index=False), "",
             "## MCC, sensitivity and specificity by mode", "",
             metrics.round(4).to_markdown(index=False), "",
             "## Missed pathogenic variants, common (gnomADe_AF > 1e-4) vs rare", "",
             misses[["dataset", "inheritance", "model", "n_pathogenic_common", "miss_rate_common",
                     "n_pathogenic_rare", "miss_rate_rare"]].round(4).to_markdown(index=False), "",
             "## Paired bootstrap, TriMVPP vs Drop_AF inside each mode", "",
             tests[["dataset", "inheritance", "n", "estimate_a", "estimate_b", "delta",
                    "ci_low", "ci_high", "p_value", "p_holm"]].round(4).to_markdown(index=False), ""]
    (out / "T9_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"T9 written to {out}")


def _drop_af_threshold() -> float:
    """Mean of the five stored validation thresholds of the LOGO Drop_AF runs."""
    thresholds = []
    for seed in J.SEEDS:
        run = f"cross_attention_ablation_{J.DROP_AF}_seed_{seed}"
        path = (J.EXPERIMENTS / "cross_attention_ablation_20261121_155305"
                / "module06_architecture_experiments" / run / f"{run}_validation_metrics.csv")
        frame = pd.read_csv(path)
        value = frame.loc[frame["Target_Config"].eq("B_with_geometry"), "Decision_Threshold"]
        thresholds.append(float(value.iloc[0]))
    return float(np.mean(thresholds))


def _rate(group: pd.DataFrame, call: pd.Series, *, label: int, value: int) -> float:
    mask = group["Label"].eq(label)
    if not mask.any():
        return float("nan")
    return float(call.loc[mask].eq(value).mean())


def _auroc(y, score) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def _figure(misses: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = misses.loc[misses["inheritance"].isin(["AD", "AR", "XL"])]
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    width = 0.2
    for axis, dataset in zip(axes, J.DATASETS):
        part = frame.loc[frame["dataset"].eq(dataset)]
        modes = ["AD", "AR", "XL"]
        positions = np.arange(len(modes))
        for offset, (model, color) in enumerate((("TriMVPP", "#1b4965"),
                                                 ("TriMVPP Drop_AF", "#9ec5ab"))):
            for shift, (column, alpha) in enumerate((("miss_rate_rare", 1.0),
                                                     ("miss_rate_common", 0.55))):
                values = (part.loc[part["model"].eq(model)].set_index("inheritance")[column]
                          .reindex(modes).to_numpy(dtype=float))
                axis.bar(positions + (offset * 2 + shift - 1.5) * width, values, width,
                         color=color, alpha=alpha,
                         label=f"{model} ({'common' if shift else 'rare'})" if axis is axes[0] else None)
        axis.set_xticks(positions)
        axis.set_xticklabels(modes)
        axis.set_title(dataset)
        axis.grid(alpha=0.25, axis="y", linewidth=0.5)
    axes[0].set_ylabel("missed pathogenic fraction")
    axes[0].legend(fontsize=7, frameon=False)
    figure.suptitle("Missed pathogenic variants by inheritance mode and allele frequency", y=1.03)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
