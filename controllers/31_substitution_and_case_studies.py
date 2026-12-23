"""T11 - amino-acid substitution structure of the model's errors, and case studies.

Two questions. First, does TriMVPP behave like a substitution matrix? If its
mean pathogenic probability across the 20x20 reference-to-alternative amino-acid
grid is a monotone function of BLOSUM62 or of Grantham distance, then much of
its protein-side signal is exchangeability that has been known since the 1970s.
Second, which genes carry the residual errors, and what does the score profile
along a protein look like for a gene with enough test variants to see it.

The grid is built from the five-seed ensemble on the pooled evaluation cohorts
and, separately, per cohort. Correlations use Spearman's rho over the cells that
hold at least ``MIN_CELL`` variants, with a gene-clustered bootstrap confidence
interval, because cells are dominated by a few large genes.

Grantham distances are recomputed from the composition, polarity and volume
values of Grantham (1974) with the published constants, so no external matrix
file is needed; BLOSUM62 comes from Biopython.

Outputs: ``experiments/journal_dec2026/T11_substitutions/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J

MIN_CELL = 10
MIN_GENE_VARIANTS = 30
N_BOOTSTRAP = 2_000
SEED = 20261222

# Grantham (1974), Science 185:862-864: composition, polarity, molecular volume.
GRANTHAM_PROPERTIES = {
    "A": (0.00, 8.1, 31.0), "R": (0.65, 10.5, 124.0), "N": (1.33, 11.6, 56.0),
    "D": (1.38, 13.0, 54.0), "C": (2.75, 5.5, 55.0), "Q": (0.89, 10.5, 85.0),
    "E": (0.92, 12.3, 83.0), "G": (0.74, 9.0, 3.0), "H": (0.58, 10.4, 96.0),
    "I": (0.00, 5.2, 111.0), "L": (0.00, 4.9, 111.0), "K": (0.33, 11.3, 119.0),
    "M": (0.00, 5.7, 105.0), "F": (0.00, 5.2, 132.0), "P": (0.39, 8.0, 32.5),
    "S": (1.42, 9.2, 32.0), "T": (0.71, 8.6, 61.0), "W": (0.13, 5.4, 170.0),
    "Y": (0.20, 6.2, 136.0), "V": (0.00, 5.9, 84.0),
}
ALPHA, BETA, GAMMA, RHO = 1.833, 0.1018, 0.000399, 50.723
AMINO_ACIDS = sorted(GRANTHAM_PROPERTIES)


def grantham_distance(first: str, second: str) -> float:
    if first not in GRANTHAM_PROPERTIES or second not in GRANTHAM_PROPERTIES:
        return float("nan")
    c1, p1, v1 = GRANTHAM_PROPERTIES[first]
    c2, p2, v2 = GRANTHAM_PROPERTIES[second]
    return RHO * float(np.sqrt(ALPHA * (c1 - c2) ** 2 + BETA * (p1 - p2) ** 2
                               + GAMMA * (v1 - v2) ** 2))


def blosum62() -> dict[tuple[str, str], float]:
    from Bio.Align import substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62")
    return {(first, second): float(matrix[first, second])
            for first in AMINO_ACIDS for second in AMINO_ACIDS}


def cohort_table() -> pd.DataFrame:
    full = J.full_predictions()
    frames = []
    for dataset in J.DATASETS:
        ensemble = J.ensemble(full.loc[full["Dataset"].eq(dataset)])
        annotation = J.annotations(dataset, ("Variant_ID", "Amino_acids", "SYMBOL",
                                             "Protein_position", "REVEL_score",
                                             "AlphaMissense_score"))
        merged = ensemble.merge(annotation, on="Variant_ID", validate="one_to_one")
        merged["ref_aa"] = merged["Amino_acids"].astype(str).str.split("/").str[0]
        merged["alt_aa"] = merged["Amino_acids"].astype(str).str.split("/").str[-1]
        merged["call"] = merged["score"].ge(J.ENSEMBLE_THRESHOLD).astype(int)
        merged["error"] = merged["call"].ne(merged["Label"]).astype(int)
        merged["dataset"] = dataset
        frames.append(merged)
    frame = pd.concat(frames, ignore_index=True)
    return frame.loc[frame["ref_aa"].isin(AMINO_ACIDS) & frame["alt_aa"].isin(AMINO_ACIDS)].copy()


def grid(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["ref_aa", "alt_aa"]).agg(
        n=("score", "size"), n_positive=("Label", "sum"),
        mean_probability=("score", "mean"), error_rate=("error", "mean"),
        n_genes=("SYMBOL", "nunique"))
    grouped = grouped.reset_index()
    grouped["blosum62"] = [blosum62()[(a, b)] for a, b in zip(grouped["ref_aa"], grouped["alt_aa"])]
    grouped["grantham"] = [grantham_distance(a, b)
                           for a, b in zip(grouped["ref_aa"], grouped["alt_aa"])]
    grouped["label_rate"] = grouped["n_positive"] / grouped["n"]
    return grouped


def clustered_spearman(frame: pd.DataFrame, value: str, reference: str,
                       cells: pd.DataFrame) -> dict:
    """Spearman rho between a cell statistic and a matrix, with a gene-cluster bootstrap."""
    from scipy.stats import spearmanr

    usable = cells.loc[cells["n"].ge(MIN_CELL)].dropna(subset=[value, reference])
    observed = float(spearmanr(usable[value], usable[reference]).statistic)
    genes = frame["SYMBOL"].dropna().unique()
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(genes, size=len(genes), replace=True)
        counts = pd.Series(sample).value_counts()
        part = frame.loc[frame["SYMBOL"].isin(counts.index)].copy()
        part["weight"] = part["SYMBOL"].map(counts)
        cell = part.groupby(["ref_aa", "alt_aa"]).apply(
            lambda group: pd.Series({
                "n": group["weight"].sum(),
                "mean_probability": np.average(group["score"], weights=group["weight"]),
                "error_rate": np.average(group["error"], weights=group["weight"]),
                "label_rate": np.average(group["Label"], weights=group["weight"]),
            }), include_groups=False).reset_index()
        cell = cell.merge(cells[["ref_aa", "alt_aa", reference]], on=["ref_aa", "alt_aa"])
        cell = cell.loc[cell["n"].ge(MIN_CELL)].dropna(subset=[value, reference])
        if len(cell) > 10:
            draws.append(spearmanr(cell[value], cell[reference]).statistic)
    draws = np.asarray(draws, dtype=float)
    return {"statistic": value, "reference": reference, "n_cells": int(len(usable)),
            "rho": observed, "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)), "n_bootstrap": int(len(draws))}


def main() -> None:
    out = J.output_dir("T11_substitutions")
    frame = cohort_table()
    frame.to_csv(out / "variant_substitutions.csv", index=False)

    pooled = grid(frame)
    pooled.round(6).to_csv(out / "substitution_grid_pooled.csv", index=False)
    per_dataset = pd.concat([grid(part).assign(dataset=dataset)
                             for dataset, part in frame.groupby("dataset")], ignore_index=True)
    per_dataset.round(6).to_csv(out / "substitution_grid_by_dataset.csv", index=False)

    correlations = [
        clustered_spearman(frame, statistic, reference, pooled)
        for statistic in ("mean_probability", "error_rate", "label_rate")
        for reference in ("blosum62", "grantham")
    ]
    correlation_frame = pd.DataFrame(correlations)
    correlation_frame.round(6).to_csv(out / "matrix_correlations.csv", index=False)

    genes = (frame.groupby(["dataset", "SYMBOL"])
             .agg(n=("score", "size"), n_positive=("Label", "sum"),
                  n_negative=("Label", lambda value: int((value == 0).sum())),
                  errors=("error", "sum"), error_rate=("error", "mean"),
                  mean_probability=("score", "mean"))
             .reset_index())
    genes["MCC"] = [
        J.mcc(part["Label"], part["call"])
        for (_, _), part in frame.groupby(["dataset", "SYMBOL"])
    ]
    genes.round(6).to_csv(out / "per_gene_performance.csv", index=False)

    candidates = genes.loc[genes["dataset"].eq("Test") & genes["n"].ge(MIN_GENE_VARIANTS)
                           & genes["n_positive"].ge(5) & genes["n_negative"].ge(5)]
    case_genes = candidates.sort_values("n", ascending=False).head(3)["SYMBOL"].tolist()
    _grid_figure(pooled, out / "substitution_grid.png")
    _case_figure(frame, case_genes, out / "case_studies.png")

    lines = ["# T11 - substitution grid, matrix correlation and case studies", "",
             "## Spearman correlation of grid statistics with substitution matrices", "",
             "Cells with at least "
             f"{MIN_CELL} variants; 95% CI from a {N_BOOTSTRAP}-draw gene-clustered bootstrap.", "",
             correlation_frame.round(4).to_markdown(index=False), "",
             "## Ten substitutions with the highest error rate (pooled, n >= 20)", "",
             pooled.loc[pooled["n"].ge(20)].sort_values("error_rate", ascending=False).head(10)
             [["ref_aa", "alt_aa", "n", "n_genes", "label_rate", "mean_probability",
               "error_rate", "blosum62", "grantham"]].round(4).to_markdown(index=False), "",
             "## Case-study genes (Test, >= 30 variants, both classes)", "",
             candidates.sort_values("n", ascending=False).head(10)
             [["SYMBOL", "n", "n_positive", "n_negative", "errors", "error_rate", "MCC"]]
             .round(4).to_markdown(index=False), "",
             "## Ten worst genes by MCC (any cohort, >= 30 variants, both classes)", "",
             genes.loc[genes["n"].ge(MIN_GENE_VARIANTS) & genes["n_positive"].ge(5)
                       & genes["n_negative"].ge(5)]
             .sort_values("MCC").head(10)
             [["dataset", "SYMBOL", "n", "n_positive", "n_negative", "error_rate", "MCC"]]
             .round(4).to_markdown(index=False), ""]
    (out / "T11_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"T11 written to {out}; case-study genes: {case_genes}")


def _grid_figure(pooled: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, (column, title, cmap) in zip(axes, (
        ("mean_probability", "mean pathogenic probability", "magma"),
        ("error_rate", "error rate", "magma"),
        ("label_rate", "observed pathogenic fraction", "magma"),
    )):
        matrix = (pooled.pivot(index="ref_aa", columns="alt_aa", values=column)
                  .reindex(index=AMINO_ACIDS, columns=AMINO_ACIDS))
        counts = (pooled.pivot(index="ref_aa", columns="alt_aa", values="n")
                  .reindex(index=AMINO_ACIDS, columns=AMINO_ACIDS))
        matrix = matrix.where(counts.ge(MIN_CELL))
        image = axis.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=1)
        axis.set_xticks(range(len(AMINO_ACIDS)))
        axis.set_xticklabels(AMINO_ACIDS, fontsize=7)
        axis.set_yticks(range(len(AMINO_ACIDS)))
        axis.set_yticklabels(AMINO_ACIDS, fontsize=7)
        axis.set_xlabel("alternative amino acid")
        axis.set_ylabel("reference amino acid")
        axis.set_title(title, fontsize=9)
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.suptitle(f"20x20 substitution grid, cells with at least {MIN_CELL} variants", y=1.02)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _case_figure(frame: pd.DataFrame, case_genes: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not case_genes:
        return
    figure, axes = plt.subplots(len(case_genes), 1, figsize=(10, 2.6 * len(case_genes)))
    for axis, gene in zip(np.atleast_1d(axes), case_genes):
        part = frame.loc[frame["dataset"].eq("Test") & frame["SYMBOL"].eq(gene)].copy()
        part["position"] = pd.to_numeric(
            part["Protein_position"].astype(str).str.split("-").str[0], errors="coerce")
        for label, colour, marker in ((0, "#2a6f4e", "o"), (1, "#c1666b", "^")):
            subset = part.loc[part["Label"].eq(label)]
            axis.scatter(subset["position"], subset["score"], s=14, color=colour, marker=marker,
                         label="pathogenic" if label else "benign", alpha=0.8)
        axis.axhline(J.ENSEMBLE_THRESHOLD, color="black", linewidth=0.8, linestyle="--")
        axis.set_ylim(-0.03, 1.03)
        axis.set_ylabel("score")
        axis.set_title(f"{gene} (n = {len(part)})", fontsize=9)
        axis.grid(alpha=0.2, linewidth=0.5)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    np.atleast_1d(axes)[-1].set_xlabel("protein position")
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
