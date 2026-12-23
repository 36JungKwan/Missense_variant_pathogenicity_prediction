"""T10 - ACMG/AMP evidence strengths, and the probability calibration behind them.

A clinical laboratory cannot use a raw MCC. It needs to know which score range
supports PP3 or BP4, and at which strength. Pejaver et al. (2022, Am J Hum
Genet 109:2163-2177) fixed the arithmetic: with a prior probability of
pathogenicity of 0.0441 the Bayesian ACMG framework gives c = 1,124, so a local
positive likelihood ratio lr+(s) = p(s | pathogenic) / p(s | benign) supports

    PP3 supporting / moderate / strong / very strong at lr+ >= 2.406 / 5.790 /
    33.53 / 1,124, and BP4 supporting / moderate / strong / very strong at
    lr+ <= 0.4156 / 0.1727 / 0.0298 / 0.0009.

This controller estimates lr+ for the five-seed TriMVPP ensemble **on the
validation split only** (13,701 variants, never used for training or model
selection), two ways:

* a sliding window of the k nearest validation scores, which is the estimator
  Pejaver et al. describe, used for the curve; and
* isotonic regression, which is monotone by construction and therefore yields
  the contiguous score intervals the ACMG tiers need.

A tier is granted only when the lower bound of a 1,000-sample bootstrap
one-sided 95% interval for lr+ still clears the required ratio. The resulting
thresholds are then applied, unchanged, to the four evaluation cohorts and
compared with REVEL at the thresholds published by Pejaver et al.

The same validation split gives the calibration report (Brier score, expected
calibration error, reliability curves) before and after isotonic recalibration,
which is what justifies reading the output as a probability at all.

Outputs: ``experiments/journal_dec2026/T10_acmg_calibration/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J

PRIOR = 0.0441
LR_THRESHOLDS = {
    "PP3_VeryStrong": 1124.0, "PP3_Strong": 33.53, "PP3_Moderate": 5.790, "PP3_Supporting": 2.406,
    "BP4_Supporting": 0.4156, "BP4_Moderate": 0.1727, "BP4_Strong": 0.0298, "BP4_VeryStrong": 0.0009,
}
PP3_TIERS = ["PP3_Supporting", "PP3_Moderate", "PP3_Strong", "PP3_VeryStrong"]
BP4_TIERS = ["BP4_Supporting", "BP4_Moderate", "BP4_Strong", "BP4_VeryStrong"]
# Pejaver et al. 2022, Table 2 (REVEL row).
REVEL_TIERS = {
    "BP4_VeryStrong": (-np.inf, 0.003), "BP4_Strong": (0.003, 0.016),
    "BP4_Moderate": (0.016, 0.183), "BP4_Supporting": (0.183, 0.290),
    "PP3_Supporting": (0.644, 0.773), "PP3_Moderate": (0.773, 0.932),
    "PP3_Strong": (0.932, np.inf),
}
WINDOW = 500
N_BOOTSTRAP = 1_000
SEED = 20261222


def local_lr_window(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray,
                    prevalence: float, window: int = WINDOW) -> np.ndarray:
    """lr+ from the pathogenic fraction among the `window` nearest validation scores."""
    order = np.argsort(scores)
    sorted_scores, sorted_labels = scores[order], labels[order]
    cumulative = np.concatenate([[0.0], np.cumsum(sorted_labels)])
    half = window // 2
    values = []
    for point in grid:
        centre = int(np.searchsorted(sorted_scores, point))
        start = max(0, min(centre - half, len(sorted_scores) - window))
        end = start + window
        positives = cumulative[end] - cumulative[start]
        fraction = positives / window
        values.append(_odds(fraction) / _odds(prevalence))
    return np.asarray(values)


def _odds(probability: float | np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return probability / (1 - probability)


def isotonic_lr(scores: np.ndarray, labels: np.ndarray, prevalence: float):
    """Monotone lr+ as a callable, fitted by isotonic regression on validation."""
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, labels)

    def predict(values: np.ndarray) -> np.ndarray:
        return _odds(model.predict(np.asarray(values, dtype=float))) / _odds(prevalence)

    return model, predict


def tier_thresholds(scores: np.ndarray, labels: np.ndarray, prevalence: float) -> pd.DataFrame:
    """Lowest PP3 / highest BP4 score whose bootstrap lower bound clears each lr+ target."""
    rng = np.random.default_rng(SEED)
    grid = np.unique(np.quantile(scores, np.linspace(0, 1, 2001)))
    _, predict = isotonic_lr(scores, labels, prevalence)
    point_estimate = predict(grid)

    draws = np.empty((N_BOOTSTRAP, len(grid)))
    for index in range(N_BOOTSTRAP):
        sample = rng.integers(0, len(scores), len(scores))
        _, bootstrap_predict = isotonic_lr(scores[sample], labels[sample], prevalence)
        draws[index] = bootstrap_predict(grid)
    lower = np.quantile(draws, 0.05, axis=0)
    upper = np.quantile(draws, 0.95, axis=0)

    rows = []
    for tier in PP3_TIERS:
        target = LR_THRESHOLDS[tier]
        eligible = np.flatnonzero(lower >= target)
        threshold = float(grid[eligible[0]]) if eligible.size else np.nan
        # A tier resting on zero benign variants above the threshold has an unbounded
        # likelihood ratio; the estimate is censored, not evidence of a huge ratio.
        benign_above = int(((scores >= threshold) & (labels == 0)).sum()) if eligible.size else 0
        rows.append(dict(tier=tier, lr_target=target, threshold=threshold, direction=">=",
                         lr_point=float(point_estimate[eligible[0]]) if eligible.size else np.nan,
                         lr_bound=float(lower[eligible[0]]) if eligible.size else np.nan,
                         n_opposite_class_beyond=benign_above,
                         censored=bool(eligible.size and benign_above == 0),
                         granted=bool(eligible.size)))
    for tier in BP4_TIERS:
        target = LR_THRESHOLDS[tier]
        eligible = np.flatnonzero(upper <= target)
        threshold = float(grid[eligible[-1]]) if eligible.size else np.nan
        pathogenic_below = int(((scores <= threshold) & (labels == 1)).sum()) if eligible.size else 0
        rows.append(dict(tier=tier, lr_target=target, threshold=threshold, direction="<=",
                         lr_point=float(point_estimate[eligible[-1]]) if eligible.size else np.nan,
                         lr_bound=float(upper[eligible[-1]]) if eligible.size else np.nan,
                         n_opposite_class_beyond=pathogenic_below,
                         censored=bool(eligible.size and pathogenic_below == 0),
                         granted=bool(eligible.size)))
    return pd.DataFrame(rows)


def assign_tier(score: pd.Series, thresholds: pd.DataFrame) -> pd.Series:
    """Strongest tier each score reaches; 'indeterminate' when it reaches none."""
    assignment = pd.Series("indeterminate", index=score.index)
    for tier in BP4_TIERS:  # weakest first, overwritten by stronger tiers
        row = thresholds.loc[thresholds["tier"].eq(tier)].iloc[0]
        if row["granted"]:
            assignment[score.le(row["threshold"])] = tier
    for tier in PP3_TIERS:
        row = thresholds.loc[thresholds["tier"].eq(tier)].iloc[0]
        if row["granted"]:
            assignment[score.ge(row["threshold"])] = tier
    return assignment


def revel_tier(score: pd.Series) -> pd.Series:
    assignment = pd.Series("indeterminate", index=score.index)
    assignment[score.isna()] = "no_score"
    for tier, (low, high) in REVEL_TIERS.items():
        assignment[score.gt(low) & score.le(high) if low != -np.inf else score.le(high)] = tier
    assignment[score.ge(0.932)] = "PP3_Strong"
    return assignment


def calibration_report(y: np.ndarray, probability: np.ndarray, bins: int = 15) -> dict:
    y = np.asarray(y, dtype=float)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        error += mask.mean() * abs(y[mask].mean() - probability[mask].mean())
    return {
        "Brier": float(np.mean((probability - y) ** 2)),
        "ECE_15bin": float(error),
        "mean_probability": float(probability.mean()),
        "observed_rate": float(y.mean()),
    }


def main() -> None:
    out = J.output_dir("T10_acmg_calibration")
    validation = J.ensemble(J.validation_predictions().assign(Dataset="Validation"))
    scores = validation["score"].to_numpy(dtype=float)
    labels = validation["Label"].to_numpy(dtype=float)
    prevalence = float(labels.mean())
    print(f"Validation: {len(validation):,} variants, prevalence {prevalence:.4f}")

    thresholds = tier_thresholds(scores, labels, prevalence)
    thresholds.round(6).to_csv(out / "acmg_thresholds_validation.csv", index=False)

    grid = np.unique(np.quantile(scores, np.linspace(0, 1, 1001)))
    curve = pd.DataFrame({
        "score": grid,
        "lr_window": local_lr_window(scores, labels, grid, prevalence),
        "lr_isotonic": isotonic_lr(scores, labels, prevalence)[1](grid),
    })
    curve["posterior_isotonic"] = (curve["lr_isotonic"] * PRIOR) / (
        (curve["lr_isotonic"] - 1) * PRIOR + 1)
    curve.round(6).to_csv(out / "local_likelihood_ratio_curve.csv", index=False)

    isotonic_model, _ = isotonic_lr(scores, labels, prevalence)
    full = J.full_predictions()
    tier_rows, calibration_rows = [], []
    calibration_rows.append(dict(dataset="Validation", model="TriMVPP raw",
                                 **calibration_report(labels, scores)))
    calibration_rows.append(dict(dataset="Validation", model="TriMVPP isotonic",
                                 **calibration_report(labels, isotonic_model.predict(scores))))

    for dataset in J.DATASETS:
        ensemble = J.ensemble(full.loc[full["Dataset"].eq(dataset)])
        annotation = J.annotations(dataset, ("Variant_ID", "REVEL_score"))
        merged = ensemble.merge(annotation, on="Variant_ID", validate="one_to_one")
        merged["TriMVPP_tier"] = assign_tier(merged["score"], thresholds)
        merged["REVEL_tier"] = revel_tier(pd.to_numeric(merged["REVEL_score"], errors="coerce"))

        for model, column in (("TriMVPP", "TriMVPP_tier"), ("REVEL (Pejaver 2022)", "REVEL_tier")):
            for tier, group in merged.groupby(column):
                tier_rows.append(dict(
                    dataset=dataset, model=model, tier=tier, n=len(group),
                    share=len(group) / len(merged),
                    observed_pathogenic_rate=float(group["Label"].mean()),
                    n_pathogenic=int(group["Label"].sum()),
                ))
        calibration_rows.append(dict(dataset=dataset, model="TriMVPP raw",
                                     **calibration_report(merged["Label"], merged["score"])))
        calibration_rows.append(dict(
            dataset=dataset, model="TriMVPP isotonic",
            **calibration_report(merged["Label"], isotonic_model.predict(merged["score"]))))
        merged.assign(dataset=dataset).to_csv(out / f"tiers_{dataset}.csv", index=False)

    tiers = pd.DataFrame(tier_rows)
    calibration = pd.DataFrame(calibration_rows)
    tiers.round(6).to_csv(out / "evidence_tier_yield.csv", index=False)
    calibration.round(6).to_csv(out / "calibration_metrics.csv", index=False)
    _figures(curve, thresholds, validation, isotonic_model, full, out)

    order = BP4_TIERS[::-1] + ["indeterminate", "no_score"] + PP3_TIERS
    pivot = (tiers.pivot_table(index=["dataset", "model"], columns="tier", values="share")
             .reindex(columns=[tier for tier in order if tier in set(tiers["tier"])]))
    lines = ["# T10 - ACMG/AMP evidence strengths and calibration", "",
             f"Validation prevalence {prevalence:.4f}; prior 0.0441; lr+ targets from Pejaver et al. 2022 Table 1.",
             "", "## Score thresholds granted on validation (bootstrap one-sided 95% bound)", "",
             "`censored = True` marks a tier whose threshold has no variant of the opposite class",
             "beyond it on validation, so its likelihood ratio is a lower bound only and the tier",
             "should not be claimed.", "",
             thresholds.round(4).to_markdown(index=False), "",
             "## Share of cohort in each evidence tier", "", pivot.round(4).to_markdown(), "",
             "## Observed pathogenic rate inside each tier", "",
             tiers.pivot_table(index=["dataset", "model"], columns="tier",
                               values="observed_pathogenic_rate")
             .reindex(columns=[tier for tier in order if tier in set(tiers["tier"])])
             .round(4).to_markdown(), "",
             "## Probability calibration", "", calibration.round(4).to_markdown(index=False), ""]
    (out / "T10_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"T10 written to {out}")


def _figures(curve: pd.DataFrame, thresholds: pd.DataFrame, validation: pd.DataFrame,
             isotonic_model, full: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axis = axes[0]
    axis.plot(curve["score"], curve["lr_window"], color="#5fa8d3", linewidth=1.2,
              label=f"sliding window (k={WINDOW})")
    axis.plot(curve["score"], curve["lr_isotonic"], color="#1b4965", linewidth=1.6,
              label="isotonic")
    for tier, style in (("PP3_Strong", "-"), ("PP3_Moderate", "--"), ("PP3_Supporting", ":")):
        axis.axhline(LR_THRESHOLDS[tier], color="#c1666b", linewidth=0.8, linestyle=style)
    for tier, style in (("BP4_Strong", "-"), ("BP4_Moderate", "--"), ("BP4_Supporting", ":")):
        axis.axhline(LR_THRESHOLDS[tier], color="#2a6f4e", linewidth=0.8, linestyle=style)
    axis.set_yscale("log")
    axis.set_xlabel("TriMVPP ensemble score (validation)")
    axis.set_ylabel("local positive likelihood ratio")
    axis.legend(fontsize=7, frameon=False)
    axis.grid(alpha=0.25, linewidth=0.5)

    axis = axes[1]
    for name, probability, colour in (
        ("Validation raw", validation["score"].to_numpy(), "#1b4965"),
        ("Validation isotonic", isotonic_model.predict(validation["score"]), "#5fa8d3"),
    ):
        bins = np.linspace(0, 1, 16)
        index = np.clip(np.digitize(probability, bins[1:-1]), 0, 14)
        frame = pd.DataFrame({"bin": index, "p": probability,
                              "y": validation["Label"].to_numpy(dtype=float)})
        grouped = frame.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        axis.plot(grouped["p"], grouped["y"], marker="o", markersize=4, linewidth=1.4,
                  color=colour, label=name)
    for dataset, colour in (("Test", "#c1666b"), ("ProteinGym", "#e0a458")):
        ensemble = J.ensemble(full.loc[full["Dataset"].eq(dataset)])
        probability = ensemble["score"].to_numpy()
        bins = np.linspace(0, 1, 16)
        index = np.clip(np.digitize(probability, bins[1:-1]), 0, 14)
        frame = pd.DataFrame({"bin": index, "p": probability,
                              "y": ensemble["Label"].to_numpy(dtype=float)})
        grouped = frame.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
        axis.plot(grouped["p"], grouped["y"], marker="s", markersize=4, linewidth=1.2,
                  color=colour, label=f"{dataset} raw")
    axis.plot([0, 1], [0, 1], color="black", linewidth=0.7, linestyle="--")
    axis.set_xlabel("predicted probability")
    axis.set_ylabel("observed pathogenic fraction")
    axis.legend(fontsize=7, frameon=False)
    axis.grid(alpha=0.25, linewidth=0.5)
    figure.tight_layout()
    figure.savefig(out / "acmg_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
