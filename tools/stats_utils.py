"""Paired tests for binary variant benchmarks. Align observations before use."""

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def align_variants(left, right, *, key="Variant_ID", label="Label", require_same=False):
    """Join unique variant IDs and check agreement on labels when both are supplied."""
    for frame in (left, right):
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{key} must be populated and unique in each input.")
    paired = left.merge(right, on=key, validate="one_to_one", suffixes=("", "_other"))
    if require_same and (len(paired) != len(left) or len(paired) != len(right)):
        raise ValueError("Inputs do not have the same variant IDs.")
    if label in left and label in right:
        if not paired[label].eq(paired[f"{label}_other"]).all():
            raise ValueError("Labels disagree for matched variant IDs.")
        paired = paired.drop(columns=f"{label}_other")
    return paired


def _inputs(y, a, b, *, binary=False):
    y, a, b = (np.asarray(value, dtype=float) for value in (y, a, b))
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Labels must be one-dimensional and contain both 0 and 1.")
    if a.shape != b.shape or a.ndim not in (1, 2) or a.shape[0] != len(y) or not a.size:
        raise ValueError("Inputs must have matching shape (variants,) or (variants, seeds).")
    for values in (a, b):
        if not np.isfinite(values).all() or (binary and not np.isin(values, [0, 1]).all()):
            raise ValueError("Inputs must be finite and binary when predictions are required.")
    return y.astype(bool), a, b


def _contrast(a, b, low, high, p):
    return dict(estimate_a=float(a), estimate_b=float(b), delta=float(a - b),
                ci_low=float(low), ci_high=float(high), p_value=float(p))


def _bootstrap_contrast(a, b, deltas):
    """Percentile CI and a two-sided test with the bootstrap null centered at zero."""
    low, high = np.quantile(deltas, [0.025, 0.975])
    observed = a - b
    extreme = np.count_nonzero(np.abs(deltas - observed) >= abs(observed) - 1e-14)
    return _contrast(a, b, low, high, (extreme + 1) / (len(deltas) + 1))


def _binary_metric(tp, fp, positives, negatives, metric):
    fn, tn = positives - tp, negatives - fp
    if metric == "F1":
        num, den = 2 * tp, 2 * tp + fp + fn
    elif metric == "MCC":
        num = tp * tn - fp * fn
        den = np.sqrt((tp + fp) * positives * negatives * (tn + fn))
    else:
        raise ValueError(f"Unsupported binary metric {metric!r}.")
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def stratified_sample_counts(y, fraction=1.0):
    """Return (positive, negative) draws preserving prevalence up to rounding."""
    y = np.asarray(y)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Labels must contain both 0 and 1.")
    if not 0 < fraction <= 1:
        raise ValueError("The sample fraction must be in (0, 1].")
    total = max(2, int(np.floor(len(y) * fraction + 0.5)))
    positive = int(np.clip(np.floor(total * np.mean(y) + 0.5), 1, total - 1))
    return positive, total - positive


def paired_binary_bootstrap(y, pred_a, pred_b, *, metric="MCC", n_resamples=10_000, seed=20261207):
    """Stratified paired variant bootstrap for mean per-seed MCC or F1.

    Columns are matched seeds when supplied. Each replicate uses the same
    variants for every column and keeps the original class counts fixed.
    """
    y, a, b = _inputs(y, pred_a, pred_b, binary=True)
    if n_resamples < 2:
        raise ValueError("Use at least two resamples.")
    a, b = a.reshape(len(y), -1), b.reshape(len(y), -1)
    paired = np.column_stack((a, b))
    rng = np.random.default_rng(seed)
    # Drawing counts of unique prediction patterns is equivalent to drawing
    # rows with replacement and saves work for discrete predictions.
    totals = []
    for mask in (y, ~y):
        patterns, counts = np.unique(paired[mask], axis=0, return_counts=True)
        draws = rng.multinomial(mask.sum(), counts / mask.sum(), size=n_resamples)
        totals.append(np.vstack((counts @ patterns, draws @ patterns)))
    values = _binary_metric(*totals, float(y.sum()), float((~y).sum()), metric)
    a_mean, b_mean = [part.mean(axis=1) for part in np.split(values, 2, axis=1)]
    return _bootstrap_contrast(a_mean[0], b_mean[0], a_mean[1:] - b_mean[1:])


def paired_stratified_bootstrap(y, score_a, score_b, *, thresholds=None, predictions=None,
                                sample_counts=None, n_resamples=10_000, seed=20261207):
    """Paired variant bootstrap for MCC, AUROC and average precision (AUPRC).

    Pass one score per variant per model with either fixed MCC thresholds or
    two vectors of fixed binary calls. The original estimates use all variants.
    Each replicate shares its draws across models and metrics. sample_counts
    optionally sets (positive, negative) draws from the original class pools.
    Results contain pointwise percentile CIs and two-sided bootstrap p-values
    for the contrasts, plus percentile CIs for the individual metrics.
    """
    y, a, b = _inputs(y, score_a, score_b)
    if a.ndim != 1 or n_resamples < 2 or (thresholds is None) == (predictions is None):
        raise ValueError("Supply two score vectors, thresholds or binary calls, and at least two draws.")
    if predictions is None:
        cutoffs = np.asarray(thresholds, dtype=float)
        if cutoffs.shape != (2,) or not np.isfinite(cutoffs).all():
            raise ValueError("Supply two finite thresholds.")
        calls = (a >= cutoffs[0], b >= cutoffs[1])
    else:
        _, first, second = _inputs(y, *predictions, binary=True)
        if first.shape != a.shape:
            raise ValueError("Match the shape of the score vectors and binary calls.")
        calls = (first.astype(bool), second.astype(bool))

    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if sample_counts is None:
        sample_counts = (len(pos), len(neg))
    if len(sample_counts) != 2 or any(
        not isinstance(count, (int, np.integer)) or count < 1 for count in sample_counts
    ):
        raise ValueError("Supply positive integer draw counts for both classes.")
    count_pos, count_neg = sample_counts
    metrics = ("MCC", "AUROC", "AUPRC")
    rng = np.random.default_rng(seed)
    rankings = []
    for score, called in zip((a, b), calls):
        order = np.argsort(-score)
        starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
        rankings.append((order, starts, y[order], called[order]))

    def evaluate(weights, ranking, class_counts):
        n_pos, n_neg = map(float, class_counts)
        order, starts, positive, called = ranking
        weights = weights[order]
        tp, fp = weights[positive & called].sum(), weights[~positive & called].sum()
        mcc = _binary_metric(float(tp), float(fp), n_pos, n_neg, "MCC")
        # Accumulate all equal scores together using the same threshold convention
        # as sklearn's binary ROC and average precision.
        positive_counts = np.add.reduceat(weights * positive, starts)
        total_counts = np.add.reduceat(weights, starts)
        cum_pos = np.cumsum(positive_counts)
        cum_total = np.cumsum(total_counts)
        neg_counts = total_counts - positive_counts
        auroc = np.dot(neg_counts, cum_pos - 0.5 * positive_counts) / (n_pos * n_neg)
        precision = np.divide(
            cum_pos, cum_total, out=np.zeros(len(starts)), where=cum_total > 0,
        )
        auprc = np.dot(positive_counts, precision) / n_pos
        return mcc, auroc, auprc

    original = np.ones(len(y), dtype=int)
    observed = np.array([evaluate(original, ranking, (len(pos), len(neg))) for ranking in rankings])
    samples = np.empty((n_resamples, 2, len(metrics)))
    for i in range(n_resamples):
        draw = np.concatenate((rng.choice(pos, count_pos), rng.choice(neg, count_neg)))
        weights = np.bincount(draw, minlength=len(y))
        samples[i] = [evaluate(weights, ranking, sample_counts) for ranking in rankings]
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        metric: dict(
            _bootstrap_contrast(*observed[:, i], samples[:, 0, i] - samples[:, 1, i]),
            ci_a_low=float(intervals[0, 0, i]), ci_a_high=float(intervals[1, 0, i]),
            ci_b_low=float(intervals[0, 1, i]), ci_b_high=float(intervals[1, 1, i]),
        )
        for i, metric in enumerate(metrics)
    }


def paired_delong(y, score_a, score_b):
    """Two-sided paired DeLong test and normal 95% CI for delta AUROC."""
    y, a, b = _inputs(y, score_a, score_b)
    if a.ndim != 1 or min(y.sum(), (~y).sum()) < 2:
        raise ValueError("DeLong requires single score vectors and at least two per class.")
    effects = []
    estimates = []
    for score in (a, b):
        pos, neg = np.sort(score[y]), np.sort(score[~y])

        def mid_count(reference, values):
            return (np.searchsorted(reference, values, side="left")
                    + np.searchsorted(reference, values, side="right")) / 2

        by_positive = mid_count(neg, score[y]) / len(neg)
        by_negative = 1 - mid_count(pos, score[~y]) / len(pos)
        estimates.append(by_positive.mean())
        effects.append((by_positive, by_negative))
    delta = estimates[0] - estimates[1]
    variance = sum(np.var(first - second, ddof=1) / len(first)
                   for first, second in zip(*effects))
    if variance == 0:
        p = 1.0 if delta == 0 else np.nan
    else:
        p = 2 * stats.norm.sf(abs(delta) / np.sqrt(variance))
    margin = stats.norm.ppf(0.975) * np.sqrt(variance)
    return _contrast(*estimates, max(-1, delta - margin), min(1, delta + margin), p)


def paired_seed_tests(a, b):
    """Paired t CI/test and exact two-sided sign-flip p on a fixed test set."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not 2 <= len(a) <= 16:
        raise ValueError("Supply two aligned vectors of 2 to 16 seed metrics.")
    if not np.isfinite(a - b).all():
        raise ValueError("Seed metrics must be finite.")
    diff = a - b
    delta = diff.mean()
    error = stats.sem(diff)
    margin = stats.t.ppf(0.975, len(diff) - 1) * error
    p = 2 * stats.t.sf(abs(delta) / error, len(diff) - 1) if error else (
        1.0 if delta == 0 else np.nan
    )
    signs = np.array(list(product((-1, 1), repeat=len(diff))))
    permutation = np.abs(signs @ diff / len(diff))
    result = _contrast(a.mean(), b.mean(), delta - margin, delta + margin, p)
    result["p_sign_flip"] = float(np.mean(permutation >= abs(delta) - 1e-14))
    return result


def exact_mcnemar(y, pred_a, pred_b):
    """Test paired accuracy using the two discordant counts."""
    y, a, b = _inputs(y, pred_a, pred_b, binary=True)
    if a.ndim != 1:
        raise ValueError("McNemar requires one prediction vector per tool.")
    a_correct, b_correct = a == y, b == y
    a_only = int(np.count_nonzero(a_correct & ~b_correct))
    b_only = int(np.count_nonzero(b_correct & ~a_correct))
    p = stats.binomtest(a_only, a_only + b_only).pvalue if a_only + b_only else 1.0
    return dict(a_only_correct=a_only, b_only_correct=b_only,
                delta_accuracy=float(a_correct.mean() - b_correct.mean()), p_value=float(p))


def paired_score_permutation(y, score_a, score_b, *, metric="AUROC", n_resamples=2_000,
                             seed=20261207):
    """Swap paired scores within variants under the exchangeability null."""
    y, a, b = _inputs(y, score_a, score_b)
    if a.ndim != 1 or n_resamples < 1:
        raise ValueError("Supply single score vectors and a positive resample count.")
    evaluate = {"AUROC": roc_auc_score, "AP": average_precision_score}[metric]
    observed = evaluate(y, a) - evaluate(y, b)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_resamples):
        swap = rng.integers(0, 2, size=len(y), dtype=bool)
        delta = evaluate(y, np.where(swap, b, a)) - evaluate(y, np.where(swap, a, b))
        extreme += abs(delta) >= abs(observed) - 1e-14
    return dict(delta=float(observed), p_value=float((extreme + 1) / (n_resamples + 1)))


def holm_adjust(p_values):
    """Holm-adjust valid p-values, preserving positions and NaNs."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.isinf(p).any() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected a vector of p-values in [0, 1] or NaN.")
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    adjusted = np.full(p.shape, np.nan)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1))
    )
    return adjusted


def paired_cluster_bootstrap(y, a, b, groups, *, metric, n_resamples=2_000, seed=20261207):
    """Resample whole genes or proteins and recompute a paired contrast.

    This estimates variant-weighted performance under cluster sampling.
    Replicates with one outcome class are discarded and counted in the result.
    """
    y, a, b = _inputs(y, a, b, binary=metric in {"MCC", "F1"})
    groups = np.asarray(groups)
    if a.ndim != 1 or groups.shape != y.shape or pd.isna(groups).any() or n_resamples < 2:
        raise ValueError("Supply one score vector per tool, complete groups and at least two draws.")
    codes, keys = pd.factorize(groups)
    if len(keys) < 2:
        raise ValueError("At least two groups are required.")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n_resamples)
    counts = np.vstack((np.ones(len(keys)), counts))
    pos = counts @ np.bincount(codes[y], minlength=len(keys))
    neg = counts @ np.bincount(codes[~y], minlength=len(keys))
    valid = (pos > 0) & (neg > 0)
    counts, pos, neg = counts[valid], pos[valid], neg[valid]
    if len(counts) < 3:
        raise ValueError("Fewer than two cluster draws contained both classes.")
    if metric in {"MCC", "F1"}:
        estimates = []
        for prediction in (a, b):
            positive = np.bincount(codes[y], weights=prediction[y], minlength=len(keys))
            negative = np.bincount(codes[~y], weights=prediction[~y], minlength=len(keys))
            estimates.append(_binary_metric(counts @ positive, counts @ negative, pos, neg, metric))
        first, second = estimates
    else:
        evaluate = {"AUROC": roc_auc_score, "AP": average_precision_score}[metric]
        first, second = np.array([
            [evaluate(y, a, sample_weight=weights[codes]),
             evaluate(y, b, sample_weight=weights[codes])]
            for weights in counts
        ]).T
    result = _bootstrap_contrast(first[0], second[0], first[1:] - second[1:])
    return dict(result, n_clusters=len(keys), n_resamples_valid=len(counts) - 1)
