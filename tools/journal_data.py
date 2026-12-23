"""Shared loaders for the December 2026 journal analyses (controllers 26-33).

Every analysis in this round reuses three local sources:

* per-seed variant-level predictions of the reference TriMVPP configuration
  (CrossAttention_ThreeModalities / MLP / ``B_with_geometry``) and of the 44
  ablation configurations trained in the same round;
* the per-seed validation predictions of the reference configuration, used for
  every threshold and every calibration step so that no test set is touched;
* the post-VEP annotation Parquet files of the four evaluation cohorts.

The module exposes those three sources, the ensemble rule used in notebook 21
(mean probability over the five planned seeds) and a small metric helper, so
that the controllers only contain analysis logic.

Paths default to this repository and to ``<repo>/../data``; override with
``TRIMVPP_REPO_DIR`` and ``TRIMVPP_ANNOTATION_DIR``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (5, 6, 7, 37, 42)
DATASETS = ("Test", "ClinVarHQ", "ProteinGym", "UniProt")
DATASET_SIZES = {"Test": 6095, "ClinVarHQ": 703, "ProteinGym": 1472, "UniProt": 1333}

#: Validation threshold of the five-seed ensemble, selected in notebook 21 on the
#: validation ensemble only (``docs/training_dataset_ensemble_thresholds.csv``).
ENSEMBLE_THRESHOLD = 0.687626

REPO = Path(os.getenv("TRIMVPP_REPO_DIR", Path(__file__).resolve().parents[1]))
EXPERIMENTS = REPO / "experiments"
ANNOTATION_DIR = Path(os.getenv("TRIMVPP_ANNOTATION_DIR", REPO.parent / "data"))
OUTPUT_ROOT = Path(os.getenv("TRIMVPP_JOURNAL_DIR", EXPERIMENTS / "journal_dec2026"))

_FUSION = (
    EXPERIMENTS / "fusion_classifier_benchmark_20261120_192605"
    / "module06_architecture_experiments" / "fusion_classifier_benchmark"
)
_ABLATION = (
    EXPERIMENTS / "cross_attention_ablation_20261121_155305"
    / "module06_architecture_experiments"
)
_TRAINING_ABLATION = (
    EXPERIMENTS / "training_dataset_ablation_20261125_005218"
    / "module06_architecture_experiments" / "training_dataset_ablation"
)
_AF_INTERVENTION = EXPERIMENTS / "cross_attention_explainability_v2" / "af_intervention.csv"

_ANNOTATION_FILES = {
    "Test": ANNOTATION_DIR / "clinvar_dbsnp_train_val_test" / "test" / "test_after_vep_final.parquet",
    "ClinVarHQ": ANNOTATION_DIR / "benchmark_test" / "after_vep" / "clinvarhq_after_vep_final.parquet",
    "ProteinGym": ANNOTATION_DIR / "benchmark_test" / "after_vep" / "proteingym_after_vep_final.parquet",
    "UniProt": ANNOTATION_DIR / "benchmark_test" / "after_vep" / "uniprot_after_vep_final.parquet",
}

#: Ablation conditions used by more than one controller.
NO_DNA = "modality_ablation_Protein_Bio_SpliceAI_Geometry"
NO_PROTEIN = "modality_ablation_DNA_Bio_SpliceAI_Geometry"
DROP_AF = "feature_group_ablation_Drop_AF"


def _strip_prefix(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["Dataset"] = frame["Dataset"].str.replace(r"^Train[123]Val_", "", regex=True)
    return frame


@lru_cache(maxsize=None)
def full_predictions() -> pd.DataFrame:
    """Per-seed predictions of the reference TriMVPP configuration on four cohorts."""
    frame = pd.read_csv(
        _FUSION / "seed_level_test_predictions.csv",
        usecols=["Target_Config", "Dataset", "Variant_ID", "Label",
                 "Probability_Pathogenic", "Prediction", "Fusion", "Classifier", "Seed"],
        dtype={"Variant_ID": str},
    ).query(
        "Fusion == 'CrossAttention_ThreeModalities' and Classifier == 'MLP' "
        "and Target_Config == 'B_with_geometry'"
    )
    frame = _strip_prefix(frame)[["Dataset", "Variant_ID", "Label", "Seed",
                                  "Probability_Pathogenic", "Prediction"]]
    _check_coverage(frame, "Full TriMVPP")
    return frame.reset_index(drop=True)


@lru_cache(maxsize=None)
def ablation_predictions(condition: str) -> pd.DataFrame:
    """Per-seed predictions of one ablation condition, e.g. ``NO_DNA``."""
    frames = []
    for seed in SEEDS:
        run = f"cross_attention_ablation_{condition}_seed_{seed}"
        path = _ABLATION / run / f"{run}_test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path, dtype={"Variant_ID": str}).assign(Seed=seed))
    frame = _strip_prefix(pd.concat(frames, ignore_index=True))
    frame = frame.rename(columns={"Prediction": "Prediction"})[
        ["Dataset", "Variant_ID", "Label", "Seed", "Probability_Pathogenic", "Prediction"]
    ]
    _check_coverage(frame, condition)
    return frame


@lru_cache(maxsize=None)
def validation_predictions(cohort: str = "train3_reference") -> pd.DataFrame:
    """Per-seed validation predictions (13,701 variants) of a training cohort."""
    frame = pd.read_csv(
        _TRAINING_ABLATION / "ensemble_validation_seed_predictions.csv.gz",
        dtype={"Variant_ID": str},
    )
    frame = frame.loc[frame["Training_Cohort"].eq(cohort)].drop(columns="Training_Cohort")
    if set(frame["Seed"]) != set(SEEDS) or len(frame) != 13_701 * len(SEEDS):
        raise ValueError(f"Unexpected validation coverage for {cohort}: {frame.shape}")
    return frame.reset_index(drop=True)


@lru_cache(maxsize=None)
def af_scenarios() -> pd.DataFrame:
    """Saved AF-intervention predictions (original / af_zero / af_median)."""
    frame = pd.read_csv(
        _AF_INTERVENTION,
        usecols=["Seed", "Dataset", "Variant_ID", "True_Label", "Scenario",
                 "Logit", "Probability_Pathogenic", "Predicted_Label", "Decision_Threshold"],
        dtype={"Variant_ID": str},
    ).rename(columns={"True_Label": "Label", "Predicted_Label": "Prediction"})
    return _strip_prefix(frame)


def _check_coverage(frame: pd.DataFrame, name: str) -> None:
    sizes = frame.groupby(["Dataset", "Seed"]).size().unstack()
    for dataset, expected in DATASET_SIZES.items():
        if dataset not in sizes.index:
            raise ValueError(f"{name}: cohort {dataset} missing")
        if not (sizes.loc[dataset] == expected).all():
            raise ValueError(f"{name}: unexpected cohort size for {dataset}")
    if frame.duplicated(["Dataset", "Variant_ID", "Seed"]).any():
        raise ValueError(f"{name}: duplicate variant/seed rows")


def ensemble(frame: pd.DataFrame, score: str = "Probability_Pathogenic") -> pd.DataFrame:
    """Mean probability over the five planned seeds, per cohort and variant."""
    if set(frame["Seed"]) != set(SEEDS):
        raise ValueError("Expected exactly the five planned seeds.")
    labels = frame.groupby(["Dataset", "Variant_ID"])["Label"].nunique()
    if (labels > 1).any():
        raise ValueError("A variant carries different labels across seeds.")
    out = (frame.groupby(["Dataset", "Variant_ID"], as_index=False)
           .agg(Label=("Label", "first"), score=(score, "mean"), n_seeds=(score, "size")))
    if not out["n_seeds"].eq(len(SEEDS)).all():
        raise ValueError("Every variant must have five seed predictions.")
    return out.drop(columns="n_seeds")


@lru_cache(maxsize=None)
def annotations(dataset: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Post-VEP annotation table of one cohort (all columns by default)."""
    import pyarrow.parquet as pq

    path = _ANNOTATION_FILES[dataset]
    available = set(pq.ParquetFile(path).schema_arrow.names)
    use = sorted(set(columns) & available) if columns else None
    if columns:
        missing = sorted(set(columns) - available)
        if missing:
            raise KeyError(f"{dataset}: missing annotation columns {missing}")
    frame = pd.read_parquet(path, columns=use)
    frame["Variant_ID"] = frame["Variant_ID"].astype(str)
    if frame["Variant_ID"].duplicated().any():
        raise ValueError(f"{dataset}: duplicate Variant_ID in annotations")
    if len(frame) != DATASET_SIZES[dataset]:
        raise ValueError(f"{dataset}: expected {DATASET_SIZES[dataset]} rows, found {len(frame)}")
    return frame


def mcc(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum())
    tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return float("nan")
    return (tp * tn - fp * fn) / denominator


def classification_metrics(y, score, threshold) -> dict:
    """MCC, sensitivity, specificity, AUROC and AUPRC for one score column."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    positives = int(y.sum())
    negatives = int((1 - y).sum())
    out = {
        "n": int(len(y)), "n_positive": positives, "n_negative": negatives,
        "MCC": mcc(y, pred),
        "Sensitivity": float(((y == 1) & (pred == 1)).sum() / positives) if positives else float("nan"),
        "Specificity": float(((y == 0) & (pred == 0)).sum() / negatives) if negatives else float("nan"),
    }
    if positives and negatives:
        out["AUROC"] = float(roc_auc_score(y, score))
        out["AUPRC"] = float(average_precision_score(y, score))
    else:
        out["AUROC"] = float("nan")
        out["AUPRC"] = float("nan")
    return out


def output_dir(task: str) -> Path:
    path = OUTPUT_ROOT / task
    path.mkdir(parents=True, exist_ok=True)
    return path


def variant_parts(variant_id: pd.Series) -> pd.DataFrame:
    """Split ``chrom_pos_ref_alt`` identifiers into their four fields."""
    parts = variant_id.str.split("_", expand=True)
    if parts.shape[1] != 4:
        raise ValueError("Variant_ID must have four underscore-separated fields.")
    parts.columns = ["chrom", "pos", "ref", "alt"]
    parts["pos"] = parts["pos"].astype(int)
    return parts
