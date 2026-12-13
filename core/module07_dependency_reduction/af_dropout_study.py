"""Notebook 23 workflow for training, selecting and evaluating AF dropout."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from tqdm.auto import tqdm

from core.module05v2_fusion_classifier.dataset import BIO_CORE_COLUMNS, SPLICEAI_COLUMNS
from core.module05v2_fusion_classifier.pipeline import (
    FusionBatchPipeline,
    _resolve_bio_path,
    _resolve_geom_path,
)
from core.module06_architecture_experiments.architecture_experiment_runner import (
    _architecture_loader,
    _attach_token_cache,
    _forward,
    run_architecture_experiment,
)
from core.module06_architecture_experiments.cross_attention_3modal_experiment import (
    CrossAttentionThreeModalities,
)
from core.module06_architecture_experiments.fm_ablation_preparation import (
    SPLIT_FILES,
    build_model_configs,
)
from core.module07_dependency_reduction.af_dropout import AF_FEATURES, AFDropoutCrossAttention

BIO_COLUMNS = (*BIO_CORE_COLUMNS, *SPLICEAI_COLUMNS)
GEOM_COLUMNS = [
    f"{modality}_{feature}"
    for modality in ("dna", "prot")
    for feature in ("LVD_L2", "LVD_Cosine", "LID", "LVD_Relative")
]
TEST_SPLITS = {"test": "Held-out", "clinvarhq": "ClinVar HQ", "proteingym": "ProteinGym"}
EMBEDDING_REPRESENTATION = "ref_alt_concat"
AF_STRATA = ("unobserved_or_missing", "very_rare", "other")
BASELINE = "Full TriMVPP"
DROP_AF = "Drop_AF"


def _file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_step2_config(runs_dir, seeds):
    """Recover the architecture and shared hyperparameters from the reference run."""
    configs = {}
    for seed in seeds:
        run = f"step2_nt_v1_dna1001_esm1b_prot501_seed{seed}"
        path = Path(runs_dir) / run / "_resume_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))["config"]
        config = dict(manifest[f"{run}_config"])
        matches = (
            manifest["dna_model"]["name"] == "nt_v1_500m_dna_1001"
            and manifest["protein_model"]["name"] == "esm1b_650m_prot_501"
            and config["seed"] == seed
            and config["k_radius"] == 16
        )
        if not matches:
            raise ValueError(f"Unexpected reference run configuration: {path}")
        configs[seed] = config
    return configs


def prepare_study(base_dir, output_dir, batch_size, device, splits=tuple(TEST_SPLITS)):
    """Resolve and validate inputs for the requested splits without rebuilding caches."""
    base_dir = Path(base_dir).resolve()
    output_dir = Path(output_dir).resolve()
    geometry_root = base_dir / "geometry_v2_k64_step2_matched" / "train3"
    token_root = base_dir / "fm_embeddings" / "token_level_cache" / "module06"
    models = {model["name"]: model for model in build_model_configs()}
    dna = models["nt_v1_500m_dna_1001"]
    protein = models["esm1b_650m_prot_501"]
    index = {"models": {model["name"]: {} for model in (dna, protein)}}
    inputs = {}
    for split in ("train3", "val", *splits):
        raw_path = base_dir / SPLIT_FILES[split]
        raw = _file_signature(raw_path)
        tables = {
            "raw": raw,
            "bio": _file_signature(_resolve_bio_path(str(base_dir / "processed_parquet"), split)),
        }
        for model in (dna, protein):
            name = model["name"]
            geom = _resolve_geom_path(str(geometry_root), split, name, "center")
            tables[f"{name}_geometry"] = _file_signature(geom)
            folder = token_root / name / split
            manifest_path = folder / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest["status"] != "complete"
                or manifest["model_id"] != model["model_id"]
                or manifest["sequence_length"] != model["sequence_length"]
                or Path(manifest["input_path"]).resolve() != raw_path.resolve()
                or manifest["input_size_bytes"] != raw["size"]
            ):
                raise ValueError(f"Token cache does not match the requested inputs: {manifest_path}")
            # Copied parquets may have a different mtime. The shared window loader
            # also verifies each selected Variant_ID against the cached shard.
            tables[f"{name}_tokens"] = _file_signature(manifest_path)
            index["models"][name][split] = {
                "status": "complete", "path": str(folder), "manifest": str(manifest_path),
            }
        inputs[split] = tables

    target = {
        "name": "B_with_geometry",
        "ablation": "bio_core_dna_prot_spliceai_geom",
        "active_modalities": ["dna", "prot", "bio_core", "spliceai", "geom"],
        "bio_feature_names": list(BIO_COLUMNS),
        "geom_feature_names": GEOM_COLUMNS,
    }
    scaler = base_dir / "normalization_artifacts" / "bio_freq_scaler.pkl"
    pipeline = FusionBatchPipeline(
        base_dir=str(base_dir),
        config={"batch_size": int(batch_size), "num_workers": 0, "seed": 42},
        datasets=[],
        models_space=[dna, protein],
        pooling_strategies=["center"],
        experiments=[],
        explainability={"enable_shap": False, "enable_lime": False},
        geometry_dir=str(geometry_root),
        geom_feature_names=GEOM_COLUMNS,
        batch_run_dir=str(output_dir),
    )
    return {
        "pipeline": pipeline,
        "TARGET_CONFIGS": [target],
        "datasets": [],
        "DNA_MODEL": dna,
        "PROTEIN_MODEL": protein,
        "DEVICE": torch.device(device),
        "token_embedding_cache_index": index,
        "token_only": True,
        "token_window_radius": 16,
        "write_window_cache": False,
        "prepared_window_datasets": {},
        "stage_root": output_dir / "runs",
        "input_data_signature": {
            **{split: inputs[split] for split in ("train3", "val")},
            "device_type": torch.device(device).type,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "split_inputs": inputs,
        "frequency_scaler": _file_signature(scaler)["path"],
    }


def _build_model(dimensions, config, bio_columns):
    if config["af_dropout_probability"] > 0:
        return AFDropoutCrossAttention(dimensions, config, bio_columns)
    return CrossAttentionThreeModalities(
        dimensions["token_dna"], dimensions["token_protein"],
        dimensions["bio"], dimensions["geometry"], config,
    )


def train_candidates(context, seed_configs, probabilities):
    """Train matched controls and dropout models; the shared runner resumes by epoch."""
    probabilities = tuple(float(p) for p in probabilities)
    if not probabilities or len(set(probabilities)) != len(probabilities) or any(
        not 0 < p < 1 for p in probabilities
    ):
        raise ValueError("Provide distinct AF dropout probabilities between 0 and 1.")
    conditions = [
        (BASELINE, "full", 0.0, BIO_COLUMNS),
        (DROP_AF, "drop_af", 0.0, tuple(name for name in BIO_COLUMNS if name not in AF_FEATURES)),
        *[(f"AF-dropout {p}", f"af_dropout_{p}", p, BIO_COLUMNS) for p in probabilities],
    ]
    records = []
    for condition, key, probability, bio_columns in conditions:
        target = {**context["TARGET_CONFIGS"][0], "bio_feature_names": list(bio_columns)}
        run_context = {**context, "TARGET_CONFIGS": [target]}
        for seed, reference_config in seed_configs.items():
            config = {**reference_config, "af_dropout_probability": probability}
            result = run_architecture_experiment(
                context=run_context,
                experiment_config=config,
                model_builder=lambda dims, cfg: _build_model(dims, cfg, bio_columns),
                architecture="CrossAttention_ThreeModalities",
                variant=key,
                experiment_key=f"{key}_seed{seed}",
                source="module07_af_dropout",
                manifest_architecture="trimvpp_grouped_af_dropout_v1",
                embedding_representation=EMBEDDING_REPRESENTATION,
                evaluate_test=False,
            )
            checkpoint = Path(result["output_dir"]) / "checkpoints" / target["name"] / "best_model.pth"
            validation = result["validation_metrics"].iloc[0]
            records.append({
                "condition": condition, "seed": seed, "config": config,
                "bio_columns": bio_columns, "checkpoint": checkpoint,
                "threshold": float(validation["Decision_Threshold"]),
                "best_epoch": int(validation["Best_Epoch"]),
                "clean_val_mcc": float(validation["Val_MCC"]),
            })
    return records


def _split_loader(context, split, with_tokens=True):
    loader = _architecture_loader(
        context["pipeline"], context, context["TARGET_CONFIGS"][0],
        split, "center", context["DNA_MODEL"], context["PROTEIN_MODEL"], False,
        "train3", 42, EMBEDDING_REPRESENTATION,
    )
    if with_tokens:
        loader = _attach_token_cache(loader, context, split, window_radius=context["token_window_radius"])
    return loader


def af_intervention_values(context):
    """Match Notebook 19's raw-zero and train-median replacements."""
    train = _split_loader(context, "train3", with_tokens=False).dataset
    af_indices = [train.bio_cols.index(name) for name in AF_FEATURES]
    scaler = joblib.load(context["frequency_scaler"])
    zero_log_af = pd.DataFrame([np.log10([1e-8, 1e-8])], columns=AF_FEATURES)
    zero = scaler.transform(zero_log_af)[0]
    median = np.median(train.bio_tensor[:, af_indices].numpy(), axis=0)
    return {"af_zero": zero, "af_median": median}


def _raw_af_by_id(context, split):
    path = context["split_inputs"][split]["raw"]["path"]
    raw = pd.read_parquet(path, columns=["Variant_ID", "gnomADe_AF"])
    raw["Variant_ID"] = raw["Variant_ID"].astype(str)
    return pd.to_numeric(raw.set_index("Variant_ID", verify_integrity=True)["gnomADe_AF"], errors="coerce")


@torch.inference_mode()
def _score_model(context, run, loader, split, interventions, raw_af, rare_af_cutoff):
    device = context["DEVICE"]
    kept = [BIO_COLUMNS.index(name) for name in run["bio_columns"]]
    af_indices = [BIO_COLUMNS.index(name) for name in AF_FEATURES]
    dimensions = {
        "token_dna": loader.dataset.token_hidden_sizes["dna"],
        "token_protein": loader.dataset.token_hidden_sizes["protein"],
        "bio": len(kept),
        "geometry": loader.dataset.geom_tensor.shape[1],
    }
    model = _build_model(dimensions, run["config"], run["bio_columns"]).to(device)
    model.load_state_dict(torch.load(run["checkpoint"], map_location=device, weights_only=True))
    model.eval()
    replacements = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in interventions.items()
    }
    frames = []
    for batch in tqdm(loader, desc=f"{split} | {run['condition']} | seed {run['seed']}", leave=False):
        device_batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        bio = device_batch["bio_features"]
        device_batch["bio_features"] = bio[:, kept]
        original = _forward(model, device_batch, device)
        scenarios = {"original": original}
        for scenario, replacement in replacements.items():
            if run["condition"] == DROP_AF:
                scenarios[scenario] = original
            else:
                perturbed = bio.clone()
                perturbed[:, af_indices] = replacement
                device_batch["bio_features"] = perturbed
                scenarios[scenario] = _forward(model, device_batch, device)
        frames.append(pd.DataFrame({
            "Variant_ID": batch["variant_id"],
            "Label": batch["label"].reshape(-1).numpy().astype(int),
            **{name: logits.reshape(-1).cpu().numpy() for name, logits in scenarios.items()},
            **{f"{name}_probability": torch.sigmoid(logits).reshape(-1).cpu().numpy()
               for name, logits in scenarios.items()},
        }))
    predictions = pd.concat(frames, ignore_index=True)
    if not predictions["Variant_ID"].isin(raw_af.index).all():
        raise ValueError(f"{split} contains evaluated variants absent from the raw AF input.")
    frequency = predictions["Variant_ID"].map(raw_af)
    predictions["gnomADe_AF"] = frequency
    predictions["gnomAD_stratum"] = np.select(
        [frequency.isna() | frequency.eq(0), frequency.gt(0) & frequency.le(rare_af_cutoff)],
        AF_STRATA[:2], default=AF_STRATA[2],
    )
    predictions["Condition"] = run["condition"]
    predictions["Seed"] = run["seed"]
    predictions["Split"] = split
    predictions["Decision_Threshold"] = run["threshold"]
    return predictions


def _score_rows(predictions, scenarios):
    first = predictions.iloc[0]
    threshold = first["Decision_Threshold"]
    labels = predictions["Label"].to_numpy()
    original = predictions["original"].to_numpy()
    original_calls = predictions["original_probability"].to_numpy(dtype=float) >= threshold
    rows = []
    for scenario in scenarios:
        probabilities = predictions[f"{scenario}_probability"].to_numpy(dtype=float)
        calls = probabilities >= threshold
        row = {
            "Split": first["Split"], "Condition": first["Condition"], "Seed": first["Seed"],
            "Scenario": scenario, "N": len(labels), "Decision_Threshold": threshold,
            "Mean_Absolute_Logit_Change": np.mean(np.abs(predictions[scenario] - original)),
            "Prediction_Flip_Rate": np.mean(calls != original_calls),
            "MCC": matthews_corrcoef(labels, calls),
            "AUROC": roc_auc_score(labels, probabilities),
            "AUPRC": average_precision_score(labels, probabilities),
        }
        for stratum in AF_STRATA:
            benign = (labels == 0) & predictions["gnomAD_stratum"].eq(stratum).to_numpy()
            row[f"N_Benign_{stratum}"] = int(benign.sum())
            row[f"Benign_FPR_{stratum}"] = calls[benign].mean() if benign.any() else np.nan
        rows.append(row)
    return rows


def evaluate_candidates(context, runs, splits, interventions, rare_af_cutoff):
    """Compare interventions on identical rows at each seed's clean validation threshold."""
    metrics, predictions = [], []
    for split in splits:
        raw_af = _raw_af_by_id(context, split)
        loader = _split_loader(context, split)
        for run in runs:
            frame = _score_model(context, run, loader, split, interventions, raw_af, rare_af_cutoff)
            predictions.append(frame)
            metrics.extend(_score_rows(frame, ["original", *interventions]))
        del loader
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def select_probability(validation_metrics, max_mcc_loss):
    """Pick the least AF-sensitive dropout candidate within a clean-MCC loss budget."""
    clean = validation_metrics.query("Scenario == 'original'").groupby("Condition")["MCC"].mean()
    sensitivity = (
        validation_metrics.query("Scenario == 'af_zero'")
        .groupby("Condition")["Mean_Absolute_Logit_Change"].mean()
    )
    summary = pd.concat([clean.rename("Clean_MCC"), sensitivity.rename("AF_Zero_Logit_Change")], axis=1)
    summary["MCC_Delta_vs_Full"] = summary["Clean_MCC"] - clean.loc[BASELINE]
    summary["Eligible"] = (
        summary.index.str.startswith("AF-dropout ")
        & (summary["MCC_Delta_vs_Full"] >= -float(max_mcc_loss))
        & (summary["AF_Zero_Logit_Change"] < sensitivity.loc[BASELINE])
    )
    summary = summary.sort_values(["AF_Zero_Logit_Change", "Clean_MCC"], ascending=[True, False])
    passing = summary.index[summary["Eligible"]]
    return (passing[0] if len(passing) else None), summary.reset_index(names="Condition")
