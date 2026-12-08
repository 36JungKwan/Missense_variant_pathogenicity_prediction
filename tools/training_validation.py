"""Replay the training-cohort checkpoints on the original validation split."""

import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef

from core.module05v2_fusion_classifier.pipeline import FusionBatchPipeline
from core.module06_architecture_experiments.architecture_experiment_runner import (
    _architecture_loader,
    _attach_token_cache,
    _collect,
)
from core.module06_architecture_experiments.cross_attention_3modal_experiment import (
    _builder as build_model,
)
from core.module06_architecture_experiments.fm_ablation_preparation import build_model_configs


def validation_predictions(*, data_dir, experiments, ablation, seeds, cohorts):
    """Return per-variant probabilities for every requested cohort and seed."""
    saved = pd.read_csv(ablation / "seed_level_validation_metrics.csv")
    saved = saved.loc[saved.Training_Cohort.isin(cohorts) & saved.Seed.isin(seeds)]
    if (saved.duplicated(["Training_Cohort", "Seed"]).any()
            or len(saved) != len(cohorts) * len(seeds)):
        raise ValueError("Expected one original validation record for every cohort and seed.")
    dna, protein = [
        next(model for model in build_model_configs(1001, 501) if model["name"] == name)
        for name in ("nt_v1_500m_dna_1001", "esm1b_650m_prot_501")
    ]
    geom_features = [
        f"{modality}_{feature}"
        for modality in ("dna", "prot")
        for feature in ("LVD_L2", "LVD_Cosine", "LID", "LVD_Relative")
    ]
    target = dict(active_modalities=["dna", "prot", "bio_core", "spliceai", "geom"],
                  geom_feature_names=geom_features)
    pipeline = FusionBatchPipeline(
        base_dir=str(data_dir), config={"batch_size": 64, "num_workers": 0},
        datasets=[], models_space=[dna, protein], pooling_strategies=["center"],
        experiments=[], batch_run_dir=str(ablation),
        geometry_dir=str(data_dir / "geometry_v2_k64_step2_matched" / "{context}"),
        geom_feature_names=geom_features,
    )
    cache_index = json.loads((ablation / "fm_ablation_token_cache_index.json").read_text("utf-8"))
    for model in (dna, protein):
        folder = data_dir / "fm_embeddings" / "token_level_cache" / "module06" / model["name"] / "val"
        cache_index["models"][model["name"]]["val"].update(
            path=str(folder), manifest=str(folder / "manifest.json"),
        )
    context = dict(token_embedding_cache_index=cache_index, DNA_MODEL=dna,
                   PROTEIN_MODEL=protein, token_only=True, token_batch_size=64)
    loader = None
    frames = []
    for cohort in cohorts:
        split = str(saved.loc[saved.Training_Cohort.eq(cohort), "Training_Split"].unique().item())
        base = _architecture_loader(
            pipeline, context, target, "val", "center", dna, protein,
            False, split, seeds[0], "ref_alt_concat",
        )
        ids = base.dataset.df.Variant_ID.astype(str).to_numpy()
        if loader is None:
            loader = _attach_token_cache(base, context, "val", window_radius=16)
            cached_ids = ids
        else:
            # The DNA/protein cache is shared across cohorts, while geometry
            # features are recomputed against each cohort's training set.
            if not np.array_equal(ids, cached_ids):
                raise ValueError(f"Validation token order differs for {cohort}.")
            loader.dataset.base_dataset = base.dataset
            loader.dataset.df = base.dataset.df
        dataset = loader.dataset
        dimensions = dict(token_dna=dataset.token_hidden_sizes["dna"],
                          token_protein=dataset.token_hidden_sizes["protein"],
                          bio=dataset.bio_tensor.shape[1], geometry=dataset.geom_tensor.shape[1])
        for row in saved.loc[saved.Training_Cohort.eq(cohort)].itertuples(index=False):
            source = PureWindowsPath(row.Checkpoint_Source)
            if "experiments" in source.parts:
                checkpoint = Path(experiments).joinpath(*source.parts[source.parts.index("experiments") + 1:])
            else:
                checkpoint = ablation / f"{cohort}_seed_{row.Seed}" / "checkpoints/B_with_geometry/best_model.pth"
            config = json.loads(row.Hyperparameters)
            if config["k_radius"] != 16:
                raise ValueError(f"Unexpected token-window radius for {cohort}, seed {row.Seed}.")
            model = build_model(dimensions, config).to(pipeline.device)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            print(f"Replay validation: {cohort}, seed {row.Seed}", flush=True)
            _, labels, probabilities = _collect(model, loader, pipeline.device)
            mcc = matthews_corrcoef(labels, probabilities.astype(float) >= row.Decision_Threshold)
            if not np.isclose(mcc, row.Val_MCC, atol=0.000051, rtol=0):
                raise ValueError(
                    f"{cohort}, seed {row.Seed}: replay MCC {mcc:.6f}, saved {row.Val_MCC:.6f}."
                )
            frames.append(pd.DataFrame(dict(
                Variant_ID=ids, Label=labels, Probability_Pathogenic=probabilities.astype(float),
                Seed=row.Seed, Training_Cohort=cohort,
            )))
    return pd.concat(frames, ignore_index=True)
