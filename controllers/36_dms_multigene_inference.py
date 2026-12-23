"""A1 - score the five-gene ProteinGym DMS cohort. RUN THIS ON THE TRAINING MACHINE.

``core/module01_data_processing_vep/03_dms_proteingym_genomic_mapping.ipynb`` mapped
nine ProteinGym DMS assays over five genes on the test chromosomes (PTEN, CYP2C9,
SHOC2, CASP7 on chr10; SRC on chr20) to GRCh38 and carried them through VEP and the
sequence-window steps, leaving 6,166 variants with the full feature set. Notebook 25
already scores that file, but it filters ``SYMBOL == "PTEN"`` and keeps 962 of them.

This script runs the same inference over every gene in the file, so the paper gains an
evaluation cohort whose labels are experimental measurements rather than ClinVar
assertions. It reuses notebook 25's pipeline verbatim - the same normalisation
artifacts, the same Train3 FAISS indexes and scalers, the same ``k_radius`` 16 token
windows, the same checkpoint-manifest checks - and changes only the cohort and the set
of conditions. No model is trained and nothing in ``experiments/`` is overwritten.

Usage on the training machine, from the repository root::

    python controllers/36_dms_multigene_inference.py --dry-run   # check inputs first
    python controllers/36_dms_multigene_inference.py

Environment variables (all optional, defaults match notebook 25):

``TRIMVPP_DATA_DIR``            variant data root, default ``F:/variant_data``
``TRIMVPP_AF_RUNS_DIR``         notebook 23 run folders holding the checkpoints
``TRIMVPP_DMS_OUTPUT_DIR``      where to write, default ``experiments/dms_multigene``
``TRIMVPP_DMS_CONDITIONS``      comma-separated, default ``full,drop_af,af_dropout_0.8,af_dropout_0.9``
``TRIMVPP_DMS_GENOMIC_DIR``     per-assay Parquet files from notebook 03, to attach DMS scores
``TRIMVPP_DMS_BATCH_SIZE``      inference batch size, default 64

What to copy back for the analysis machine: ``dms_predictions.parquet`` and, if the
assay directory was available, ``dms_assay_scores.parquet``. Both are a few MB.
Everything under ``features/`` is a cache and does not need to be copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CWD = Path.cwd().resolve()
REPO = next(p for p in (Path(__file__).resolve(), *Path(__file__).resolve().parents)
            if (p / "core").is_dir() and (p / "controllers").is_dir())
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA_DIR = Path(os.environ.get("TRIMVPP_DATA_DIR", "F:/variant_data")).resolve()
RUNS_DIR = Path(os.environ.get(
    "TRIMVPP_AF_RUNS_DIR",
    str(REPO / "experiments" / "module07_af_dropout" / "notebook23" / "runs"))).resolve()
OUTPUT_DIR = Path(os.environ.get(
    "TRIMVPP_DMS_OUTPUT_DIR", str(REPO / "experiments" / "dms_multigene"))).resolve()
GENOMIC_DIR = os.environ.get("TRIMVPP_DMS_GENOMIC_DIR")
BATCH_SIZE = int(os.environ.get("TRIMVPP_DMS_BATCH_SIZE", "64"))

#: The cohort file, as notebook 25 names it. The plain name is the step before
#: SpliceAI; it is accepted only so that a clear error can say what is missing.
COHORT_CANDIDATES = (
    "dms_proteingym_full_seq_after_vep_final_spliceai.parquet",
    "dms_proteingym_full_seq_after_vep_final.parquet",
)
SEEDS = (5, 6, 7, 37, 42)
TARGET = "B_with_geometry"
SPLIT = "dms"
AA = "[ACDEFGHIKLMNPQRSTVWY]"
SEQUENCE_COLUMNS = {"ref_seq_1001": 1001, "alt_seq_1001": 1001,
                    "prot_ref_seq_501": 501, "prot_alt_seq_501": 501}
SEQUENCE_POSITION_COLUMNS = ("variant_char_pos", "mut_char_pos", "mutation_pos",
                             "mut_pos", "variant_pos")
BASELINE_COLUMNS = ("REVEL_score", "AlphaMissense_score")
DEFAULT_CONDITIONS = "full,drop_af,af_dropout_0.8,af_dropout_0.9"


def feature_columns():
    """The feature lists, taken from the training code whenever that code can be imported.

    ``af_dropout_study`` pulls in transformers and the foundation-model stack, which the
    analysis machine does not have. So that ``--dry-run`` still checks the cohort there,
    fall back to the light definitions this module is built from - and when the real
    import does work, assert that the two agree, so the fallback can never drift.
    """
    from core.module05v2_fusion_classifier.dataset import BIO_CORE_COLUMNS, SPLICEAI_COLUMNS

    light_bio = (*BIO_CORE_COLUMNS, *SPLICEAI_COLUMNS)
    light_geom = [f"{modality}_{feature}"
                  for modality in ("dna", "prot")
                  for feature in ("LVD_L2", "LVD_Cosine", "LID", "LVD_Relative")]
    light_af = ("AF", "gnomADe_AF")
    try:
        from core.module07_dependency_reduction.af_dropout import AF_FEATURES
        from core.module07_dependency_reduction.af_dropout_study import BIO_COLUMNS, GEOM_COLUMNS
    except ImportError as error:
        print(f"[!] Training stack not importable here ({error.name}); using the light feature "
              "definitions. Inference itself needs the full stack.")
        return light_bio, light_geom, light_af
    if (tuple(BIO_COLUMNS) != light_bio or list(GEOM_COLUMNS) != light_geom
            or tuple(AF_FEATURES) != light_af):
        raise ValueError("This script's fallback feature lists no longer match the training code.")
    return tuple(BIO_COLUMNS), list(GEOM_COLUMNS), tuple(AF_FEATURES)


def condition_label(key: str) -> str:
    if key == "full":
        return "Full TriMVPP"
    if key == "drop_af":
        return "Drop_AF"
    if key.startswith("af_dropout_"):
        return f"AF-dropout {key.removeprefix('af_dropout_')}"
    return key


def cohort_path() -> Path:
    for name in COHORT_CANDIDATES:
        path = DATA_DIR / name
        if path.is_file():
            if name.endswith("_final.parquet"):
                print(f"[!] Using {name}: this is the step BEFORE SpliceAI. Notebook 25 scores\n"
                      f"    the *_spliceai.parquet file. Check that the nine SpliceAI features\n"
                      f"    are present, otherwise run the SpliceAI step first.")
            return path
    raise FileNotFoundError(
        f"No DMS cohort file in {DATA_DIR}. Expected one of: {', '.join(COHORT_CANDIDATES)}")


def load_cohort(path: Path, bio_columns, geom_columns) -> pd.DataFrame:
    """Read the cohort and apply exactly the validity checks notebook 25 applies to PTEN."""
    frame = pd.read_parquet(path)
    frame["Variant_ID"] = frame["Variant_ID"].astype(str)
    amino_acids = frame["Amino_acids"].astype(str).str.extract(rf"^({AA})/({AA})$")
    valid = (frame["Consequence"].eq("missense_variant")
             & amino_acids[0].notna() & amino_acids[1].notna()
             & frame["Protein_position"].notna())
    dropped = int((~valid).sum())
    frame = frame.loc[valid].copy()
    frame["Position"] = pd.to_numeric(frame["Protein_position"], errors="coerce").astype("Int64")
    frame["Mutant"] = (amino_acids.loc[frame.index, 0] + frame["Position"].astype(str)
                       + amino_acids.loc[frame.index, 1])

    missing = [name for name in (*bio_columns, *SEQUENCE_COLUMNS) if name not in frame.columns]
    if missing:
        raise KeyError(f"{path.name} is missing required columns: {missing}")
    incomplete = frame[list(bio_columns)].isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{int(incomplete.sum())} variants have a missing biological feature. The cohort "
            "must already be filtered; see notebook 04_02 cell 21.")
    for column, length in SEQUENCE_COLUMNS.items():
        wrong = frame[column].astype(str).str.len().ne(length)
        if wrong.any():
            raise ValueError(f"{int(wrong.sum())} rows have {column} of unexpected length.")
    if frame["Variant_ID"].duplicated().any():
        raise ValueError("Duplicate Variant_ID in the cohort.")

    frame = frame.sort_values("Variant_ID", kind="stable").reset_index(drop=True)
    print(f"[=] Cohort: {len(frame):,} variants over {frame['SYMBOL'].nunique()} genes "
          f"({dropped:,} rows dropped as non-missense or unparsable).")
    print(frame["SYMBOL"].value_counts().to_string())
    return frame


def find_checkpoints(conditions, bio_columns, af_features):
    """Locate and verify one checkpoint per condition and seed, as notebook 25 does."""
    runs, missing = [], []
    for key in conditions:
        for seed in SEEDS:
            run_name = f"{key}_seed{seed}"
            folder = RUNS_DIR / run_name
            manifest_path = folder / "_resume_manifest.json"
            checkpoint = folder / "checkpoints" / TARGET / "best_model.pth"
            if not manifest_path.is_file() or not checkpoint.is_file():
                missing.append(run_name)
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["config"]
            config = manifest[f"{run_name}_config"]
            target, = (entry for entry in manifest["target_configs"] if entry["name"] == TARGET)
            columns = [name for name in bio_columns
                       if key != "drop_af" or name not in af_features]
            probability = float(key.removeprefix("af_dropout_")) if key.startswith("af_dropout_") else 0.0
            geom_columns = target["geom_feature_names"]
            if (config["seed"] != seed or config["k_radius"] != 16
                    or config["af_dropout_probability"] != probability
                    or target["bio_feature_names"] != columns
                    or manifest["training_split"] != "train3"
                    or manifest["geometry_context"] != "train3"
                    or manifest["dna_model"]["name"] != "nt_v1_500m_dna_1001"
                    or manifest["protein_model"]["name"] != "esm1b_650m_prot_501"):
                raise ValueError(f"Unexpected checkpoint configuration for {run_name}.")
            runs.append((condition_label(key), seed, columns, config, checkpoint, geom_columns))
    if missing:
        print(f"[!] Skipping {len(missing)} run(s) with no checkpoint in {RUNS_DIR}: "
              f"{', '.join(sorted(missing))}")
    if not runs:
        raise FileNotFoundError(f"No usable checkpoint under {RUNS_DIR}.")
    print(f"[=] {len(runs)} checkpoints: "
          + ", ".join(sorted({label for label, *_ in runs})))
    return runs


def prepare_features(variants: pd.DataFrame, cohort_file: Path, bio_columns, geom_columns, device):
    """Notebook 25's `prepare_pten_features`, with the cohort as its only difference."""
    from core.module03_geometry_extraction.extractor import LatentGeometryCalculator
    from core.module03_geometry_extraction.geometry_v2 import _extract_raw_geometry, _load_delta
    from core.module04_geo_bio_context_normalization.normalizer import AdvancedFeatureNormalizer
    from core.module05v2_fusion_classifier.pipeline import FusionBatchPipeline
    from core.module06_architecture_experiments.fm_ablation_preparation import (
        build_model_configs, extract_missing_token_caches)
    from core.module06_architecture_experiments.fm_sequence_length_ablation import (
        build_center_geometry_embeddings)

    signature = hashlib.sha256()
    with cohort_file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            signature.update(block)
    signature.update(",".join(variants["Variant_ID"]).encode())
    workspace = OUTPUT_DIR / "features" / signature.hexdigest()[:16]
    bio_dir = workspace / "processed_parquet"
    geom_dir = workspace / "geometry"
    bio_dir.mkdir(parents=True, exist_ok=True)
    (geom_dir / SPLIT).mkdir(parents=True, exist_ok=True)

    models = {model["name"]: model for model in build_model_configs()}
    dna = {**models["nt_v1_500m_dna_1001"], "batch_size": 2}
    protein = models["esm1b_650m_prot_501"]

    subset_path = workspace / f"{SPLIT}_variants.parquet"
    if not subset_path.is_file():
        columns = ["Variant_ID", *SEQUENCE_COLUMNS,
                   *(name for name in SEQUENCE_POSITION_COLUMNS if name in variants)]
        partial = subset_path.with_suffix(".tmp.parquet")
        variants[columns].to_parquet(partial, index=False)
        partial.replace(subset_path)
    split = [{"name": SPLIT, "input_path": str(subset_path)}]

    normalizer = AdvancedFeatureNormalizer()
    bio = normalizer.transform_bio(variants[["Variant_ID", *bio_columns]],
                                   str(DATA_DIR / "normalization_artifacts"))
    bio.to_parquet(bio_dir / f"{SPLIT}_normalized.parquet", index=False)

    print("[*] Extracting token caches (this is the slow step: NT-v1 over 1,001 bp windows).")
    cache_index = extract_missing_token_caches(
        model_configs=[dna, protein], split_configs=split,
        cache_root=workspace / "token_cache", batch_run_dir=workspace, device=str(device),
    )["index"]
    centers = workspace / "center_embeddings"
    build_center_geometry_embeddings(
        model_configs=[dna, protein], split_configs=split,
        token_cache_index=cache_index, output_root=centers,
    )

    index_dir = DATA_DIR / "faiss_indexes_v2_step2_matched" / "train3"
    scaler_dir = DATA_DIR / "normalization_artifacts_v2_step2_matched" / "train3"
    for model in (dna, protein):
        name = f"{model['name']}_center"
        payload, ids, ref, alt, _ = _load_delta(centers / SPLIT / f"{name}.pt")
        if not np.array_equal(ids.astype(str), variants["Variant_ID"].to_numpy()):
            raise ValueError(f"Token cache has unexpected variant order for {name}.")
        calculator = LatentGeometryCalculator(k_neighbors=64)
        calculator.load_global_index(str(index_dir / f"{name}.index"))
        geometry = _extract_raw_geometry(calculator, payload, ids, ref, alt, exclude_self=False)
        normalizer.transform_geom_v2(geometry, str(scaler_dir), name).to_parquet(
            geom_dir / SPLIT / f"{name}_geom_v2_norm.parquet", index=False)
        del calculator

    pipeline = FusionBatchPipeline(
        base_dir=str(DATA_DIR), config={"batch_size": BATCH_SIZE, "num_workers": 0, "seed": 42},
        datasets=[], models_space=[dna, protein], pooling_strategies=["center"], experiments=[],
        geometry_dir=str(geom_dir), geom_feature_names=geom_columns,
        batch_run_dir=str(workspace),
    )
    pipeline.bio_dir = str(bio_dir)
    return {
        "pipeline": pipeline, "DNA_MODEL": dna, "PROTEIN_MODEL": protein, "DEVICE": device,
        "TARGET_CONFIGS": [{
            "name": TARGET, "active_modalities": ["dna", "prot", "bio_core", "spliceai", "geom"],
            "bio_feature_names": list(bio_columns), "geom_feature_names": geom_columns,
        }],
        "token_embedding_cache_index": cache_index, "token_only": True,
        "token_window_radius": 16, "write_window_cache": True,
    }


def predict(loader, runs, variants, device):
    import torch
    from tqdm.auto import tqdm

    from core.module06_architecture_experiments.cross_attention_explainability import (
        _model_inputs, move_batch_to_device)
    from core.module07_dependency_reduction.af_dropout_study import _build_model

    frames = []
    dataset = loader.dataset
    expected = variants["Variant_ID"].tolist()
    with torch.inference_mode():
        for label, seed, columns, config, checkpoint, _ in tqdm(runs, desc="checkpoints"):
            keep = [dataset.bio_cols.index(name) for name in columns]
            dimensions = {
                "token_dna": dataset.token_hidden_sizes["dna"],
                "token_protein": dataset.token_hidden_sizes["protein"],
                "bio": len(columns), "geometry": dataset.geom_tensor.shape[1],
            }
            model = _build_model(dimensions, config, columns)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(device).eval()
            seen = []
            for batch in loader:
                batch = move_batch_to_device(batch, device)
                batch["bio_features"] = batch["bio_features"][:, keep]
                logits = _model_inputs(model, batch, batch).reshape(-1)
                seen.extend(batch["variant_id"])
                frames.append(pd.DataFrame({
                    "Variant_ID": batch["variant_id"], "Model": label, "Seed": seed,
                    "Logit": logits.cpu().numpy(),
                    "Probability_Pathogenic": torch.sigmoid(logits).cpu().numpy(),
                    "Checkpoint": str(checkpoint),
                }))
            if seen != expected:
                raise ValueError(f"Inference changed the cohort order for {label}, seed {seed}.")
            del model
    predictions = pd.concat(frames, ignore_index=True)
    if not np.isfinite(predictions["Logit"]).all():
        raise ValueError("A model returned a non-finite logit.")
    return predictions


def attach_assay_scores(variants: pd.DataFrame) -> pd.DataFrame | None:
    """Join the per-assay DMS measurements, so the analysis machine needs one file."""
    if not GENOMIC_DIR:
        print("[!] TRIMVPP_DMS_GENOMIC_DIR not set; skipping the DMS score table. Set it to the "
              "folder of per-assay Parquet files written by notebook 03.")
        return None
    directory = Path(GENOMIC_DIR)
    files = sorted(directory.glob("*.parquet"))
    if not files:
        print(f"[!] No per-assay Parquet file in {directory}; skipping the DMS score table.")
        return None
    keys = variants.assign(
        key=("chr" + variants["CHROM"].astype(str).str.removeprefix("chr") + "_"
             + variants["POS"].astype(str) + "_" + variants["REF"] + "_" + variants["ALT"])
    )[["Variant_ID", "key", "SYMBOL"]]
    rows = []
    for path in files:
        assay = pd.read_parquet(path, columns=["mutant", "chr", "pos", "ref", "alt",
                                               "DMS_score", "DMS_score_bin"])
        assay["key"] = (assay["chr"].astype(str) + "_" + assay["pos"].astype(str) + "_"
                        + assay["ref"] + "_" + assay["alt"])
        merged = keys.merge(assay, on="key", validate="one_to_many")
        rows.append(merged.assign(Assay=path.stem)[
            ["Variant_ID", "SYMBOL", "Assay", "mutant", "DMS_score", "DMS_score_bin"]])
        print(f"    {path.stem}: {len(merged):,} of {len(assay):,} rows matched the cohort")
    scores = pd.concat(rows, ignore_index=True)
    print(f"[=] DMS scores: {len(scores):,} rows over {scores['Assay'].nunique()} assays, "
          f"{scores['Variant_ID'].nunique():,} distinct variants.")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="validate inputs, checkpoints and the DMS join, then stop")
    parser.add_argument("--genes", default="",
                        help="comma-separated gene symbols; default every gene in the file")
    arguments = parser.parse_args()

    BIO_COLUMNS, GEOM_COLUMNS, AF_FEATURES = feature_columns()

    conditions = [key.strip() for key in
                  os.environ.get("TRIMVPP_DMS_CONDITIONS", DEFAULT_CONDITIONS).split(",")
                  if key.strip()]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[=] Repository    {REPO}")
    print(f"[=] Variant data  {DATA_DIR}")
    print(f"[=] Checkpoints   {RUNS_DIR}")
    print(f"[=] Output        {OUTPUT_DIR}")

    path = cohort_path()
    variants = load_cohort(path, BIO_COLUMNS, GEOM_COLUMNS)
    if arguments.genes:
        wanted = {gene.strip() for gene in arguments.genes.split(",") if gene.strip()}
        variants = variants.loc[variants["SYMBOL"].isin(wanted)].reset_index(drop=True)
        print(f"[=] Restricted to {sorted(wanted)}: {len(variants):,} variants.")
    runs = find_checkpoints(conditions, BIO_COLUMNS, AF_FEATURES)
    scores = attach_assay_scores(variants)

    if arguments.dry_run:
        print(f"\n[=] Dry run complete. Inference would produce "
              f"{len(variants) * len(runs):,} prediction rows.")
        return

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"[=] Device        {device}")
    if device.type != "cuda":
        print("[!] No GPU visible. Feature extraction on CPU will take many hours.")

    from core.module07_dependency_reduction.af_dropout_study import _split_loader
    study = prepare_features(variants, path, BIO_COLUMNS, GEOM_COLUMNS, device)
    loader = _split_loader(study, SPLIT)
    predictions = predict(loader, runs, variants, device)

    details = ["Variant_ID", "CHROM", "POS", "REF", "ALT", "SYMBOL", "Feature", "ENSP",
               "Position", "Mutant", *AF_FEATURES, *BASELINE_COLUMNS]
    details = [name for name in details if name in variants.columns]
    predictions = predictions.merge(variants[details], on="Variant_ID",
                                    how="left", validate="many_to_one")
    predictions.to_parquet(OUTPUT_DIR / "dms_predictions.parquet", index=False)
    print(f"[=] Wrote {len(predictions):,} predictions to "
          f"{OUTPUT_DIR / 'dms_predictions.parquet'}")
    if scores is not None:
        scores.to_parquet(OUTPUT_DIR / "dms_assay_scores.parquet", index=False)
        print(f"[=] Wrote {OUTPUT_DIR / 'dms_assay_scores.parquet'}")
    print("\n[=] Copy back: dms_predictions.parquet"
          + (" and dms_assay_scores.parquet" if scores is not None else "")
          + ". The features/ folder is a cache and stays here.")


if __name__ == "__main__":
    main()
