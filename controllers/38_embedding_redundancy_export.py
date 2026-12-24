"""C2 - T6: how much of the tabular features the embeddings already encode.

RUN THIS ON THE TRAINING MACHINE.

T5 found no stratum in which the DNA branch helps, and D1 settles the framing on
"protein-dominant, with the DNA branch shown not to contribute". That claim is far
stronger if it comes with a mechanism, and the plan names one: the two foundation-model
embeddings may already carry the conservation and splicing signal that the 28 tabular
features supply, so the DNA branch adds a copy rather than new information.

Two measurements answer that:

1. **Decodability.** Ridge regression from the centre embedding to each tabular
   feature, fitted on the training split and scored on Validation. A high R^2 means
   the feature is recoverable from the embedding, so passing it separately is partly
   redundant. Both branches are measured, plus the two concatenated, so the question
   "does DNA add anything the protein branch does not already have" is answered
   feature by feature.
2. **Representational overlap.** Linear CKA between the DNA and the protein embedding
   over the same variants, on the reference, the alternate, and the difference vector.
   CKA near 1 means the two branches span nearly the same subspace.

Neither needs a checkpoint, a GPU or any training of the model: both only read the
stored centre embeddings. Linear CKA is computed in feature space
(``||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)``), never with an n x n Gram matrix, so
memory stays in the hundreds of MB.

Usage, from the repository root::

    python controllers/38_embedding_redundancy_export.py --dry-run
    python controllers/38_embedding_redundancy_export.py

Environment variables:

``TRIMVPP_DATA_DIR``                variant data root, default ``F:/variant_data``
``TRIMVPP_CENTER_EMBEDDINGS_DIR``   folder holding ``<split>/<model>_center.pt``;
                                    if unset the script searches under the data root
``TRIMVPP_T6_OUTPUT_DIR``           where to write, default ``<repo>/experiments/t6_embedding_redundancy``
``TRIMVPP_T6_CKA_SAMPLE``           variants used for CKA, default 10000

Everything written is small; copy the whole output folder back.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = next(p for p in (Path(__file__).resolve(), *Path(__file__).resolve().parents)
            if (p / "core").is_dir() and (p / "controllers").is_dir())
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA_DIR = Path(os.environ.get("TRIMVPP_DATA_DIR", "F:/variant_data")).resolve()
OUTPUT_DIR = Path(os.environ.get(
    "TRIMVPP_T6_OUTPUT_DIR", str(REPO / "experiments" / "t6_embedding_redundancy"))).resolve()
CKA_SAMPLE = int(os.environ.get("TRIMVPP_T6_CKA_SAMPLE", "10000"))
CENTERS_ENV = os.environ.get("TRIMVPP_CENTER_EMBEDDINGS_DIR")

MODELS = {"dna": "nt_v1_500m_dna_1001_center", "protein": "esm1b_650m_prot_501_center"}
FIT_SPLIT = "train3"
EVAL_SPLIT = "val"
SPLIT_FILES = {"train3": "train3_full_seq_final.parquet", "val": "val_full_seq_final.parquet"}
ALPHAS = (1.0, 10.0, 100.0, 1_000.0, 10_000.0)
RANDOM_STATE = 20261223


def find_centers() -> Path:
    """Locate the folder that holds ``<split>/<model>_center.pt`` for both splits."""
    if CENTERS_ENV:
        root = Path(CENTERS_ENV).resolve()
        if not all((root / split / f"{name}.pt").is_file()
                   for split in (FIT_SPLIT, EVAL_SPLIT) for name in MODELS.values()):
            raise FileNotFoundError(
                f"{root} does not hold <split>/<model>_center.pt for {FIT_SPLIT} and {EVAL_SPLIT}.")
        return root
    needle = f"{MODELS['dna']}.pt"
    for candidate in sorted(DATA_DIR.glob(f"**/{EVAL_SPLIT}/{needle}")):
        root = candidate.parent.parent
        if all((root / split / f"{name}.pt").is_file()
               for split in (FIT_SPLIT, EVAL_SPLIT) for name in MODELS.values()):
            print(f"[=] Found centre embeddings under {root}")
            return root
    raise FileNotFoundError(
        f"No folder under {DATA_DIR} holds {FIT_SPLIT}/ and {EVAL_SPLIT}/ centre embeddings. "
        "Set TRIMVPP_CENTER_EMBEDDINGS_DIR to the folder that contains them.")


def _load_centre_file(path: Path):
    """``geometry_v2._load_delta`` without its FAISS import.

    That module pulls in ``faiss`` at import time, which the analysis machine does not
    have, and nothing here needs a nearest-neighbour index. The three lines below are
    the whole of what this script uses from it; they are checked against the real
    function whenever that function can be imported.
    """
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    metadata = np.asarray(data["metadata"])
    ref_tensor = data["E_ref"]
    alt_tensor = data["E_alt"]
    reference = ref_tensor.detach().numpy().astype(np.float32)
    alternate = alt_tensor.detach().numpy().astype(np.float32)
    delta = (alt_tensor - ref_tensor).detach().numpy().astype(np.float32)
    return metadata, reference, alternate, delta


def load_centers(root: Path, split: str) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Variant ids and, per branch, the reference, alternate and difference matrices."""
    try:
        from core.module03_geometry_extraction.geometry_v2 import _load_delta
    except ImportError:
        _load_delta = None

    ids, blocks = None, {}
    for branch, name in MODELS.items():
        path = root / split / f"{name}.pt"
        metadata, reference, alternate, delta = _load_centre_file(path)
        if _load_delta is not None:
            _, reference_ids, official_ref, official_alt, official_delta = _load_delta(path)
            if (not np.array_equal(np.asarray(reference_ids).astype(str),
                                   metadata.astype(str))
                    or not np.allclose(official_ref.detach().cpu().numpy(), reference)
                    or not np.allclose(official_alt.detach().cpu().numpy(), alternate)
                    or not np.allclose(official_delta, delta)):
                raise ValueError("This script's centre-embedding reader no longer matches "
                                 "geometry_v2._load_delta.")
        variant_ids = metadata.astype(str)
        if ids is None:
            ids = variant_ids
        elif not np.array_equal(ids, variant_ids):
            raise ValueError(f"{split}: the two branches store different variant orders.")
        blocks[branch] = {"ref": reference, "alt": alternate,
                          "delta": np.asarray(delta, dtype=np.float32)}
        print(f"    {split}/{branch}: {blocks[branch]['ref'].shape[0]:,} x "
              f"{blocks[branch]['ref'].shape[1]} dimensions")
    return ids, blocks


def targets(split: str, ids: np.ndarray, bio_columns) -> pd.DataFrame:
    """The tabular features of the same variants, in the same order."""
    path = target_path(split)
    frame = pd.read_parquet(path, columns=["Variant_ID", *bio_columns])
    frame["Variant_ID"] = frame["Variant_ID"].astype(str)
    frame = frame.drop_duplicates("Variant_ID").set_index("Variant_ID")
    missing = [variant for variant in ids[:1000] if variant not in frame.index]
    if missing:
        raise KeyError(f"{split}: {len(missing)} of the first 1,000 embedded variants are "
                       f"absent from {path.name}, e.g. {missing[:3]}")
    aligned = frame.reindex(ids)
    for column in ("AF", "gnomADe_AF"):
        if column in aligned:
            aligned[f"log10_{column}"] = np.log10(
                pd.to_numeric(aligned[column], errors="coerce").fillna(0.0) + 1e-6)
    return aligned.apply(pd.to_numeric, errors="coerce")


def target_path(split: str) -> Path:
    base = DATA_DIR / SPLIT_FILES[split]
    annotated = base.with_name(f"{base.stem}_spliceai.parquet")
    return annotated if annotated.is_file() else base


def features(blocks: dict, branches: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([blocks[branch][part] for branch in branches
                           for part in ("ref", "alt", "delta")], axis=1)


def ridge_scores(fit_x, fit_y, eval_x, eval_y, names) -> list[dict]:
    """Ridge per target; alpha chosen by 3-fold CV on the fitting split only."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    # Ref, alt and delta are nearly collinear. Use float64 in the Ridge solves.
    fit_scaled = fit_x.astype(np.float64)
    eval_scaled = eval_x.astype(np.float64)
    scaler = StandardScaler(copy=False)
    fit_scaled = scaler.fit_transform(fit_scaled)
    eval_scaled = scaler.transform(eval_scaled)
    folds = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    fit_valid = np.isfinite(fit_y)
    eval_valid = np.isfinite(eval_y)
    rows = {}
    groups = {}
    for index, name in enumerate(names):
        usable = fit_valid[:, index]
        scored = eval_valid[:, index]
        rows[index] = dict(target=name, alpha=np.nan, r2_validation=np.nan,
                           n_fit=int(usable.sum()), n_eval=int(scored.sum()),
                           status="too few finite values or constant")
        if usable.sum() < 100 or scored.sum() < 100 or np.std(eval_y[scored, index]) == 0:
            continue
        groups.setdefault(usable.tobytes(), []).append(index)

    # Ridge fits independent responses against the same design matrix.
    for indices in groups.values():
        usable = fit_valid[:, indices[0]]
        train_x = fit_scaled[usable]
        train_y = fit_y[np.ix_(usable, indices)]
        cv = np.zeros((len(ALPHAS), len(indices)))
        for inner_fit, inner_eval in folds.split(train_x):
            fold_x = train_x[inner_fit]
            holdout_x = train_x[inner_eval]
            for alpha_index, alpha in enumerate(ALPHAS):
                model = Ridge(alpha=alpha).fit(fold_x, train_y[inner_fit])
                cv[alpha_index] += r2_score(train_y[inner_eval], model.predict(holdout_x),
                                           multioutput="raw_values")
        cv /= folds.get_n_splits()
        best = cv.argmax(axis=0)
        for alpha_index, alpha in enumerate(ALPHAS):
            selected = np.flatnonzero(best == alpha_index)
            if not selected.size:
                continue
            model = Ridge(alpha=alpha).fit(train_x, train_y[:, selected])
            predictions = model.predict(eval_scaled).reshape(len(eval_scaled), selected.size)
            for column, group_index in enumerate(selected):
                index = indices[group_index]
                scored = eval_valid[:, index]
                score = r2_score(eval_y[scored, index], predictions[scored, column])
                rows[index].update(alpha=alpha, cv_r2_fit_split=cv[alpha_index, group_index],
                                   r2_validation=score, status="ok")
                print(f"    {names[index]:32s} alpha {alpha:>8g}  R2(val) {score:+.3f}")
    return [rows[index] for index in range(len(names))]


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA in feature space, so no n x n matrix is ever formed."""
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = y.T @ x
    numerator = float(np.sum(cross * cross))
    denominator = float(np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro"))
    return numerator / denominator if denominator > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="check that every input is present, then stop")
    arguments = parser.parse_args()

    from pyarrow.parquet import read_schema
    from core.module05v2_fusion_classifier.dataset import BIO_CORE_COLUMNS, SPLICEAI_COLUMNS
    bio_columns = (*BIO_CORE_COLUMNS, *SPLICEAI_COLUMNS)

    print(f"[=] Variant data {DATA_DIR}")
    print(f"[=] Output       {OUTPUT_DIR}")
    centers = find_centers()
    for split in (FIT_SPLIT, EVAL_SPLIT):
        path = target_path(split)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found.")
        columns = set(read_schema(path).names)
        missing = [name for name in ("Variant_ID", *bio_columns) if name not in columns]
        if missing:
            raise KeyError(f"{path} is missing required columns: {missing}")
        print(f"    {split}: {path} ok")
        for name in MODELS.values():
            embedding = centers / split / f"{name}.pt"
            print(f"        {name}.pt {embedding.stat().st_size / 1e6:,.0f} MB")
    if arguments.dry_run:
        print("[=] Dry run complete; no embedding was loaded.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[*] Loading centre embeddings ...")
    fit_ids, fit_blocks = load_centers(centers, FIT_SPLIT)
    eval_ids, eval_blocks = load_centers(centers, EVAL_SPLIT)
    fit_targets = targets(FIT_SPLIT, fit_ids, bio_columns)
    eval_targets = targets(EVAL_SPLIT, eval_ids, bio_columns)
    names = list(fit_targets.columns)

    rows = []
    for label, branches in (("DNA", ("dna",)), ("Protein", ("protein",)),
                            ("DNA+Protein", ("dna", "protein"))):
        print(f"[*] Ridge from {label} embedding ...")
        scores = ridge_scores(features(fit_blocks, branches), fit_targets.to_numpy(float),
                              features(eval_blocks, branches), eval_targets.to_numpy(float),
                              names)
        rows.extend(dict(branch=label, **row) for row in scores)
    decodability = pd.DataFrame(rows)
    decodability.round(6).to_csv(OUTPUT_DIR / "feature_decodability.csv", index=False)

    print("[*] Linear CKA between the two branches on Validation ...")
    rng = np.random.default_rng(RANDOM_STATE)
    size = min(CKA_SAMPLE, len(eval_ids))
    sample = rng.choice(len(eval_ids), size=size, replace=False)
    cka = pd.DataFrame([
        dict(representation=part, n=size,
             cka=linear_cka(eval_blocks["dna"][part][sample],
                            eval_blocks["protein"][part][sample]))
        for part in ("ref", "alt", "delta")
    ])
    cka.round(6).to_csv(OUTPUT_DIR / "dna_protein_cka.csv", index=False)
    print(cka.round(4).to_string(index=False))

    pivot = decodability.pivot_table(index="target", columns="branch", values="r2_validation")
    lines = [
        "# T6 - what the embeddings already encode", "",
        f"Ridge fitted on {FIT_SPLIT} ({len(fit_ids):,} variants), scored on {EVAL_SPLIT} "
        f"({len(eval_ids):,}). Features per branch: reference, alternate and their difference. "
        f"Alpha chosen by 3-fold CV on {FIT_SPLIT} only.", "",
        "## R^2 on Validation", "", pivot.round(3).to_markdown(), "",
        "## Linear CKA between the DNA and the protein branch", "",
        cka.round(4).to_markdown(index=False), "",
        "A high R^2 means the tabular feature is largely recoverable from the embedding, so "
        "supplying it separately duplicates information the branch already carries. A CKA "
        "near 1 means the two branches span nearly the same subspace.", "",
    ]
    (OUTPUT_DIR / "T6_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT_DIR / "t6_manifest.json").write_text(json.dumps({
        "centers": str(centers), "fit_split": FIT_SPLIT, "eval_split": EVAL_SPLIT,
        "n_fit": int(len(fit_ids)), "n_eval": int(len(eval_ids)),
        "alphas": list(ALPHAS), "cka_sample": size, "random_state": RANDOM_STATE,
    }, indent=2), encoding="utf-8")
    print(f"[=] Copy the whole folder back: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
