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
   feature by feature. Two R^2 values are reported per target: cross-validated inside
   the fitting split, which is train3 and so the training chromosomes, and on
   Validation, which is held-out chromosomes. A target decodable in-split but not on
   Validation is encoded by the embedding in a way that does not survive the
   chromosome split, which is not the same finding as a target the embedding does not
   encode; reporting only the second number conflates the two.
2. **Representational overlap.** Linear CKA between the DNA and the protein embedding
   over the same variants, on the reference, the alternate, and the difference vector.
   CKA near 1 means the two branches span nearly the same subspace.

Neither needs a checkpoint, a GPU or any training of the model: both only read the
stored centre embeddings. Linear CKA is computed in feature space
(``||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)``), never with an n x n Gram matrix, so
memory stays in the hundreds of MB.

Usage, from the repository root::

    python controllers/38_embedding_redundancy_export.py --self-test
    python controllers/38_embedding_redundancy_export.py --dry-run
    python controllers/38_embedding_redundancy_export.py

``--self-test`` needs neither the embeddings nor the variant data, so run it on any
machine: it checks the Ridge solver against scikit-learn's and checks that the alpha
grid is wide enough to show an interior optimum.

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
# Half a decade apart, from 1e-2 to 1e9. The first run of this script used
# (1, 10, 100, 1e3, 1e4) and every one of the 66 fits selected 1e4, the top of the
# grid, so the chosen alpha was a grid boundary rather than an optimum and the
# negative R^2 of the DNA branch could not be separated from under-regularisation.
# The grid now has room at both ends: a strongly decodable target can prefer an alpha
# below 1 just as a weakly decodable one can prefer 1e8. A grid this wide is
# affordable because _ridge_path solves every alpha from one eigendecomposition. The
# grid-edge guard at the end of main() keeps a saturated grid from passing unnoticed
# again.
ALPHAS = tuple(float(10.0 ** exponent) for exponent in np.arange(-2.0, 9.5, 0.5))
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


def _ridge_path(train_x, train_y, alphas):
    """Ridge coefficients for every alpha from one eigendecomposition.

    ``sklearn.linear_model.Ridge`` recomputes ``X^T X`` on every ``fit`` call, and with
    15,000 rows and up to 7,680 columns that single product costs more than everything
    else in this script put together. It is what made the first version's five-point
    alpha grid as wide as it could afford to be. Here ``X^T X = V diag(s) V^T`` is
    formed once, after which

        w(alpha) = V diag(1 / (s + alpha)) V^T X^T y

    is a handful of small products, so the grid can be as fine as the question needs.
    LAPACK's divide-and-conquer driver is asked for by name because on a 7,680-column
    Gram matrix it is about three times faster than the default, which is what makes
    the whole 23-point grid cost less than the original five-point one. Centring is
    applied through the rank-one corrections rather than by copying the design matrix,
    which would double the peak memory. The result matches
    ``Ridge(alpha=..., fit_intercept=True)``; ``--self-test`` checks that it does.
    """
    from scipy.linalg import eigh

    rows = train_x.shape[0]
    x_mean = train_x.mean(axis=0)
    y_mean = train_y.mean(axis=0)
    gram = train_x.T @ train_x
    gram -= rows * np.outer(x_mean, x_mean)
    cross = train_x.T @ train_y - rows * np.outer(x_mean, y_mean)
    eigenvalues, eigenvectors = eigh(gram, driver="evd", overwrite_a=True,
                                     check_finite=False)
    del gram
    # X^T X is positive semi-definite, so eigenvalues below zero are rounding noise.
    np.maximum(eigenvalues, 0.0, out=eigenvalues)
    projected = eigenvectors.T @ cross
    for alpha in alphas:
        weights = eigenvectors @ (projected / (eigenvalues + alpha)[:, None])
        yield float(alpha), weights, y_mean - x_mean @ weights


def ridge_scores(fit_x, fit_y, eval_x, eval_y, names) -> list[dict]:
    """Ridge per target; alpha chosen by 3-fold CV on the fitting split only.

    Two numbers come back per target, and the difference between them is the point.
    ``cv_r2_fit_split`` is the cross-validated R^2 inside the fitting split, which is
    train3 and therefore the same chromosomes the model was trained on;
    ``r2_validation`` is the R^2 on Validation, which is held-out chromosomes. A target
    that is decodable in-split but not out-of-split tells a different story from one
    that is not decodable at all, and only the pair distinguishes them.
    """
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
        rows[index] = dict(target=name, alpha=np.nan, alpha_at_grid_edge=False,
                           cv_r2_fit_split=np.nan, r2_validation=np.nan,
                           generalisation_gap=np.nan,
                           n_fit=int(usable.sum()), n_eval=int(scored.sum()),
                           status="too few finite values or constant")
        if usable.sum() < 100 or scored.sum() < 100 or np.std(eval_y[scored, index]) == 0:
            continue
        groups.setdefault(usable.tobytes(), []).append(index)

    # Ridge fits independent responses against the same design matrix.
    for indices in groups.values():
        usable = fit_valid[:, indices[0]]
        train_x = fit_scaled if usable.all() else fit_scaled[usable]
        train_y = fit_y[np.ix_(usable, indices)]
        cv = np.zeros((len(ALPHAS), len(indices)))
        for inner_fit, inner_eval in folds.split(train_x):
            fold_x, holdout_x = train_x[inner_fit], train_x[inner_eval]
            fold_y, holdout_y = train_y[inner_fit], train_y[inner_eval]
            for alpha_index, (_, weights, intercept) in enumerate(
                    _ridge_path(fold_x, fold_y, ALPHAS)):
                cv[alpha_index] += r2_score(holdout_y, holdout_x @ weights + intercept,
                                            multioutput="raw_values")
            del fold_x, holdout_x, fold_y, holdout_y
        cv /= folds.get_n_splits()
        best = cv.argmax(axis=0)
        for alpha_index, (alpha, weights, intercept) in enumerate(
                _ridge_path(train_x, train_y, ALPHAS)):
            selected = np.flatnonzero(best == alpha_index)
            if not selected.size:
                continue
            predictions = eval_scaled @ weights[:, selected] + intercept[selected]
            for column, group_index in enumerate(selected):
                index = indices[group_index]
                scored = eval_valid[:, index]
                score = r2_score(eval_y[scored, index], predictions[scored, column])
                in_split = float(cv[alpha_index, group_index])
                rows[index].update(
                    alpha=alpha,
                    alpha_at_grid_edge=bool(alpha_index in (0, len(ALPHAS) - 1)),
                    cv_r2_fit_split=in_split, r2_validation=score,
                    generalisation_gap=in_split - score, status="ok")
                print(f"    {names[index]:32s} alpha {alpha:>9.3g}  "
                      f"R2(cv-in-split) {in_split:+.3f}  R2(val) {score:+.3f}")
    return [rows[index] for index in range(len(names))]


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA in feature space, so no n x n matrix is ever formed."""
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = y.T @ x
    numerator = float(np.sum(cross * cross))
    denominator = float(np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro"))
    return numerator / denominator if denominator > 0 else float("nan")


def write_outputs(decodability, cka, centers, n_fit, n_eval, cka_size) -> int:
    """Write the three result files; return how many fits sit on the alpha grid edge."""
    fitted = decodability[decodability["status"] == "ok"]
    at_edge = fitted[fitted["alpha_at_grid_edge"]]
    edge_note = (
        f"All {len(fitted)} fits chose an alpha strictly inside "
        f"[{ALPHAS[0]:g}, {ALPHAS[-1]:g}], so each selected alpha is an optimum rather "
        "than a boundary." if at_edge.empty else
        f"**{len(at_edge)} of {len(fitted)} fits chose an alpha on the edge of the grid "
        f"[{ALPHAS[0]:g}, {ALPHAS[-1]:g}]**, so for those targets the selected value is a "
        "boundary, not an optimum, and the R^2 is a lower bound on what the embedding "
        "encodes. Widen ALPHAS and run again before drawing any conclusion from them: "
        + ", ".join(f"{row.branch}/{row.target} (alpha {row.alpha:g})"
                    for row in at_edge.itertuples()))

    # dropna=False so a target that was skipped still shows up, as a blank row. Without
    # it a feature nobody could fit vanishes from the summary and looks like one that
    # was never on the list.
    validation = decodability.pivot_table(index="target", columns="branch",
                                          values="r2_validation", dropna=False)
    in_split = decodability.pivot_table(index="target", columns="branch",
                                        values="cv_r2_fit_split", dropna=False)
    gap = decodability.pivot_table(index="target", columns="branch",
                                   values="generalisation_gap", dropna=False)
    lines = [
        "# T6 - what the embeddings already encode", "",
        f"Ridge fitted on {FIT_SPLIT} ({n_fit:,} variants), scored on {EVAL_SPLIT} "
        f"({n_eval:,}). Features per branch: reference, alternate and their difference. "
        f"Alpha chosen by 3-fold CV on {FIT_SPLIT} only, over {len(ALPHAS)} values from "
        f"{ALPHAS[0]:g} to {ALPHAS[-1]:g}.", "",
        "## Alpha grid", "", edge_note, "",
        "## R^2 on Validation (held-out chromosomes)", "",
        validation.round(3).to_markdown(), "",
        f"## R^2 cross-validated inside {FIT_SPLIT} (training chromosomes)", "",
        in_split.round(3).to_markdown(), "",
        "## Generalisation gap (in-split minus Validation)", "",
        gap.round(3).to_markdown(), "",
        "## Linear CKA between the DNA and the protein branch", "",
        cka.round(4).to_markdown(index=False), "",
        "A high R^2 on Validation means the tabular feature is largely recoverable from "
        "the embedding, so supplying it separately duplicates information the branch "
        "already carries. The two R^2 tables must be read together: a target with a "
        "positive in-split R^2 and a negative Validation R^2 is one the embedding does "
        "encode within the training chromosomes but in a way that does not transfer "
        "across the chromosome split, which is a different finding from a target the "
        "embedding does not encode at all. A CKA near 1 means the two branches span "
        "nearly the same subspace.", "",
    ]
    (OUTPUT_DIR / "T6_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT_DIR / "t6_manifest.json").write_text(json.dumps({
        "centers": str(centers), "fit_split": FIT_SPLIT, "eval_split": EVAL_SPLIT,
        "n_fit": int(n_fit), "n_eval": int(n_eval),
        "alphas": list(ALPHAS), "n_fits_ok": int(len(fitted)),
        "n_alpha_at_grid_edge": int(len(at_edge)),
        "alpha_grid_saturated": bool(len(at_edge)),
        "cka_sample": cka_size, "random_state": RANDOM_STATE,
    }, indent=2), encoding="utf-8")

    if not at_edge.empty:
        print("\n" + "!" * 78)
        print(f"[!] {len(at_edge)} of {len(fitted)} fits selected an alpha on the EDGE of "
              f"the grid [{ALPHAS[0]:g}, {ALPHAS[-1]:g}].")
        print("[!] Those R^2 values are lower bounds, not estimates. Widen ALPHAS in this "
              "script and run it again")
        print("[!] before reporting them.")
        print("!" * 78 + "\n")
    else:
        print(f"[=] All {len(fitted)} fits chose an alpha strictly inside the grid.")
    return int(len(at_edge))


def self_test() -> None:
    """Check _ridge_path against sklearn's Ridge, and that a wide grid is exercised.

    This runs anywhere; it needs no embeddings. It exists because _ridge_path replaced
    a direct sklearn call, and a silent disagreement there would corrupt every number
    the script reports.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(RANDOM_STATE)
    rows, columns, responses = 400, 60, 4
    design = rng.normal(size=(rows, columns))
    # Mimic the real design: ref, alt and delta, the third nearly the difference of
    # the first two, so the Gram matrix is as ill-conditioned as the real one.
    design = np.hstack([design, design + rng.normal(scale=0.01, size=design.shape),
                        rng.normal(scale=0.01, size=design.shape)])
    design = StandardScaler().fit_transform(design)
    truth = rng.normal(size=(design.shape[1], responses))
    target = design @ truth + rng.normal(scale=2.0, size=(rows, responses))

    worst = 0.0
    for alpha, weights, intercept in _ridge_path(design, target, ALPHAS):
        reference = Ridge(alpha=alpha, fit_intercept=True).fit(design, target)
        worst = max(worst,
                    float(np.abs(weights.T - reference.coef_).max()),
                    float(np.abs(intercept - reference.intercept_).max()))
    print(f"[=] _ridge_path vs sklearn Ridge over {len(ALPHAS)} alphas "
          f"({ALPHAS[0]:g} to {ALPHAS[-1]:g}): largest absolute difference {worst:.2e}")
    if worst > 1e-6:
        raise AssertionError(f"_ridge_path disagrees with sklearn Ridge by {worst:.2e}")

    # A grid that cannot reach the optimum is the bug this run fixes; prove the grid
    # is wide enough to show an interior optimum on data whose optimum is interior.
    fit_rows = rows // 2
    scores = []
    for alpha, weights, intercept in _ridge_path(design[:fit_rows], target[:fit_rows],
                                                 ALPHAS):
        predicted = design[fit_rows:] @ weights + intercept
        held_out = target[fit_rows:]
        residual = ((held_out - predicted) ** 2).sum()
        total = ((held_out - held_out.mean(axis=0)) ** 2).sum()
        scores.append(1.0 - residual / total)
    best = int(np.argmax(scores))
    print(f"[=] Held-out optimum at alpha {ALPHAS[best]:g} "
          f"(index {best} of {len(ALPHAS) - 1}), R2 {scores[best]:+.3f}")
    if best in (0, len(ALPHAS) - 1):
        raise AssertionError("the self-test's own optimum sits on the grid edge; "
                             "widen ALPHAS before trusting any selected alpha")
    print("[=] Self-test passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="check that every input is present, then stop")
    parser.add_argument("--self-test", action="store_true",
                        help="check the Ridge solver and the alpha grid, then stop; "
                             "needs no embeddings, so it runs on any machine")
    arguments = parser.parse_args()

    if arguments.self_test:
        self_test()
        return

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

    write_outputs(decodability, cka, centers, len(fit_ids), len(eval_ids), size)
    print(f"[=] Copy the whole folder back: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
