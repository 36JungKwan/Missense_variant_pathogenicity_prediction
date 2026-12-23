"""C1 - reduce the stored attention tensors for T8. RUN THIS ON THE TRAINING MACHINE.

T8 asks whether cross-attention tracks three-dimensional proximity: does the model
attend to a protein offset because that residue sits near the variant in the folded
structure, or only because it sits near it in sequence? The per-residue structure
table needed for the answer (pLDDT, RSA, secondary structure, C-alpha coordinates)
already exists on the analysis machine, in
``experiments/journal_dec2026/T7_structure/residues/``. What is missing there is the
attention, and that cannot simply be copied: ``shared/attention_test_full.seed_*.parquet``
holds a ``[3, 8, 33, 33]`` tensor and a ``[3, 8, 33, 28]`` tensor per variant, about
2-3 GB over the five seeds.

Almost none of that volume is needed. This script collapses the layer and head axes
for the per-variant exports - T8 compares offsets, not heads - while keeping layer and
head resolution in the exports that are averaged over variants, which are small enough
to keep whole. Padding offsets are excluded using the stored ``DNA_Valid`` and
``Protein_Valid`` flags rather than silently averaged in. The result is tens of MB.

Usage, from the repository root::

    python controllers/37_attention_reduction_export.py --dry-run
    python controllers/37_attention_reduction_export.py

Environment variables:

``TRIMVPP_SHARED_DIR``      folder holding the attention Parquet files and the JSON,
                            default ``<repo>/shared``
``TRIMVPP_T8_OUTPUT_DIR``   where to write, default ``<repo>/experiments/t8_attention_export``
``TRIMVPP_T8_BATCH``        rows decoded at a time, default 256

Copy back every file in the output folder; together they are far smaller than one
seed of the input. No GPU and no checkpoint is needed - this only reads Parquet.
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

SHARED_DIR = Path(os.environ.get("TRIMVPP_SHARED_DIR", str(REPO / "shared"))).resolve()
OUTPUT_DIR = Path(os.environ.get(
    "TRIMVPP_T8_OUTPUT_DIR", str(REPO / "experiments" / "t8_attention_export"))).resolve()
BATCH = int(os.environ.get("TRIMVPP_T8_BATCH", "256"))
MANIFEST = "attention_test_full.json"
TENSORS = ("AF_to_Protein", "Protein_to_DNA", "Protein_to_Tabular")
VALID = {"AF_to_Protein": (None, "Protein_Valid"),
         "Protein_to_DNA": ("Protein_Valid", "DNA_Valid"),
         "Protein_to_Tabular": ("Protein_Valid", None)}


def manifest() -> dict:
    path = SHARED_DIR / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Set TRIMVPP_SHARED_DIR.")
    return json.loads(path.read_text(encoding="utf-8"))


def _decode(column: pd.Series, shape: tuple[int, ...]) -> np.ndarray:
    """Flat float16 lists -> ``(rows, *shape)`` float32."""
    stacked = np.stack([np.asarray(value, dtype=np.float32) for value in column])
    expected = int(np.prod(shape))
    if stacked.shape[1] != expected:
        raise ValueError(f"Expected {expected} values per row, found {stacked.shape[1]}.")
    return stacked.reshape(len(stacked), *shape)


def _mask(frame: pd.DataFrame, name: str | None, length: int) -> np.ndarray:
    if name is None:
        return np.ones((len(frame), length), dtype=bool)
    mask = np.stack([np.asarray(value, dtype=bool) for value in frame[name]])
    if mask.shape[1] != length:
        raise ValueError(f"{name} has {mask.shape[1]} flags, expected {length}.")
    return mask


def _masked_mean(values: np.ndarray, axis: int, mask: np.ndarray) -> np.ndarray:
    """Mean over ``axis`` using a per-row boolean mask broadcast onto that axis."""
    shape = [1] * values.ndim
    shape[0], shape[axis] = mask.shape
    weights = mask.reshape(shape).astype(np.float32)
    total = (values * weights).sum(axis=axis)
    count = np.broadcast_to(weights, values.shape).sum(axis=axis)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def reduce_seed(path: Path, fields: dict, offsets: list[int], tabular: list[str]):
    """Stream one seed and return the per-variant tables and the variant-averaged tensors."""
    import pyarrow.parquet as pq

    columns = ["Variant_ID", "True_Label", "Seed", "DNA_Valid", "Protein_Valid", *TENSORS]
    reader = pq.ParquetFile(path)
    present = set(reader.schema_arrow.names)
    missing = [name for name in columns if name not in present]
    if missing:
        raise KeyError(f"{path.name} is missing columns: {missing}")

    per_variant, totals, counts = [], {}, {}
    rows = 0
    for batch in reader.iter_batches(batch_size=BATCH, columns=columns):
        frame = batch.to_pandas()
        rows += len(frame)
        protein_valid = _mask(frame, "Protein_Valid", len(offsets))
        dna_valid = _mask(frame, "DNA_Valid", len(offsets))
        record = pd.DataFrame({
            "Variant_ID": frame["Variant_ID"].astype(str),
            "True_Label": frame["True_Label"].to_numpy(),
            "Seed": frame["Seed"].to_numpy(),
        })

        for name in TENSORS:
            shape = tuple(fields[name]["shape"])
            values = _decode(frame[name], shape)
            # Variant-averaged tensor: layer and head resolution is cheap to keep here.
            totals[name] = totals.get(name, 0) + np.nan_to_num(values).sum(axis=0)
            counts[name] = counts.get(name, 0) + len(values)
            # Per-variant: collapse layer and head, then the axis T8 does not compare.
            collapsed = values.mean(axis=(1, 2))  # (rows, query, key)
            if name == "AF_to_Protein":
                # Average the two AF queries: one weight per protein offset.
                weights = collapsed.mean(axis=1)
                for index, offset in enumerate(offsets):
                    record[f"af_to_protein_{offset:+d}"] = np.where(
                        protein_valid[:, index], weights[:, index], np.nan)
            elif name == "Protein_to_DNA":
                # For each protein query offset, how much it attends to DNA overall.
                marginal = _masked_mean(collapsed, axis=2, mask=dna_valid)
                for index, offset in enumerate(offsets):
                    record[f"protein_to_dna_{offset:+d}"] = np.where(
                        protein_valid[:, index], marginal[:, index], np.nan)
            else:
                # For each tabular feature, averaged over the valid protein queries.
                marginal = _masked_mean(collapsed, axis=1, mask=protein_valid)
                for index, feature in enumerate(tabular):
                    record[f"protein_to_tabular__{feature}"] = marginal[:, index]
        per_variant.append(record)

    averaged = {name: totals[name] / counts[name] for name in TENSORS}
    return pd.concat(per_variant, ignore_index=True), averaged, rows


def long_form(averaged: dict, seed: int, fields: dict, offsets: list[int], tabular: list[str]):
    """The variant-averaged tensors as tidy rows, layer and head kept."""
    rows = []
    labels = {"AF_to_Protein": (fields["AF_to_Protein"]["queries"], offsets),
              "Protein_to_DNA": (offsets, offsets),
              "Protein_to_Tabular": (offsets, tabular)}
    for name, values in averaged.items():
        queries, keys = labels[name]
        layers, heads = values.shape[0], values.shape[1]
        for layer in range(layers):
            for head in range(heads):
                block = values[layer, head]
                for q_index, query in enumerate(queries):
                    for k_index, key in enumerate(keys):
                        rows.append((seed, name, layer + 1, head, str(query), str(key),
                                     float(block[q_index, k_index])))
    return pd.DataFrame(rows, columns=["Seed", "tensor", "layer", "head", "query", "key",
                                       "weight"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="check the files and report sizes, then stop")
    parser.add_argument("--seeds", default="", help="comma-separated subset of seeds")
    arguments = parser.parse_args()

    meta = manifest()
    fields = meta["fields"]
    offsets = list(fields["Protein_to_DNA"]["queries"])
    tabular = list(fields["Protein_to_Tabular"]["keys"])
    files = {entry["seed"]: SHARED_DIR / entry["file"] for entry in meta["files"]}
    if arguments.seeds:
        wanted = {int(seed) for seed in arguments.seeds.split(",")}
        files = {seed: path for seed, path in files.items() if seed in wanted}

    print(f"[=] Shared dir  {SHARED_DIR}")
    print(f"[=] Output      {OUTPUT_DIR}")
    print(f"[=] Axis order  {meta['axis_order']}, dtype {meta['dtype']}, "
          f"{meta['variants_per_seed']:,} variants per seed")
    total = 0
    for seed, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found.")
        size = path.stat().st_size
        total += size
        print(f"    seed {seed}: {path.name} ({size / 1e6:,.0f} MB)")
    print(f"[=] Input total {total / 1e9:.2f} GB")
    if arguments.dry_run:
        print("[=] Dry run complete; nothing was read beyond the headers.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_variant, long_rows = [], []
    for seed, path in files.items():
        print(f"[*] Reducing seed {seed} ...")
        record, averaged, rows = reduce_seed(path, fields, offsets, tabular)
        if rows != meta["variants_per_seed"]:
            raise ValueError(f"seed {seed}: read {rows:,} rows, manifest says "
                             f"{meta['variants_per_seed']:,}.")
        per_variant.append(record)
        long_rows.append(long_form(averaged, seed, fields, offsets, tabular))
        print(f"    {rows:,} variants reduced")

    variants = pd.concat(per_variant, ignore_index=True)
    variants.to_parquet(OUTPUT_DIR / "attention_per_variant.parquet", index=False)
    averaged_frame = pd.concat(long_rows, ignore_index=True)
    averaged_frame.to_parquet(OUTPUT_DIR / "attention_mean_by_layer_head.parquet", index=False)
    (OUTPUT_DIR / "reduction_manifest.json").write_text(json.dumps({
        "source": str(SHARED_DIR), "seeds": sorted(files), "offsets": offsets,
        "tabular_features": tabular, "axis_order": meta["axis_order"],
        "per_variant_reduction": {
            "af_to_protein_<offset>": "mean over layer, head and the two AF queries; "
                                      "NaN where Protein_Valid is false",
            "protein_to_dna_<offset>": "mean over layer, head and the valid DNA keys; "
                                       "NaN where Protein_Valid is false",
            "protein_to_tabular__<feature>": "mean over layer, head and the valid protein queries",
        },
        "mean_by_layer_head": "mean over variants only; layer, head, query and key kept",
    }, indent=2), encoding="utf-8")

    for name in ("attention_per_variant.parquet", "attention_mean_by_layer_head.parquet"):
        size = (OUTPUT_DIR / name).stat().st_size
        print(f"[=] {name}: {size / 1e6:,.1f} MB")
    print(f"[=] Copy the whole folder back: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
