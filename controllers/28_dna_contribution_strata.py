"""T5 - where the DNA branch actually contributes.

Removing the nucleotide-language-model branch costs about 0.004 MCC on the
held-out test set, which is why the multi-modal claim is weak. The question this
controller answers is not how large that average is but whether it hides a
subgroup in which the DNA branch matters: variants near exon boundaries, at
particular codon positions, in CpG context, or in GC-rich windows.

Two models are compared variant by variant, both trained in the same ablation
round with the five planned seeds:

* ``Full`` - CrossAttention_ThreeModalities / MLP / B_with_geometry;
* ``modality_ablation_Protein_Bio_SpliceAI_Geometry`` - the same model without
  the DNA branch.

For every stratum the controller reports, per seed, MCC of both models and the
mean per-variant log-loss difference (no-DNA minus full, so positive means the
DNA branch helps), then aggregates to mean +/- SD over seeds and flags strata
whose mean Delta MCC exceeds two seed-level standard deviations.

Strata: codon position of the substituted base, transition vs transversion, CpG
context, distance from the variant to the nearest exon boundary of its VEP
transcript (Ensembl REST, cached), and GC content of the 100 bp window centred
on the variant. SpliceAI delta strata need the SpliceAI VCF, which lives on the
training machine; they are left to a server-side rerun.

Outputs: ``experiments/journal_dec2026/T5_dna_strata/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J
from tools.ensembl_exons import distance_to_boundary, exon_table

PURINES, PYRIMIDINES = {"A", "G"}, {"C", "T"}
EXON_BINS = [0, 3, 10, 50, np.inf]
EXON_LABELS = ["1-3 bp", "4-10 bp", "11-50 bp", ">50 bp"]
GC_BINS = [0, 0.35, 0.45, 0.55, 1.01]
GC_LABELS = ["<35%", "35-45%", "45-55%", ">55%"]
SEQUENCE_FILES = {
    "Test": "clinvar_dbsnp_train_val_test/test/test_full_seq_after_vep_final.parquet",
    "ClinVarHQ": "benchmark_test/after_vep/clinvarhq_full_seq_after_vep_final.parquet",
    "ProteinGym": "benchmark_test/after_vep/proteingym_full_seq_after_vep_final.parquet",
    "UniProt": "benchmark_test/after_vep/uniprot_full_seq_after_vep_final.parquet",
}


def codon_position(codons: pd.Series) -> pd.Series:
    """Position (1-3) of the substituted base inside the codon, from VEP's Codons."""
    reference = codons.str.split("/").str[0]

    def position(value: object) -> float:
        if not isinstance(value, str) or len(value) != 3:
            return float("nan")
        upper = [index for index, letter in enumerate(value) if letter.isupper()]
        return float(upper[0] + 1) if len(upper) == 1 else float("nan")

    return reference.map(position)


def sequence_context(dataset: str) -> pd.DataFrame:
    """CpG context and GC content from the stored 601 bp reference window."""
    path = J.ANNOTATION_DIR / SEQUENCE_FILES[dataset]
    frame = pd.read_parquet(path, columns=["Variant_ID", "ref_seq"])
    frame["Variant_ID"] = frame["Variant_ID"].astype(str)
    centre = frame["ref_seq"].str.len().floordiv(2)
    sequences = frame["ref_seq"].str.upper()
    frame["centre_base"] = [sequence[index] for sequence, index in zip(sequences, centre)]
    frame["previous_base"] = [sequence[index - 1] for sequence, index in zip(sequences, centre)]
    frame["next_base"] = [sequence[index + 1] for sequence, index in zip(sequences, centre)]
    window = [sequence[index - 50:index + 51] for sequence, index in zip(sequences, centre)]
    frame["gc_content"] = [
        (piece.count("G") + piece.count("C")) / len(piece) if piece else np.nan for piece in window
    ]
    return frame.drop(columns="ref_seq")


def build_strata(dataset: str, cache: Path) -> pd.DataFrame:
    annotation = J.annotations(dataset, ("Variant_ID", "Codons", "Feature", "Label", "SYMBOL"))
    parts = J.variant_parts(annotation["Variant_ID"])
    frame = pd.concat([annotation.reset_index(drop=True), parts], axis=1)
    frame = frame.merge(sequence_context(dataset), on="Variant_ID", how="left", validate="one_to_one")

    reference_matches = frame["centre_base"].eq(frame["ref"])
    frame["reference_base_matches_window"] = reference_matches

    frame["codon_position"] = codon_position(frame["Codons"]).map(
        {1.0: "codon 1", 2.0: "codon 2", 3.0: "codon 3"}).fillna("unknown")
    frame["substitution_type"] = np.where(
        (frame["ref"].isin(PURINES) & frame["alt"].isin(PURINES))
        | (frame["ref"].isin(PYRIMIDINES) & frame["alt"].isin(PYRIMIDINES)),
        "transition", "transversion")
    frame["cpg_context"] = np.where(
        ((frame["ref"].eq("C") & frame["next_base"].eq("G"))
         | (frame["ref"].eq("G") & frame["previous_base"].eq("C"))), "CpG", "non-CpG")
    frame["gc_window"] = pd.cut(frame["gc_content"], bins=GC_BINS, labels=GC_LABELS,
                                include_lowest=True).astype(str)

    records = exon_table(frame["Feature"].dropna().unique().tolist(), cache)
    frame["transcript_strand"] = frame["Feature"].map(
        lambda transcript: {1: "plus strand", -1: "minus strand"}.get(
            (records.get(transcript) or {}).get("strand"), "unknown strand"))
    # VEP's Codons field carries the substituted base in transcript orientation. Comparing it
    # with the allele stored in Variant_ID detects cohorts whose REF/ALT were written on the
    # transcript strand instead of the genomic plus strand, which silently corrupts alt_seq.
    complement = {"A": "T", "T": "A", "C": "G", "G": "C"}
    codon_base = frame["Codons"].str.split("/").str[0].map(
        lambda value: next((letter for letter in value if letter.isupper()), None)
        if isinstance(value, str) else None)
    expected = np.where(frame["transcript_strand"].eq("minus strand"),
                        frame["ref"].map(complement), frame["ref"])
    frame["allele_orientation"] = np.where(codon_base.to_numpy() == expected,
                                           "consistent", "inconsistent")

    distances, kinds = [], []
    for transcript, position in zip(frame["Feature"], frame["pos"]):
        record = records.get(transcript) or {}
        distance, kind = distance_to_boundary(int(position), record)
        distances.append(distance)
        kinds.append(kind)
    frame["exon_boundary_distance"] = distances
    frame["exon_position_kind"] = kinds
    frame["exon_boundary_bin"] = pd.cut(frame["exon_boundary_distance"], bins=EXON_BINS,
                                        labels=EXON_LABELS).astype(str)
    frame.loc[frame["exon_position_kind"].ne("exonic"), "exon_boundary_bin"] = "not_in_exon_model"
    return frame


def log_loss_per_variant(probability: pd.Series, label: pd.Series) -> pd.Series:
    clipped = probability.clip(1e-7, 1 - 1e-7)
    return -(label * np.log(clipped) + (1 - label) * np.log(1 - clipped))


def main() -> None:
    out = J.output_dir("T5_dna_strata")
    cache = out / "ensembl_exons.json"
    full = J.full_predictions()
    no_dna = J.ablation_predictions(J.NO_DNA)

    strata_columns = ["codon_position", "substitution_type", "cpg_context",
                      "gc_window", "exon_boundary_bin", "transcript_strand",
                      "allele_orientation"]
    rows, audit = [], []
    for dataset in J.DATASETS:
        print(f"[{dataset}] building strata")
        strata = build_strata(dataset, cache)
        audit.append(dict(
            dataset=dataset, n=len(strata),
            window_reference_mismatch=int((~strata["reference_base_matches_window"]).sum()),
            unknown_codon_position=int(strata["codon_position"].eq("unknown").sum()),
            not_in_exon_model=int(strata["exon_boundary_bin"].eq("not_in_exon_model").sum()),
            allele_orientation_inconsistent=int(strata["allele_orientation"].eq("inconsistent").sum()),
            min_exon_boundary_distance=float(np.nanmin(strata["exon_boundary_distance"])),
        ))
        paired = (full.loc[full["Dataset"].eq(dataset)]
                  .merge(no_dna.loc[no_dna["Dataset"].eq(dataset)],
                         on=["Dataset", "Variant_ID", "Label", "Seed"],
                         suffixes=("_full", "_nodna"), validate="one_to_one")
                  .merge(strata[["Variant_ID", *strata_columns]], on="Variant_ID", validate="many_to_one"))
        if len(paired) != len(full.loc[full["Dataset"].eq(dataset)]):
            raise ValueError(f"{dataset}: prediction/stratum join lost rows")
        paired["logloss_full"] = log_loss_per_variant(paired["Probability_Pathogenic_full"], paired["Label"])
        paired["logloss_nodna"] = log_loss_per_variant(paired["Probability_Pathogenic_nodna"], paired["Label"])
        paired["delta_logloss"] = paired["logloss_nodna"] - paired["logloss_full"]

        for column in strata_columns:
            for (stratum, seed), group in paired.groupby([column, "Seed"]):
                rows.append(dict(
                    dataset=dataset, stratum_type=column, stratum=str(stratum), seed=seed,
                    n=len(group), n_positive=int(group["Label"].sum()),
                    mcc_full=J.mcc(group["Label"], group["Prediction_full"]),
                    mcc_nodna=J.mcc(group["Label"], group["Prediction_nodna"]),
                    delta_mcc=J.mcc(group["Label"], group["Prediction_full"])
                    - J.mcc(group["Label"], group["Prediction_nodna"]),
                    delta_logloss=float(group["delta_logloss"].mean()),
                ))

    seed_frame = pd.DataFrame(rows)
    summary = (seed_frame.groupby(["dataset", "stratum_type", "stratum"])
               .agg(n=("n", "first"), n_positive=("n_positive", "first"),
                    mcc_full=("mcc_full", "mean"), mcc_nodna=("mcc_nodna", "mean"),
                    delta_mcc_mean=("delta_mcc", "mean"), delta_mcc_sd=("delta_mcc", "std"),
                    delta_logloss_mean=("delta_logloss", "mean"),
                    delta_logloss_sd=("delta_logloss", "std"))
               .reset_index())
    summary["dna_helps_beyond_2sd"] = (
        summary["delta_mcc_mean"].abs() > 2 * summary["delta_mcc_sd"].replace(0, np.nan)
    ) & summary["delta_mcc_mean"].gt(0)
    summary["dna_hurts_beyond_2sd"] = (
        summary["delta_mcc_mean"].abs() > 2 * summary["delta_mcc_sd"].replace(0, np.nan)
    ) & summary["delta_mcc_mean"].lt(0)

    seed_frame.to_csv(out / "dna_strata_by_seed.csv", index=False)
    summary.round(6).to_csv(out / "dna_strata_summary.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "stratum_audit.csv", index=False)
    _figure(summary, out / "delta_mcc_by_stratum.png")

    lines = ["# T5 - subgroups in which the DNA branch changes the decision", "",
             "Delta MCC = MCC(full) - MCC(no DNA branch); Delta log-loss = log-loss(no DNA) -",
             "log-loss(full). Positive values mean the DNA branch helps. SD is over the five seeds.", "",
             "## Stratum construction audit", "", pd.DataFrame(audit).to_markdown(index=False), ""]
    for dataset in J.DATASETS:
        part = summary.loc[summary["dataset"].eq(dataset)]
        lines += [f"## {dataset}", "",
                  part[["stratum_type", "stratum", "n", "n_positive", "mcc_full", "mcc_nodna",
                        "delta_mcc_mean", "delta_mcc_sd", "delta_logloss_mean",
                        "dna_helps_beyond_2sd", "dna_hurts_beyond_2sd"]]
                  .round(4).to_markdown(index=False), ""]
    (out / "T5_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"T5 written to {out}")


def _figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    types = summary["stratum_type"].unique().tolist()
    figure, axes = plt.subplots(len(types), 1, figsize=(9, 2.1 * len(types)), sharex=False)
    colors = {"Test": "#1b4965", "ClinVarHQ": "#5fa8d3", "ProteinGym": "#c1666b", "UniProt": "#e0a458"}
    for axis, stratum_type in zip(np.atleast_1d(axes), types):
        part = summary.loc[summary["stratum_type"].eq(stratum_type)]
        labels = sorted(part["stratum"].unique())
        positions = np.arange(len(labels))
        width = 0.2
        for offset, dataset in enumerate(J.DATASETS):
            values = (part.loc[part["dataset"].eq(dataset)].set_index("stratum")
                      .reindex(labels)[["delta_mcc_mean", "delta_mcc_sd"]])
            axis.bar(positions + (offset - 1.5) * width, values["delta_mcc_mean"].to_numpy(dtype=float),
                     width, yerr=values["delta_mcc_sd"].to_numpy(dtype=float), capsize=1.5,
                     color=colors[dataset], label=dataset if axis is np.atleast_1d(axes)[0] else None,
                     error_kw={"linewidth": 0.6})
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=7)
        axis.set_ylabel(stratum_type, fontsize=8)
        axis.grid(alpha=0.2, axis="y", linewidth=0.5)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, ncol=4)
    figure.suptitle("Delta MCC from removing the DNA branch, by stratum", y=1.0)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
