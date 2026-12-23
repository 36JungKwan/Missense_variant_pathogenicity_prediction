"""R3 (new) - how independent the four evaluation cohorts really are.

The capstone and the conference paper describe ClinVar HQ, ProteinGym and
UniProt as independent benchmarks. Chromosome-wise splitting keeps the training
variants out, but it does nothing about three other routes by which a benchmark
can repeat the held-out test set or the training proteins:

1. the same variant appearing in two cohorts;
2. the same protein position, scored on a different alternative allele;
3. a different protein that is homologous to a training protein, so that the
   protein language model and the latent-geometry neighbourhood have already
   seen the fold.

This controller measures all three, then recomputes the headline metrics on the
subset of each benchmark that is disjoint from the held-out test set, which is
the number a reviewer will ask for. Homology is screened with 5-mer containment
between protein sequences and every pair above the screen is confirmed with a
global pairwise alignment identity (Biopython), which reproduces what an MMseqs2
run would be used for here without adding a binary dependency.

Outputs: ``experiments/journal_dec2026/R3_independence/``.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J

SEQUENCE_FILES = {
    "train1": "clinvar_dbsnp_train_val_test/train/train1_full_seq_final.parquet",
    "train2": "clinvar_dbsnp_train_val_test/train/train2_full_seq_final.parquet",
    "train3": "clinvar_dbsnp_train_val_test/train/train3_full_seq_final.parquet",
    "val": "clinvar_dbsnp_train_val_test/val/val_full_seq_final.parquet",
    "Test": "clinvar_dbsnp_train_val_test/test/test_full_seq_after_vep_final.parquet",
    "ClinVarHQ": "benchmark_test/after_vep/clinvarhq_full_seq_after_vep_final.parquet",
    "ProteinGym": "benchmark_test/after_vep/proteingym_full_seq_after_vep_final.parquet",
    "UniProt": "benchmark_test/after_vep/uniprot_full_seq_after_vep_final.parquet",
}
TRAINING = ("train1", "train2", "train3", "val")
KMER = 5
TOP_CANDIDATES = 10
IDENTITY_REPORT = 0.30
MAX_ALIGNMENTS = 30_000


def cohort(name: str) -> pd.DataFrame:
    path = J.ANNOTATION_DIR / SEQUENCE_FILES[name]
    columns = ["Variant_ID", "Label", "SYMBOL", "Protein_position", "Amino_acids", "prot_ref_seq"]
    import pyarrow.parquet as pq
    available = set(pq.ParquetFile(path).schema_arrow.names)
    frame = pd.read_parquet(path, columns=[c for c in columns if c in available])
    frame["Variant_ID"] = frame["Variant_ID"].astype(str)
    frame["position_key"] = (frame["SYMBOL"].astype(str) + ":"
                             + frame["Protein_position"].astype(str).str.split("-").str[0])
    frame["cohort"] = name
    return frame


def overlap_tables(cohorts: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for left, right in combinations(cohorts, 2):
        a, b = cohorts[left], cohorts[right]
        shared = set(a["Variant_ID"]) & set(b["Variant_ID"])
        shared_positions = set(a["position_key"]) & set(b["position_key"])
        shared_genes = set(a["SYMBOL"].dropna()) & set(b["SYMBOL"].dropna())
        agreement = np.nan
        if shared:
            labels = (a.loc[a["Variant_ID"].isin(shared), ["Variant_ID", "Label"]]
                      .merge(b.loc[b["Variant_ID"].isin(shared), ["Variant_ID", "Label"]],
                             on="Variant_ID", suffixes=("_left", "_right")))
            agreement = float(labels["Label_left"].eq(labels["Label_right"]).mean())
        rows.append(dict(
            cohort_a=left, cohort_b=right, n_a=len(a), n_b=len(b),
            shared_variants=len(shared),
            share_of_b=len(shared) / len(b) if len(b) else np.nan,
            shared_positions=len(shared_positions),
            position_share_of_b=len(shared_positions) / b["position_key"].nunique(),
            shared_genes=len(shared_genes),
            gene_share_of_b=len(shared_genes) / b["SYMBOL"].nunique(),
            label_agreement_on_shared=agreement,
        ))
    pairwise = pd.DataFrame(rows)

    training_ids = set().union(*[set(cohorts[name]["Variant_ID"]) for name in TRAINING])
    training_positions = set().union(*[set(cohorts[name]["position_key"]) for name in TRAINING])
    training_genes = set().union(*[set(cohorts[name]["SYMBOL"].dropna()) for name in TRAINING])
    test_ids = set(cohorts["Test"]["Variant_ID"])
    rows = []
    for name in J.DATASETS:
        frame = cohorts[name]
        rows.append(dict(
            cohort=name, n=len(frame),
            in_training_variants=int(frame["Variant_ID"].isin(training_ids).sum()),
            in_training_positions=int(frame["position_key"].isin(training_positions).sum()),
            in_training_genes=int(frame["SYMBOL"].isin(training_genes).sum()),
            in_test_variants=int(frame["Variant_ID"].isin(test_ids).sum()) if name != "Test" else len(frame),
        ))
    return pairwise, pd.DataFrame(rows)


STANDARD_AA = set("ARNDCQEGHILKMFPSTWYV")


def _sanitise(sequence: str) -> str:
    """Keep the 20 standard residues; AlphaFold-free entries carry U, X or stop codons."""
    return "".join(letter for letter in sequence.upper() if letter in STANDARD_AA)


def protein_sequences(cohorts: dict[str, pd.DataFrame], names: tuple[str, ...]) -> dict[str, str]:
    sequences: dict[str, str] = {}
    for name in names:
        frame = cohorts[name]
        if "prot_ref_seq" not in frame:
            continue
        for gene, sequence in zip(frame["SYMBOL"], frame["prot_ref_seq"]):
            if isinstance(sequence, str) and len(sequence) >= 50:
                key = str(gene)
                if key not in sequences or len(sequence) > len(sequences[key]):
                    sequences[key] = _sanitise(sequence)
    return sequences


def homology(train_sequences: dict[str, str], query_sequences: dict[str, str]) -> pd.DataFrame:
    """5-mer containment screen, then global alignment identity for the screened pairs."""
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "global"

    train_kmers = {gene: {sequence[i:i + KMER] for i in range(len(sequence) - KMER + 1)}
                   for gene, sequence in train_sequences.items()}
    index: dict[str, set[str]] = {}
    for gene, kmers in train_kmers.items():
        for kmer in kmers:
            index.setdefault(kmer, set()).add(gene)

    rows, alignments = [], 0
    for query, sequence in query_sequences.items():
        kmers = {sequence[i:i + KMER] for i in range(len(sequence) - KMER + 1)}
        if not kmers:
            continue
        counts: dict[str, int] = {}
        for kmer in kmers:
            for gene in index.get(kmer, ()):  # noqa: PLC0206 - set of candidate genes
                counts[gene] = counts.get(gene, 0) + 1
        candidates = [(gene, hits / len(kmers)) for gene, hits in counts.items() if gene != query]
        # Gene name breaks ties so the screen does not depend on set iteration order,
        # which Python randomises per process (PYTHONHASHSEED) and which otherwise
        # moves a handful of borderline pairs in and out between runs.
        candidates.sort(key=lambda item: (-item[1], item[0]))
        for gene, containment in candidates[:TOP_CANDIDATES]:
            if alignments >= MAX_ALIGNMENTS:
                break
            target = train_sequences[gene]
            if min(len(sequence), len(target)) < 50:
                continue
            alignments += 1
            alignment = aligner.align(sequence, target)[0]
            matches = sum(1 for a, b in zip(*alignment) if a == b and a != "-")
            identity = matches / min(len(sequence), len(target))
            if identity >= IDENTITY_REPORT:
                rows.append(dict(query_gene=query, train_gene=gene, containment=containment,
                                 identity=identity, query_length=len(sequence),
                                 train_length=len(target)))
    print(f"  alignments computed: {alignments}")
    return pd.DataFrame(rows)


def main() -> None:
    out = J.output_dir("R3_independence")
    cohorts = {name: cohort(name) for name in SEQUENCE_FILES}
    pairwise, versus_training = overlap_tables(cohorts)
    pairwise.round(6).to_csv(out / "pairwise_overlap.csv", index=False)
    versus_training.to_csv(out / "overlap_with_training_and_test.csv", index=False)

    print("Protein homology screen")
    train_sequences = protein_sequences(cohorts, TRAINING)
    homology_rows = []
    for name in J.DATASETS:
        query = protein_sequences(cohorts, (name,))
        frame = homology(train_sequences, query)
        homology_rows.append(frame.assign(cohort=name))
        print(f"  {name}: {len(query)} proteins, {len(frame)} homologous pairs >= "
              f"{IDENTITY_REPORT:.0%} identity")
    homologous = pd.concat(homology_rows, ignore_index=True)
    homologous.round(6).to_csv(out / "protein_homology_pairs.csv", index=False)

    # --- Metrics on the subset of each benchmark that is disjoint from Held-out Test -----
    full = J.full_predictions()
    test_ids = set(cohorts["Test"]["Variant_ID"])
    homologous_genes = set(homologous["query_gene"])
    rows = []
    for dataset in J.DATASETS:
        ensemble = J.ensemble(full.loc[full["Dataset"].eq(dataset)])
        annotation = J.annotations(dataset, ("Variant_ID", "SYMBOL"))
        merged = ensemble.merge(annotation, on="Variant_ID", validate="one_to_one")
        subsets = {
            "all": merged,
            "disjoint_from_test": merged.loc[~merged["Variant_ID"].isin(test_ids)],
            "no_homologous_protein": merged.loc[~merged["SYMBOL"].isin(homologous_genes)],
            "disjoint_and_non_homologous": merged.loc[
                ~merged["Variant_ID"].isin(test_ids) & ~merged["SYMBOL"].isin(homologous_genes)],
        }
        for subset_name, subset in subsets.items():
            if subset.empty:
                continue
            if subset["Label"].nunique() < 2:
                # Keep the row so the reader sees why the subset carries no metric.
                rows.append(dict(dataset=dataset, subset=subset_name, n=len(subset),
                                 n_positive=int(subset["Label"].sum()),
                                 n_negative=int(subset["Label"].eq(0).sum()),
                                 MCC=np.nan, Sensitivity=np.nan, Specificity=np.nan,
                                 AUROC=np.nan, AUPRC=np.nan))
                continue
            rows.append(dict(dataset=dataset, subset=subset_name,
                             **J.classification_metrics(subset["Label"], subset["score"],
                                                        J.ENSEMBLE_THRESHOLD)))
    metrics = pd.DataFrame(rows)
    metrics.round(6).to_csv(out / "metrics_on_independent_subsets.csv", index=False)
    _figure(versus_training, metrics, out / "benchmark_independence.png")

    lines = ["# R3 - independence of the evaluation cohorts", "",
             "## Pairwise overlap between cohorts and splits", "",
             pairwise.loc[pairwise["shared_variants"].gt(0)
                          | pairwise["shared_positions"].gt(0)]
             .round(4).to_markdown(index=False), "",
             "## Each benchmark against the training splits and the held-out test set", "",
             versus_training.to_markdown(index=False), "",
             f"## Proteins homologous to a training protein (>= {IDENTITY_REPORT:.0%} identity)", "",
             (homologous.groupby("cohort").agg(pairs=("identity", "size"),
                                               genes=("query_gene", "nunique"),
                                               max_identity=("identity", "max"))
              .round(4).to_markdown() if not homologous.empty else "none found"), "",
             "## Headline metrics on independent subsets", "",
             metrics.round(4).to_markdown(index=False), ""]
    (out / "R3_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"R3 written to {out}")


def _figure(versus_training: pd.DataFrame, metrics: pd.DataFrame, path: Path) -> None:
    """Left: how much of each benchmark repeats the held-out test set.

    Right: the headline MCC once that overlap - and the homologous proteins -
    are removed, which is the number a reviewer asks for.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmarks = [name for name in J.DATASETS if name != "Test"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    share = versus_training.set_index("cohort").loc[benchmarks]
    positions = np.arange(len(benchmarks))
    left.bar(positions, 100 * share["in_test_variants"] / share["n"], 0.5, color="#1b4965")
    for x, (overlap, total) in enumerate(zip(share["in_test_variants"], share["n"])):
        left.text(x, 100 * overlap / total + 1.5, f"{overlap}/{total}",
                  ha="center", fontsize=8)
    left.set_xticks(positions)
    left.set_xticklabels(benchmarks)
    left.set_ylabel("% of the benchmark also in Held-out Test")
    left.set_ylim(0, 105)
    left.grid(alpha=0.25, axis="y", linewidth=0.5)
    left.set_title("Overlap with the held-out test set", fontsize=10)

    subsets = {"all": "#1b4965", "disjoint_from_test": "#c1666b",
               "no_homologous_protein": "#9ec5ab",
               "disjoint_and_non_homologous": "#e0a458"}
    positions = np.arange(len(J.DATASETS))
    for offset, (subset, colour) in enumerate(subsets.items()):
        values = [
            metrics.loc[metrics["dataset"].eq(dataset) & metrics["subset"].eq(subset), "MCC"]
            .astype(float).mean()
            for dataset in J.DATASETS
        ]
        right.bar(positions + (offset - 1.5) * 0.2, values, 0.2, color=colour,
                  label=subset.replace("_", " "))
    right.set_xticks(positions)
    right.set_xticklabels(J.DATASETS)
    right.set_ylabel("MCC (5-seed ensemble)")
    right.set_ylim(0, 1.15)  # headroom so the legend never sits on a bar
    right.grid(alpha=0.25, axis="y", linewidth=0.5)
    right.legend(fontsize=7, frameon=False, ncol=2)
    right.set_title("Headline MCC on the independent subsets", fontsize=10)

    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
