"""T7 - performance against AlphaFold structural context and Pfam domains.

The capstone ranks variants without ever asking where in the protein the model
is right. This controller attaches, to every evaluated variant, the AlphaFold
model confidence at that residue (pLDDT), its relative solvent accessibility
(buried when RSA < 0.2), its secondary structure and whether it falls inside a
Pfam domain, then compares TriMVPP, the retrained ``Drop_AF`` model, REVEL and
AlphaMissense inside each stratum.

The pre-registered question is whether the gap to AlphaMissense on ProteinGym
sits in the buried core, where a protein language model has the most structural
signal to exploit.

Quality controls: the amino acid in the AlphaFold model at ``Protein_position``
must equal the reference amino acid from VEP, and proteins that AlphaFold DB
splits into fragments (longer than 2,700 residues) are dropped and counted. Both
counts are reported, and every stratified metric uses only the variants that
pass.

Outputs: ``experiments/journal_dec2026/T7_structure/``. Structure downloads are
cached as per-residue CSVs, so a rerun makes no network calls.
"""

from __future__ import annotations

import sys
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import journal_data as J
from tools import structure_context as S
from tools.stats_utils import holm_adjust, paired_binary_bootstrap

PLDDT_BINS = [0, 50, 70, 90, 100.01]
PLDDT_LABELS = ["<50", "50-70", "70-90", ">90"]
BURIED_CUTOFF = 0.2
SOTA = {"REVEL": ("REVEL_score", 0.50, "ge"), "AlphaMissense": ("AlphaMissense_score", 0.564, "gt")}
N_BOOTSTRAP = 10_000


def protein_position(value: object) -> float:
    """VEP writes ranges such as '123-125' for multi-residue effects."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    text = str(value).split("-")[0].split("/")[0]
    try:
        return float(text)
    except ValueError:
        return float("nan")


def variant_structure(dataset: str, out: Path) -> pd.DataFrame:
    annotation = J.annotations(dataset, (
        "Variant_ID", "ENSP", "Protein_position", "Amino_acids", "SYMBOL", "Label",
        "REVEL_score", "AlphaMissense_score"))
    frame = annotation.copy()
    frame["protein_position"] = frame["Protein_position"].map(protein_position)
    frame["ref_aa"] = frame["Amino_acids"].astype(str).str.split("/").str[0]
    frame["alt_aa"] = frame["Amino_acids"].astype(str).str.split("/").str[-1]

    mapping = S.map_ensembl_proteins(frame["ENSP"].dropna().unique().tolist(),
                                     out / "uniprot_mapping.json")
    frame["accession"] = frame["ENSP"].map(lambda value: (mapping.get(value) or {}).get("accession"))
    frame["uniprot_length"] = frame["ENSP"].map(
        lambda value: (mapping.get(value) or {}).get("length"))
    return frame


def attach_residue_features(frame: pd.DataFrame, out: Path) -> pd.DataFrame:
    residues_dir = out / "residues"
    pfam_cache = out / "pfam.json"
    accessions = sorted(frame["accession"].dropna().unique())
    tables, failures = {}, {}
    for index, accession in enumerate(accessions, start=1):
        if index % 100 == 0:
            print(f"  structures {index}/{len(accessions)}")
        try:
            tables[accession] = S.residue_table(accession, residues_dir)
        except (urllib.error.HTTPError, FileNotFoundError, KeyError, ValueError) as error:
            failures[accession] = type(error).__name__
    domains = {}
    for index, accession in enumerate(sorted(tables), start=1):
        if index % 200 == 0:
            print(f"  pfam {index}/{len(tables)}")
        try:
            domains[accession] = S.pfam_domains(accession, pfam_cache)
        except (urllib.error.HTTPError, ValueError):
            domains[accession] = []

    merged = []
    for accession, group in frame.groupby("accession", dropna=True):
        table = tables.get(accession)
        if table is None:
            group = group.assign(structure_status=failures.get(accession, "download_failed"))
            merged.append(group)
            continue
        lookup = table.set_index("residue_number")
        group = group.copy()
        positions = group["protein_position"]
        group["plddt"] = positions.map(lookup["plddt"])
        group["rsa"] = positions.map(lookup["rsa"])
        group["secondary_structure"] = positions.map(lookup["secondary_structure"])
        group["model_aa"] = positions.map(lookup["residue_aa"])
        group["model_length"] = len(lookup)
        intervals = domains.get(accession, [])
        group["in_pfam_domain"] = positions.map(
            lambda position: any(interval["start"] <= position <= interval["end"]
                                 for interval in intervals) if np.isfinite(position) else np.nan)
        group["structure_status"] = np.where(
            group["model_aa"].isna(), "position_outside_model",
            np.where(group["model_aa"].eq(group["ref_aa"]), "ok", "reference_aa_mismatch"))
        group.loc[group["model_length"] > S.FRAGMENT_LENGTH_LIMIT, "structure_status"] = "fragmented"
        merged.append(group)
    unmapped = frame.loc[frame["accession"].isna()].assign(structure_status="no_uniprot_accession")
    return pd.concat([*merged, unmapped], ignore_index=True)


def model_calls(frame: pd.DataFrame, full: pd.DataFrame, drop_af: pd.DataFrame,
                dataset: str, drop_af_threshold: float) -> pd.DataFrame:
    frame = frame.merge(J.ensemble(full.loc[full["Dataset"].eq(dataset)])[["Variant_ID", "score"]]
                        .rename(columns={"score": "TriMVPP"}), on="Variant_ID", validate="one_to_one")
    frame = frame.merge(J.ensemble(drop_af.loc[drop_af["Dataset"].eq(dataset)])[["Variant_ID", "score"]]
                        .rename(columns={"score": "Drop_AF"}), on="Variant_ID", validate="one_to_one")
    frame["TriMVPP_call"] = frame["TriMVPP"].ge(J.ENSEMBLE_THRESHOLD).astype(float)
    frame["Drop_AF_call"] = frame["Drop_AF"].ge(drop_af_threshold).astype(float)
    for model, (column, cutoff, operator) in SOTA.items():
        score = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        frame[model] = score
        call = score.ge(cutoff) if operator == "ge" else score.gt(cutoff)
        frame[f"{model}_call"] = call.astype(float).where(score.notna())
    return frame


def main() -> None:
    out = J.output_dir("T7_structure")
    full = J.full_predictions()
    drop_af = J.ablation_predictions(J.DROP_AF)
    drop_af_threshold = _drop_af_threshold()

    models = ["TriMVPP", "Drop_AF", "REVEL", "AlphaMissense"]
    audit_rows, metric_rows, test_rows = [], [], []
    everything = []
    for dataset in J.DATASETS:
        print(f"[{dataset}] structural context")
        frame = attach_residue_features(variant_structure(dataset, out), out)
        frame = model_calls(frame, full, drop_af, dataset, drop_af_threshold)
        audit_rows.append(dict(dataset=dataset, n=len(frame),
                               **frame["structure_status"].value_counts().to_dict(),
                               n_accessions=int(frame["accession"].nunique())))
        usable = frame.loc[frame["structure_status"].eq("ok")].copy()
        usable["plddt_bin"] = pd.cut(usable["plddt"], bins=PLDDT_BINS, labels=PLDDT_LABELS).astype(str)
        usable["burial"] = np.where(usable["rsa"] < BURIED_CUTOFF, "buried", "exposed")
        usable["domain"] = np.where(usable["in_pfam_domain"].fillna(False), "in domain", "outside domain")
        usable["dataset"] = dataset
        everything.append(usable)

        for stratum_type in ("plddt_bin", "burial", "domain", "secondary_structure"):
            for stratum, group in usable.groupby(stratum_type):
                base = dict(dataset=dataset, stratum_type=stratum_type, stratum=str(stratum),
                            n=len(group), n_positive=int(group["Label"].sum()),
                            n_negative=int(group["Label"].eq(0).sum()))
                for model in models:
                    scored = group.dropna(subset=[model, f"{model}_call"])
                    metric_rows.append(dict(
                        base, model=model, n_scored=len(scored),
                        MCC=J.mcc(scored["Label"], scored[f"{model}_call"]),
                        AUROC=_auroc(scored["Label"], scored[model]),
                    ))
                for model in ("REVEL", "AlphaMissense"):
                    paired = group.dropna(subset=[f"{model}_call"])
                    if paired["Label"].nunique() < 2 or len(paired) < 30:
                        continue
                    result = paired_binary_bootstrap(paired["Label"], paired["TriMVPP_call"],
                                                     paired[f"{model}_call"], n_resamples=N_BOOTSTRAP)
                    test_rows.append(dict(base, model_b=model, metric="MCC", n_paired=len(paired),
                                          **result))

    combined = pd.concat(everything, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["p_holm"] = holm_adjust(tests["p_value"])
    audit = pd.DataFrame(audit_rows).fillna(0)

    combined.to_csv(out / "variant_structural_context.csv", index=False)
    metrics.round(6).to_csv(out / "metrics_by_structure_stratum.csv", index=False)
    tests.round(6).to_csv(out / "mcc_tests_vs_sota.csv", index=False)
    audit.to_csv(out / "structure_audit.csv", index=False)
    _figure(metrics, out / "mcc_by_structure.png")

    burial = (metrics.loc[metrics["stratum_type"].eq("burial")]
              .pivot_table(index=["dataset", "stratum"], columns="model", values="MCC"))
    lines = ["# T7 - structural context of correct and incorrect calls", "",
             "## Annotation audit", "", audit.to_markdown(index=False), "",
             "## MCC by burial (RSA < 0.2 = buried)", "", burial.round(4).to_markdown(), "",
             "## MCC by pLDDT bin", "",
             (metrics.loc[metrics["stratum_type"].eq("plddt_bin")]
              .pivot_table(index=["dataset", "stratum"], columns="model", values="MCC")
              .round(4).to_markdown()), "",
             "## MCC inside and outside Pfam domains", "",
             (metrics.loc[metrics["stratum_type"].eq("domain")]
              .pivot_table(index=["dataset", "stratum"], columns="model", values="MCC")
              .round(4).to_markdown()), "",
             "## MCC by secondary structure", "",
             (metrics.loc[metrics["stratum_type"].eq("secondary_structure")]
              .pivot_table(index=["dataset", "stratum"], columns="model", values="MCC")
              .round(4).to_markdown()), "",
             "## Paired bootstrap, TriMVPP vs published tools inside each stratum", "",
             tests[["dataset", "stratum_type", "stratum", "model_b", "n_paired", "estimate_a",
                    "estimate_b", "delta", "ci_low", "ci_high", "p_value", "p_holm"]]
             .round(4).to_markdown(index=False), ""]
    (out / "T7_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"T7 written to {out}")


def _drop_af_threshold() -> float:
    thresholds = []
    for seed in J.SEEDS:
        run = f"cross_attention_ablation_{J.DROP_AF}_seed_{seed}"
        path = (J.EXPERIMENTS / "cross_attention_ablation_20261121_155305"
                / "module06_architecture_experiments" / run / f"{run}_validation_metrics.csv")
        frame = pd.read_csv(path)
        thresholds.append(float(frame.loc[frame["Target_Config"].eq("B_with_geometry"),
                                          "Decision_Threshold"].iloc[0]))
    return float(np.mean(thresholds))


def _auroc(y, score) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return float("nan")
    return float(roc_auc_score(y, score))


def _figure(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    types = ["plddt_bin", "burial", "domain", "secondary_structure"]
    colors = {"TriMVPP": "#1b4965", "Drop_AF": "#9ec5ab", "REVEL": "#c1666b",
              "AlphaMissense": "#e0a458"}
    figure, axes = plt.subplots(len(types), len(J.DATASETS), figsize=(15, 2.4 * len(types)),
                                sharey="row")
    for row, stratum_type in enumerate(types):
        part = metrics.loc[metrics["stratum_type"].eq(stratum_type)]
        labels = (PLDDT_LABELS if stratum_type == "plddt_bin"
                  else sorted(part["stratum"].unique()))
        labels = [label for label in labels if label in set(part["stratum"])]
        for column, dataset in enumerate(J.DATASETS):
            axis = axes[row, column]
            subset = part.loc[part["dataset"].eq(dataset)]
            positions = np.arange(len(labels))
            for offset, model in enumerate(colors):
                values = (subset.loc[subset["model"].eq(model)].set_index("stratum")
                          .reindex(labels)["MCC"].to_numpy(dtype=float))
                axis.bar(positions + (offset - 1.5) * 0.2, values, 0.2, color=colors[model],
                         label=model if row == 0 and column == 0 else None)
            axis.set_xticks(positions)
            axis.set_xticklabels(labels, fontsize=6, rotation=20)
            axis.grid(alpha=0.2, axis="y", linewidth=0.5)
            if row == 0:
                axis.set_title(dataset, fontsize=9)
            if column == 0:
                axis.set_ylabel(stratum_type, fontsize=8)
    axes[0, 0].legend(fontsize=6, frameon=False, ncol=2)
    figure.suptitle("MCC by AlphaFold structural context", y=1.0)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
