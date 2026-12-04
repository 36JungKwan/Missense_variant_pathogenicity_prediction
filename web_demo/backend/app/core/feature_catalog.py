"""Danh mục 28 đặc trưng dạng bảng hiển thị cho người dùng (giá trị GỐC, chưa chuẩn hoá).

Thứ tự đúng như đầu vào mô hình: 11 AF/bảo tồn + 9 SpliceAI + 8 hình học (DNA rồi Protein).
`kind` cho frontend biết cách định dạng số: af (tần số), score, delta (0-1), position (bp), geometry.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from app.core.constants import BIO_CORE_COLUMNS, GEOM_COLUMNS, SPLICEAI_COLUMNS

_SPLICE_EVENT = {"AG": "acceptor gain", "AL": "acceptor loss", "DG": "donor gain", "DL": "donor loss"}
_FM_NAME = {"dna": ("DNA", "NTv1-500M"), "prot": ("Protein", "ESM-1b 650M")}

_BIO: Dict[str, Dict[str, str]] = {
    "AF": dict(name="1000 Genomes AF", short="1KG AF", group="Allele frequency", kind="af",
               description="Allele frequency in the 1000 Genomes Project. Missing means the variant was not observed "
                           "(treated as 0); pathogenic variants are usually very rare."),
    "gnomADe_AF": dict(name="gnomAD exomes AF", short="gnomAD AF", group="Allele frequency", kind="af",
                       description="Allele frequency in gnomAD exomes. Missing means the variant was not observed "
                                   "(treated as 0); a frequency below 0.001 is typical of disease variants."),
    "phyloP100way_vertebrate": dict(name="phyloP 100-way vertebrate", short="phyloP 100v", group="Conservation",
                                    kind="score", description="Base-wise conservation across 100 vertebrates. Positive "
                                    "values mean the base is conserved, negative values that it evolves fast."),
    "phyloP470way_mammalian": dict(name="phyloP 470-way mammalian", short="phyloP 470m", group="Conservation",
                                   kind="score", description="Base-wise conservation across 470 mammals. Positive "
                                   "values mean the base is conserved, negative values that it evolves fast."),
    "phyloP17way_primate": dict(name="phyloP 17-way primate", short="phyloP 17p", group="Conservation", kind="score",
                                description="Base-wise conservation across 17 primates. Positive values mean the base "
                                            "is conserved, negative values that it evolves fast."),
    "phastCons100way_vertebrate": dict(name="phastCons 100-way vertebrate", short="phastCons 100v",
                                       group="Conservation", kind="delta",
                                       description="Probability (0-1) that the base lies in a conserved element "
                                                   "across 100 vertebrates."),
    "phastCons470way_mammalian": dict(name="phastCons 470-way mammalian", short="phastCons 470m",
                                      group="Conservation", kind="delta",
                                      description="Probability (0-1) that the base lies in a conserved element "
                                                  "across 470 mammals."),
    "phastCons17way_primate": dict(name="phastCons 17-way primate", short="phastCons 17p", group="Conservation",
                                   kind="delta", description="Probability (0-1) that the base lies in a conserved "
                                                             "element across 17 primates."),
    "GERP++_RS": dict(name="GERP++ RS", short="GERP++ RS", group="Conservation", kind="score",
                      description="Rejected substitutions: substitutions removed by purifying selection at the site. "
                                  "Values above 2 indicate evolutionary constraint."),
    "GERP++_NR": dict(name="GERP++ NR", short="GERP++ NR", group="Conservation", kind="score",
                      description="Neutral rate: number of substitutions expected at the site without selection."),
    "GERP_92_mammals": dict(name="GERP 92 mammals", short="GERP 92m", group="Conservation", kind="score",
                            description="GERP constraint score computed across 92 mammals; higher values mean "
                                        "stronger constraint."),
}


def _splice(column: str) -> Dict[str, str]:
    tail = column.rsplit("_", 2)
    if column.endswith("DS_max"):
        return dict(name="SpliceAI max delta", short="SAI DS max", group="SpliceAI", kind="delta",
                    description="Largest of the four SpliceAI delta scores, the overall predicted effect on "
                                "splicing (0-1).")
    measure, event = tail[-2], tail[-1]
    label = _SPLICE_EVENT[event]
    if measure == "DS":
        return dict(name=f"SpliceAI {label} (DS)", short=f"SAI DS {event}", group="SpliceAI", kind="delta",
                    description=f"Delta score (0-1): probability that the variant causes a splice {label}. "
                                "Scores of 0.2 or more are usually considered relevant.")
    return dict(name=f"SpliceAI {label} position", short=f"SAI DP {event}", group="SpliceAI", kind="position",
                description=f"Position (bp, relative to the variant) of the predicted splice {label}.")


def _geometry(column: str) -> Dict[str, str]:
    prefix, measure = column.split("_", 1)
    branch, model = _FM_NAME[prefix]
    space = f"the {model} embedding space"
    meta = {
        "LVD_L2": ("LVD (L2)", "LVD L2", f"Euclidean distance between the reference and alternate embeddings of the "
                                         f"variant token in {space}; larger means a stronger change."),
        "LVD_Cosine": ("LVD (cosine)", "LVD cos", f"Cosine distance between the reference and alternate embeddings "
                                                  f"of the variant token in {space}."),
        "LID": ("LID", "LID", f"Local intrinsic dimensionality of the reference-to-alternate displacement among the "
                              f"displacements of the training variants in {space} (k = 64 neighbours)."),
        "LVD_Relative": ("LVD (relative)", "LVD rel", f"Euclidean shift divided by the norm of the reference "
                                                      f"embedding in {space}."),
    }[measure]
    return dict(name=f"{branch} {meta[0]}", short=f"{branch[:4]} {meta[1]}", group=f"{branch} geometry",
                kind="geometry", description=meta[2])


FEATURE_CATALOG: List[Dict[str, Any]] = (
    [dict(key=c, **_BIO[c]) for c in BIO_CORE_COLUMNS]
    + [dict(key=c, **_splice(c)) for c in SPLICEAI_COLUMNS]
    + [dict(key=c, **_geometry(c)) for c in GEOM_COLUMNS]
)
FEATURE_KEYS: List[str] = [f["key"] for f in FEATURE_CATALOG]
assert len(FEATURE_KEYS) == 28


def tabular_values(raw: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """28 giá trị gốc theo đúng thứ tự danh mục; thiếu hoặc NaN -> None."""
    raw = raw or {}
    out: Dict[str, Optional[float]] = {}
    for key in FEATURE_KEYS:
        value = raw.get(key)
        try:
            number = float(value) if value is not None else None
        except (TypeError, ValueError):
            number = None
        out[key] = None if number is None or math.isnan(number) or math.isinf(number) else number
    return out
