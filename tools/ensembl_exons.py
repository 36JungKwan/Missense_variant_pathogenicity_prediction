"""Cached Ensembl REST lookup of exon structures for VEP transcripts.

The post-VEP tables record the transcript (``Feature``) each variant was
annotated against but not the exon boundaries, which the splicing strata of T5
need. This helper fetches exon coordinates once per transcript and caches them
as JSON next to the analysis outputs, so repeated runs make no network calls.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = "https://rest.ensembl.org"
BATCH = 300
RETRIES = 4


def _post(ids: list[str]) -> dict:
    request = urllib.request.Request(
        f"{SERVER}/lookup/id?expand=1",
        data=json.dumps({"ids": ids}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == RETRIES - 1:
                raise
            print(f"  Ensembl retry {attempt + 1}: {error}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def exon_table(transcripts: list[str], cache: Path) -> dict[str, dict]:
    """Map transcript id -> {strand, exons: [[start, end], ...]}; cached on disk."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    known: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    missing = sorted({t for t in transcripts if t and t not in known})
    for start in range(0, len(missing), BATCH):
        chunk = missing[start:start + BATCH]
        print(f"  Ensembl lookup {start + len(chunk)}/{len(missing)}")
        for key, value in _post(chunk).items():
            if not value or value.get("object_type") != "Transcript":
                known[key] = {"strand": None, "exons": []}
                continue
            known[key] = {
                "strand": value.get("strand"),
                "chrom": value.get("seq_region_name"),
                "exons": sorted([[exon["start"], exon["end"]] for exon in value.get("Exon", [])]),
            }
        cache.write_text(json.dumps(known), encoding="utf-8")
    return known


def distance_to_boundary(position: int, record: dict) -> tuple[float, str]:
    """Distance in bp to the nearest boundary of the exon containing the position.

    Returns ``(distance, 'exonic')`` when the position falls inside an exon
    (1 = the terminal base of the exon), ``(nan, 'no_exon_model')`` when the
    transcript has no exon model, and ``(distance, 'intronic_or_utr_gap')`` when
    the position falls between the annotated exons.
    """
    exons = record.get("exons") or []
    if not exons:
        return float("nan"), "no_exon_model"
    for start, end in exons:
        if start <= position <= end:
            return float(min(position - start, end - position) + 1), "exonic"
    nearest = min(min(abs(position - start), abs(position - end)) for start, end in exons)
    return float(nearest), "intronic_or_utr_gap"
