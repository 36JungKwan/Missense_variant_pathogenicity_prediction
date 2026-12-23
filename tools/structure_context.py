"""Per-residue structural context from AlphaFold DB, Pfam and UniProt.

T7 needs, for every variant position, the model confidence (pLDDT), the
relative solvent accessibility, the secondary structure and whether the residue
sits inside a Pfam domain. This module fetches that once per protein and caches
the derived per-residue table, so the 100 MB of downloaded structures never
have to be kept or fetched twice.

Sources: UniProt ID mapping (Ensembl protein -> accession), AlphaFold DB model
files (pLDDT in the B-factor column, DSSP-derived secondary structure in
``_struct_conf``) and the InterPro API for Pfam domain boundaries. Solvent
accessibility is computed with Biopython's Shrake-Rupley implementation and
normalised by the Tien et al. (2013) theoretical maxima.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

USER_AGENT = "structure-analysis/1.0"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction"
INTERPRO_API = "https://www.ebi.ac.uk/interpro/api/entry/pfam/protein/uniprot"
UNIPROT_API = "https://rest.uniprot.org"
FRAGMENT_LENGTH_LIMIT = 2_700

# Tien et al. 2013 (PLoS ONE 8:e80635), theoretical maximum accessible surface area.
MAX_ASA = {
    "ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLN": 225, "GLU": 223,
    "GLY": 104, "HIS": 224, "ILE": 197, "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240,
    "PRO": 159, "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174,
}
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _request(url: str, *, data: bytes | None = None, retries: int = 4) -> bytes:
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (404, 403):
                raise
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def map_ensembl_proteins(identifiers: list[str], cache: Path) -> dict[str, dict]:
    """Ensembl protein id -> {accession, length}, via the UniProt ID mapping service."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    known: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    missing = sorted({value for value in identifiers if value and value not in known})
    for start in range(0, len(missing), 500):
        chunk = missing[start:start + 500]
        for database in ("UniProtKB-Swiss-Prot", "UniProtKB"):
            payload = urllib.parse.urlencode({
                "from": "Ensembl_Protein", "to": database, "ids": ",".join(chunk),
            }).encode()
            job = json.loads(_request(f"{UNIPROT_API}/idmapping/run", data=payload))["jobId"]
            for _ in range(60):
                status = json.loads(_request(f"{UNIPROT_API}/idmapping/status/{job}"))
                if status.get("jobStatus") in (None, "FINISHED") or "results" in status:
                    break
                time.sleep(2)
            results = json.loads(_request(
                f"{UNIPROT_API}/idmapping/uniprotkb/results/{job}"
                f"?size=500&fields=accession,length"))
            for entry in results.get("results", []):
                source = entry["from"]
                if source in known:
                    continue
                target = entry["to"]
                known[source] = {
                    "accession": target["primaryAccession"],
                    "length": target.get("sequence", {}).get("length"),
                    "entry_type": target.get("entryType"),
                }
            chunk = [value for value in chunk if value not in known]
            if not chunk:
                break
        for value in chunk:
            known[value] = {"accession": None, "length": None, "entry_type": None}
        cache.write_text(json.dumps(known), encoding="utf-8")
        print(f"  UniProt mapping {min(start + 500, len(missing))}/{len(missing)}")
    return known


def _parse_secondary_structure(text: str) -> dict[int, str]:
    """Residue number -> H (helix), E (strand) or T (turn) from ``_struct_conf``.

    The loop's column order is read from its own header rather than assumed, because
    AlphaFold DM releases have reordered it before.
    """
    assignment: dict[int, str] = {}
    columns: list[str] = []
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("_struct_conf.") and not stripped.startswith("_struct_conf_type."):
            columns.append(stripped.split(".", 1)[1])
            inside = True
            continue
        if not inside:
            continue
        if stripped.startswith("#") or stripped.startswith("_") or stripped.startswith("loop_"):
            break
        fields = stripped.split()
        if len(fields) != len(columns):
            continue
        record = dict(zip(columns, fields))
        kind = record.get("conf_type_id", "")
        label = "H" if kind.startswith("HELX") else ("E" if kind.startswith("STRN")
                                                     else ("T" if kind.startswith("TURN") else None))
        if label is None:
            continue
        try:
            start = int(record["beg_auth_seq_id"])
            end = int(record["end_auth_seq_id"])
        except (KeyError, ValueError):
            continue
        for residue in range(start, end + 1):
            assignment[residue] = label
    return assignment


def residue_table(accession: str, cache_dir: Path) -> pd.DataFrame:
    """Per-residue pLDDT, RSA and secondary structure for one AlphaFold model."""
    cache = cache_dir / f"{accession}.csv.gz"
    if cache.is_file():
        cached = pd.read_csv(cache)
        # Caches written before CA coordinates were added are refreshed on demand.
        if "ca_x" in cached.columns:
            return cached
    cache_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(_request(f"{ALPHAFOLD_API}/{accession}"))
    if not metadata:
        raise FileNotFoundError(accession)
    entry = metadata[0]
    text = _request(entry["cifUrl"]).decode("utf-8", errors="replace")

    from io import StringIO

    from Bio.PDB import MMCIFParser
    from Bio.PDB.SASA import ShrakeRupley

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(accession, StringIO(text))
    model = next(structure.get_models())
    ShrakeRupley().compute(model, level="R")

    helices = _parse_secondary_structure(text)
    rows = []
    for residue in model.get_residues():
        name = residue.get_resname()
        number = residue.id[1]
        plddt = float(np.mean([atom.get_bfactor() for atom in residue]))
        maximum = MAX_ASA.get(name)
        # CA coordinates are kept so that T8 can measure contacts without refetching models.
        alpha_carbon = residue["CA"].get_coord() if "CA" in residue else (np.nan, np.nan, np.nan)
        rows.append({
            "ca_x": float(alpha_carbon[0]),
            "ca_y": float(alpha_carbon[1]),
            "ca_z": float(alpha_carbon[2]),
            "accession": accession,
            "residue_number": number,
            "residue_aa": THREE_TO_ONE.get(name, "X"),
            "plddt": plddt,
            "sasa": float(residue.sasa),
            "rsa": float(residue.sasa / maximum) if maximum else np.nan,
            "secondary_structure": helices.get(number, "C"),
            "fragment_start": entry.get("uniprotStart"),
            "fragment_end": entry.get("uniprotEnd"),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False, compression="gzip")
    return frame


def pfam_domains(accession: str, cache: Path) -> list[dict]:
    """Pfam domain intervals for one accession, cached in a single JSON file."""
    known: dict[str, list] = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if accession in known:
        return known[accession]
    try:
        body = _request(f"{INTERPRO_API}/{accession}/").strip()
        # InterPro answers 204 with an empty body for proteins that have no Pfam entry.
        payload = json.loads(body) if body else {"results": []}
        domains = []
        for result in payload.get("results", []):
            pfam = result["metadata"]["accession"]
            for protein in result.get("proteins", []):
                for location in protein.get("entry_protein_locations", []):
                    for fragment in location.get("fragments", []):
                        domains.append({"pfam": pfam, "start": fragment["start"],
                                        "end": fragment["end"]})
    except urllib.error.HTTPError as error:
        if error.code != 204 and error.code != 404:
            raise
        domains = []
    known[accession] = domains
    cache.write_text(json.dumps(known), encoding="utf-8")
    return domains
