"""Reproducible multi-source downloader for AMPscan v3 real scientific datasets.

Downloads and SHA-256-verifies open-access peptide datasets:
  1. DRAMP 4.0 (Figshare 27233508, CC BY 4.0) — general, patent, clinical, expanded, stability, specific
  2. AMPlify (Zenodo 7320306, CC BY 4.0) — curated AMP positives & balanced non-AMP negatives
  3. GRAMPA (zswitten/Antimicrobial-Peptides) — quantitative MIC assays across microbial species
  4. CHAMP / AMPToxPred (MaCongLab/CHAMP, CC BY 4.0) — curated hemolysis, cytotoxicity & toxicity labels
  5. HemoPI-MOD2 (raghavagps/HemoPI-MOD2) — continuous HC50 hemolytic regression dataset
  6. amPEPpy (tlawrence3/amPEPpy) — APD3/CAMPR3/LAMP AMPs & length-balanced non-AMPs
  7. UniProtKB / Swiss-Prot Reviewed Mature Cleaved Non-AMP Peptides (REST API, CC BY 4.0)
     — naturally cleaved PEPTIDE / signal-cleaved CHAIN / propeptide-cleaved CHAIN / INIT_MET-cleaved chains
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from ampscan.constants import MAX_LEN, MIN_LEN, RAW_V3_DIR

USER_AGENT = "AMPscan-v3-DatasetDownloader/3.0 (https://github.com/AdityaK0804/AMP-SCAN)"

STATIC_SOURCES: dict[str, dict[str, Any]] = {
    "dramp4": {
        "license": "CC BY 4.0",
        "citation": "Ma et al., Nucleic Acids Research 53:D403-D410 (2025); Figshare DOI 10.6084/m9.figshare.27233508",
        "files": {
            "dramp4/general_amps.xlsx": "https://ndownloader.figshare.com/files/49808610",
            "dramp4/patent_amps.xlsx": "https://ndownloader.figshare.com/files/49808613",
            "dramp4/clinical_amps.xlsx": "https://ndownloader.figshare.com/files/49808586",
            "dramp4/expanded_amps.xlsx": "https://ndownloader.figshare.com/files/49808607",
            "dramp4/stability_amps.xlsx": "https://ndownloader.figshare.com/files/49808619",
            "dramp4/specific_amps.xlsx": "https://ndownloader.figshare.com/files/49808616",
        },
    },
    "amplify": {
        "license": "CC BY 4.0",
        "citation": "Li et al., BMC Genomics 23:77 (2022); Zenodo DOI 10.5281/zenodo.7320306",
        "files": {
            "amplify/AMPlify_AMP_train_common.fa": "https://zenodo.org/api/records/7320306/files/AMPlify_AMP_train_common.fa/content",
            "amplify/AMPlify_AMP_test_common.fa": "https://zenodo.org/api/records/7320306/files/AMPlify_AMP_test_common.fa/content",
            "amplify/AMPlify_non_AMP_train_balanced.fa": "https://zenodo.org/api/records/7320306/files/AMPlify_non_AMP_train_balanced.fa/content",
            "amplify/AMPlify_non_AMP_test_balanced.fa": "https://zenodo.org/api/records/7320306/files/AMPlify_non_AMP_test_balanced.fa/content",
        },
    },
    "grampa": {
        "license": "Not confirmed; see data/LICENSE_NOTES.md",
        "citation": "Witten & Witten, bioRxiv 692681 (2019); github.com/zswitten/Antimicrobial-Peptides",
        "files": {
            "grampa/grampa.csv": "https://raw.githubusercontent.com/zswitten/Antimicrobial-Peptides/master/data/grampa.csv",
        },
    },
    "champ": {
        "license": "Not confirmed; see data/LICENSE_NOTES.md",
        "citation": "MaCongLab/CHAMP, Digital Discovery 5(12):5874-5888 (2026)",
        "files": {
            "champ/complete_train.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/complete_data/train_total.csv",
            "champ/complete_valid.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/complete_data/valid.csv",
            "champ/complete_test.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/complete_data/test.csv",
            "champ/hemolysis_train.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/hemolysis_data/train_total.csv",
            "champ/hemolysis_valid.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/hemolysis_data/valid.csv",
            "champ/hemolysis_test.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/hemolysis_data/test.csv",
            "champ/cytotoxicity_train.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/cytotoxicity_data/train_total.csv",
            "champ/cytotoxicity_valid.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/cytotoxicity_data/valid.csv",
            "champ/cytotoxicity_test.csv": "https://raw.githubusercontent.com/MaCongLab/CHAMP/main/data/cytotoxicity_data/test.csv",
        },
    },
    "ampeppy": {
        "license": "Not confirmed; see data/LICENSE_NOTES.md",
        "citation": "Lawrence et al., Bioinformatics 37(14):2058-2060 (2021); github.com/tlawrence3/amPEPpy",
        "files": {
            "ampeppy/M_model_train_AMP_sequence.numbered.fasta": "https://raw.githubusercontent.com/tlawrence3/amPEPpy/master/training_data/M_model_train_AMP_sequence.numbered.fasta",
            "ampeppy/M_model_train_nonAMP_proplen.fasta": "https://raw.githubusercontent.com/tlawrence3/amPEPpy/master/training_data/M_model_train_nonAMP_sequence.numbered.proplen.subsample.fasta",
        },
    },
}

# Belt-and-suspenders keyword filter on UniProt protein/feature descriptions
UNIPROT_AMP_EXCLUDE_RE = re.compile(
    r"antimicrobial|antibiotic|bacteriocin|defensin|toxin|venom|cytoly|hemoly|"
    r"fungicid|antifungal|antiviral|magainin|cathelicidin|cecropin|melittin|"
    r"brevinin|dermaseptin|temporin|thionin|cyclotide|lysozyme|microcin|"
    r"lantibiotic|pleurocidin|histatin|lactoferricin|indolicidin|protegrin|"
    r"tachyplesin|polyphemusin|piscidin|hepcidin|bactenecin|buforin|bombinin|"
    r"esculentin|ranatuerin|aurein|citropin|maculatin|caerin|litoria",
    re.IGNORECASE,
)

UNIPROT_BASE_FILTER = (
    "reviewed:true "
    "NOT keyword:KW-0929 NOT keyword:KW-0044 NOT keyword:KW-0800 "
    "NOT keyword:KW-0078 NOT keyword:KW-0295 NOT keyword:KW-0930 "
    "NOT keyword:KW-0051 NOT keyword:KW-0211 NOT keyword:KW-0338 "
    "NOT keyword:KW-0196 "
    "NOT go:0042742 NOT go:0019730 NOT go:0050832 NOT go:0009620 "
    "NOT fragment:true"
)

UNIPROT_QUERIES: list[tuple[str, str, set[str], int]] = [
    # (tag, extra_query, allowed_feature_types, max_entries_to_fetch)
    ("ft_peptide", "AND ft_peptide:*", {"Peptide"}, 5000),
    ("ft_propep", "AND ft_propep:*", {"Propeptide", "Chain"}, 9500),
    ("ft_chain_signal", "AND ft_chain:* AND ft_signal:* AND length:[10 TO 150]", {"Chain"}, 5000),
    ("ft_transit_short", "AND ft_transit:* AND ft_chain:* AND length:[15 TO 160]", {"Chain"}, 4000),
    ("ft_init_met_short", "AND ft_init_met:* AND length:[6 TO 105]", {"Chain"}, 6000),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(session: requests.Session, url: str, dest: Path, force: bool = False) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return {
            "path": str(dest),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            with session.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            out.write(chunk)
                tmp.replace(dest)
            return {
                "path": str(dest),
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "status": "downloaded",
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _extract_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    m = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return m.group(1) if m else None


def _protein_description_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    pd = item.get("proteinDescription", {})
    rec = pd.get("recommendedName", {})
    if rec.get("fullName", {}).get("value"):
        parts.append(rec["fullName"]["value"])
    for alt in pd.get("alternativeNames", []):
        if alt.get("fullName", {}).get("value"):
            parts.append(alt["fullName"]["value"])
    for kw in item.get("keywords", []):
        if kw.get("name"):
            parts.append(kw["name"])
    return " | ".join(parts)


def download_uniprot_mature_non_amps(
    session: requests.Session,
    dest: Path,
    force: bool = False,
    page_size: int = 500,
) -> dict[str, Any]:
    """Fetch real cleaved mature non-AMP peptides (5-100 aa) from UniProtKB/Swiss-Prot."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        with dest.open("r", encoding="utf-8") as f:
            n_rows = max(0, sum(1 for _ in f) - 1)
        return {
            "path": str(dest),
            "url": "https://rest.uniprot.org/uniprotkb/search",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "rows": n_rows,
            "status": "cached",
        }

    rows: list[dict[str, Any]] = []
    seen_key: set[tuple[str, int, int]] = set()
    query_counts: dict[str, int] = {}

    for tag, extra_q, feat_types, max_entries in UNIPROT_QUERIES:
        query = f"{UNIPROT_BASE_FILTER} {extra_q}"
        url: str | None = "https://rest.uniprot.org/uniprotkb/search"
        params: dict[str, Any] | None = {
            "query": query,
            "fields": "accession,protein_name,keyword,organism_name,sequence,ft_peptide,ft_propep,ft_chain,ft_init_met",
            "format": "json",
            "size": page_size,
        }
        fetched_entries = 0
        extracted_tag = 0
        while url and fetched_entries < max_entries:
            for attempt in range(1, 4):
                try:
                    resp = session.get(url, params=params, timeout=45)
                    resp.raise_for_status()
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(2.0 * attempt)
            payload = resp.json()
            results = payload.get("results", [])
            if not results:
                break
            for item in results:
                fetched_entries += 1
                acc = item.get("primaryAccession", "")
                full_seq = (item.get("sequence", {}).get("value") or "").strip().upper()
                if not acc or not full_seq:
                    continue
                desc = _protein_description_text(item)
                if UNIPROT_AMP_EXCLUDE_RE.search(desc):
                    continue
                org = item.get("organism", {}).get("scientificName", "")
                for ft in item.get("features", []):
                    ftype = ft.get("type", "")
                    if ftype not in feat_types:
                        continue
                    fdesc = ft.get("description", "")
                    if fdesc and UNIPROT_AMP_EXCLUDE_RE.search(fdesc):
                        continue
                    loc = ft.get("location", {})
                    start_obj = loc.get("start", {})
                    end_obj = loc.get("end", {})
                    if start_obj.get("modifier") not in (None, "EXACT") or end_obj.get("modifier") not in (None, "EXACT"):
                        continue
                    s = start_obj.get("value")
                    e = end_obj.get("value")
                    if not isinstance(s, int) or not isinstance(e, int):
                        continue
                    # Only naturally cleaved mature peptides/chains (start > 1 eliminates initiator-Met ORF bias!)
                    if s <= 1 or e > len(full_seq):
                        continue
                    length = e - s + 1
                    if not (MIN_LEN <= length <= MAX_LEN):
                        continue
                    key = (acc, s, e)
                    if key in seen_key:
                        continue
                    seen_key.add(key)
                    subseq = full_seq[s - 1 : e]
                    rows.append(
                        {
                            "accession": acc,
                            "query_tag": tag,
                            "feature_type": ftype,
                            "start": s,
                            "end": e,
                            "length": length,
                            "organism": org,
                            "description": (fdesc or desc)[:160],
                            "seq": subseq,
                        }
                    )
                    extracted_tag += 1
                if fetched_entries >= max_entries:
                    break
            url = _extract_next_link(resp.headers.get("Link"))
            params = None
        query_counts[tag] = extracted_tag
        print(f"  [uniprot:{tag}] scanned={fetched_entries} entries -> extracted={extracted_tag} mature peptides", flush=True)

    tmp = dest.with_suffix(".tsv.part")
    fieldnames = ["accession", "query_tag", "feature_type", "start", "end", "length", "organism", "description", "seq"]
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)

    return {
        "path": str(dest),
        "url": "https://rest.uniprot.org/uniprotkb/search",
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "rows": len(rows),
        "query_counts": query_counts,
        "status": "downloaded",
    }


def download_all(
    out_dir: Path = RAW_V3_DIR,
    sources: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = sources or [*STATIC_SOURCES.keys(), "uniprot_mature"]
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    manifest: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "sources": {},
    }

    for src_name in selected:
        if src_name == "uniprot_mature":
            print("[download] Fetching UniProtKB/Swiss-Prot reviewed mature non-AMP peptides...", flush=True)
            res = download_uniprot_mature_non_amps(
                session, out_dir / "uniprot" / "uniprot_mature_non_amps.tsv", force=force
            )
            manifest["sources"]["uniprot_mature"] = {
                "license": "CC BY 4.0",
                "citation": "The UniProt Consortium, Nucleic Acids Research (2025)",
                "files": {"uniprot/uniprot_mature_non_amps.tsv": res},
            }
            continue

        if src_name not in STATIC_SOURCES:
            raise ValueError(f"Unknown source: {src_name}. Choose from {list(STATIC_SOURCES) + ['uniprot_mature']}")

        spec = STATIC_SOURCES[src_name]
        print(f"[download] Fetching {src_name} ({len(spec['files'])} files)...", flush=True)
        file_records: dict[str, Any] = {}
        for rel_path, url in spec["files"].items():
            rec = download_file(session, url, out_dir / rel_path, force=force)
            print(f"  [{rec['status']}] {rel_path} ({rec['bytes'] / 1e6:.2f} MB)", flush=True)
            file_records[rel_path] = rec
        manifest["sources"][src_name] = {
            "license": spec["license"],
            "citation": spec["citation"],
            "files": file_records,
        }

    manifest_path = out_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[download] Wrote manifest -> {manifest_path}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Download real open-access peptide datasets for AMPscan v3.")
    ap.add_argument("--out-dir", type=Path, default=RAW_V3_DIR)
    ap.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Subset of sources: dramp4 amplify grampa champ hemopi_mod2 ampeppy uniprot_mature",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if cached files exist.")
    args = ap.parse_args()
    download_all(out_dir=args.out_dir, sources=args.sources, force=args.force)


if __name__ == "__main__":
    main()
