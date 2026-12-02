"""
Allele-frequency library.

Tables are kept as wide CSV files (Allele + one column per marker) with a JSON
side-car holding the population name, source/citation, sample size and type
(autosomal / Y / X).  Two places are searched:

    <package>/frequencies/        tables shipped with GenoLR
    ~/.genolr/frequencies/       tables imported by the user

Import accepts:
    * wide layout (Allele, marker1, marker2, ...) - common wide layout
    * long layout (Marker/Locus, Allele, Frequency) - e.g. STRidER and most
      published supplementary tables; a Count column with an N column (or a
      given N) is converted to frequencies
Tables can also be built from a laboratory database by allele counting.
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import re
from typing import Dict, List, Optional

from .data import FrequencyTable, canonical_marker, format_allele, read_profiles_csv, marker_type

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.join(HERE, "frequencies")
USER_DIR = os.path.join(os.path.expanduser("~"), ".genolr", "frequencies")


def _meta_path(csv_path: str) -> str:
    return os.path.splitext(csv_path)[0] + ".json"


def list_tables() -> Dict[str, dict]:
    """{display name: {path, population, source, n, markers, type, origin}}"""
    out = {}
    for origin, d in (("bundled", PACKAGE_DIR), ("user", USER_DIR)):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(".csv"):
                continue
            p = os.path.join(d, f)
            meta = {}
            if os.path.exists(_meta_path(p)):
                try:
                    with open(_meta_path(p), encoding="utf-8") as fh:
                        meta = json.load(fh)
                except Exception:
                    meta = {}
            name = meta.get("name") or os.path.splitext(f)[0]
            meta.update({"path": p, "origin": origin})
            out[name + ("" if origin == "bundled" else " (user)")] = meta
    return out


def _read_rows(path: str) -> List[List[str]]:
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    first = text.splitlines()[0] if text else ""
    sep = "\t" if first.count("\t") > first.count(",") else (";" if first.count(";") > first.count(",") else ",")
    return [r for r in csv.reader(text.splitlines(), delimiter=sep) if r and any(c.strip() for c in r)]


def parse_any(path: str, n_individuals: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """Read wide or long frequency / count tables into {marker: {allele: frequency}}."""
    rows = _read_rows(path)
    head = [h.strip() for h in rows[0]]
    low = [h.lower() for h in head]
    if low[0] in ("allele", "alleles"):
        ft = FrequencyTable.from_csv(path)
        return {ft.display_names.get(k, k): v for k, v in ft.freqs.items()}
    im = next((i for i, h in enumerate(low) if h in ("marker", "locus", "markername", "str", "loci")), None)
    ia = next((i for i, h in enumerate(low) if h in ("allele", "alleles", "allele name")), None)
    if im is None or ia is None:
        raise ValueError("Unrecognised layout: expected 'Allele' + marker columns, or 'Marker', 'Allele', 'Frequency'")
    ifq = next((i for i, h in enumerate(low) if h in ("frequency", "freq", "f", "allele frequency", "p")), None)
    ic = next((i for i, h in enumerate(low) if h in ("count", "counts", "n_allele", "allele count")), None)
    ina = next((i for i, h in enumerate(low) if h in ("n", "2n", "sample size", "total")), None)
    out: Dict[str, Dict[str, float]] = {}
    counts: Dict[str, Dict[str, float]] = {}
    for r in rows[1:]:
        r = r + [""] * (len(head) - len(r))
        m, a = r[im].strip(), format_allele(r[ia])
        if not m or not a:
            continue
        if ifq is not None and r[ifq].strip():
            out.setdefault(m, {})[a] = float(r[ifq])
        elif ic is not None and r[ic].strip():
            counts.setdefault(m, {})[a] = float(r[ic])
    for m, d in counts.items():
        tot = sum(d.values())
        out[m] = {a: c / tot for a, c in d.items()}
    return out


def save_table(freqs: Dict[str, Dict[str, float]], name: str, population: str = "", source: str = "",
               n: Optional[int] = None, directory: Optional[str] = None) -> str:
    directory = directory or USER_DIR
    os.makedirs(directory, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "table"
    path = os.path.join(directory, safe + ".csv")
    markers = list(freqs)
    alleles = sorted({a for d in freqs.values() for a in d}, key=lambda a: (_num(a) is None, _num(a) or 0, a))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Allele"] + markers)
        for a in alleles:
            w.writerow([a] + [("%.6g" % freqs[m][a]) if a in freqs[m] else "" for m in markers])
    types = sorted({marker_type(m) for m in markers})
    meta = {"name": name, "population": population, "source": source, "n": n, "markers": len(markers),
            "type": "/".join(types), "imported": datetime.date.today().isoformat(),
            "column_sums": {m: round(sum(freqs[m].values()), 4) for m in markers}}
    with open(_meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return path


def import_table(path: str, name: str, population: str = "", source: str = "", n: Optional[int] = None) -> str:
    freqs = parse_any(path, n)
    bad = {m: round(sum(d.values()), 3) for m, d in freqs.items() if not (0.95 <= sum(d.values()) <= 1.05)}
    if bad:
        raise ValueError("Frequencies do not sum to ~1 for: " + ", ".join(f"{m} ({s})" for m, s in list(bad.items())[:8]))
    return save_table(freqs, name, population, source, n)


def build_from_profiles(profile_files: List[str], name: str, population: str = "", min_count: int = 5) -> str:
    """
    Allele counting over single-source reference profiles (each person counted
    once).  Alleles observed fewer than ``min_count`` times get frequency
    min_count / 2N (NRC II minimum allele frequency recommendation).
    """
    profs = {}
    for f in profile_files:
        profs.update(read_profiles_csv(f))
    counts: Dict[str, Dict[str, int]] = {}
    totals: Dict[str, int] = {}
    names: Dict[str, str] = {}
    for p in profs.values():
        for k, l in p.loci.items():
            if marker_type(k) != "A" or not l.alleles or len(set(l.alleles)) > 2:
                continue
            g = l.alleles if len(l.alleles) == 2 else l.alleles * 2
            names[k] = l.marker
            for a in g[:2]:
                counts.setdefault(k, {})[a] = counts.get(k, {}).get(a, 0) + 1
            totals[k] = totals.get(k, 0) + 2
    freqs = {}
    for k, d in counts.items():
        two_n = totals[k]
        f = {a: max(c, min_count) / two_n for a, c in d.items()}
        s = sum(f.values())
        freqs[names[k]] = {a: v / s for a, v in f.items()}
    n = max(totals.values()) // 2 if totals else 0
    return save_table(freqs, name, population, f"allele counting over {len(profs)} profiles (min count {min_count})", n)


def _num(a):
    try:
        return float(a)
    except ValueError:
        return None
