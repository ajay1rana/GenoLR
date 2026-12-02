"""Export of match statistics and deconvoluted profiles (CSV / Excel)."""
from __future__ import annotations

import csv
import math
from typing import Dict, List, Optional

from .data import Profile, LocusObservation, canonical_marker, write_profiles_csv


def _xlsx(path: str, sheets: Dict[str, List[list]]):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name[:31])
        for r in rows:
            ws.append(r)
        if rows:
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="0F766E")
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, w + 2))
            ws.freeze_panes = "A2"
    wb.save(path)


def _csv(path: str, rows: List[list]):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def match_rows(ms: dict) -> Dict[str, List[list]]:
    summary = [["Reference", "Loci compared", "Alleles of reference seen in evidence", "Alleles of reference",
                "Loci with missing alleles", "log10 LR (semi-continuous)", "LR (semi-continuous)",
                "log10 LR (continuous)", "LR (continuous)", "log10 RMP of reference", "Conclusion"]]
    for r in ms["rows"]:
        summary.append([r["reference"], r.get("loci"), r.get("alleles_seen"), r.get("alleles_total"),
                        "; ".join(r.get("loci_with_missing", [])),
                        _r(r.get("log10_lr_qual")), _lr(r.get("log10_lr_qual")),
                        _r(r.get("log10_lr_cont")), _lr(r.get("log10_lr_cont")), _r(r.get("log10_rmp")),
                        r.get("verbal", r.get("note", ""))])
    markers = []
    for r in ms["rows"]:
        for m in r.get("per_locus_qual", {}):
            if m not in markers:
                markers.append(m)
    per = [["Locus"] + [r["reference"] for r in ms["rows"]]]
    for m in markers:
        per.append([m] + [_r(r.get("per_locus_qual", {}).get(m)) for r in ms["rows"]])
    settings = [["Setting", "Value"], ["Number of contributors", ms["n_contributors"]],
                ["Conditioning profiles", ", ".join(ms["conditioned"]) or "none"], ["Theta", ms["theta"]],
                ["Drop-out Pr(D)", ms["dropout"]], ["Drop-in Pr(C)", ms["dropin"]],
                ["Evidence CPI", ms["cpi"]["cpi"]], ["Evidence CPE", ms["cpi"]["cpe"]]]
    return {"Match statistics": summary, "Per-locus log10 LR": per, "Settings": settings}


def export_match_statistics(ms: dict, path: str) -> None:
    sheets = match_rows(ms)
    if path.lower().endswith(".xlsx"):
        _xlsx(path, sheets)
    else:
        _csv(path, sheets["Match statistics"])


def deconvolution_rows(res: dict, hyp: str = "Hd") -> Dict[str, List[list]]:
    """Genotype probabilities of each unknown plus the deconvoluted (most probable) profile."""
    dec = (res.get("continuous") or {}).get("deconvolution", {}).get(hyp)
    if not dec:
        raise ValueError(f"No deconvolution available under {hyp} (run the continuous model with unknown contributors)")
    long_rows = [["Proposition", "Locus", "Unknown", "Rank", "Genotype", "Posterior probability"]]
    prof_rows = [["Unknown", "Locus", "Most probable genotype", "Probability", "Second genotype", "Probability",
                  "Reported (p >= threshold)"]]
    for r in dec:
        for u, marg in enumerate(r["marginal"]):
            for rank, g in enumerate(marg, start=1):
                long_rows.append([hyp, r["marker"], f"U{u + 1}", rank, g["genotype"], round(g["prob"], 6)])
            top = marg[0] if marg else {"genotype": "", "prob": 0}
            sec = marg[1] if len(marg) > 1 else {"genotype": "", "prob": 0}
            prof_rows.append([f"U{u + 1}", r["marker"], top["genotype"], round(top["prob"], 6), sec["genotype"],
                              round(sec["prob"], 6), ""])
    return {"Deconvoluted profile": prof_rows, "Genotype probabilities": long_rows}


def deconvoluted_profiles(res: dict, hyp: str = "Hd", threshold: float = 0.95) -> List[Profile]:
    """Most probable genotype of each unknown, kept only where its probability >= threshold
    (otherwise the locus is left empty), ready for database searching."""
    dec = (res.get("continuous") or {}).get("deconvolution", {}).get(hyp) or []
    profs: Dict[int, Profile] = {}
    for r in dec:
        for u, marg in enumerate(r["marginal"]):
            p = profs.setdefault(u, Profile(f"{res.get('case_id', 'case')}_{hyp}_U{u + 1}"))
            k = canonical_marker(r["marker"])
            if marg and marg[0]["prob"] >= threshold and "Q" not in marg[0]["genotype"].split("/"):
                p.loci[k] = LocusObservation(r["marker"], marg[0]["genotype"].split("/"))
            else:
                p.loci[k] = LocusObservation(r["marker"], [])
    return list(profs.values())


def export_deconvolution(res: dict, path: str, hyp: str = "Hd", threshold: float = 0.95) -> None:
    sheets = deconvolution_rows(res, hyp)
    for row in sheets["Deconvoluted profile"][1:]:
        row[6] = row[2] if (row[3] or 0) >= threshold and "Q" not in str(row[2]).split("/") else "(not resolved)"
    if path.lower().endswith(".xlsx"):
        _xlsx(path, sheets)
    elif path.lower().endswith(".csv") and "_genotypes" not in path:
        # reference-format CSV of the deconvoluted unknown(s), directly importable as profiles
        write_profiles_csv(path, deconvoluted_profiles(res, hyp, threshold))
    else:
        _csv(path, sheets["Genotype probabilities"])


def _r(v):
    return None if v is None else round(float(v), 3)


def _lr(v):
    if v is None:
        return None
    e = math.floor(v)
    return f"{10 ** (v - e):.2f}E{e:+d}"
