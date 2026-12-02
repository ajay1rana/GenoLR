"""
Match statistics for several reference samples against one evidence profile.

For each candidate reference R (not among the conditioning profiles C):
    Hp: C + R + (N - |C| - 1) unknowns      Hd: C + (N - |C|) unknowns
where N is the assumed number of contributors.  Reported per reference:
qualitative LR (fixed Pr(D)), optionally the continuous MLE LR, allele
concordance (how many of R's alleles are seen in the evidence, loci with
missing alleles), the theta-corrected random-match probability of R (and so
the largest LR possible), plus the evidence-level combined probability of
inclusion (CPI/CPE, only meaningful when no drop-out is possible).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from .case import Case, Hypothesis
from .data import FrequencyTable, Profile
from . import qualitative as Q
from . import continuous as C
from .validation import verbal


def concordance(evidence: Profile, ref: Profile, markers: List[str]) -> dict:
    tot = seen = full = 0
    missing = []
    for m in markers:
        g = ref.genotype(m)
        if g is None or m not in evidence.loci:
            continue
        ev = set(evidence.loci[m].alleles)
        u = set(g)
        tot += len(u)
        k = len(u & ev)
        seen += k
        if k == len(u):
            full += 1
        else:
            missing.append(evidence.loci[m].marker)
    return {"alleles_total": tot, "alleles_seen": seen, "loci_fully_included": full, "loci_with_missing": missing}


def cpi(evidence: Profile, freq: FrequencyTable, markers: List[str]) -> Dict[str, float]:
    """Combined probability of inclusion (unrestricted, theta = 0)."""
    log10 = 0.0
    n = 0
    for m in markers:
        als = evidence.loci[m].alleles
        if not als:
            continue
        lf = freq.locus_freqs(m, als)
        s = min(1.0, sum(lf[a] for a in set(als)))
        log10 += 2 * math.log10(s)
        n += 1
    return {"log10_cpi": log10, "cpi": 10 ** log10, "cpe": 1 - 10 ** log10, "loci": n}


def match_statistics(evidence: Profile, references: Dict[str, Profile], freq: FrequencyTable,
                     conditioned: List[str], n_contributors: int, theta: float = 0.01, at: float = 50.0,
                     dropout: float = 0.1, dropin: float = 0.05, continuous: bool = False,
                     cont_settings: Optional[C.ContinuousSettings] = None, progress=None) -> dict:
    rows = []
    cands = [r for r in references if r not in conditioned]
    for i, name in enumerate(cands):
        if progress:
            progress(f"Match statistics: {name} ({i + 1}/{len(cands)})")
        n_u_hp = n_contributors - len(conditioned) - 1
        n_u_hd = n_contributors - len(conditioned)
        if n_u_hp < 0:
            raise ValueError("Number of contributors is smaller than the conditioning profiles plus the candidate")
        refs = {k: references[k] for k in conditioned}
        refs[name] = references[name]
        case = Case(evidence, refs, freq, Hypothesis(list(conditioned) + [name], n_u_hp),
                    Hypothesis(list(conditioned), n_u_hd), theta=theta, analytical_threshold=at)
        markers = case.used_markers()
        row = {"reference": name, "loci": len(markers)}
        if len(markers) == 0:
            row["note"] = "no loci in common"
            rows.append(row)
            continue
        row.update(concordance(evidence, references[name], markers))
        q = Q.lr_fixed(case, dropout, dropin)
        row["log10_lr_qual"] = q.log10_lr
        row["per_locus_qual"] = q.per_locus_log10
        rmp = case.poi_match_probability()
        row["log10_rmp"] = sum(math.log10(v) for v in rmp.values())
        if continuous and evidence.has_heights():
            cr = C.lr_mle(case, cont_settings or C.ContinuousSettings())
            row["log10_lr_cont"] = cr.log10_lr
            row["mx_hp"] = list(map(float, cr.fit_hp.params.mx))
        main = row.get("log10_lr_cont", row["log10_lr_qual"])
        row["verbal"] = verbal(main, f"{name} contributing", f"{name} not contributing")
        rows.append(row)
    rows.sort(key=lambda r: -(r.get("log10_lr_cont", r.get("log10_lr_qual", -1e9))))
    mk = [m for m in evidence.markers() if freq.has_marker(m)]
    return {"rows": rows, "conditioned": list(conditioned), "n_contributors": n_contributors,
            "cpi": cpi(evidence, freq, mk), "theta": theta, "dropout": dropout, "dropin": dropin}
