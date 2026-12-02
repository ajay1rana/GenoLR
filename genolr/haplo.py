"""
Lineage and X-chromosome markers.

Y-STR (single-source haplotype)
    Matches of the evidence haplotype in a reference haplotype database are
    counted over the markers typed in both.  Reported:
      * counting estimate x/N,
      * augmented estimate (x+1)/(N+1),
      * upper 95 % Clopper-Pearson bound (x = 0: 1 - 0.05^(1/N)),
      * optional theta (subpopulation) correction p' = theta + (1-theta) p,
    and LR = 1/p' using the upper bound (conservative).  Y-STR haplotypes are
    shared by paternal relatives; the LR addresses the paternal lineage, not
    the individual.  Multi-copy loci (DYS385a/b, DYF387S1a/b) are compared as
    allele sets.

X-STR (single source)
    Female (two X):  genotype probability with the theta-corrected formula
    Male (one X):    allele probability theta + (1-theta) p
    Product over markers.  Linkage between X-STRs of the same linkage group is
    NOT modelled (markers are treated as independent): use haplotype
    frequencies of linkage groups when available for casework.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from scipy.stats import beta as beta_dist

from .data import Profile, FrequencyTable, marker_type, canonical_marker
from .popgen import genotype_match_probability


def y_haplotype(p: Profile) -> Dict[str, str]:
    out = {}
    for k, l in p.loci.items():
        if marker_type(k) == "Y" and l.alleles:
            out[k] = ",".join(sorted(set(l.alleles), key=lambda a: (len(a), a)))
    return out


def y_statistics(evidence: Profile, database: Dict[str, Profile], theta: float = 0.0, conf: float = 0.95) -> dict:
    hap = y_haplotype(evidence)
    if not hap:
        raise ValueError("The evidence has no Y-STR alleles")
    markers = sorted(hap)
    N = x = 0
    matches = []
    for name, p in database.items():
        h = y_haplotype(p)
        if not all(m in h for m in markers):
            continue                      # database profile not typed for every evidence marker
        N += 1
        if all(h[m] == hap[m] for m in markers):
            x += 1
            matches.append(name)
    if N == 0:
        raise ValueError("No database haplotype is typed for all evidence Y-markers")
    p_count = x / N
    p_aug = (x + 1) / (N + 1)
    p_upper = 1 - (1 - conf) ** (1 / N) if x == 0 else float(beta_dist.ppf(conf, x + 1, N - x))
    p_theta = theta + (1 - theta) * p_upper
    return {"markers": [evidence.loci[m].marker for m in markers], "n_markers": len(markers), "haplotype": hap,
            "database_size": N, "matches": x, "matching_profiles": matches, "p_count": p_count,
            "p_augmented": p_aug, "p_upper": p_upper, "theta": theta, "p_reported": p_theta,
            "lr": 1.0 / p_theta, "log10_lr": -math.log10(p_theta), "confidence": conf}


def x_sex(p: Profile) -> str:
    a = p.loci.get("AMEL") or p.loci.get("AMELOGENIN")
    if a and a.alleles:
        return "male" if "Y" in [x.upper() for x in a.alleles] else "female"
    xs = [l for k, l in p.loci.items() if marker_type(k) == "X" and l.alleles]
    if xs and all(len(set(l.alleles)) == 1 for l in xs) and len(xs) >= 4:
        return "male"
    return "female"


def x_statistics(evidence: Profile, reference: Optional[Profile], freq: FrequencyTable, theta: float = 0.0,
                 sex: Optional[str] = None) -> dict:
    """Single-source X-STR random-match probability (independence across markers)."""
    sex = sex or x_sex(evidence)
    rows = []
    log10 = 0.0
    for k, l in evidence.loci.items():
        if marker_type(k) != "X" or not l.alleles or not freq.has_marker(k):
            continue
        als = sorted(set(l.alleles))
        if reference is not None:
            r = reference.loci.get(k)
            if r is None or sorted(set(r.alleles)) != als:
                rows.append({"marker": l.marker, "evidence": "/".join(als),
                             "reference": "/".join(sorted(set(r.alleles))) if r else "n/t", "p": None, "match": False})
                continue
        lf = freq.locus_freqs(k, als)
        if sex == "male":
            p = theta + (1 - theta) * lf[als[0]]
        else:
            g = als if len(als) == 2 else als * 2
            p = genotype_match_probability(g, lf, theta, conditioned=g)
        log10 += math.log10(p)
        rows.append({"marker": l.marker, "evidence": "/".join(als), "reference": "/".join(als), "p": p, "match": True})
    excluded = [r["marker"] for r in rows if not r["match"]]
    return {"sex": sex, "rows": rows, "log10_rmp": log10, "log10_lr": None if excluded else -log10,
            "excluded_at": excluded,
            "note": "X-STR markers treated as independent; linkage within linkage groups not modelled."}
