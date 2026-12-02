"""
Case-specific validation and database tools.

* Non-contributor (performance) test - Gill & Haned 2013: the POI is replaced by N random genotypes drawn from the allele
  frequencies and the LR is recomputed.  The proportion of random persons with
  LR >= the observed LR is an empirical p-value (bounded by 1/LR).
* Database search: LR for every profile in a reference database.
* Verbal equivalents of the LR.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

import numpy as np

from .case import Case
from . import qualitative as Q
from . import continuous as C


def random_genotypes(case: Case, rng: np.random.Generator) -> Dict[str, List[str]]:
    g = {}
    for m in case.used_markers():
        lf = case.freq.locus_freqs(m, [])
        al = list(lf.keys())
        p = np.array([lf[a] for a in al]); p = p / p.sum()
        i, j = rng.choice(len(al), size=2, p=p)
        g[m] = sorted([al[i], al[j]])
    return g


def _with_poi(case: Case, geno: Dict[str, List[str]]) -> Case:
    c2 = copy.copy(case)
    refs = dict(case.references)
    from .data import Profile, LocusObservation
    p = Profile(case.poi + "*")
    for m, g in geno.items():
        p.loci[m] = LocusObservation(m, list(g))
    refs[case.poi] = p
    c2.references = refs
    c2.markers = case.used_markers()
    return c2


def non_contributor_test(case: Case, model: str = "qualitative", n: int = 500, seed: int = 11,
                         d: float = 0.1, pC: float = 0.05, cont_settings: Optional[C.ContinuousSettings] = None,
                         observed_log10: Optional[float] = None, progress=None) -> Dict[str, object]:
    if not case.poi:
        raise ValueError("Non-contributor test needs a person of interest (in Hp but not in Hd)")
    rng = np.random.default_rng(seed)
    out = []
    if model == "qualitative":
        base_hd = None
        for i in range(n):
            c2 = _with_poi(case, random_genotypes(case, rng))
            lp = c2.build(c2.hp)
            if base_hd is None or case.theta > 0:
                base_hd = Q.log_likelihood(c2.build(c2.hd), d, d, pC)
            out.append((Q.log_likelihood(lp, d, d, pC) - base_hd) / math.log(10))
            if progress and i % 20 == 0:
                progress(i, n)
    else:
        st = copy.copy(cont_settings or C.ContinuousSettings())
        st.n_starts = min(st.n_starts, 3)
        fhd = None
        for i in range(n):
            c2 = _with_poi(case, random_genotypes(case, rng))
            if fhd is None or case.theta > 0:
                fhd = C.fit(c2, c2.hd, st)
            fhp = C.fit(c2, c2.hp, st)
            out.append((fhp.loglik - fhd.loglik) / math.log(10))
            if progress and i % 5 == 0:
                progress(i, n)
    arr = np.array(out)
    res = {"log10_lr": arr.tolist(), "n": n, "model": model,
           "max": float(arr.max()), "q50": float(np.quantile(arr, .5)), "q99": float(np.quantile(arr, .99)),
           "prop_lr_gt_1": float(np.mean(arr > 0))}
    if observed_log10 is not None:
        k = int(np.sum(arr >= observed_log10))
        res["observed_log10"] = observed_log10
        res["n_exceeding_observed"] = k
        res["empirical_p"] = (k + 1) / (n + 1)
        res["theoretical_p_bound"] = min(1.0, 10 ** (-observed_log10))
    return res


def database_search(case: Case, database: Dict[str, "Profile"], model: str = "qualitative", d: float = 0.1,
                    pC: float = 0.05, cont_settings: Optional[C.ContinuousSettings] = None, min_loci: int = 8):
    """Replace the POI with every database profile and rank by LR."""
    from .data import Profile
    results = []
    st = cont_settings or C.ContinuousSettings()
    fhd_cache = None
    for name, prof in database.items():
        refs = dict(case.references)
        refs[case.poi] = prof
        c2 = copy.copy(case)
        c2.references = refs
        c2.markers = None
        mk = c2.used_markers()
        if len(mk) < min_loci:
            results.append({"name": name, "log10_lr": None, "loci": len(mk), "note": "too few shared loci"})
            continue
        if model == "qualitative":
            r = Q.lr_fixed(c2, d, pC)
            results.append({"name": name, "log10_lr": r.log10_lr, "loci": len(mk)})
        else:
            r = C.lr_mle(c2, st)
            results.append({"name": name, "log10_lr": r.log10_lr, "loci": len(mk)})
    results.sort(key=lambda r: -(r["log10_lr"] if r["log10_lr"] is not None else -1e9))
    return results


VERBAL_SCALE = [  # ENFSI Guideline for Evaluative Reporting (2015)
    (1, "no support for either proposition"),
    (10, "weak support"),
    (100, "moderate support"),
    (1000, "moderately strong support"),
    (10000, "strong support"),
    (1000000, "very strong support"),
    (float("inf"), "extremely strong support"),
]


def verbal(log10_lr: float, hp_label: str = "Hp", hd_label: str = "Hd") -> str:
    if abs(log10_lr) < 1e-9:
        return "The findings are equally probable under both propositions (LR = 1)."
    lr = 10 ** abs(log10_lr)
    favoured = hp_label if log10_lr > 0 else hd_label
    for upper, words in VERBAL_SCALE[1:]:
        if lr < upper:
            return f"The findings provide {words} for {favoured} rather than the alternative."
    return f"The findings provide extremely strong support for {favoured} rather than the alternative."


def fmt_lr(log10_lr: float) -> str:
    if log10_lr is None or not np.isfinite(log10_lr):
        return str(log10_lr)
    e = math.floor(log10_lr)
    m = 10 ** (log10_lr - e)
    if m >= 9.995:
        m, e = 1.0, e + 1
    return f"{m:.2f} x 10^{e}"
