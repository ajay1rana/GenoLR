"""
Number-of-contributors (NOC) assessment.

* Maximum allele count (MAC): at least ceil(max alleles per locus / 2) contributors.
* Total allele count over loci (compared with the expected range).
* Model-based: for N = Nmin..Nmax the evidence is fitted with the continuous
  model under "known contributors + unknowns" (or the semi-continuous model
  when there are no peak heights); maximum log-likelihood, AIC and BIC are
  compared.  The N with the smallest BIC is suggested, together with the
  likelihood gain of each extra contributor.  The final choice of N remains
  the analyst's decision.
"""
from __future__ import annotations

import math
from typing import List, Optional

from .case import Case, Hypothesis
from .data import FrequencyTable, Profile, marker_type
from . import continuous as C
from . import qualitative as Q


def allele_counts(evidence: Profile) -> dict:
    per = {l.marker: len(set(l.alleles)) for k, l in evidence.loci.items() if marker_type(k) == "A"}
    mx = max(per.values()) if per else 0
    return {"per_locus": per, "max_alleles": mx, "min_contributors": math.ceil(mx / 2) if mx else 0,
            "total_alleles": sum(per.values()), "loci": len(per)}


def estimate_noc(evidence: Profile, freq: FrequencyTable, known: Optional[dict] = None, n_max: int = 4,
                 theta: float = 0.01, at: float = 50.0, dropin: float = 0.05, lam: float = 0.01,
                 stutter: bool = False, progress=None) -> dict:
    known = known or {}
    ac = allele_counts(evidence)
    n_min = max(1, ac["min_contributors"], len(known))
    rows = []
    use_cont = evidence.has_heights()
    for n in range(n_min, max(n_min, n_max) + 1):
        if progress:
            progress(f"NOC: fitting {n} contributor(s)...")
        hyp = Hypothesis(list(known), n - len(known))
        case = Case(evidence, dict(known), freq, hyp, hyp, theta=theta, analytical_threshold=at)
        try:
            if use_cont:
                st = C.ContinuousSettings(pC=dropin, lambda_dropin=lam, stutter=stutter, n_starts=3)
                f = C.fit(case, hyp, st)
                ll = f.loglik
                k = (n - 1) + 2 + int(stutter)
                extra = {"mx": [round(float(x), 3) for x in f.params.mx]}
            else:
                lp = case.build(hyp)
                d, ll = Q.mle_dropout(lp, dropin)
                k = 1
                extra = {"dropout": round(d, 3)}
        except ValueError as e:
            rows.append({"n": n, "error": str(e)})
            break
        n_obs = sum(len(l.alleles) for kk, l in evidence.loci.items() if marker_type(kk) == "A") or 1
        rows.append({"n": n, "loglik": ll, "k": k, "aic": 2 * k - 2 * ll, "bic": k * math.log(n_obs) - 2 * ll, **extra})
    ok = [r for r in rows if "bic" in r]
    best = min(ok, key=lambda r: r["bic"])["n"] if ok else None
    for a, b in zip(ok, ok[1:]):
        b["log10_gain"] = (b["loglik"] - a["loglik"]) / math.log(10)
    return {"allele_counts": ac, "model": "continuous" if use_cont else "semi-continuous", "rows": rows,
            "suggested": best, "known": list(known)}
