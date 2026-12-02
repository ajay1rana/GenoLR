"""
Semi-continuous ("qualitative", semi-continuous) model.

Follows the published semi-continuous model (Gill & Haned 2013; Haned et al. 2012):

* Each contributor k has a drop-out probability d_k (one value
  per known contributor and one shared by all unknowns).  A homozygous
  contributor drops the allele with probability d_k^2, so for allele a the
  probability that every copy drops out is  prod_k d_k ** n_ak.
* Drop-in: an observed allele that nobody carries is a drop-in with
  probability pC * p_a; a locus with no drop-in contributes (1 - pC).
* P(E | H) = sum over all genotypes of the unknowns of
  P(E | genotypes, d, pC) * P(genotypes | typed individuals, theta).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.optimize import minimize_scalar

from .case import Case, Hypothesis
from .popgen import LocusSetup, logsumexp


def _dropout_vector(setup: LocusSetup, d_known: Union[float, Sequence[float]], d_unknown: float) -> np.ndarray:
    K = setup.counts.shape[1]
    nk = setup.n_known
    if np.isscalar(d_known):
        dk = [float(d_known)] * nk
    else:
        dk = list(d_known)
        if len(dk) != nk:
            raise ValueError("d_known must have one value per known contributor")
    return np.array(dk + [float(d_unknown)] * (K - nk))


def locus_log_lik_vector(setup: LocusSetup, d: np.ndarray, pC: float) -> np.ndarray:
    """log P(E_locus | genotype combination m) for every m (no prior)."""
    N = setup.counts                                   # (M, K, nA)
    K = N.shape[1]
    pat = getattr(setup, "_qpat", None)
    if pat is None and N.size and N.max() <= 2 and N.min() >= 0 and 3 ** K <= 6561:
        from .continuous import pattern_codes
        pat = pattern_codes(N)                         # each allele's copy pattern over contributors
        setup._qpat = pat
    if pat is not None:
        # P(all copies of allele a drop out) = prod_k d_k^n_ak, tabulated once per pattern
        Qp = np.array([[(r // (3 ** k)) % 3 for k in range(K)] for r in range(3 ** K)], float)
        table = np.prod(np.power(np.asarray(d, float)[None, :], Qp), axis=1)
        pdrop = table[pat]                             # (M, nA)
        carried = pat > 0
    elif np.all(np.asarray(d) > 0):
        # pooled unknowns (dosage > 2): P(all copies drop out) = exp(sum_k n_ak log d_k), one pass over the counts
        ld = np.log(np.asarray(d, float))
        pdrop = np.exp(np.einsum("mka,k->ma", N, ld))
        carried = np.einsum("mka->ma", N) > 0
    else:
        pdrop = np.prod(np.power(d[None, :, None], N), axis=1)  # (M, nA)
        carried = N.sum(axis=1) > 0                     # (M, nA)
    with np.errstate(divide="ignore"):
        log_keep = np.log1p(-pdrop)
        log_drop = np.log(pdrop)
        log_di_allele = np.log(pC * np.maximum(setup.freqs, 1e-300)) if pC > 0 else np.full(len(setup.freqs), -np.inf)
    no_di = math.log(1.0 - pC) if pC < 1 else -np.inf
    total = None
    for observed, _ in setup.views():           # replicate amplifications: independent given the genotypes
        obs = observed[None, :]
        with np.errstate(invalid="ignore"):
            ll = np.where(obs & carried, log_keep, 0.0).sum(axis=1) + np.where(~obs & carried, log_drop, 0.0).sum(axis=1)
            dropin = obs & ~carried
            any_di = dropin.any(axis=1)
            di = np.where(dropin, log_di_allele[None, :], 0.0).sum(axis=1)
        ll += np.where(any_di, di, no_di)
        total = ll if total is None else total + ll
    return total


def log_likelihood(loci: List[LocusSetup], d_known, d_unknown: float, pC: float, per_locus: bool = False):
    vals = []
    for s in loci:
        d = _dropout_vector(s, d_known, d_unknown)
        vals.append(logsumexp(s.log_prior + locus_log_lik_vector(s, d, pC)))
    return vals if per_locus else float(np.sum(vals))


@dataclass
class QualResult:
    log10_lr: float
    per_locus_log10: Dict[str, float]
    loglik_hp: float
    loglik_hd: float
    d_hp: float
    d_hd: float
    pC: float
    method: str
    notes: List[str] = field(default_factory=list)

    @property
    def lr(self) -> float:
        return 10 ** self.log10_lr


def lr_fixed(case: Case, d: float, pC: float, d_unknown: Optional[float] = None) -> QualResult:
    """LR with a user-specified drop-out probability."""
    du = d if d_unknown is None else d_unknown
    lp = case.build(case.hp)
    ld = case.build(case.hd)
    hp = log_likelihood(lp, d, du, pC, per_locus=True)
    hd = log_likelihood(ld, d, du, pC, per_locus=True)
    markers = [s.marker for s in lp]
    per = {case.display_marker(m): (a - b) / math.log(10) for m, a, b in zip(markers, hp, hd)}
    return QualResult(sum(per.values()), per, float(sum(hp)), float(sum(hd)), d, d, pC,
                      method=f"fixed Pr(D)={d:g}" + (f", Pr(D unknowns)={du:g}" if d_unknown is not None else ""))


def mle_dropout(loci: List[LocusSetup], pC: float) -> (float, float):
    """Maximum-likelihood estimate of a common drop-out probability."""
    f = lambda d: -log_likelihood(loci, d, d, pC)
    r = minimize_scalar(f, bounds=(1e-6, 0.999), method="bounded", options={"xatol": 1e-6})
    # guard against a boundary maximum missed by the bounded search
    best_d, best_v = r.x, r.fun
    for d0 in (1e-6, 0.01, 0.05, 0.2, 0.5, 0.9, 0.999):
        v = f(d0)
        if v < best_v:
            best_d, best_v = d0, v
    return float(best_d), float(-best_v)


def lr_mle(case: Case, pC: float) -> QualResult:
    """LR with drop-out estimated by maximum likelihood separately under Hp and Hd
    (MLE-based semi-continuous LR)."""
    lp = case.build(case.hp)
    ld = case.build(case.hd)
    dhp, _ = mle_dropout(lp, pC)
    dhd, _ = mle_dropout(ld, pC)
    hp = log_likelihood(lp, dhp, dhp, pC, per_locus=True)
    hd = log_likelihood(ld, dhd, dhd, pC, per_locus=True)
    per = {case.display_marker(s.marker): (a - b) / math.log(10) for s, a, b in zip(lp, hp, hd)}
    return QualResult(sum(per.values()), per, float(sum(hp)), float(sum(hd)), dhp, dhd, pC,
                      method="drop-out by maximum likelihood under each hypothesis")


def mle_dropout_per_contributor(loci: List[LocusSetup], pC: float) -> (List[float], float, float):
    """Maximum-likelihood drop-out probabilities with one Pr(D) for each typed contributor and one shared Pr(D)
    for the unknown contributors (as drop-out is set per contributor in LRmix). A major contributor then keeps a
    low Pr(D) while a minor / degraded one gets a high Pr(D), instead of both sharing one compromise value.
    Returns (d for the typed contributors, d for the unknowns, max log-likelihood)."""
    from scipy.optimize import minimize
    if not loci:
        return [], 0.1, 0.0
    nk = loci[0].n_known
    nu = loci[0].counts.shape[1] - nk
    npar = nk + (1 if nu > 0 else 0)
    lo, hi = 1e-6, 0.999

    def unpack(z):
        d = lo + (hi - lo) / (1.0 + np.exp(-np.clip(z, -40, 40)))
        return list(d[:nk]), (float(d[nk]) if nu > 0 else 0.1)

    def f(z):
        dk, du = unpack(z)
        v = log_likelihood(loci, dk, du, pC)
        return -v if np.isfinite(v) else 1e12

    def logit(d):
        d = min(max(d, lo + 1e-9), hi - 1e-9)
        return math.log((d - lo) / (hi - d))
    best = None
    d_common, _ = mle_dropout(loci, pC)
    for start in (d_common, 0.02, 0.3, 0.7):
        for mix in range(2):
            z0 = np.array([logit(start)] * npar)
            if mix and npar > 1:
                z0[0] = logit(0.02)                     # first typed contributor as a clean major
            r = minimize(f, z0, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
    dk, du = unpack(best.x)
    # a profile-likelihood fallback: never worse than the common-d solution
    v_common = log_likelihood(loci, d_common, d_common, pC)
    if v_common > -best.fun:
        return [d_common] * nk, d_common, float(v_common)
    return [float(x) for x in dk], float(du), float(-best.fun)


def lr_mle_per_contributor(case: Case, pC: float) -> QualResult:
    """LR with Pr(D) estimated per contributor (typed contributors individually, unknowns jointly) under each
    hypothesis. Less dependent on a single compromise Pr(D) for mixtures of a major and a minor contributor."""
    lp = case.build(case.hp)
    ld = case.build(case.hd)
    dkp, dup, _ = mle_dropout_per_contributor(lp, pC)
    dkd, dud, _ = mle_dropout_per_contributor(ld, pC)
    hp = log_likelihood(lp, dkp, dup, pC, per_locus=True)
    hd = log_likelihood(ld, dkd, dud, pC, per_locus=True)
    per = {case.display_marker(s.marker): (a - b) / math.log(10) for s, a, b in zip(lp, hp, hd)}
    names_p = list(case.hp.contributors) + [f"U{i + 1}" for i in range(case.hp.n_unknown)]
    names_d = list(case.hd.contributors) + [f"U{i + 1}" for i in range(case.hd.n_unknown)]
    dp = dkp + [dup] * case.hp.n_unknown
    dd = dkd + [dud] * case.hd.n_unknown
    res = QualResult(sum(per.values()), per, float(sum(hp)), float(sum(hd)),
                     float(np.mean(dp)) if dp else 0.0, float(np.mean(dd)) if dd else 0.0, pC,
                     method="drop-out by maximum likelihood per contributor")
    res.notes.append("Pr(D) under Hp: " + ", ".join(f"{n} {d:.3f}" for n, d in zip(names_p, dp)))
    res.notes.append("Pr(D) under Hd: " + ", ".join(f"{n} {d:.3f}" for n, d in zip(names_d, dd)))
    res.d_per_contributor = {"hp": dict(zip(names_p, dp)), "hd": dict(zip(names_d, dd))}
    return res


def sensitivity_dropout(case: Case, pC: float, grid: Optional[Sequence[float]] = None) -> Dict[float, float]:
    """log10 LR as a function of Pr(D) (sensitivity plot)."""
    grid = list(grid) if grid is not None else [round(x, 3) for x in np.linspace(0.01, 0.99, 50)]
    lp = case.build(case.hp)
    ld = case.build(case.hd)
    out = {}
    for d in grid:
        out[d] = (log_likelihood(lp, d, d, pC) - log_likelihood(ld, d, d, pC)) / math.log(10)
    return out


# ----------------------------------------------------------------------
# Drop-out estimation by simulation (Haned et al. 2012)
# ----------------------------------------------------------------------
def dropout_distribution(case: Case, hyp: Hypothesis, n_sim: int = 2000, seed: int = 1,
                         grid: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """
    For each d on a grid simulate n_sim replicate profiles under ``hyp``
    (unknown genotypes drawn from the allele frequencies, every allele copy
    dropping out with probability d, homozygote d^2) and keep the d values for
    which the simulated number of distinct observed alleles equals the number
    observed in the evidence (drop-in ignored).  Returns the
    accepted-d sample and its 5% / 50% / 95% quantiles.
    """
    rng = np.random.default_rng(seed)
    grid = np.array(grid if grid is not None else np.linspace(0.005, 0.995, 100))
    markers = case.used_markers()
    target = sum(len(set(case.evidence.loci[m].alleles)) for m in markers)
    known = {m: [case.references[n].genotype(m) for n in hyp.contributors] for m in markers}
    freqs = {}
    for m in markers:
        lf = case.locus_freqs(m)
        al = list(lf.keys())
        p = np.array([lf[a] for a in al]); p = p / p.sum()
        freqs[m] = (al, p)
    accepted = []
    for d in grid:
        n_alleles = np.zeros(n_sim, dtype=int)
        for m in markers:
            al, p = freqs[m]
            idx = {a: i for i, a in enumerate(al)}
            # dosage matrix (n_sim, nA) per contributor -> survive if any copy survives
            surv = np.zeros((n_sim, len(al)), dtype=bool)
            for g in known[m]:
                for a in g:
                    surv[:, idx[a]] |= rng.random(n_sim) > d
            for _u in range(hyp.n_unknown):
                for _c in range(2):
                    draw = rng.choice(len(al), size=n_sim, p=p)
                    keep = rng.random(n_sim) > d
                    surv[np.arange(n_sim)[keep], draw[keep]] = True
            n_alleles += surv.sum(axis=1)
        k = int(np.sum(n_alleles == target))
        accepted += [float(d)] * k
    if not accepted:
        return {"accepted": [], "q05": None, "q50": None, "q95": None, "target_alleles": target}
    a = np.array(accepted)
    return {"accepted": a.tolist(), "q05": float(np.quantile(a, 0.05)), "q50": float(np.quantile(a, 0.5)),
            "q95": float(np.quantile(a, 0.95)), "target_alleles": target}
