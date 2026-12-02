"""
Continuous (quantitative) gamma peak-height model of the continuous type
(Bleka, Storvik & Gill 2016, FSI:Genetics 21:35-44; Bleka et al. 2016 BMC
Bioinformatics).

For a genotype configuration, the expected contribution at allele position a is

    c_a = sum_k Mx_k * n_ak * beta ** x_a          (x_a = (bp_a - 125)/100, degradation)

with backward stutter proportion xi moving part of the parent's (a+1) signal:

    s_a = (1 - xi - xf) * c_a + xi * c_{a+1} + xf * c_{a-1}

(xf: optional forward stutter proportion, from the allele one repeat shorter).
Replicate amplifications of the same extract share the genotypes and the
parameters; their likelihoods multiply for each genotype combination.

and the peak height is gamma distributed with

    shape = s_a / omega^2,   scale = mu * omega^2      (mean mu*s_a, CV omega/sqrt(s_a))

* observed peak (height y >= AT) with s_a > 0 : gamma density f(y)
* position with s_a > 0 not observed          : drop-out, F(AT)   (gamma CDF)
* observed peak with s_a = 0                  : drop-in, pC * p_a * lambda * exp(-lambda (y - AT))
* locus without drop-in                       : (1 - pC)

Parameters (Mx, mu, omega, beta, xi) are shared across loci and estimated by
maximum likelihood separately under Hp and under Hd; LR = max L(Hp) / max L(Hd)
(MLE-based LR).  Several random starts are used because the
likelihood surface can be multimodal; the number of starts reaching the best
maximum is reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, gammainc

from .case import Case, Hypothesis
from .popgen import LocusSetup, logsumexp

LOG10 = math.log(10.0)


@dataclass
class ContinuousSettings:
    pC: float = 0.05
    lambda_dropin: float = 0.01       # usual default drop-in peak-height rate
    degradation: bool = False         # needs fragment sizes (kit file)
    stutter: bool = False             # backward stutter
    xi_max: float = 0.5
    forward_stutter: bool = False     # forward (+1 repeat) stutter
    xf_max: float = 0.15
    n_starts: int = 6
    seed: int = 1
    size_lookup: Optional[object] = None
    early_stop: bool = True           # stop the remaining starts once 3 starts reach the same maximum
    analytic_gradient: bool = True    # gradient from the copy-pattern table (no stutter); False = numerical


@dataclass
class Params:
    mx: np.ndarray
    mu: float
    omega: float
    beta: float = 1.0
    xi: float = 0.0
    xf: float = 0.0

    def as_dict(self) -> dict:
        return {"Mx": [float(x) for x in self.mx], "mu": self.mu, "omega": self.omega, "beta": self.beta, "xi": self.xi,
                "xf": self.xf}


def _stuttered(s: LocusSetup, p: Params, c: np.ndarray) -> np.ndarray:
    """Apply backward (xi) and forward (xf) stutter to the expected signal c (rows x positions)."""
    xi = p.xi if (p.xi > 0 and s.parent_index is not None) else 0.0
    xf = p.xf if (p.xf > 0 and getattr(s, "fparent_index", None) is not None) else 0.0
    if xi == 0 and xf == 0:
        return c
    out = (1.0 - xi - xf) * c
    if xi:
        par = s.parent_index
        out = out + xi * np.where(par[None, :] >= 0, c[:, np.maximum(par, 0)], 0.0)
    if xf:
        fp = s.fparent_index
        out = out + xf * np.where(fp[None, :] >= 0, c[:, np.maximum(fp, 0)], 0.0)
    return out


def pattern_codes(N: np.ndarray) -> np.ndarray:
    """Allele-copy pattern of each combination and allele, coded base 3 over contributors (M, nP)."""
    K = N.shape[1]
    out = np.zeros((N.shape[0], N.shape[2]), dtype=np.int32)
    for k in range(K):
        out += N[:, k, :].astype(np.int32) * (3 ** k)
    return out


def _patterns(s: LocusSetup):
    """Cache: the allele-copy pattern (n_1..n_K, each 0-2) of every genotype combination and allele, coded base 3
    and stored per allele column (nP, M) as small integers, plus the table of all 3^K patterns. The expected
    signal of an allele depends only on its pattern, so the gamma terms are computed once per pattern and
    looked up per column (fast and memory-light for millions of combinations)."""
    cache = getattr(s, "_pat_cache", None)
    if cache is None:
        N = np.asarray(s.counts)
        K = N.shape[1]
        if N.size == 0 or N.max() > 2 or N.min() < 0 or 3 ** K > 65535:
            cache = (None, None)
        else:
            pat = pattern_codes(N)                                             # (M, nP)
            dt = np.uint8 if 3 ** K <= 255 else np.uint16
            patT = np.ascontiguousarray(pat.T.astype(dt))                     # (nP, M)
            Q = np.array([[(r // (3 ** k)) % 3 for k in range(K)] for r in range(3 ** K)], float)
            cache = (patT, Q)
        s._pat_cache = cache
    return cache


def locus_log_lik_vector(s: LocusSetup, p: Params, at: float, pC: float, lam: float) -> np.ndarray:
    """log P(E_locus | genotype combination), summed over the replicate amplifications."""
    fr = _fast_locus(s, p, at, pC, lam, want_vector=True)
    if fr is not None:
        return fr[1]
    stut = (p.xi > 0 and s.parent_index is not None) or (p.xf > 0 and getattr(s, "fparent_index", None) is not None)
    cache = None if stut else _patterns(s)
    ll = None
    for obs, hts in s.views():
        if cache is not None and cache[0] is not None:
            v = _locus_ll_patterns(s, p, at, pC, lam, *cache, observed=obs, heights=hts)
        else:
            v = _locus_ll_full(s, p, at, pC, lam, observed=obs, heights=hts)
        ll = v if ll is None else ll + v
    return ll


def _table(s, p, at, Q, s_obs, s_h):
    """Gamma log-terms of every copy pattern (rows) at every allele position (columns), and the mask of patterns with
    expected signal."""
    nP = len(s.freqs)
    cP = Q @ np.asarray(p.mx, float)                                    # (P,) signal per pattern
    if s.deg_x is not None and p.beta != 1.0:
        c = cP[:, None] * np.power(p.beta, s.deg_x)[None, :]            # (P, nP)
    else:
        c = np.repeat(cP[:, None], nP, axis=1)
    shape = c / (p.omega ** 2)
    scale = p.mu * p.omega ** 2
    obs = s_obs[None, :]
    pos = shape > 1e-12
    y = s_h[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_shape = np.where(pos, shape, 1.0)
        logpdf = (safe_shape - 1.0) * np.log(np.maximum(y, 1e-300)) - y / scale - gammaln(safe_shape) - safe_shape * math.log(scale)
        cdf = gammainc(safe_shape, at / scale)
        logcdf = np.log(np.maximum(cdf, 1e-300))
    return np.where(obs & pos, logpdf, 0.0) + np.where(~obs & pos, logcdf, 0.0), pos


def _locus_ll_patterns(s, p, at, pC, lam, patT, Q, observed=None, heights=None) -> np.ndarray:
    s_obs = s.observed if observed is None else observed
    s_h = s.heights if heights is None else heights
    nP = len(s.freqs)
    T, pos = _table(s, p, at, Q, s_obs, s_h)
    obs = s_obs[None, :]
    M = patT.shape[1]
    ll = np.zeros(M)
    for j in range(nP):
        ll += T[patT[j], j]
    # drop-in: an observed allele with no expected signal (no carrier, or carriers with Mx = 0)
    Dt = obs & ~pos                                                    # (P, nP)
    no_di = math.log(1.0 - pC) if pC < 1 else -np.inf
    if not Dt.any():
        return ll + no_di
    cols = [j for j in range(nP) if Dt[:, j].any()]
    any_m = np.zeros(M, dtype=bool)
    for j in cols:
        any_m |= Dt[patT[j], j]
    if pC > 0:
        log_di = math.log(pC) + np.log(np.maximum(s.freqs, 1e-300)) + math.log(lam) - lam * (s_h - at)
        W = np.where(Dt, log_di[None, :], 0.0)
        di = np.zeros(M)
        for j in cols:
            di += W[patT[j], j]
    else:
        di = np.where(any_m, -np.inf, 0.0)
    ll += np.where(any_m, di, no_di)
    return ll


def _locus_ll_full(s: LocusSetup, p: Params, at: float, pC: float, lam: float, observed=None, heights=None) -> np.ndarray:
    s_obs = s.observed if observed is None else observed
    s_h = s.heights if heights is None else heights
    N = s.counts                                         # (M, K, nP)
    c = np.einsum("mkp,k->mp", N, p.mx)                  # (M, nP)
    if s.deg_x is not None and p.beta != 1.0:
        c = c * np.power(p.beta, s.deg_x)[None, :]
    c = _stuttered(s, p, c)
    shape = c / (p.omega ** 2)
    scale = p.mu * p.omega ** 2
    obs = s_obs[None, :]
    pos = shape > 1e-12
    y = s_h[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_shape = np.where(pos, shape, 1.0)
        logpdf = (safe_shape - 1.0) * np.log(np.maximum(y, 1e-300)) - y / scale - gammaln(safe_shape) - safe_shape * math.log(scale)
        cdf = gammainc(safe_shape, at / scale)
        logcdf = np.log(np.maximum(cdf, 1e-300))
    ll = np.where(obs & pos, logpdf, 0.0).sum(axis=1)
    ll += np.where(~obs & pos, logcdf, 0.0).sum(axis=1)
    dropin = obs & ~pos
    any_di = dropin.any(axis=1)
    if pC > 0:
        log_di = math.log(pC) + np.log(np.maximum(s.freqs, 1e-300)) + math.log(lam) - lam * (s_h - at)
    else:
        log_di = np.full(len(s.freqs), -np.inf)
    with np.errstate(invalid="ignore"):
        di = np.where(dropin, log_di[None, :], 0.0).sum(axis=1)
    ll += np.where(any_di, di, math.log(1.0 - pC) if pC < 1 else -np.inf)
    return ll


# ----------------------------------------------------------------------
# Fast evaluation of the pattern path: drop-in folded into the pattern table, combinations split into blocks that
# run in parallel threads (NumPy releases the GIL in the gathers and reductions).
# ----------------------------------------------------------------------
import os as _os
from concurrent.futures import ThreadPoolExecutor as _TPE

_N_THREADS = max(1, min(8, (_os.cpu_count() or 1)))
_POOL = None
_BLOCK = 262144


def _pool():
    global _POOL
    if _POOL is None and _N_THREADS > 1:
        _POOL = _TPE(max_workers=_N_THREADS)
    return _POOL


def _blocks(M: int):
    if M <= _BLOCK or _N_THREADS == 1:
        return [(0, M)]
    n = max(_N_THREADS, -(-M // (4 * _BLOCK)))
    step = -(-M // n)
    return [(i, min(M, i + step)) for i in range(0, M, step)]


def _col_tables(s, xi_on: bool, xf_on: bool):
    """Per allele column j: the distinct (own, back-stutter parent, forward-stutter parent) copy-pattern triples that
    occur among the genotype combinations (rows, -1 = no such parent) and each combination's row index (inv). The
    expected signal at j depends only on that triple, so the gamma terms are computed per distinct triple."""
    key = (bool(xi_on), bool(xf_on))
    cache = getattr(s, "_col_cache", None)
    if cache is None:
        cache = {}
        s._col_cache = cache
    if key in cache:
        return cache[key]
    patT, Qm = _patterns(s)
    nPat = Qm.shape[0]
    nP, M = patT.shape
    par = s.parent_index if (xi_on and s.parent_index is not None) else np.full(nP, -1)
    fpar = s.fparent_index if (xf_on and getattr(s, "fparent_index", None) is not None) else np.full(nP, -1)
    cols = []
    for j in range(nP):
        if par[j] < 0 and fpar[j] < 0:
            rows = np.stack([np.arange(nPat), -np.ones(nPat, int), -np.ones(nPat, int)], axis=1)
            cols.append((rows, patT[j]))
            continue
        code = patT[j].astype(np.int64)
        mult = nPat
        if par[j] >= 0:
            code = code + mult * patT[par[j]].astype(np.int64)
        mult *= nPat
        if fpar[j] >= 0:
            code = code + mult * patT[fpar[j]].astype(np.int64)
        present = np.bincount(code, minlength=1) > 0
        uniq = np.flatnonzero(present)
        mapping = np.zeros(len(present), dtype=np.int64)
        mapping[uniq] = np.arange(len(uniq))
        dt = np.uint16 if len(uniq) < 65536 else np.uint32
        inv = mapping[code].astype(dt)
        p0 = uniq % nPat
        p1 = (uniq // nPat) % nPat if par[j] >= 0 else -np.ones(len(uniq), int)
        p2 = uniq // (nPat * nPat) if fpar[j] >= 0 else -np.ones(len(uniq), int)
        cols.append((np.stack([p0, p1, p2], axis=1), inv))
    cache[key] = (cols, par, fpar)
    return cache[key]


def _col_terms(s, p, at, Qm, cols, par, fpar, obs, hts, floor=None):
    """Gamma log-terms and expected signal of every distinct row of every column (flat arrays + offsets)."""
    cP = Qm @ np.asarray(p.mx, float)
    nP = len(cols)
    dg = np.power(p.beta, s.deg_x) if (s.deg_x is not None and p.beta != 1.0) else np.ones(nP)
    xi = p.xi if (par >= 0).any() else 0.0
    xf = p.xf if (fpar >= 0).any() else 0.0
    sig, yv, ov, colid = [], [], [], []
    for j, (rows, _) in enumerate(cols):
        v = (1.0 - xi - xf) * cP[rows[:, 0]] * dg[j]
        if par[j] >= 0:
            v = v + xi * cP[rows[:, 1]] * dg[par[j]]
        if fpar[j] >= 0:
            v = v + xf * cP[rows[:, 2]] * dg[fpar[j]]
        sig.append(v)
    off = np.cumsum([0] + [len(x) for x in sig])
    sig = np.concatenate(sig)
    colid = np.repeat(np.arange(nP), np.diff(off))
    y = hts[colid]
    ob = obs[colid]
    shape = sig / (p.omega ** 2)
    scale = p.mu * p.omega ** 2
    pos = shape > 1e-12
    if floor is None:
        floor = bool(np.all(np.asarray(p.mx) > 0))     # Mx exactly 0 (user input): that person's alleles are drop-in
    if floor:
        zr = np.concatenate([(r[:, 0] == 0) & (r[:, 1] <= 0) & (r[:, 2] <= 0) for r, _ in cols])
        shape = np.where(zr, shape, np.maximum(shape, 1e-12))
        pos = ~zr
    with np.errstate(divide="ignore", invalid="ignore"):
        ss = np.where(pos, shape, 1.0)
        logpdf = (ss - 1.0) * np.log(np.maximum(y, 1e-300)) - y / scale - gammaln(ss) - ss * math.log(scale)
        logcdf = np.log(np.maximum(gammainc(ss, at / scale), 1e-300))
    T = np.where(ob & pos, logpdf, 0.0) + np.where(~ob & pos, logcdf, 0.0)
    return T, pos, sig, off, colid


def _engine_ok(s, p):
    return _patterns(s)[0] is not None


def _folded(s, p, at, pC, lam):
    """Per replicate: folded flat tables (gamma terms + drop-in at observed alleles without expected signal) and the
    per-combination 'no drop-in' term. None if some carried allele has no expected signal (Mx ~ 0)."""
    patT, Qm = _patterns(s)
    xi_on = p.xi > 0 and s.parent_index is not None
    xf_on = p.xf > 0 and getattr(s, "fparent_index", None) is not None
    cols, par, fpar = _col_tables(s, xi_on, xf_on)
    no_di = math.log(1.0 - pC) if pC < 1 else -np.inf
    out = []
    for v, (obs, hts) in enumerate(s.views()):
        T, pos, sig, off, colid = _col_terms(s, p, at, Qm, cols, par, fpar, obs, hts)
        zero_row = np.concatenate([(r[:, 0] == 0) & (r[:, 1] <= 0) & (r[:, 2] <= 0) for r, _ in cols])
        if np.any(pos == zero_row):              # a carried pattern without signal (an Mx exactly 0): general path
            return None
        ob = obs[colid]
        with np.errstate(divide="ignore"):
            log_di = (math.log(pC) + np.log(np.maximum(s.freqs, 1e-300)) + math.log(lam) - lam * (hts - at)) if pC > 0 \
                else np.full(len(s.freqs), -np.inf)
        Tf = np.where(ob & zero_row, log_di[colid], T)
        ck = ("nodi", xi_on, xf_on, v, no_di)
        cc = s._col_cache
        nodi = cc.get(ck)
        if nodi is None:
            anym = np.zeros(patT.shape[1], dtype=bool)
            for j in np.nonzero(obs)[0]:
                rows, inv = cols[j]
                z = (rows[:, 0] == 0) & (rows[:, 1] <= 0) & (rows[:, 2] <= 0)
                if z.any():
                    anym |= z[inv]
            nodi = np.where(anym, 0.0, no_di)
            cc[ck] = nodi
        out.append(([Tf[off[j]:off[j + 1]] for j in range(len(cols))], nodi))
    return out, cols, par, fpar, (xi_on, xf_on)


def _fast_locus(s, p, at, pC, lam, grad_pm=None, want_vector=False):
    """log P(E_locus | H) from the per-column tables in parallel blocks; with grad_pm also the gradient terms; with
    want_vector the per-combination log-likelihood. None if the general path must be used."""
    if not _engine_ok(s, p):
        return None
    fo = _folded(s, p, at, pC, lam)
    if fo is None:
        return None
    tabs, cols, par, fpar, key = fo
    patT = _patterns(s)[0]
    M = patT.shape[1]
    nP = len(cols)
    a = np.empty(M)

    def part(lo, hi):
        x = s.log_prior[lo:hi].copy()
        for Tl, nodi in tabs:
            for j in range(nP):
                x += Tl[j][cols[j][1][lo:hi]]
            x += nodi[lo:hi]
        a[lo:hi] = x
        m = float(x.max()) if hi > lo else -np.inf
        return m, (float(np.exp(x - m).sum()) if np.isfinite(m) else 0.0)

    bl = _blocks(M)
    pool = _pool()
    res = list(pool.map(lambda b: part(*b), bl)) if (pool and len(bl) > 1) else [part(*b) for b in bl]
    mm = max(r[0] for r in res)
    if not np.isfinite(mm):
        L = -np.inf
    else:
        L = mm + math.log(sum(se * math.exp(m - mm) for m, se in res if np.isfinite(m)))
    if want_vector:
        return L, a - s.log_prior
    if grad_pm is None or not np.isfinite(L):
        return L, None
    W = _column_weights(a, L, cols, bl, pool)
    g = np.zeros(len(grad_pm))
    Qm = _patterns(s)[1]
    views = s.views()
    for k, (pp, pn) in enumerate(grad_pm):
        d = 0.0
        for obs, hts in views:
            d = d + _col_terms(s, pp, at, Qm, cols, par, fpar, obs, hts)[0] - _col_terms(s, pn, at, Qm, cols, par, fpar, obs, hts)[0]
        g[k] = float(np.dot(W, d))
    return L, g


def _column_weights(a, L, cols, bl, pool):
    """Posterior weight of every distinct row of every column (flat, same order as _col_terms)."""
    sizes = [len(r) for r, _ in cols]

    def wpart(lo, hi):
        w = np.exp(a[lo:hi] - L)
        # combinations with negligible posterior weight (< 1e-15 each; together < 1e-8) are skipped
        sel = np.flatnonzero(w > 1e-15)
        w = w[sel]
        return np.concatenate([np.bincount(inv[lo:hi][sel], weights=w, minlength=n) for (r, inv), n in zip(cols, sizes)])

    Ws = list(pool.map(lambda b: wpart(*b), bl)) if (pool and len(bl) > 1) else [wpart(*b) for b in bl]
    return np.sum(Ws, axis=0)


def gradient_capable(loci: List[LocusSetup], settings: "ContinuousSettings") -> bool:
    """Analytic-gradient path: copy-pattern tables available and no stutter (the expected signal of an allele then
    depends on its own copy pattern only)."""
    return all(_patterns(s)[0] is not None for s in loci)


def log_likelihood_grad(loci: List[LocusSetup], tr: "_Transform", z: np.ndarray, at: float, pC: float, lam: float,
                        h: float = 1e-5):
    """Log-likelihood and its gradient on the optimiser's scale z. The likelihood of a locus is a sum over genotype
    combinations m of prior_m * exp(sum_j T[pattern_mj, j]); its derivative is therefore sum_{p,j} W[p,j] dT[p,j],
    with W[p,j] the posterior weight of the combinations carrying pattern p at allele j. Only the small pattern
    table T is differentiated (central differences); the millions of combinations are visited once, as in one
    likelihood evaluation, instead of once per parameter."""
    z = np.asarray(z, float)
    p = tr.to_params(z)
    n = len(z)
    pm = []
    for k in range(n):
        e = np.zeros(n); e[k] = h
        pm.append((tr.to_params(z + e), tr.to_params(z - e)))
    total, g = 0.0, np.zeros(n)
    for s in loci:
        fr = _fast_locus(s, p, at, pC, lam, grad_pm=pm)
        if fr is not None:
            total += fr[0]
            if not np.isfinite(fr[0]):
                return total, g
            g += fr[1] / (2 * h)
            continue
        patT, Qm = _patterns(s)
        a = s.log_prior + locus_log_lik_vector(s, p, at, pC, lam)
        L = logsumexp(a)
        total += L
        if not np.isfinite(L):
            return total, g
        w = np.exp(a - L)
        nPat, nP = Qm.shape[0], patT.shape[0]
        Wpj = np.empty((nPat, nP))
        for j in range(nP):
            Wpj[:, j] = np.bincount(patT[j], weights=w, minlength=nPat)
        views = s.views()
        for k, (pp, pn) in enumerate(pm):
            d = 0.0
            for obs, hts in views:
                d = d + _table(s, pp, at, Qm, obs, hts)[0] - _table(s, pn, at, Qm, obs, hts)[0]
            g[k] += float(np.sum(Wpj * d)) / (2 * h)
    return total, g


def _locus_logL(s, p, at, pC, lam) -> float:
    fr = _fast_locus(s, p, at, pC, lam)
    if fr is not None:
        return fr[0]
    return logsumexp(s.log_prior + locus_log_lik_vector(s, p, at, pC, lam))


def log_likelihood(loci: List[LocusSetup], p: Params, at: float, pC: float, lam: float, per_locus=False):
    vals = [_locus_logL(s, p, at, pC, lam) for s in loci]
    return vals if per_locus else float(np.sum(vals))


def _sigmoid(x: float) -> float:
    x = min(max(float(x), -_Transform_Z_SIG), _Transform_Z_SIG)
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


_Transform_Z_SIG = 35.0


# ----------------------------------------------------------------------
# Parameter transformation for unconstrained optimisation
# ----------------------------------------------------------------------
class _Transform:
    def __init__(self, K: int, settings: ContinuousSettings):
        self.K = K
        self.s = settings

    def n(self) -> int:
        return (self.K - 1) + 2 + int(self.s.degradation) + int(self.s.stutter) + int(self.s.forward_stutter)

    # bounds on the transformed scale keep every exp() finite (fixes OverflowError
    # reported when the optimiser wanders far out, e.g. 2 unknowns + stutter)
    Z_MX = 30.0
    LOG_MU = (0.0, math.log(1e6))
    LOG_OMEGA = (math.log(1e-3), math.log(5.0))
    Z_SIG = 35.0

    def to_params(self, z: np.ndarray) -> Params:
        K = self.K
        z = np.asarray(z, dtype=float)
        zz = np.clip(np.concatenate([z[:K - 1], [0.0]]), -self.Z_MX, self.Z_MX)
        e = np.exp(zz - zz.max())
        mx = e / e.sum()
        i = K - 1
        mu = math.exp(min(max(z[i], self.LOG_MU[0]), self.LOG_MU[1]))
        omega = math.exp(min(max(z[i + 1], self.LOG_OMEGA[0]), self.LOG_OMEGA[1]))
        i += 2
        beta, xi = 1.0, 0.0
        if self.s.degradation:
            beta = _sigmoid(z[i]); i += 1
        if self.s.stutter:
            xi = self.s.xi_max * _sigmoid(z[i]); i += 1
        xf = 0.0
        if self.s.forward_stutter:
            xf = self.s.xf_max * _sigmoid(z[i]); i += 1
        return Params(mx, mu, omega, beta, xi, xf)

    def from_params(self, p: Params) -> np.ndarray:
        mx = np.clip(p.mx, 1e-6, None)
        z = list(np.log(mx[:-1] / mx[-1]))
        z += [math.log(p.mu), math.log(p.omega)]
        if self.s.degradation:
            b = min(max(p.beta, 1e-4), 1 - 1e-4); z.append(math.log(b / (1 - b)))
        if self.s.stutter:
            x = min(max(p.xi / self.s.xi_max, 1e-4), 1 - 1e-4); z.append(math.log(x / (1 - x)))
        if self.s.forward_stutter:
            x = min(max(p.xf / self.s.xf_max, 1e-4), 1 - 1e-4); z.append(math.log(x / (1 - x)))
        return np.array(z)


@dataclass
class FitResult:
    hypothesis: Hypothesis
    params: Params
    loglik: float
    per_locus: List[float]
    n_starts: int
    start_logliks: List[float]
    converged_same: int           # how many starts reached the best maximum (within 0.01)
    loci: List[LocusSetup] = field(repr=False, default_factory=list)


def fit(case: Case, hyp: Hypothesis, settings: ContinuousSettings, loci: Optional[List[LocusSetup]] = None) -> FitResult:
    if loci is None:
        loci = case.build(hyp, continuous=True, size_lookup=settings.size_lookup, forward_stutter=settings.forward_stutter)
    K = hyp.n_contributors
    if K < 1:
        raise ValueError("Hypothesis must have at least one contributor")
    at = case.analytical_threshold
    tr = _Transform(K, settings)
    rng = np.random.default_rng(settings.seed)

    sums = [s.heights[s.observed].sum() for s in loci if s.observed.any()]
    mu0 = max(float(np.mean(sums)) / 2.0, at) if sums else 500.0

    def nll(z):
        if not np.all(np.isfinite(z)):
            return 1e12
        p = tr.to_params(z)
        v = log_likelihood(loci, p, at, settings.pC, settings.lambda_dropin)
        return 1e12 if not np.isfinite(v) else -v

    starts = []
    for i in range(settings.n_starts):
        mx = rng.dirichlet(np.ones(K)) if i > 0 else np.sort(np.linspace(1.0, 0.3, K) / np.linspace(1.0, 0.3, K).sum())[::-1]
        p0 = Params(mx, mu0 * math.exp(rng.normal(0, 0.3)) if i > 0 else mu0,
                    0.2 if i == 0 else float(rng.uniform(0.05, 0.6)),
                    0.8 if i == 0 else float(rng.uniform(0.3, 0.99)),
                    0.05 if i == 0 else float(rng.uniform(0.01, 0.2)),
                    0.02 if i == 0 else float(rng.uniform(0.005, 0.08)))
        starts.append(tr.from_params(p0))
    results = []

    use_grad = settings.analytic_gradient and gradient_capable(loci, settings)

    def nll_grad(z):
        if not np.all(np.isfinite(z)):
            return 1e12, np.zeros(len(z))
        v, g = log_likelihood_grad(loci, tr, z, at, settings.pC, settings.lambda_dropin)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e12, np.zeros(len(z))
        return -v, -g

    def refine(z):
        r2 = minimize(nll, z, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        return r2

    for z0 in starts:
        if tr.n() == 0:
            results.append((nll(z0), z0)); continue
        if use_grad:
            r = minimize(nll_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7})
            results.append((float(r.fun), r.x))
        else:
            r = minimize(nll, z0, method="L-BFGS-B", options={"maxiter": 2000})
            r2 = refine(r.x)            # every start is polished: L-BFGS-B alone can stop on a ridge (Mx -> 0)
            best = r2 if r2.fun < r.fun else r
            results.append((float(best.fun), best.x))
        if settings.early_stop and len(results) >= 3:
            b = min(v for v, _ in results)
            if sum(1 for v, _ in results if abs(v - b) < 0.01) >= 3:
                break
    results.sort(key=lambda t: t[0])
    if use_grad and tr.n() > 0 and float(np.min(tr.to_params(results[0][1]).mx)) < 0.02:
        # best maximum with a contributor near Mx = 0 (a ridge where the gradient is flat): a short simplex step,
        # then a final gradient polish; replaces the best result only if higher
        z = results[0][1]
        r2 = minimize(nll, z, method="Nelder-Mead", options={"maxiter": 20 * tr.n(), "xatol": 1e-5, "fatol": 1e-7})
        if r2.fun < results[0][0] - 1e-9:
            r3 = minimize(nll_grad, r2.x, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7})
            best = r3 if r3.fun < r2.fun else r2
            results[0] = (float(best.fun), best.x)
            results.sort(key=lambda t: t[0])
    best_nll, best_z = results[0]
    p = tr.to_params(best_z)
    per = log_likelihood(loci, p, at, settings.pC, settings.lambda_dropin, per_locus=True)
    same = sum(1 for v, _ in results if abs(v - best_nll) < 0.01)
    return FitResult(hyp, p, -best_nll, per, len(results), [-v for v, _ in results], same, loci)


@dataclass
class ContResult:
    log10_lr: float
    per_locus_log10: Dict[str, float]
    fit_hp: FitResult
    fit_hd: FitResult
    settings: ContinuousSettings

    @property
    def lr(self) -> float:
        return 10 ** self.log10_lr


def lr_mle(case: Case, settings: Optional[ContinuousSettings] = None) -> ContResult:
    settings = settings or ContinuousSettings()
    fhp = fit(case, case.hp, settings)
    fhd = fit(case, case.hd, settings)
    per = {case.display_marker(s.marker): (a - b) / LOG10 for s, a, b in zip(fhp.loci, fhp.per_locus, fhd.per_locus)}
    return ContResult((fhp.loglik - fhd.loglik) / LOG10, per, fhp, fhd, settings)


# ----------------------------------------------------------------------
# Deconvolution, fitted heights and model validation
# ----------------------------------------------------------------------
def genotype_posteriors(fr: FitResult, case: Case, settings: ContinuousSettings, top: int = 5):
    """Posterior probabilities of the unknown contributors' genotypes at the MLE."""
    out = []
    at = case.analytical_threshold
    for s in fr.loci:
        lw = s.log_prior + locus_log_lik_vector(s, fr.params, at, settings.pC, settings.lambda_dropin)
        w = np.exp(lw - logsumexp(lw))
        order = np.argsort(-w)[:top]
        joint = [(s.unknown_genotypes[i], float(w[i])) for i in order]
        marg = []
        nU = len(s.unknown_genotypes[0])
        lazy = hasattr(s.unknown_genotypes, "marginal_index")
        for u in range(nU):
            d: Dict[Tuple[str, str], float] = {}
            if lazy:
                lab = s.unknown_genotypes.labels()
                tot = np.bincount(s.unknown_genotypes.marginal_index(u), weights=w, minlength=len(lab))
                for g, v in enumerate(tot):
                    d[lab[g]] = d.get(lab[g], 0.0) + float(v)
            else:
                for i, gs in enumerate(s.unknown_genotypes):
                    d[gs[u]] = d.get(gs[u], 0.0) + w[i]
            marg.append(sorted(d.items(), key=lambda t: -t[1])[:top])
        out.append({"marker": case.display_marker(s.marker), "joint": joint, "marginal": marg})
    return out


def _signal_posterior(s, p, at, pC, lam):
    """(expected signal per combination and allele position (M, nP) as a callable over columns, posterior weights)
    for diagnostics. With the column tables: per allele the distinct expected signals and their posterior weights."""
    fr = _fast_locus(s, p, at, pC, lam, want_vector=True) if _engine_ok(s, p) else None
    if fr is not None and np.isfinite(fr[0]):
        L, vec = fr
        a = s.log_prior + vec
        xi_on = p.xi > 0 and s.parent_index is not None
        xf_on = p.xf > 0 and getattr(s, "fparent_index", None) is not None
        cols, par, fpar = _col_tables(s, xi_on, xf_on)
        W = _column_weights(a, L, cols, _blocks(len(a)), _pool())
        Qm = _patterns(s)[1]
        sig = _col_terms(s, p, at, Qm, cols, par, fpar, s.observed, s.heights)[2]
        off = np.cumsum([0] + [len(r) for r, _ in cols])
        return [(sig[off[j]:off[j + 1]], W[off[j]:off[j + 1]]) for j in range(len(cols))]
    lw = s.log_prior + locus_log_lik_vector(s, p, at, pC, lam)
    w = np.exp(lw - logsumexp(lw))
    c = np.einsum("mkp,k->mp", s.counts, p.mx)
    if s.deg_x is not None and p.beta != 1.0:
        c = c * np.power(p.beta, s.deg_x)[None, :]
    c = _stuttered(s, p, c)
    return [(c[:, j], w) for j in range(c.shape[1])]


def fitted_heights(fr: FitResult, case: Case, settings: ContinuousSettings):
    """Observed vs. posterior-expected peak height for each observed allele."""
    rows = []
    at = case.analytical_threshold
    p = fr.params
    for s in fr.loci:
        sp = _signal_posterior(s, p, at, settings.pC, settings.lambda_dropin)
        for i, a in enumerate(s.alleles):
            if s.observed[i]:
                sig, w = sp[i]
                rows.append({"marker": case.display_marker(s.marker), "allele": a, "observed": float(s.heights[i]),
                             "expected": float(np.sum(w * sig) * p.mu)})
    return rows


def validation_pvalues(fr: FitResult, case: Case, settings: ContinuousSettings):
    """
    Probability-integral transform of each observed peak height under the
    fitted model, conditional on the peak being above AT:
        u = sum_g w_g [F(y | g) - F(AT | g)] / [1 - F(AT | g)]
    Under a well-fitting model the u values are ~Uniform(0,1) (
    model-validation PP-plot).  Peaks explained only as drop-in are skipped.
    """
    from scipy.stats import kstest
    at = case.analytical_threshold
    p = fr.params
    us, labels = [], []
    scale = p.mu * p.omega ** 2
    for s in fr.loci:
        sp = _signal_posterior(s, p, at, settings.pC, settings.lambda_dropin)
        for i, a in enumerate(s.alleles):
            if not s.observed[i]:
                continue
            sig, w = sp[i]
            sh = sig / p.omega ** 2
            ok = sh > 1e-12
            if not np.any(ok) or w[ok].sum() < 1e-6:
                continue
            Fy = gammainc(np.where(ok, sh, 1), s.heights[i] / scale)
            Fa = gammainc(np.where(ok, sh, 1), at / scale)
            u = np.where(ok, (Fy - Fa) / np.maximum(1 - Fa, 1e-300), 0.0)
            ww = np.where(ok, w, 0.0); ww = ww / ww.sum()
            us.append(float(np.sum(ww * u)))
            labels.append(f"{case.display_marker(s.marker)}:{a}")
    n = len(us)
    ks_p = float(kstest(us, "uniform").pvalue) if n >= 3 else float("nan")
    # Bonferroni-adjusted two-sided 95% envelope for each order statistic (Beta distribution)
    from scipy.stats import beta as beta_dist
    alpha = 0.05 / max(n, 1)
    env = [(float(beta_dist.ppf(alpha / 2, k, n + 1 - k)), float(beta_dist.ppf(1 - alpha / 2, k, n + 1 - k))) for k in range(1, n + 1)]
    srt = sorted(zip(us, labels))
    outside = [lab for (u, lab), (lo, hi) in zip(srt, env) if u < lo or u > hi]
    return {"u": us, "labels": labels, "ks_pvalue": ks_p, "envelope": env, "outside_envelope": outside}


# ----------------------------------------------------------------------
# Bayesian sampling of the parameters (Metropolis-Hastings)
# ----------------------------------------------------------------------
def mcmc(case: Case, hyp: Hypothesis, settings: ContinuousSettings, start: Params, n_iter: int = 3000,
         n_chains: int = 4, step: float = 0.05, seed: int = 7, loci: Optional[List[LocusSetup]] = None):
    """
    Random-walk Metropolis on the transformed parameters with flat priors on
    the transformed scale.  Returns chains of Mx and the Gelman-Rubin R-hat for
    every parameter.  Intended for assessing parameter uncertainty; the LR
    reported by GenoLR is the MLE-based one.
    """
    if loci is None:
        loci = case.build(hyp, continuous=True, size_lookup=settings.size_lookup, forward_stutter=settings.forward_stutter)
    K = hyp.n_contributors
    tr = _Transform(K, settings)
    at = case.analytical_threshold
    rng = np.random.default_rng(seed)
    z_hat = tr.from_params(start)
    d = len(z_hat)

    def ll(z):
        return log_likelihood(loci, tr.to_params(z), at, settings.pC, settings.lambda_dropin)

    chains = []
    accept = []
    for c in range(n_chains):
        z = z_hat + rng.normal(0, step, d)
        cur = ll(z)
        samples = np.zeros((n_iter, d))
        acc = 0
        for t in range(n_iter):
            prop = z + rng.normal(0, step, d)
            v = ll(prop)
            if np.log(rng.random()) < v - cur:
                z, cur = prop, v
                acc += 1
            samples[t] = z
        chains.append(samples[n_iter // 2:])
        accept.append(acc / n_iter)
    chains = np.array(chains)                     # (C, T, d)
    C, T, _ = chains.shape
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    B = T * means.var(axis=0, ddof=1)
    var_hat = (T - 1) / T * W + B / T
    rhat = np.sqrt(var_hat / np.maximum(W, 1e-300))
    mx = np.array([[tr.to_params(z).mx for z in ch] for ch in chains])
    return {"mx_chains": mx, "rhat": rhat.tolist(), "acceptance": accept, "transform": tr, "z_chains": chains}
