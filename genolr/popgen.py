"""
Population-genetic building blocks shared by the semi-continuous and the
continuous models.

* Allele universe per locus with the "Q-allele" (all alleles that are neither
  observed in the evidence nor carried by a typed reference are merged into one
  category Q with frequency 1 - sum(other frequencies)).  Because the
  Dirichlet / Balding-Nichols model is closed under merging of categories this
  is exact, and it is standard practice in probabilistic genotyping software.
* Exhaustive enumeration of the genotypes of all unknown contributors.
* Genotype prior with the Balding-Nichols sampling formula (theta / Fst
  correction), conditioning on every typed individual in the case
  (contributors under the hypothesis and conditioned non-contributors, e.g. the
  person of interest under Hd).

  P(next allele = a | n_a of n previously sampled) = (n_a*theta + (1-theta)*p_a) / (1 + (n-1)*theta)
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .data import allele_numeric

Q_ALLELE = "Q"
def _default_max_combinations() -> int:
    """Exhaustive enumeration limit per locus, from the computer's memory (about 70 bytes per genotype combination
    are kept for the continuous model; half the memory is allowed). GENOLR_MAX_COMBINATIONS overrides it."""
    import os
    env = os.environ.get("GENOLR_MAX_COMBINATIONS")
    if env:
        return int(float(env))
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        mem = 8 * 1024 ** 3
    return int(max(6_000_000, min(60_000_000, 0.5 * mem / 70)))


MAX_COMBINATIONS = _default_max_combinations()   # 8 GB: ~60 M (4 unknowns over 12 alleles incl. Q = 61.5 M ... 4 over 11 = 19 M)
MAX_POOLED = 8_000_000        # semi-continuous: allele-count vectors of the pooled unknowns per locus
COMPACT_FROM = 100_000        # above this many combinations, counts are stored as uint8 and genotypes lazily


@dataclass
class LocusSetup:
    marker: str
    alleles: List[str]                 # allele universe (may end with 'Q')
    freqs: np.ndarray                  # population frequency of each allele in `alleles`
    observed: np.ndarray               # bool mask: allele observed in evidence
    heights: np.ndarray                # peak height for observed alleles (0 if not observed / qualitative)
    counts: np.ndarray                 # (M, K, nA) allele dosage per contributor per genotype combination
    log_prior: np.ndarray              # (M,) log P(unknown genotypes | typed individuals, theta)
    n_known: int                       # number of known contributors (first n_known of K)
    unknown_genotypes: List[List[tuple]] = field(default_factory=list)  # per combo: list of (a1,a2) per unknown
    # filled for the continuous model
    parent_index: Optional[np.ndarray] = None   # position index of the stutter parent (a+1), -1 if none
    deg_x: Optional[np.ndarray] = None          # (size_bp - 125)/100 per position, 0 if unknown
    fparent_index: Optional[np.ndarray] = None  # position index of the forward-stutter parent (a-1), -1 if none
    # further replicate amplifications of the evidence (replicate 1 is observed/heights): (R-1, nP) each
    rep_observed: Optional[np.ndarray] = None
    rep_heights: Optional[np.ndarray] = None
    relative_note: str = ""

    def views(self):
        """(observed, heights) of every replicate, replicate 1 first."""
        out = [(self.observed, self.heights)]
        if self.rep_observed is not None:
            out += [(self.rep_observed[r], self.rep_heights[r]) for r in range(self.rep_observed.shape[0])]
        return out

    @property
    def n_comb(self) -> int:
        return self.counts.shape[0]


def _sort_key(a: str):
    v = allele_numeric(a)
    return (0, v, "") if v is not None else (1, 0.0, a)


RELATIONSHIPS = {
    # IBD probabilities (k0, k1, k2) of a relative of the POI
    "unrelated": (1.0, 0.0, 0.0),
    "parent_child": (0.0, 1.0, 0.0),
    "full_sibling": (0.25, 0.5, 0.25),
    "half_sibling": (0.5, 0.5, 0.0),
    "grandparent_grandchild": (0.5, 0.5, 0.0),
    "uncle_aunt_nephew_niece": (0.5, 0.5, 0.0),
    "first_cousin": (0.75, 0.25, 0.0),
}


def related_log_prior(draws: np.ndarray, base_counts: np.ndarray, n0: int, p: np.ndarray, theta: float,
                      poi: Sequence[int], ibd: Sequence[float]) -> np.ndarray:
    """log P(unknown genotypes) when unknown 1 (draws[:, 0:2]) is a relative of the POI (allele indices ``poi``)
    with IBD probabilities ibd = (k0, k1, k2); the other unknowns are unrelated. Alleles not identical by descent
    are drawn with the Balding-Nichols sampling formula given the typed alleles (``base_counts``, n0)."""
    M, J = draws.shape
    k0, k1, k2 = (float(x) for x in ibd)
    others = draws[:, 2:]
    het_o = (others[:, 0::2] != others[:, 1::2]).sum(axis=1).astype(float) if J > 2 else np.zeros(M)
    het_all = het_o + (draws[:, 0] != draws[:, 1])
    terms = []
    with np.errstate(divide="ignore"):
        if k0 > 0:
            terms.append(math.log(k0) + sampling_log_prob(draws, base_counts, n0, p, theta) + het_all * math.log(2.0))
        if k2 > 0:
            g = np.sort(draws[:, 0:2], axis=1); pg = sorted(poi)
            match = (g[:, 0] == pg[0]) & (g[:, 1] == pg[1])
            t2 = sampling_log_prob(others, base_counts, n0, p, theta) + het_o * math.log(2.0)
            terms.append(math.log(k2) + np.where(match, t2, -np.inf))
        if k1 > 0:
            c0, c1 = draws[:, 0], draws[:, 1]
            cnt0 = (c0 == poi[0]).astype(float) + (c0 == poi[1])
            cnt1 = (c1 == poi[0]).astype(float) + (c1 == poi[1])
            la = np.log(0.5 * cnt0) + sampling_log_prob(np.concatenate([c1[:, None], others], axis=1), base_counts, n0, p, theta)
            lb = np.log(0.5 * cnt1) + sampling_log_prob(np.concatenate([c0[:, None], others], axis=1), base_counts, n0, p, theta)
            lb = np.where(c0 != c1, lb, -np.inf)
            terms.append(math.log(k1) + np.logaddexp(la, lb) + het_o * math.log(2.0))
    out = terms[0]
    for t in terms[1:]:
        out = np.logaddexp(out, t)
    return out


def genotype_list(n_alleles: int):
    return [(i, j) for i in range(n_alleles) for j in range(i, n_alleles)]


def sampling_log_prob(draws: np.ndarray, base_counts: np.ndarray, n0: int, p: np.ndarray, theta: float) -> np.ndarray:
    """
    Log probability of sequentially sampling the allele indices in ``draws``
    (shape (M, J)) given ``base_counts`` (nA,) of n0 already-sampled alleles,
    using the Balding-Nichols sampling formula.
    """
    M, J = draws.shape
    logp = np.zeros(M)
    if J == 0:
        return logp
    c = np.tile(base_counts.astype(float), (M, 1))
    rows = np.arange(M)
    for j in range(J):
        a = draws[:, j]
        num = theta * c[rows, a] + (1.0 - theta) * p[a]
        den = 1.0 + (n0 + j - 1.0) * theta
        with np.errstate(divide="ignore"):
            logp += np.log(num) - math.log(den)
        c[rows, a] += 1.0
    return logp


def genotype_match_probability(genotype: Sequence[str], freqs: Dict[str, float], theta: float,
                               conditioned: Sequence[str] = ()) -> float:
    """
    P(genotype | conditioned alleles) with the sampling formula.  With
    conditioned = genotype itself this gives NRC II eq. 4.10:
      hom aa: [2t+(1-t)p][3t+(1-t)p] / [(1+t)(1+2t)]
      het ab: 2[t+(1-t)pa][t+(1-t)pb] / [(1+t)(1+2t)]
    """
    counts: Dict[str, int] = {}
    for a in conditioned:
        counts[a] = counts.get(a, 0) + 1
    n = len(conditioned)
    prob = 1.0
    for a in genotype:
        prob *= (counts.get(a, 0) * theta + (1 - theta) * freqs[a]) / (1 + (n - 1) * theta)
        counts[a] = counts.get(a, 0) + 1
        n += 1
    if genotype[0] != genotype[1]:
        prob *= 2.0
    return prob


class LazyCounts:
    """Allele copies (M, K, nP) of every genotype combination, built only when an array is asked for (the fast
    continuous engine uses the copy patterns instead), so millions of combinations need little memory."""

    def __init__(self, known_counts, combo_idx, Gtab):
        self.known, self.combo, self.Gtab = known_counts, combo_idx, Gtab
        self.shape = (combo_idx.shape[0], known_counts.shape[0] + combo_idx.shape[1], Gtab.shape[1])
        self.dtype = np.dtype(np.uint8)
        self.size = int(np.prod(self.shape))

    def __array__(self, dtype=None, copy=None):
        M, K, nP = self.shape
        nk = self.known.shape[0]
        out = np.empty(self.shape, dtype=np.uint8)
        if nk:
            out[:, :nk, :] = self.known.astype(np.uint8)[None]
        for u in range(self.combo.shape[1]):
            out[:, nk + u, :] = self.Gtab[self.combo[:, u]]
        return out if dtype is None else out.astype(dtype)

    def max(self):
        return int(max(self.Gtab.max(), self.known.max() if self.known.size else 0))

    def min(self):
        return 0


class LazyGenotypes:
    """Genotypes of the unknown contributors per combination, generated on demand (memory-light list)."""

    def __init__(self, combo_idx: np.ndarray, gl, positions):
        self.combo_idx, self.gl, self.positions = combo_idx, gl, positions

    def __len__(self):
        return self.combo_idx.shape[0]

    def __getitem__(self, i):
        return [(self.positions[self.gl[g][0]], self.positions[self.gl[g][1]]) for g in self.combo_idx[int(i)]]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def marginal_index(self, u: int) -> np.ndarray:
        """Genotype index (into ``labels``) of unknown u for every combination."""
        return self.combo_idx[:, u]

    def labels(self):
        return [(self.positions[i], self.positions[j]) for i, j in self.gl]


def _build_grouped(marker, positions, freqs, observed, heights, known_counts, base_counts, n0, n_unknown, theta):
    """Semi-continuous set-up with the unknown contributors pooled. When the unknowns share one drop-out
    probability (fixed Pr(D), common MLE, or per-contributor MLE with a joint Pr(D) for the unknowns), the
    likelihood depends only on how many copies of each allele the unknowns carry together (c). The sampling
    formula is exchangeable, so the prior summed over all genotype combinations with totals c is exactly
    multinomial(2U; c) x P(one sequence with counts c). The pooled unknowns are one pseudo-contributor whose
    dosage can exceed 2; results equal full enumeration (e.g. 12,870 vectors instead of 4.1 M combinations)."""
    nA = len(freqs)
    J = 2 * n_unknown
    c = allele_count_vectors(J, nA)                     # every way to share 2U allele copies among nA alleles
    G = c.shape[0]
    if G > MAX_POOLED:
        raise ValueError(f"Marker {marker}: {n_unknown} unknown contributors over {nA} alleles give {G:,} allele-count "
                         f"vectors (limit {MAX_POOLED:,}).")
    p = np.asarray(freqs, float)
    lgJ = math.lgamma(J + 1)
    # log P(sequence with counts c) = sum_a sum_{j<c_a} log(theta*(b_a + j) + (1-theta)*p_a) - sum_i log(1 + (n0 + i - 1)*theta)
    jmax = J
    tab = np.zeros((nA, jmax + 1))                     # cumulative log numerator for 0..jmax copies
    for a in range(nA):
        acc = 0.0
        for j in range(jmax):
            num = theta * (base_counts[a] + j) + (1.0 - theta) * p[a]
            acc += math.log(num) if num > 0 else -math.inf
            tab[a, j + 1] = acc
    den = sum(math.log(1.0 + (n0 + i - 1.0) * theta) for i in range(J))
    with np.errstate(invalid="ignore"):
        logseq = tab[np.arange(nA)[None, :], c].sum(axis=1) - den
    logmult = lgJ - np.sum(_lgamma_table(J)[c], axis=1)
    log_prior = logmult + logseq
    nk = known_counts.shape[0]
    dt = np.uint8 if G > COMPACT_FROM else np.float64
    counts = np.empty((G, nk + 1, nA), dtype=dt)
    if nk:
        counts[:, :nk, :] = known_counts.astype(dt)[None, :, :]
    counts[:, nk, :] = c
    st = LocusSetup(marker=marker, alleles=list(positions), freqs=np.asarray(freqs, float), observed=observed,
                    heights=heights, counts=counts, log_prior=log_prior, n_known=nk,
                    unknown_genotypes=[])
    st.pooled_unknowns = n_unknown
    return st


def allele_count_vectors(J: int, n: int) -> np.ndarray:
    """All vectors of n non-negative integers summing to J (compositions), built with NumPy, shape (C(J+n-1, n-1), n)."""
    rows = np.zeros((1, 0), dtype=np.int16)
    rem = np.array([J], dtype=np.int64)
    for _ in range(n - 1):
        reps = rem + 1
        tot = int(reps.sum())
        k = np.arange(tot) - np.repeat(np.cumsum(reps) - reps, reps)
        rows = np.concatenate([np.repeat(rows, reps, axis=0), k[:, None].astype(np.int16)], axis=1)
        rem = np.repeat(rem, reps) - k
    return np.concatenate([rows, rem[:, None].astype(np.int16)], axis=1).astype(np.int64)


def _lgamma_table(n: int) -> np.ndarray:
    return np.array([math.lgamma(k + 1) for k in range(n + 1)])


def build_locus(marker: str,
                evidence_alleles: List[str],
                evidence_heights: Optional[List[float]],
                known_contributors: List[List[str]],
                conditioned_noncontributors: List[List[str]],
                n_unknown: int,
                locus_freqs: Dict[str, float],
                theta: float,
                add_stutter_positions: bool = False,
                size_lookup=None,
                replicates: Optional[List[tuple]] = None,
                relative: Optional[dict] = None,
                forward_stutter: bool = False) -> LocusSetup:
    """Assemble everything needed to evaluate P(E | H) at one locus.
    replicates: further amplifications of the evidence, [(alleles, heights or None), ...].
    relative: {"genotype": [a, b], "ibd": (k0, k1, k2)} - unknown 1 is a relative of the person with that genotype."""
    replicates = replicates or []
    ev = list(dict.fromkeys(list(evidence_alleles) + [a for al, _ in replicates for a in al]))
    typed = [a for g in known_contributors + conditioned_noncontributors for a in g]
    rel_g = list(relative["genotype"]) if relative and relative.get("genotype") else []
    named = sorted(set(ev) | set(typed) | set(rel_g), key=_sort_key)

    p_named = np.array([locus_freqs[a] for a in named], dtype=float)
    q = 1.0 - p_named.sum()
    alleles = list(named)
    freqs = list(p_named)
    if q > 1e-12:
        alleles.append(Q_ALLELE)
        freqs.append(q)
    n_freq_alleles = len(alleles)

    # Extra positions that can only hold stutter peaks (continuous model).  They
    # carry no genotype probability: any unknown allele there is part of Q.
    stutter_only: List[str] = []
    if add_stutter_positions:
        for a in named:
            v = allele_numeric(a)
            if v is None:
                continue
            for dv in ((-1.0, 1.0) if forward_stutter else (-1.0,)):
                s = _fmt(v + dv)
                if s not in named and s not in stutter_only:
                    stutter_only.append(s)
    positions = alleles + stutter_only
    nP = len(positions)
    freqs_arr = np.array(freqs + [0.0] * len(stutter_only))
    idx = {a: i for i, a in enumerate(positions)}

    observed = np.zeros(nP, dtype=bool)
    heights = np.zeros(nP)
    for i, a in enumerate(evidence_alleles):
        observed[idx[a]] = True
        if evidence_heights is not None:
            heights[idx[a]] += float(evidence_heights[i])

    # Known contributors
    K = len(known_contributors) + n_unknown
    known_counts = np.zeros((len(known_contributors), nP))
    for k, g in enumerate(known_contributors):
        for a in g:
            known_counts[k, idx[a]] += 1

    base_counts = np.zeros(n_freq_alleles)
    for a in typed:
        base_counts[idx[a]] += 1
    n0 = len(typed)

    rep_obs = rep_h = None
    if replicates:
        rep_obs = np.zeros((len(replicates), nP), dtype=bool); rep_h = np.zeros((len(replicates), nP))
        for r, (al, hs) in enumerate(replicates):
            for i, a in enumerate(al):
                rep_obs[r, idx[a]] = True
                if hs is not None and evidence_heights is not None:
                    rep_h[r, idx[a]] += float(hs[i])

    def _attach(st):
        st.rep_observed, st.rep_heights = rep_obs, rep_h
        return st

    rel = None
    if relative and n_unknown >= 1 and len(rel_g) == 2 and tuple(relative.get("ibd", (1, 0, 0))) != (1.0, 0.0, 0.0):
        rel = ([idx[a] for a in rel_g], tuple(relative["ibd"]))

    if n_unknown >= 2 and not add_stutter_positions and evidence_heights is None and rel is None:
        return _attach(_build_grouped(marker, positions, freqs, observed, heights, known_counts, base_counts, n0, n_unknown, theta))

    gl = genotype_list(n_freq_alleles)
    n_comb = len(gl) ** n_unknown
    if n_comb > MAX_COMBINATIONS:
        raise ValueError(f"Marker {marker}: {n_unknown} unknown contributors over {n_freq_alleles} alleles give {n_comb:,} "
                         f"genotype combinations (limit {MAX_COMBINATIONS:,}). Reduce the number of unknowns or "
                         "condition on known contributors.")
    if n_unknown > 0:
        G = len(gl)
        gi_arr = np.array(gl, dtype=np.int16)                                     # (G, 2)
        # all combinations in itertools.product order, built with numpy (fast, no Python loop)
        combo_idx = np.stack(np.meshgrid(*[np.arange(G, dtype=np.int16)] * n_unknown, indexing="ij"), axis=-1).reshape(-1, n_unknown)
        M = combo_idx.shape[0]
        het_g = (gi_arr[:, 0] != gi_arr[:, 1]).astype(float)                       # (G,)
        compact = M > COMPACT_FROM
        dt = np.uint8 if compact else np.float64
        nk = len(known_contributors)
        Gtab = np.zeros((G, nP), dtype=np.uint8)                                   # allele copies of each genotype
        for g, (x, y) in enumerate(gl):
            Gtab[g, x] += 1; Gtab[g, y] += 1
        lazy = compact and add_stutter_positions and 3 ** K <= 65535 and (nk == 0 or known_counts.max() <= 2)
        if lazy:
            counts = LazyCounts(known_counts, combo_idx, Gtab)
        else:
            counts = np.empty((M, K, nP), dtype=dt)
            if nk:
                counts[:, :nk, :] = known_counts.astype(dt)[None, :, :]
        K_ = K
        pat_ok = 3 ** K_ <= 65535 and (nk == 0 or known_counts.max() <= 2)
        pdt = np.uint8 if 3 ** K_ <= 255 else np.uint16
        if pat_ok:
            kcode = (known_counts * (3 ** np.arange(nk))[:, None]).sum(axis=0) if nk else np.zeros(nP)
            patT = np.empty((nP, M), dtype=pdt)
            patT[:] = kcode.astype(pdt)[:, None]
        tot = np.zeros((M, n_freq_alleles), dtype=np.int16) if rel is None else None
        het = np.zeros(M)
        for u in range(n_unknown):
            cu = Gtab[combo_idx[:, u]]                                             # (M, nP) copies of unknown u
            if not lazy:
                counts[:, nk + u, :] = cu
            het += het_g[combo_idx[:, u]]
            if pat_ok:
                patT += (cu.T * pdt(3 ** (nk + u))).astype(pdt)
            if tot is not None:
                tot += cu[:, :n_freq_alleles]
        if rel is None:
            # the Balding-Nichols sequence probability depends only on how many copies of each allele are drawn
            # (exchangeable), so it is tabulated per allele and copy number instead of drawn allele by allele
            p_arr = np.array(freqs)
            lp = np.zeros(M)
            for a in range(n_freq_alleles):
                cmax = 2 * n_unknown
                t = np.zeros(cmax + 1)
                for c in range(1, cmax + 1):
                    with np.errstate(divide="ignore"):
                        t[c] = t[c - 1] + math.log(theta * (base_counts[a] + c - 1) + (1.0 - theta) * p_arr[a]) \
                            if theta * (base_counts[a] + c - 1) + (1.0 - theta) * p_arr[a] > 0 else -np.inf
                lp += t[tot[:, a]]
            lp -= sum(math.log(1.0 + (n0 + j - 1.0) * theta) for j in range(2 * n_unknown))
            log_prior = lp + het * math.log(2.0)
        else:
            draws = gi_arr[combo_idx].reshape(M, 2 * n_unknown)
            log_prior = related_log_prior(draws.astype(np.int64), base_counts, n0, np.array(freqs), theta, rel[0], rel[1])
        unk_geno = LazyGenotypes(combo_idx, gl, positions) if compact else \
            [[(positions[gl[gi][0]], positions[gl[gi][1]]) for gi in combo] for combo in combo_idx.tolist()]
    else:
        M = 1
        log_prior = np.zeros(1)
        counts = known_counts[None, :, :].copy()
        unk_geno = [[]]

    setup = LocusSetup(marker=marker, alleles=positions, freqs=freqs_arr, observed=observed, heights=heights,
                       counts=counts if (isinstance(counts, LazyCounts) or counts.dtype == np.uint8) else counts.astype(np.float64), log_prior=log_prior, n_known=len(known_contributors),
                       unknown_genotypes=unk_geno)
    if n_unknown > 0 and pat_ok:
        Qtab = np.array([[(r // (3 ** k)) % 3 for k in range(K)] for r in range(3 ** K)], float)
        setup._pat_cache = (np.ascontiguousarray(patT), Qtab)          # copy patterns for the continuous model
    _attach(setup)
    if add_stutter_positions:
        fpar = np.full(nP, -1, dtype=int)
        for i, a in enumerate(positions):
            v = allele_numeric(a)
            if v is None:
                continue
            ch = _fmt(v - 1.0)
            if ch in idx and ch != Q_ALLELE and forward_stutter:
                fpar[i] = idx[ch]
        setup.fparent_index = fpar if forward_stutter else None
        parent = np.full(nP, -1, dtype=int)
        for i, a in enumerate(positions):
            v = allele_numeric(a)
            if v is None:
                continue
            pa = _fmt(v + 1.0)
            if pa in idx and pa != Q_ALLELE:
                parent[i] = idx[pa]
        setup.parent_index = parent
        dx = np.zeros(nP)
        if size_lookup is not None:
            for i, a in enumerate(positions):
                if a == Q_ALLELE:
                    continue
                bp = size_lookup(marker, a)
                if bp is not None:
                    dx[i] = (bp - 125.0) / 100.0
        setup.deg_x = dx
    assert tuple(setup.counts.shape) == (M, K, nP)
    return setup


def _fmt(v: float) -> str:
    v = round(v, 1)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.1f" % v)


def logsumexp(x: np.ndarray) -> float:
    m = np.max(x)
    if not np.isfinite(m):
        return float(m)
    return float(m + np.log(np.sum(np.exp(x - m))))
