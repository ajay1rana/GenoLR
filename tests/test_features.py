"""Relatedness under Hd, replicate amplifications and forward stutter."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from genolr.data import FrequencyTable, LocusObservation, Profile
from genolr.case import Case, Hypothesis
from genolr import qualitative as Q
from genolr import continuous as C
from genolr.popgen import RELATIONSHIPS

P = {"1": 0.1, "2": 0.2, "3": 0.3, "4": 0.15, "5": 0.25}
F = FrequencyTable({"L1": dict(P)})


def prof(name, als, h=None, m="L1"):
    p = Profile(name)
    p.loci[m] = LocusObservation(m, als, h)
    return p


# ------------------------------------------------------------ relatedness
def _rel_lr(poi, rel, theta=0.0):
    c = Case(prof("E", poi), {"S": prof("S", poi)}, F, Hypothesis(["S"], 0),
             Hypothesis([], 1, relative_of="S", relationship=rel), theta=theta)
    return Q.lr_fixed(c, 0, 0).lr


@pytest.mark.parametrize("t", [0.0, 0.01, 0.03])
def test_full_sibling_het(t):
    pa, pb = 0.1, 0.3
    A = (t + (1 - t) * pa); B = (t + (1 - t) * pb)
    k1 = (2 * t + (1 - t) * (pa + pb)) / (2 * (1 + t))
    k0 = 2 * A * B / ((1 + t) * (1 + 2 * t))
    expect = 0.25 + 0.5 * k1 + 0.25 * k0                     # Ayres (2000) sibling match probability
    assert _rel_lr(["1", "3"], "full_sibling", t) == pytest.approx(1 / expect)


@pytest.mark.parametrize("t", [0.0, 0.02])
def test_parent_child_hom_and_het(t):
    pa = 0.1
    assert _rel_lr(["1", "1"], "parent_child", t) == pytest.approx((1 + t) / (2 * t + (1 - t) * pa))
    pa, pb = 0.1, 0.2
    assert _rel_lr(["1", "2"], "parent_child", t) == pytest.approx(2 * (1 + t) / (2 * t + (1 - t) * (pa + pb)))


def test_half_sib_and_cousin_theta0():
    pa, pb = 0.2, 0.25
    rmp = 2 * pa * pb
    k1 = (pa + pb) / 2
    for rel in ("half_sibling", "first_cousin"):
        k = RELATIONSHIPS[rel]
        assert _rel_lr(["2", "5"], rel) == pytest.approx(1 / (k[0] * rmp + k[1] * k1))


def test_unrelated_matches_default_and_custom_ibd():
    E = prof("E", ["1", "2", "3"])
    refs = {"S": prof("S", ["1", "2"]), "V": prof("V", ["3", "3"])}
    base = Case(E, refs, F, Hypothesis(["S", "V"], 0), Hypothesis(["V"], 1), theta=0.01)
    unrel = Case(E, refs, F, Hypothesis(["S", "V"], 0), Hypothesis(["V"], 1, relative_of="S", relationship="unrelated"), theta=0.01)
    custom = Case(E, refs, F, Hypothesis(["S", "V"], 0), Hypothesis(["V"], 1, relative_of="S", ibd=(0.25, 0.5, 0.25)), theta=0.01)
    sib = Case(E, refs, F, Hypothesis(["S", "V"], 0), Hypothesis(["V"], 1, relative_of="S", relationship="full_sibling"), theta=0.01)
    a = Q.lr_fixed(base, 0.1, 0.05).log10_lr
    assert Q.lr_fixed(unrel, 0.1, 0.05).log10_lr == pytest.approx(a)
    assert Q.lr_fixed(custom, 0.1, 0.05).log10_lr == pytest.approx(Q.lr_fixed(sib, 0.1, 0.05).log10_lr)
    assert Q.lr_fixed(sib, 0.1, 0.05).log10_lr < a          # a sibling alternative lowers the LR


def test_related_with_second_unknown_disables_pooling():
    """With two unknowns the pooled path is used for unrelated persons; relatedness needs the full enumeration and
    with k = (1,0,0) both must agree."""
    E = prof("E", ["1", "2", "3", "4"])
    refs = {"S": prof("S", ["1", "2"])}
    c1 = Case(E, refs, F, Hypothesis(["S"], 1), Hypothesis([], 2), theta=0.01)
    c2 = Case(E, refs, F, Hypothesis(["S"], 1), Hypothesis([], 2, relative_of="S", ibd=(1.0, 0.0, 0.0)), theta=0.01)
    c3 = Case(E, refs, F, Hypothesis(["S"], 1), Hypothesis([], 2, relative_of="S", ibd=(0.999999, 0.000001, 0.0)), theta=0.01)
    a = Q.lr_fixed(c1, 0.1, 0.05).log10_lr
    assert Q.lr_fixed(c2, 0.1, 0.05).log10_lr == pytest.approx(a)
    assert Q.lr_fixed(c3, 0.1, 0.05).log10_lr == pytest.approx(a, abs=1e-4)


def test_relatedness_validation():
    E = prof("E", ["1", "2"])
    with pytest.raises(ValueError):
        Case(E, {"S": prof("S", ["1", "2"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1, relative_of="X"))
    with pytest.raises(ValueError):
        Case(E, {"S": prof("S", ["1", "2"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1, relative_of="S", relationship="twin?"))
    with pytest.raises(ValueError):
        Case(E, {"S": prof("S", ["1", "2"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1, relative_of="S", ibd=(0.5, 0.6, 0)))


def test_relatedness_continuous_runs():
    E = prof("E", ["1", "2"], [1200, 1000])
    refs = {"S": prof("S", ["1", "2"])}
    st = C.ContinuousSettings(n_starts=2)
    un = C.lr_mle(Case(E, refs, F, Hypothesis(["S"], 0), Hypothesis([], 1), analytical_threshold=50), st)
    sib = C.lr_mle(Case(E, refs, F, Hypothesis(["S"], 0), Hypothesis([], 1, relative_of="S", relationship="full_sibling"),
                        analytical_threshold=50), st)
    assert sib.log10_lr == pytest.approx(math.log10(1 / (0.25 + 0.5 * 0.15 + 0.25 * 2 * .1 * .2)), abs=0.02)
    assert sib.log10_lr < un.log10_lr


# ------------------------------------------------------------ replicates
def test_replicates_multiply_for_known_contributors():
    """With no unknowns the likelihood is the product over replicates."""
    E1, E2 = prof("E1", ["1", "2"]), prof("E2", ["1"])
    refs = {"S": prof("S", ["1", "2"])}
    hyp = Hypothesis(["S"], 0)
    one = Q.log_likelihood(Case(E1, refs, F, hyp, hyp).build(hyp), 0.2, 0.2, 0.05)
    two = Q.log_likelihood(Case(E2, refs, F, hyp, hyp).build(hyp), 0.2, 0.2, 0.05)
    both = Q.log_likelihood(Case(E1, refs, F, hyp, hyp, replicates=[E2]).build(hyp), 0.2, 0.2, 0.05)
    assert both == pytest.approx(one + two)


def test_replicates_brute_force_with_unknown():
    """One unknown: P(E1,E2|H) = sum_g P(g) P(E1|g) P(E2|g), by explicit enumeration."""
    E1, E2 = prof("E1", ["1", "3"]), prof("E2", ["3", "4"])
    d, pC = 0.3, 0.05
    hyp = Hypothesis([], 1)
    c = Case(E1, {}, F, hyp, hyp, replicates=[E2])
    got = Q.log_likelihood(c.build(hyp), d, d, pC)
    al = list(P)
    tot = 0.0
    for i, a in enumerate(al):
        for b in al[i:]:
            pg = P[a] ** 2 if a == b else 2 * P[a] * P[b]
            g = {a: 0, b: 0}
            g[a] += 1; g[b] += 1
            lk = 1.0
            for E in (["1", "3"], ["3", "4"]):
                for x, n in g.items():
                    lk *= (1 - d ** n) if x in E else d ** n
                extra = [x for x in E if x not in g]
                lk *= np.prod([pC * P[x] for x in extra]) if extra else (1 - pC)
            tot += pg * lk
    assert got == pytest.approx(math.log(tot))


def test_replicate_strengthens_lr_with_dropout():
    E1 = prof("E1", ["1", "2", "3"])
    E2 = prof("E2", ["1", "2", "3", "4"])
    refs = {"S": prof("S", ["3", "4"])}
    single = Case(E1, refs, F, Hypothesis(["S"], 1), Hypothesis([], 2), theta=0.01)
    rep = Case(E1, refs, F, Hypothesis(["S"], 1), Hypothesis([], 2), theta=0.01, replicates=[E2])
    assert Q.lr_fixed(rep, 0.3, 0.05).log10_lr > Q.lr_fixed(single, 0.3, 0.05).log10_lr


def test_replicates_continuous_known_only():
    E1 = prof("E1", ["1", "2"], [900, 1100])
    E2 = prof("E2", ["1", "2"], [700, 600])
    refs = {"S": prof("S", ["1", "2"])}
    hyp = Hypothesis(["S"], 0)
    p = C.Params(np.array([1.0]), 1000.0, 0.3)
    def ll(case):
        return C.log_likelihood(case.build(hyp, continuous=True), p, 50, 0.05, 0.01)
    a = ll(Case(E1, refs, F, hyp, hyp, analytical_threshold=50))
    b = ll(Case(E2, refs, F, hyp, hyp, analytical_threshold=50))
    ab = ll(Case(E1, refs, F, hyp, hyp, analytical_threshold=50, replicates=[E2]))
    assert ab == pytest.approx(a + b)


# ------------------------------------------------------------ forward stutter
FS = FrequencyTable({"L1": {"9": 0.1, "10": 0.3, "11": 0.2, "12": 0.25, "13": 0.15}})


def test_forward_stutter_off_is_unchanged():
    E = prof("E", ["10", "12"], [1500, 900])
    refs = {"S": prof("S", ["10", "12"])}
    hyp = Hypothesis(["S"], 0)
    case = Case(E, refs, FS, hyp, hyp, analytical_threshold=50)
    p = C.Params(np.array([1.0]), 1200.0, 0.3, 1.0, 0.05, 0.0)
    a = C.log_likelihood(case.build(hyp, continuous=True), p, 50, 0.05, 0.01)
    b = C.log_likelihood(case.build(hyp, continuous=True, forward_stutter=True), p, 50, 0.05, 0.01)
    assert a == pytest.approx(b)


def test_forward_stutter_expected_signal():
    E = prof("E", ["10", "11"], [2000, 150])
    refs = {"S": prof("S", ["10", "10"])}
    hyp = Hypothesis(["S"], 0)
    s = Case(E, refs, FS, hyp, hyp, analytical_threshold=50).build(hyp, continuous=True, forward_stutter=True)[0]
    p = C.Params(np.array([1.0]), 1000.0, 0.3, 1.0, 0.08, 0.05)
    c = np.einsum("mkp,k->mp", s.counts, p.mx)
    out = C._stuttered(s, p, c)[0]
    i10, i11, i9 = (s.alleles.index(a) for a in ("10", "11", "9"))
    assert out[i10] == pytest.approx(2 * (1 - 0.08 - 0.05))
    assert out[i11] == pytest.approx(2 * 0.05)                # forward stutter of 10
    assert out[i9] == pytest.approx(2 * 0.08)                 # backward stutter of 10


def test_forward_stutter_explains_plus_one_peak():
    rng = np.random.default_rng(3)
    ev = Profile("E")
    refs = {"S": Profile("S")}
    loci = {}
    for j in range(8):
        m = f"L{j}"
        loci[m] = {"9": 0.1, "10": 0.3, "11": 0.2, "12": 0.25, "13": 0.15}
        # the 13 peak can only be forward stutter of 12 (11 would also fit back stutter of 12)
        ev.loci[m] = LocusObservation(m, ["10", "12", "13"], [float(2000 * rng.uniform(.9, 1.1)), float(2000 * rng.uniform(.9, 1.1)),
                                                              float(rng.uniform(110, 150))])
        refs["S"].loci[m] = LocusObservation(m, ["10", "12"], None)
    freq = FrequencyTable(loci)
    hyp = Hypothesis(["S"], 0)
    case = Case(ev, refs, freq, hyp, hyp, analytical_threshold=50)
    without = C.fit(case, hyp, C.ContinuousSettings(stutter=True, n_starts=2))
    with_fs = C.fit(case, hyp, C.ContinuousSettings(stutter=True, forward_stutter=True, n_starts=2))
    assert with_fs.loglik > without.loglik + 5
    assert 0.03 < with_fs.params.xf < 0.1


# ------------------------------------------------------------ fast engine
def test_allele_count_vectors():
    from genolr.popgen import allele_count_vectors
    a = allele_count_vectors(6, 5)
    assert a.shape == (math.comb(10, 4), 5) and (a.sum(axis=1) == 6).all() and len({tuple(r) for r in a}) == len(a)


@pytest.mark.parametrize("stutter,fwd", [(False, False), (True, False), (True, True)])
def test_column_engine_equals_full_path(stutter, fwd):
    """Per-column pattern tables (incl. back/forward stutter, replicates) equal the per-combination calculation."""
    E1 = prof("E1", ["9", "10", "11", "12", "13"], [300, 1500, 900, 1300, 120])
    E2 = prof("E2", ["9", "10", "12"], [200, 1100, 1000])
    refs = {"S": prof("S", ["10", "12"])}
    for hyp in (Hypothesis(["S"], 2), Hypothesis([], 3)):
        case = Case(E1, refs, FS, hyp, hyp, analytical_threshold=50, replicates=[E2], theta=0.01)
        loci = case.build(hyp, continuous=True, forward_stutter=fwd)
        p = C.Params(np.array([0.5, 0.3, 0.2]), 1200.0, 0.3, 1.0, 0.07 if stutter else 0.0, 0.03 if fwd else 0.0)
        for s in loci:
            fast = C.locus_log_lik_vector(s, p, 50, 0.05, 0.01)
            full = sum(C._locus_ll_full(s, p, 50, 0.05, 0.01, observed=o, heights=h) for o, h in s.views())
            assert np.allclose(fast, full, atol=1e-9)


def test_analytic_gradient_matches_numerical():
    E1 = prof("E1", ["9", "10", "11", "12", "13"], [300, 1500, 900, 1300, 120])
    refs = {"S": prof("S", ["10", "12"])}
    hyp = Hypothesis(["S"], 2)
    st = C.ContinuousSettings(stutter=True, forward_stutter=True)
    case = Case(E1, refs, FS, hyp, hyp, analytical_threshold=50)
    loci = case.build(hyp, continuous=True, forward_stutter=True)
    tr = C._Transform(3, st)
    z = tr.from_params(C.Params(np.array([0.5, 0.3, 0.2]), 1200.0, 0.3, 1.0, 0.07, 0.03))
    v, g = C.log_likelihood_grad(loci, tr, z, 50, 0.05, 0.01)
    for k in range(len(z)):
        e = np.zeros(len(z)); e[k] = 1e-5
        num = (C.log_likelihood(loci, tr.to_params(z + e), 50, 0.05, 0.01) - C.log_likelihood(loci, tr.to_params(z - e), 50, 0.05, 0.01)) / 2e-5
        assert g[k] == pytest.approx(num, rel=1e-5, abs=1e-6)


def test_lazy_counts_and_tabulated_prior():
    """Large enumerations keep counts lazily; the tabulated Balding-Nichols prior equals sequential sampling."""
    from genolr import popgen
    old = popgen.COMPACT_FROM
    try:
        popgen.COMPACT_FROM = 10
        freqs = {a: f for a, f in zip(["9", "10", "11", "12", "13"], [0.1, 0.3, 0.2, 0.25, 0.15])}
        s = popgen.build_locus("L1", ["10", "12"], [1000, 900], [], [["10", "11"]], 2, freqs, 0.03, add_stutter_positions=True)
        assert isinstance(s.counts, popgen.LazyCounts)
        N = np.asarray(s.counts)
        popgen.COMPACT_FROM = 10 ** 9
        s2 = popgen.build_locus("L1", ["10", "12"], [1000, 900], [], [["10", "11"]], 2, freqs, 0.03, add_stutter_positions=True)
        assert np.array_equal(N, s2.counts.astype(np.uint8))
        nf = len([a for a in s2.alleles if s2.freqs[s2.alleles.index(a)] > 0])
        gl = popgen.genotype_list(nf)
        idx = np.array([[gl[i][0], gl[i][1], gl[j][0], gl[j][1]] for i in range(len(gl)) for j in range(len(gl))])
        het = np.array([(gl[i][0] != gl[i][1]) + (gl[j][0] != gl[j][1]) for i in range(len(gl)) for j in range(len(gl))], float)
        base = np.zeros(nf); base[s2.alleles.index("10")] += 1; base[s2.alleles.index("11")] += 1
        ref = popgen.sampling_log_prob(idx, base, 2, s2.freqs[:nf], 0.03) + het * math.log(2)
        assert np.allclose(s2.log_prior, ref, atol=1e-12)
    finally:
        popgen.COMPACT_FROM = old
