import math
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from genolr.data import FrequencyTable, LocusObservation, Profile
from genolr.case import Case, Hypothesis
from genolr import qualitative as Q
from genolr import continuous as C
from genolr.popgen import genotype_match_probability
import reference_impl as R

P = {"1": 0.1, "2": 0.2, "3": 0.3, "4": 0.15, "5": 0.25}
F = FrequencyTable({"L1": dict(P)})


def prof(name, als, h=None, m="L1"):
    p = Profile(name)
    p.loci[m] = LocusObservation(m, als, h)
    return p


# ---------------------------------------------------------------- analytic
def test_single_source_het():
    c = Case(prof("E", ["1", "2"]), {"S": prof("S", ["1", "2"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1))
    assert Q.lr_fixed(c, 0, 0).lr == pytest.approx(1 / (2 * .1 * .2))


@pytest.mark.parametrize("t", [0.0, 0.01, 0.03])
def test_nrc_4_10(t):
    c = Case(prof("E", ["1"]), {"S": prof("S", ["1"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1), theta=t)
    hom = (2 * t + (1 - t) * .1) * (3 * t + (1 - t) * .1) / ((1 + t) * (1 + 2 * t))
    assert Q.lr_fixed(c, 0, 0).lr == pytest.approx(1 / hom)
    c = Case(prof("E", ["1", "3"]), {"S": prof("S", ["1", "3"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1), theta=t)
    het = 2 * (t + (1 - t) * .1) * (t + (1 - t) * .3) / ((1 + t) * (1 + 2 * t))
    assert Q.lr_fixed(c, 0, 0).lr == pytest.approx(1 / het)
    assert genotype_match_probability(["1", "3"], P, t, ["1", "3"]) == pytest.approx(het)


def test_two_person_classic():
    refs = {"V": prof("V", ["1", "2"]), "S": prof("S", ["3", "4"])}
    c = Case(prof("E", ["1", "2", "3", "4"]), refs, F, Hypothesis(["V", "S"], 0), Hypothesis(["V"], 1))
    assert Q.lr_fixed(c, 0, 0).lr == pytest.approx(1 / (2 * .3 * .15))
    refs = {"V": prof("V", ["1", "2"]), "S": prof("S", ["2", "3"])}
    c = Case(prof("E", ["1", "2", "3"]), refs, F, Hypothesis(["V", "S"], 0), Hypothesis(["V"], 1))
    assert Q.lr_fixed(c, 0, 0).lr == pytest.approx(1 / (.3 ** 2 + 2 * .3 * (.1 + .2)))


def test_single_source_dropout_dropin():
    d, pc, p1 = 0.2, 0.05, 0.1
    c = Case(prof("E", ["1"]), {"S": prof("S", ["1", "2"])}, F, Hypothesis(["S"], 0), Hypothesis([], 1))
    hd = p1 ** 2 * (1 - d ** 2) * (1 - pc) + 2 * p1 * (1 - p1) * (1 - d) * d * (1 - pc) + (1 - p1) ** 2 * d ** 2 * pc * p1
    hp = (1 - d) * d * (1 - pc)
    assert Q.lr_fixed(c, d, pc).lr == pytest.approx(hp / hd)


# ---------------------------------------------------------- brute force
def _random_case(rng, n_unknown_hd, theta, with_heights):
    alle = list(P)
    V = rng.sample(alle, 2) if rng.random() < .7 else [rng.choice(alle)] * 2
    S = [rng.choice(alle), rng.choice(alle)]
    E = sorted(set(rng.sample(V + S, rng.randint(1, len(set(V + S))))) | ({rng.choice(alle)} if rng.random() < .3 else set()))
    H = [float(rng.randint(60, 1500)) for _ in E] if with_heights else None
    refs = {"V": prof("V", V), "S": prof("S", S)}
    hp = Hypothesis(["V", "S"], n_unknown_hd - 1)
    hd = Hypothesis(["V"], n_unknown_hd)
    return Case(prof("E", E, H), refs, F, hp, hd, theta=theta, analytical_threshold=50), V, S, E, H


@pytest.mark.parametrize("seed", range(12))
def test_qualitative_vs_bruteforce(seed):
    rng = random.Random(seed)
    nu = 1 + seed % 2
    theta = [0, 0.01, 0.05][seed % 3]
    case, V, S, E, _ = _random_case(rng, nu, theta, False)
    d, pc = 0.15, 0.05
    hp = R.qual_locus(E, [V, S], [], nu - 1, P, theta, d, pc)
    hd = R.qual_locus(E, [V], [S], nu, P, theta, d, pc)
    if hp == 0 or hd == 0:
        pytest.skip("impossible configuration")
    res = Q.lr_fixed(case, d, pc)
    assert res.log10_lr == pytest.approx(math.log10(hp / hd), abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_continuous_likelihood_vs_bruteforce(seed):
    rng = random.Random(100 + seed)
    nu = 1 + seed % 2
    theta = [0, 0.02][seed % 2]
    case, V, S, E, H = _random_case(rng, nu, theta, True)
    st = C.ContinuousSettings(pC=0.05)
    K = 2 if nu == 1 else 3
    mx = np.array(sorted(np.random.default_rng(seed).dirichlet(np.ones(K)), reverse=True))
    params = C.Params(mx, 700.0, 0.3)
    # The continuous model (like other continuous software) merges never-observed, untyped alleles
    # into one Q allele; the reference is given the same merged table.
    named = set(E) | set(V) | set(S)
    PQ = {a: P[a] for a in P if a in named}
    if 1 - sum(PQ.values()) > 1e-12:
        PQ["Q"] = 1 - sum(PQ.values())
    for hyp, known, cond, nun in [(case.hd, [V], [S], nu), (case.hp, [V, S], [], nu - 1)]:
        loci = case.build(hyp, continuous=True)
        ll = C.log_likelihood(loci, params, 50, 0.05, 0.01)
        ref = R.cont_locus(E, H, known, cond, nun, PQ, theta, list(mx), 700.0, 0.3, 50, 0.05, 0.01)
        assert ll == pytest.approx(math.log(ref), abs=1e-8)


def test_continuous_stutter_vs_bruteforce():
    # all alleles named -> no Q allele, so stutter treatment is exactly comparable
    refs = {"V": prof("V", ["2", "4"]), "S": prof("S", ["3", "5"])}
    E, H = ["1", "2", "3", "4", "5"], [80., 900., 400., 950., 350.]
    case = Case(prof("E", E, H), refs, F, Hypothesis(["V", "S"], 0), Hypothesis(["V"], 1), analytical_threshold=50)
    st = C.ContinuousSettings(pC=0.05, stutter=True)
    params = C.Params(np.array([0.7, 0.3]), 900.0, 0.25, 1.0, 0.08)
    for hyp, known, cond, nun in [(case.hd, [["2", "4"]], [["3", "5"]], 1), (case.hp, [["2", "4"], ["3", "5"]], [], 0)]:
        loci = case.build(hyp, continuous=True)
        ll = C.log_likelihood(loci, params, 50, 0.05, 0.01)
        ref = R.cont_locus(E, H, known, cond, nun, P, 0.0, [0.7, 0.3], 900.0, 0.25, 50, 0.05, 0.01, xi=0.08)
        assert ll == pytest.approx(math.log(ref), abs=1e-8)


def test_continuous_single_source_limit():
    Fm = FrequencyTable({"L1": dict(P), "L2": dict(P)})
    E = Profile("E"); E.loci["L1"] = LocusObservation("L1", ["1", "2"], [1000., 1100.]); E.loci["L2"] = LocusObservation("L2", ["3"], [2000.])
    S = Profile("S"); S.loci["L1"] = LocusObservation("L1", ["1", "2"]); S.loci["L2"] = LocusObservation("L2", ["3", "3"])
    c = Case(E, {"S": S}, Fm, Hypothesis(["S"], 0), Hypothesis([], 1))
    r = C.lr_mle(c, C.ContinuousSettings(pC=0.0))
    assert r.lr == pytest.approx(1 / (2 * .1 * .2) / .3 ** 2, rel=1e-6)


def test_q_allele_exact_under_theta():
    # Same case evaluated with a table that has many extra alleles must equal
    # brute force over those alleles (Q merges them).
    big = {str(i): 0.05 for i in range(1, 21)}
    Fb = FrequencyTable({"L1": big})
    refs = {"V": prof("V", ["1", "2"]), "S": prof("S", ["3", "3"])}
    case = Case(prof("E", ["1", "2", "3"]), refs, Fb, Hypothesis(["V", "S"], 0), Hypothesis(["V"], 1), theta=0.03)
    res = Q.lr_fixed(case, 0.3, 0.05)
    hp = R.qual_locus(["1", "2", "3"], [["1", "2"], ["3", "3"]], [], 0, big, 0.03, 0.3, 0.05)
    hd = R.qual_locus(["1", "2", "3"], [["1", "2"]], [["3", "3"]], 1, big, 0.03, 0.3, 0.05)
    assert res.log10_lr == pytest.approx(math.log10(hp / hd), abs=1e-10)


def test_continuous_locus_with_complete_dropout(tmp_path):
    """A marker with no peaks above AT must be accepted by the continuous model (all alleles dropped out)."""
    import json, subprocess, sys, os
    ex = os.path.join(os.path.dirname(__file__), "..", "examples")
    ev = open(os.path.join(ex, "Demo_Mixture_2P.csv")).read().splitlines()
    head, rows = ev[0], ev[1:]
    first = rows[0].split(",")
    rows[0] = ",".join(first[:2] + [""] * (len(first) - 2))
    (tmp_path / "ev.csv").write_text("\n".join([head] + rows) + "\n")
    case = json.load(open(os.path.join(ex, "case_demo_mixture.json")))
    case["evidence"]["file"] = str(tmp_path / "ev.csv")
    for k in ("Victim", "Accused"):
        case["references"][k] = os.path.abspath(os.path.join(ex, case["references"][k]))
    case["frequencies"]["file"] = os.path.abspath(os.path.join(ex, case["frequencies"]["file"]))
    case["qualitative"].update(sensitivity=False, dropout_simulation=False)
    case["continuous"]["n_starts"] = 2
    case["validation"] = {"non_contributor_n": 0}
    (tmp_path / "c.json").write_text(json.dumps(case))
    env = dict(os.environ, PYTHONPATH=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    r = subprocess.run([sys.executable, "-m", "genolr", "run", str(tmp_path / "c.json"), "--quiet", "--json", str(tmp_path / "r.json")],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "r.json").read_text())
    assert res["continuous"]["log10_lr"] > 0


def _demo_case():
    import json, os
    from genolr import analysis
    ex = os.path.join(os.path.dirname(__file__), "..", "examples")
    cfg = json.load(open(os.path.join(ex, "case_demo_mixture.json")))
    return analysis.load_case(cfg, ex)[0]


def test_pattern_likelihood_equals_full_including_boundaries():
    """The fast per-pattern continuous likelihood equals the per-combination one, also when a mixture
    proportion is exactly 0 (observed alleles of that contributor must then count as drop-in)."""
    import numpy as np
    from genolr import continuous as C
    case = _demo_case()
    rng = np.random.default_rng(7)
    for hyp in (case.hp, case.hd):
        for s in case.build(hyp, continuous=True):
            K = s.counts.shape[1]
            for t in range(8):
                mx = rng.dirichlet(np.ones(K))
                if t % 2 == 0:
                    mx = np.eye(K)[t % K]
                p = C.Params(mx, float(rng.uniform(300, 3000)), float(rng.uniform(0.1, 0.5)), 1.0, 0.0)
                for pc in (0.05, 0.0):
                    a = C._locus_ll_full(s, p, 50.0, pc, 0.01)
                    b = C.locus_log_lik_vector(s, p, 50.0, pc, 0.01)
                    fin = np.isfinite(a)
                    assert (np.isfinite(b) == fin).all()
                    assert np.allclose(a[fin], b[fin], atol=1e-9)


def test_per_contributor_dropout_never_worse_than_common():
    from genolr import qualitative as Q
    case = _demo_case()
    for hyp in (case.hp, case.hd):
        loci = case.build(hyp)
        d, v_common = Q.mle_dropout(loci, 0.05)
        dk, du, v_pc = Q.mle_dropout_per_contributor(loci, 0.05)
        assert v_pc >= v_common - 1e-6
    r = Q.lr_mle_per_contributor(case, 0.05)
    assert r.d_per_contributor["hp"] and "Pr(D) under Hp" in r.notes[0]


def test_theta_conditioning_modes():
    """'all' conditions theta on every typed person, 'poi' (LRmix convention) on the contributors and the POI only:
    a typed victim who is not a contributor under Hd is then left out. They coincide when the victim is in Hd."""
    E = prof("E", ["1", "2", "3", "4"])
    refs = {"V": prof("V", ["1", "2"]), "A": prof("A", ["3", "4"])}
    def lr(hd, mode, poi="A"):
        c = Case(E, refs, F, Hypothesis(["V", "A"], 0), hd, theta=0.05, poi=poi, theta_conditioning=mode)
        return Q.lr_fixed(c, 0.1, 0.05).log10_lr
    a_all, a_poi, a_none = (lr(Hypothesis([], 2), m) for m in ("all", "poi", "none"))
    assert a_all < a_poi < a_none                     # conditioning on more typed persons lowers the LR
    assert abs(lr(Hypothesis(["V"], 1), "all") - lr(Hypothesis(["V"], 1), "poi")) < 1e-12
    with pytest.raises(ValueError):
        Case(E, refs, F, Hypothesis(["V", "A"], 0), Hypothesis([], 2), theta=0.05, theta_conditioning="poi")
