import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genolr.data import FrequencyTable, LocusObservation, Profile
from genolr.case import Case, Hypothesis
from genolr import continuous as C, bayes as B

P = {"1": 0.1, "2": 0.2, "3": 0.3, "4": 0.15, "5": 0.25}


def _case():
    F = FrequencyTable({"L1": dict(P), "L2": dict(P)})
    E = Profile("E"); E.loci["L1"] = LocusObservation("L1", ["1", "2"], [1000., 1100.]); E.loci["L2"] = LocusObservation("L2", ["3"], [2000.])
    S = Profile("S"); S.loci["L1"] = LocusObservation("L1", ["1", "2"]); S.loci["L2"] = LocusObservation("L2", ["3", "3"])
    return Case(E, {"S": S}, F, Hypothesis(["S"], 0), Hypothesis([], 1))


def test_marginal_likelihood_matches_quadrature():
    from scipy.integrate import dblquad
    c = _case()
    cs = C.ContinuousSettings(pC=0.0)
    bs = B.BayesSettings(n_iter=1200, n_chains=2, is_draws=2500)
    hp, post = B.sample_hypothesis(c, c.hp, cs, bs, label="Hp")
    f = lambda zo, zm: math.exp(post.log_post(np.array([zm, zo])) + 15)
    v, _ = dblquad(f, 4, 9, lambda x: math.log(0.0101), lambda x: math.log(1.49), epsabs=1e-12)
    assert hp.log_marginal == pytest.approx(math.log(v) - 15, abs=0.05)


def test_bayesian_lr_single_source_equals_inverse_rmp():
    c = _case()
    r = B.bayesian_lr(c, C.ContinuousSettings(pC=0.0), B.BayesSettings(n_iter=1200, n_chains=2, is_draws=2500))
    exact = math.log10(1 / (2 * .1 * .2) / .09)
    assert abs(r.log10_lr_bayes - exact) < max(0.05, 4 * r.log10_lr_bayes_se)


def test_transform_never_overflows():
    tr = C._Transform(3, C.ContinuousSettings(stutter=True, degradation=True))
    p = tr.to_params(np.array([1e6, -1e6, 1e5, -1e5, 1e9, -1e9]))
    assert np.all(np.isfinite(p.mx)) and math.isfinite(p.mu) and math.isfinite(p.omega) and 0 <= p.xi <= 0.5
