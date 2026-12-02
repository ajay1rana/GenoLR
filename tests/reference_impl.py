"""
Independent, deliberately naive reference implementation used only by the
test-suite.  It enumerates unknown genotypes over the FULL allele list of the
frequency table (no Q-allele merging), uses plain Python loops and computes
the theta-corrected prior from the joint sampling formula.  Agreement with
the vectorised engine therefore checks the Q-allele aggregation, the
enumeration and both peak-height / drop-out likelihoods.
"""
import itertools
import math

from scipy.special import gammaln, gammainc


def sampling_prob(seq, base, p, theta):
    counts = {}
    for a in base:
        counts[a] = counts.get(a, 0) + 1
    n = len(base)
    pr = 1.0
    for a in seq:
        pr *= (counts.get(a, 0) * theta + (1 - theta) * p[a]) / (1 + (n - 1) * theta)
        counts[a] = counts.get(a, 0) + 1
        n += 1
    return pr


def unknown_configs(p, n_unknown, base, theta):
    alleles = list(p)
    genos = [(a, b) for i, a in enumerate(alleles) for b in alleles[i:]]
    for combo in itertools.product(genos, repeat=n_unknown):
        seq = [a for g in combo for a in g]
        pr = sampling_prob(seq, base, p, theta)
        for g in combo:
            if g[0] != g[1]:
                pr *= 2
        yield combo, pr


def qual_locus(evid, known, cond, n_unknown, p, theta, d, pC):
    base = [a for g in known + cond for a in g]
    total = 0.0
    E = set(evid)
    for combo, prior in unknown_configs(p, n_unknown, base, theta):
        contribs = list(known) + list(combo)
        lik = 1.0
        carried = set(a for g in contribs for a in g)
        for a in carried:
            pd = 1.0
            for g in contribs:
                pd *= d ** g.count(a)
            lik *= (1 - pd) if a in E else pd
        di = [a for a in E if a not in carried]
        if di:
            for a in di:
                lik *= pC * p[a]
        else:
            lik *= (1 - pC)
        total += prior * lik
    return total


def cont_locus(evid, heights, known, cond, n_unknown, p, theta, mx, mu, omega, at, pC, lam, xi=0.0):
    base = [a for g in known + cond for a in g]
    H = dict(zip(evid, heights))
    scale = mu * omega ** 2
    total = 0.0
    for combo, prior in unknown_configs(p, n_unknown, base, theta):
        contribs = list(known) + list(combo)
        c = {}
        for k, g in enumerate(contribs):
            for a in g:
                c[a] = c.get(a, 0.0) + mx[k]
        if xi > 0:
            s = {}
            for a, v in c.items():
                s[a] = s.get(a, 0.0) + (1 - xi) * v
                child = _fmt(float(a) - 1)
                s[child] = s.get(child, 0.0) + xi * v
            c = s
        lik = 1.0
        for a, v in c.items():
            if v <= 0:
                continue
            sh = v / omega ** 2
            if a in H:
                y = H[a]
                lik *= math.exp((sh - 1) * math.log(y) - y / scale - gammaln(sh) - sh * math.log(scale))
            else:
                lik *= gammainc(sh, at / scale)
        di = [a for a in evid if c.get(a, 0) <= 0]
        if di:
            for a in di:
                lik *= pC * p[a] * lam * math.exp(-lam * (H[a] - at))
        else:
            lik *= (1 - pC)
        total += prior * lik
    return total


def _fmt(v):
    v = round(v, 1)
    return str(int(v)) if abs(v - round(v)) < 1e-9 else "%.1f" % v
