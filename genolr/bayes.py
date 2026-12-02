"""
Bayesian treatment of the continuous (gamma) model.

* Priors (independent):  Mx ~ Dirichlet(1,...,1) (uniform on the simplex);
  mu ~ log-uniform(mu_min, mu_max);  omega ~ Uniform(omega_min, omega_max);
  degradation beta ~ Uniform(0, 1);  stutter xi ~ Uniform(0, xi_max).
* Posterior sampling: adaptive random-walk Metropolis on the unconstrained
  parameterisation (additive log-ratio for Mx, log mu, log omega, logit beta /
  xi), with the Jacobian of the transformation included, several chains,
  Gelman-Rubin R-hat and effective sample size.
* Marginal likelihood p(E | H) = integral L(theta) pi(theta) d theta estimated
  by importance sampling with a multivariate-t proposal fitted to the posterior
  sample.  Bayesian LR = p(E | Hp) / p(E | Hd)  (the "Bayesian" LR of
  continuous software; it integrates over parameter uncertainty instead of
  plugging in the maximum-likelihood estimates).
* LR(theta) = L_Hp(theta) / L_Hd(theta) evaluated over posterior draws gives an
  LR distribution; its 5 % quantile is reported as a sensitivity measure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.special import gammaln

from .case import Case, Hypothesis
from . import continuous as C
from .popgen import logsumexp

LOG10 = math.log(10.0)


@dataclass
class BayesSettings:
    n_iter: int = 2000          # per chain, including warm-up
    n_chains: int = 3
    warmup_frac: float = 0.4
    is_draws: int = 2000
    mu_bounds: tuple = (10.0, 1e5)
    omega_bounds: tuple = (0.01, 1.5)
    seed: int = 2024
    lr_draws: int = 300


class _Posterior:
    def __init__(self, loci, K, cs: C.ContinuousSettings, bs: BayesSettings, at: float):
        self.loci, self.K, self.cs, self.bs, self.at = loci, K, cs, bs, at
        self.tr = C._Transform(K, cs)
        self.d = self.tr.n()
        self.lmu = (math.log(bs.mu_bounds[0]), math.log(bs.mu_bounds[1]))

    def log_prior(self, z: np.ndarray) -> float:
        K = self.K
        zm = z[:K - 1]
        if np.any(np.abs(zm) > self.tr.Z_MX):
            return -np.inf
        full = np.concatenate([zm, [0.0]])
        lse = logsumexp(full)
        log_mx = full - lse
        lp = math.lgamma(K) + float(np.sum(log_mx))            # Dirichlet(1) density (K-1)! times alr Jacobian
        i = K - 1
        if not (self.lmu[0] < z[i] < self.lmu[1]):
            return -np.inf
        lp += -math.log(self.lmu[1] - self.lmu[0])
        om = math.exp(z[i + 1]) if z[i + 1] < 5 else np.inf
        lo, hi = self.bs.omega_bounds
        if not (lo < om < hi):
            return -np.inf
        lp += math.log(om) - math.log(hi - lo)
        i += 2
        for _ in range(int(self.cs.degradation) + int(self.cs.stutter) + int(getattr(self.cs, 'forward_stutter', False))):
            x = z[i]
            if abs(x) > 30:
                return -np.inf
            lp += -abs(x) - 2 * math.log1p(math.exp(-abs(x)))   # log s(1-s), stable
            i += 1
        return lp

    def log_lik(self, z) -> float:
        p = self.tr.to_params(z)
        v = C.log_likelihood(self.loci, p, self.at, self.cs.pC, self.cs.lambda_dropin)
        return v if np.isfinite(v) else -np.inf

    def log_post(self, z) -> float:
        lp = self.log_prior(z)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_lik(z)


@dataclass
class HypothesisPosterior:
    label: str
    hypothesis: str
    samples: np.ndarray                 # (chains, draws, d) in z-space
    params: List[dict]                  # thinned natural-scale draws
    rhat: List[float]
    ess: List[float]
    acceptance: List[float]
    log_marginal: float
    log_marginal_se: float
    param_names: List[str]
    summary: Dict[str, dict] = field(default_factory=dict)


def _ess(x: np.ndarray) -> float:
    """Effective sample size of a single chain (Geyer initial positive sequence)."""
    n = len(x)
    if n < 10 or np.var(x) == 0:
        return float(n)
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1) * np.var(x))
    s = 0.0
    for k in range(1, n - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair < 0:
            break
        s += pair
    return float(n / max(1.0, 1.0 + 2.0 * s))           # n / (1 + 2 * sum of autocorrelations)


def _rhat(ch: np.ndarray) -> float:
    Cn, T = ch.shape
    if Cn < 2:
        return float("nan")
    means = ch.mean(axis=1)
    W = ch.var(axis=1, ddof=1).mean()
    B = T * means.var(ddof=1)
    var_hat = (T - 1) / T * W + B / T
    return float(math.sqrt(var_hat / W)) if W > 0 else float("nan")


def _param_names(K, cs):
    names = [f"Mx{k+1}" for k in range(K)] + ["mu", "omega"]
    if cs.degradation:
        names.append("beta")
    if cs.stutter:
        names.append("xi")
    if getattr(cs, "forward_stutter", False):
        names.append("xf")
    return names


def _natural(tr, z):
    p = tr.to_params(z)
    v = list(p.mx) + [p.mu, p.omega]
    if tr.s.degradation:
        v.append(p.beta)
    if tr.s.stutter:
        v.append(p.xi)
    if getattr(tr.s, "forward_stutter", False):
        v.append(p.xf)
    return v


def sample_hypothesis(case: Case, hyp: Hypothesis, cs: C.ContinuousSettings, bs: BayesSettings,
                      start: Optional[C.Params] = None, loci=None, label: str = "H",
                      progress: Optional[Callable[[str], None]] = None) -> (HypothesisPosterior, _Posterior):
    if loci is None:
        loci = case.build(hyp, continuous=True, size_lookup=cs.size_lookup, forward_stutter=cs.forward_stutter)
    K = hyp.n_contributors
    post = _Posterior(loci, K, cs, bs, case.analytical_threshold)
    if start is None:
        start = C.fit(case, hyp, cs, loci=loci).params
    z0 = post.tr.from_params(start)
    lo, hi = bs.omega_bounds
    # keep the starting point inside the prior support
    z0[K - 1] = min(max(z0[K - 1], post.lmu[0] + 1e-3), post.lmu[1] - 1e-3)
    z0[K] = math.log(min(max(math.exp(z0[K]), lo * 1.01), hi * 0.99))
    d = post.d
    rng = np.random.default_rng(bs.seed)
    warm = int(bs.n_iter * bs.warmup_frac)
    chains, acc_rates = [], []
    for c in range(bs.n_chains):
        z = z0 + rng.normal(0, 0.02, d)
        lp = post.log_post(z)
        tries = 0
        while not np.isfinite(lp) and tries < 50:
            z = z0 + rng.normal(0, 0.01, d); lp = post.log_post(z); tries += 1
        cov = np.eye(d) * 0.02 ** 2
        hist = []
        keep = []
        acc = 0
        for t in range(bs.n_iter):
            prop = rng.multivariate_normal(z, cov)
            lq = post.log_post(prop)
            if np.log(rng.random()) < lq - lp:
                z, lp = prop, lq
                if t >= warm:
                    acc += 1
            hist.append(z.copy())
            if t < warm and t >= 100 and t % 50 == 0:
                H = np.array(hist[t // 2:])
                emp = np.cov(H.T) if d > 1 else np.atleast_2d(np.var(H))
                cov = (2.38 ** 2 / d) * (emp + 1e-8 * np.eye(d))
            if t >= warm:
                keep.append(z.copy())
        chains.append(np.array(keep))
        acc_rates.append(acc / max(1, bs.n_iter - warm))
        if progress:
            progress(f"MCMC {label}: chain {c + 1}/{bs.n_chains} done (acceptance {acc_rates[-1]:.2f})")
    S = np.array(chains)                                     # (C, T, d)
    names = _param_names(K, cs)
    nat = np.array([[_natural(post.tr, z) for z in ch] for ch in S])   # (C, T, p)
    rhat = [_rhat(nat[:, :, j]) for j in range(nat.shape[2])]
    ess = [float(sum(_ess(nat[c, :, j]) for c in range(nat.shape[0]))) for j in range(nat.shape[2])]

    # importance-sampling estimate of the marginal likelihood
    flat = S.reshape(-1, d)
    mean = flat.mean(axis=0)
    cov = np.cov(flat.T) * 1.5 if d > 1 else np.atleast_2d(np.var(flat) * 1.5)
    cov += 1e-10 * np.eye(d)
    nu = 5.0
    L = np.linalg.cholesky(cov)
    logdet = 2 * np.sum(np.log(np.diag(L)))
    draws = []
    logw = []
    for _ in range(bs.is_draws):
        g = rng.chisquare(nu) / nu
        x = mean + (L @ rng.normal(size=d)) / math.sqrt(g)
        dz = np.linalg.solve(L, x - mean)
        logq = (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * math.log(nu * math.pi) - 0.5 * logdet
                - (nu + d) / 2 * math.log1p(dz @ dz / nu))
        logw.append(post.log_post(x) - logq)
        draws.append(x)
    logw = np.array(logw)
    logml = logsumexp(logw) - math.log(len(logw))
    w = np.exp(logw - logw.max())
    se = float(np.std(w) / (math.sqrt(len(w)) * np.mean(w))) if np.mean(w) > 0 else float("inf")
    if progress:
        progress(f"MCMC {label}: log marginal likelihood {logml:.3f} (MC s.e. {se:.3f})")

    thin = flat[rng.choice(len(flat), size=min(bs.lr_draws, len(flat)), replace=False)]
    summary = {}
    for j, n in enumerate(names):
        col = nat[:, :, j].ravel()
        summary[n] = {"mean": float(col.mean()), "sd": float(col.std()), "q025": float(np.quantile(col, .025)),
                      "q50": float(np.quantile(col, .5)), "q975": float(np.quantile(col, .975)),
                      "rhat": rhat[j], "ess": ess[j]}
    hp = HypothesisPosterior(label, hyp.describe(), S, [dict(zip(names, _natural(post.tr, z))) for z in thin],
                             rhat, ess, acc_rates, float(logml), se, names, summary)
    hp._thin_z = thin
    hp.natural = nat                                          # (chains, draws, parameters)
    return hp, post


@dataclass
class BayesResult:
    log10_lr_bayes: float
    log10_lr_bayes_se: float
    hp: HypothesisPosterior
    hd: HypothesisPosterior
    lr_distribution_log10: List[float]
    lr_q05: Optional[float]
    lr_q50: Optional[float]
    converged: bool
    notes: List[str]


def bayesian_lr(case: Case, cs: C.ContinuousSettings, bs: Optional[BayesSettings] = None,
                mle: Optional[C.ContResult] = None, progress=None) -> BayesResult:
    bs = bs or BayesSettings()
    if mle is None:
        mle = C.lr_mle(case, cs)
    php, post_hp = sample_hypothesis(case, case.hp, cs, bs, mle.fit_hp.params, mle.fit_hp.loci, "Hp", progress)
    phd, post_hd = sample_hypothesis(case, case.hd, cs, bs, mle.fit_hd.params, mle.fit_hd.loci, "Hd", progress)
    lr_log = (php.log_marginal - phd.log_marginal) / LOG10
    se = math.sqrt(php.log_marginal_se ** 2 + phd.log_marginal_se ** 2) / LOG10
    dist = []
    notes = []
    if case.hp.n_contributors == case.hd.n_contributors:
        for z in php._thin_z:
            a = post_hp.log_lik(z); b = post_hd.log_lik(z)
            if np.isfinite(a) and np.isfinite(b):
                dist.append((a - b) / LOG10)
    else:
        notes.append("LR(theta) distribution not computed: different numbers of contributors under Hp and Hd.")
    rh = [r for r in php.rhat + phd.rhat if np.isfinite(r)]
    converged = bool(rh) and max(rh) < 1.1 and min(php.ess + phd.ess) > 100
    if not converged:
        notes.append("Convergence criteria not met (R-hat < 1.1 and ESS > 100 for every parameter); increase iterations.")
    if max(php.log_marginal_se, phd.log_marginal_se) > 0.2:
        notes.append("Importance-sampling error of the marginal likelihood is large; increase the number of draws.")
    q05 = float(np.quantile(dist, 0.05)) if dist else None
    q50 = float(np.quantile(dist, 0.5)) if dist else None
    return BayesResult(float(lr_log), float(se), php, phd, dist, q05, q50, converged, notes)
