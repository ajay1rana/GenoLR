"""
High-level analysis pipeline used by the command line, the GUI and the
report generator.  A case is described by a plain dictionary / JSON file:

{
  "case_id": "CFSL(H)/1796/DNA/114/2025",
  "evidence": {"file": "Demo_Mixture_2P.csv", "sample": null},
  "references": {"Victim": "Demo_Victim.csv", "Accused": "Demo_Accused.csv"},
  "frequencies": {"file": "freqs.csv", "min_freq": 0.001, "normalize": false},
  "hp": {"contributors": ["Victim", "Accused"], "unknowns": 0},
  "hd": {"contributors": ["Victim"], "unknowns": 1,
         "relative_of": null, "relationship": "unrelated"},   # e.g. "Accused", "full_sibling"
  "replicates": [],                                           # further amplifications: [{"file": ..., "sample": ...}]
  "theta": 0.01, "analytical_threshold": 50,
  "qualitative": {"run": true, "dropout": 0.1, "dropin": 0.05},
  "continuous":  {"run": true, "dropin": 0.05, "lambda": 0.01, "stutter": false,
                  "forward_stutter": false, "degradation": false, "kit_file": null, "n_starts": 6},
  "validation":  {"non_contributor_n": 0, "mcmc_iter": 0}
}
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import os
from typing import Dict, Optional

from . import __version__
from .case import Case, Hypothesis
from .data import FrequencyTable, Profile, read_single_profile
from .kit import KitSizes
from . import qualitative as Q
from . import continuous as C
from . import validation as VAL

DEFAULTS = {
    "case_id": "",
    "theta": 0.01,
    "theta_conditioning": "all",
    "analytical_threshold": 50.0,
    "qualitative": {"run": True, "dropout": 0.1, "dropin": 0.05, "mle": True, "per_contributor": True, "sensitivity": True,
                    "dropout_simulation": False},
    "continuous": {"run": True, "dropin": 0.05, "lambda": 0.01, "stutter": False, "forward_stutter": False,
                   "degradation": False,
                   "kit_file": None, "n_starts": 6, "deconvolution": True, "validation": True},
    "validation": {"non_contributor_n": 0, "non_contributor_model": "qualitative", "mcmc_iter": 0},
    "bayesian": {"run": False, "n_iter": 2000, "n_chains": 3, "is_draws": 2000},
    "lab": {"name": "", "examiner": "", "designation": ""},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_case(cfg: dict, base_dir: str = ".") -> (Case, dict):
    cfg = _merge(DEFAULTS, cfg)

    def P(p):
        return p if os.path.isabs(p) else os.path.join(base_dir, p)

    files = {}
    fq = cfg["frequencies"]
    freq = FrequencyTable.from_csv(P(fq["file"]), min_freq=fq.get("min_freq", 0.001), normalize=fq.get("normalize", False))
    files["frequencies"] = P(fq["file"])
    ev = cfg["evidence"]
    evidence = read_single_profile(P(ev["file"]), ev.get("sample"))
    files["evidence"] = P(ev["file"])
    refs: Dict[str, Profile] = {}
    for name, spec in cfg["references"].items():
        path, sample = (spec, None) if isinstance(spec, str) else (spec["file"], spec.get("sample"))
        refs[name] = read_single_profile(P(path), sample)
        refs[name].name = name
        files[f"reference:{name}"] = P(path)
    reps = []
    for i, spec in enumerate(cfg.get("replicates") or []):
        path, sample = (spec, None) if isinstance(spec, str) else (spec["file"], spec.get("sample"))
        reps.append(read_single_profile(P(path), sample))
        files[f"replicate:{i + 2}"] = P(path)
    hp, hd = _hyp(cfg, "hp"), _hyp(cfg, "hd")
    case = Case(evidence, refs, freq, hp, hd, theta=float(cfg["theta"]),
                analytical_threshold=float(cfg["analytical_threshold"]), markers=cfg.get("markers"),
                theta_conditioning=_theta_mode(cfg), poi=cfg.get("poi") or None, replicates=reps)
    cfg["_files"] = {k: {"path": v, "sha256": sha256_file(v)} for k, v in files.items()}
    if cfg["continuous"].get("kit_file"):
        cfg["_kit"] = KitSizes.from_csv(P(cfg["continuous"]["kit_file"]))
        cfg["_files"]["kit"] = {"path": P(cfg["continuous"]["kit_file"]), "sha256": sha256_file(P(cfg["continuous"]["kit_file"]))}
    return case, cfg


def _hyp(cfg: dict, key: str) -> Hypothesis:
    h = cfg[key]
    ibd = h.get("ibd")
    return Hypothesis(list(h["contributors"]), int(h.get("unknowns", 0)), key.capitalize(),
                      relative_of=h.get("relative_of") or None, relationship=h.get("relationship") or "unrelated",
                      ibd=tuple(float(x) for x in ibd) if ibd else None)


def _theta_mode(cfg: dict) -> str:
    m = str(cfg.get("theta_conditioning", "all")).lower()
    if m not in ("all", "poi", "none"):
        raise ValueError("theta_conditioning must be 'all', 'poi' (LRmix convention) or 'none'")
    return m


def case_from_profiles(evidence: Profile, references: Dict[str, Profile], freq: FrequencyTable, cfg: dict,
                       replicates=None) -> (Case, dict):
    """Build a Case from in-memory profiles (GUI, CE imports)."""
    cfg = _merge(DEFAULTS, cfg)
    hp, hd = _hyp(cfg, "hp"), _hyp(cfg, "hd")
    rel = [h.relative_of for h in (hp, hd) if h.relative_of]
    used = {n: references[n] for n in dict.fromkeys(hp.contributors + hd.contributors + rel)}
    case = Case(evidence, used, freq, hp, hd, theta=float(cfg["theta"]),
                analytical_threshold=float(cfg["analytical_threshold"]), markers=cfg.get("markers"),
                theta_conditioning=_theta_mode(cfg), poi=cfg.get("poi") or None, replicates=list(replicates or []))
    if cfg["continuous"].get("kit_file"):
        cfg["_kit"] = KitSizes.from_csv(cfg["continuous"]["kit_file"])
    return case, cfg


def run(case: Case, cfg: dict, progress=None) -> dict:
    cfg = _merge(DEFAULTS, cfg)
    log = progress or (lambda msg: None)
    res = {"software": f"GenoLR {__version__}", "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
           "case_id": cfg.get("case_id", ""), "hp": case.hp.describe(), "hd": case.hd.describe(), "poi": case.poi,
           "theta": case.theta, "theta_conditioning": case.theta_conditioning,
           "replicates": 1 + len(case.replicates),
           "analytical_threshold": case.analytical_threshold,
           "markers": [case.display_marker(m) for m in case.used_markers()], "skipped_markers": dict(case.skipped),
           "files": cfg.get("_files", {}), "warnings": [],
           "evidence_name": case.evidence.name,
           "references_typed": {n: len([l for l in r.loci.values() if l.alleles]) for n, r in case.references.items()},
           "hp_contributors": list(case.hp.contributors), "hp_unknowns": case.hp.n_unknown,
           "hd_contributors": list(case.hd.contributors), "hd_unknowns": case.hd.n_unknown,
           "frequency_table": cfg.get("frequency_meta") or {"name": os.path.basename(case.freq.source or "") or "user table"},
           "evidence_summary": {"loci": len([m for m in case.used_markers()]),
                                "max_alleles": max((len(set(case.evidence.loci[m].alleles)) for m in case.used_markers()), default=0),
                                "peak_heights": case.evidence.has_heights()},
           "settings": {"dropout": cfg["qualitative"]["dropout"], "dropin": cfg["qualitative"]["dropin"],
                        "lambda": cfg["continuous"]["lambda"], "min_freq": case.freq.min_freq}}
    if case.hp.n_contributors != case.hd.n_contributors:
        res["warnings"].append(f"Hp has {case.hp.n_contributors} contributors but Hd has {case.hd.n_contributors}; "
                               "the number of contributors should normally be the same under both propositions.")
    max_alleles = max((len(set(case.evidence.loci[m].alleles)) for m in case.used_markers()), default=0)
    min_n = math.ceil(max_alleles / 2)
    if case.hd.n_contributors < min_n:
        res["warnings"].append(f"Evidence shows up to {max_alleles} alleles at a locus (>= {min_n} contributors) but Hd assumes "
                               f"{case.hd.n_contributors}; extra alleles will be explained by drop-in.")
    if case.poi:
        rmp = case.poi_match_probability()
        res["log10_lr_upper_bound"] = -sum(math.log10(v) for v in rmp.values())

    qc = cfg["qualitative"]
    if qc["run"]:
        log("Semi-continuous model...")
        r = Q.lr_fixed(case, qc["dropout"], qc["dropin"])
        q = {"fixed": _qres(r)}
        if qc.get("mle", True):
            q["mle"] = _qres(Q.lr_mle(case, qc["dropin"]))
        if qc.get("per_contributor", True):
            log("Semi-continuous model: Pr(D) per contributor...")
            rc = Q.lr_mle_per_contributor(case, qc["dropin"])
            q["mle_contrib"] = _qres(rc)
            q["mle_contrib"]["notes"] = list(rc.notes)
            q["mle_contrib"]["d_per_contributor"] = rc.d_per_contributor
        if qc.get("sensitivity", True):
            q["sensitivity"] = Q.sensitivity_dropout(case, qc["dropin"])
        if qc.get("dropout_simulation"):
            log("Drop-out simulation...")
            sims = {}
            for lab, h in (("Hp", case.hp), ("Hd", case.hd)):
                dd = Q.dropout_distribution(case, h, n_sim=int(qc.get("n_sim", 1000)))
                dd.pop("accepted", None)
                sims[lab] = dd
            q["dropout_simulation"] = sims
            qs = [v for s in sims.values() for v in (s["q05"], s["q95"]) if v is not None]
            if qs:
                lrs = {d: Q.lr_fixed(case, d, qc["dropin"]).log10_lr for d in qs}
                q["dropout_simulation"]["log10_lr_at_quantiles"] = lrs
                q["dropout_simulation"]["conservative_log10_lr"] = min(lrs.values())
        res["qualitative"] = q

    cc = cfg["continuous"]
    cont = None
    if cc["run"]:
        if not case.evidence.has_heights():
            res["warnings"].append("Evidence has no peak heights: continuous model skipped.")
        else:
            log("Continuous model: fitting Hp and Hd...")
            st = C.ContinuousSettings(pC=cc["dropin"], lambda_dropin=cc["lambda"], stutter=bool(cc["stutter"]),
                                      forward_stutter=bool(cc.get("forward_stutter", False)),
                                      degradation=bool(cc["degradation"]) and cfg.get("_kit") is not None,
                                      n_starts=int(cc["n_starts"]), size_lookup=cfg.get("_kit"))
            if cc["degradation"] and cfg.get("_kit") is None:
                res["warnings"].append("Degradation requested but no kit fragment-size file given: degradation not modelled.")
            cont = C.lr_mle(case, st)
            c = {"log10_lr": cont.log10_lr, "per_locus_log10": cont.per_locus_log10,
                 "hp_fit": _fit(cont.fit_hp), "hd_fit": _fit(cont.fit_hd),
                 "settings": {"dropin": st.pC, "lambda": st.lambda_dropin, "stutter": st.stutter,
                              "forward_stutter": st.forward_stutter, "degradation": st.degradation,
                              "n_starts": st.n_starts},
                 "verbal": VAL.verbal(cont.log10_lr)}
            for f, lab in ((cont.fit_hp, "Hp"), (cont.fit_hd, "Hd")):
                if f.converged_same < 2:
                    res["warnings"].append(f"Continuous model under {lab}: the best maximum was found by only {f.converged_same} of "
                                           f"{f.n_starts} optimiser starts; increase the number of starts.")
            if cc.get("deconvolution", True):
                c["deconvolution"] = {lab: _deconv(C.genotype_posteriors(f, case, st, top=3))
                                      for f, lab in ((cont.fit_hp, "Hp"), (cont.fit_hd, "Hd")) if f.hypothesis.n_unknown > 0}
                c["fitted_heights_hp"] = C.fitted_heights(cont.fit_hp, case, st)
            if cc.get("validation", True):
                vv = {}
                for f, lab in ((cont.fit_hp, "Hp"), (cont.fit_hd, "Hd")):
                    v = C.validation_pvalues(f, case, st)
                    vv[lab] = {"ks_pvalue": v["ks_pvalue"], "outside_envelope": v["outside_envelope"], "u": v["u"], "labels": v["labels"]}
                    if v["outside_envelope"]:
                        res["warnings"].append(f"Model validation under {lab}: {len(v['outside_envelope'])} peak(s) outside the "
                                               f"Bonferroni 95% envelope: {', '.join(v['outside_envelope'])}")
                c["validation"] = vv
            vc = cfg["validation"]
            if int(vc.get("mcmc_iter", 0)) > 0:
                log("MCMC sampling under Hp...")
                mc = C.mcmc(case, case.hp, st, cont.fit_hp.params, n_iter=int(vc["mcmc_iter"]), loci=cont.fit_hp.loci)
                import numpy as np
                mx = mc["mx_chains"].reshape(-1, mc["mx_chains"].shape[-1])
                c["mcmc_hp"] = {"rhat": mc["rhat"], "acceptance": mc["acceptance"],
                                "mx_mean": mx.mean(axis=0).tolist(),
                                "mx_95": [np.quantile(mx[:, k], [0.025, 0.975]).tolist() for k in range(mx.shape[1])]}
            bc = cfg["bayesian"]
            if bc.get("run"):
                from . import bayes as B
                log("Bayesian MCMC (Hp and Hd)...")
                br = B.bayesian_lr(case, st, B.BayesSettings(n_iter=int(bc["n_iter"]), n_chains=int(bc["n_chains"]),
                                                             is_draws=int(bc["is_draws"])), mle=cont, progress=log)
                c["bayesian"] = bayes_summary(br)
                res["_bayes_obj"] = br
                for n in br.notes:
                    res["warnings"].append("Bayesian: " + n)
            res["continuous"] = c
            res["_cont_obj"] = cont

    vc = cfg["validation"]
    n_nc = int(vc.get("non_contributor_n", 0))
    if n_nc > 0 and case.poi:
        model = vc.get("non_contributor_model", "qualitative")
        if model == "continuous" and cont is None:
            model = "qualitative"
        log(f"Non-contributor test ({model}, N={n_nc})...")
        obs = cont.log10_lr if model == "continuous" else res["qualitative"]["fixed"]["log10_lr"]
        nc = VAL.non_contributor_test(case, model, n=n_nc, d=qc["dropout"], pC=qc["dropin"] if model == "qualitative" else cc["dropin"],
                                      cont_settings=C.ContinuousSettings(pC=cc["dropin"], lambda_dropin=cc["lambda"],
                                                                         stutter=bool(cc["stutter"]),
                                                                         forward_stutter=bool(cc.get("forward_stutter", False)),
                                                                         n_starts=3),
                                      observed_log10=obs)
        res["non_contributor_test"] = nc

    res["added_alleles"] = case.freq.added_alleles()
    main = res.get("continuous", {}).get("log10_lr")
    if "qualitative" in res:
        qq = res["qualitative"]
        best = qq.get("mle_contrib") or qq.get("mle") or qq["fixed"]
        qq["reported"] = {"log10_lr": best["log10_lr"], "method": best["method"]}
        if main is None:
            main = best["log10_lr"]
    res["reported_log10_lr"] = main
    res["reported_model"] = "continuous" if "continuous" in res else "qualitative"
    res["verbal"] = VAL.verbal(main) if main is not None else ""
    return res


def bayes_summary(br) -> dict:
    return {"log10_lr": br.log10_lr_bayes, "log10_lr_se": br.log10_lr_bayes_se, "lr_q05": br.lr_q05, "lr_q50": br.lr_q50,
            "converged": br.converged, "notes": br.notes,
            "hp": {"log_marginal": br.hp.log_marginal, "se": br.hp.log_marginal_se, "summary": br.hp.summary,
                   "acceptance": br.hp.acceptance},
            "hd": {"log_marginal": br.hd.log_marginal, "se": br.hd.log_marginal_se, "summary": br.hd.summary,
                   "acceptance": br.hd.acceptance},
            "lr_distribution_log10": br.lr_distribution_log10}


def _qres(r: Q.QualResult) -> dict:
    return {"log10_lr": r.log10_lr, "per_locus_log10": r.per_locus_log10, "d_hp": r.d_hp, "d_hd": r.d_hd,
            "dropin": r.pC, "method": r.method, "verbal": VAL.verbal(r.log10_lr)}


def _fit(f: C.FitResult) -> dict:
    return {"hypothesis": f.hypothesis.describe(), "params": f.params.as_dict(), "loglik": f.loglik,
            "n_starts": f.n_starts, "converged_same": f.converged_same,
            "start_logliks": f.start_logliks}


def _deconv(rows):
    out = []
    for r in rows:
        out.append({"marker": r["marker"],
                    "joint": [{"genotypes": ["/".join(g) for g in gs], "prob": p} for gs, p in r["joint"]],
                    "marginal": [[{"genotype": "/".join(g), "prob": float(p)} for g, p in m] for m in r["marginal"]]})
    return out


def save_json(res: dict, path: str) -> None:
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, default=float)
