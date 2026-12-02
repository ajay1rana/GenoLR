"""Case definition: evidence, references, hypotheses and the per-locus set-up."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .data import FrequencyTable, Profile, marker_type
from .popgen import RELATIONSHIPS, LocusSetup, build_locus, genotype_match_probability


@dataclass
class Hypothesis:
    """
    contributors : names of typed references assumed to contribute.
    n_unknown    : number of unknown, unrelated contributors.
    """
    contributors: List[str]
    n_unknown: int
    label: str = ""
    # relatedness: unknown U1 is a relative (relationship, see popgen.RELATIONSHIPS) of the typed person relative_of
    relative_of: Optional[str] = None
    relationship: str = "unrelated"
    ibd: Optional[tuple] = None          # custom (k0, k1, k2), overrides `relationship`

    @property
    def n_contributors(self) -> int:
        return len(self.contributors) + self.n_unknown

    def kinship(self) -> Optional[tuple]:
        if self.relative_of is None or self.n_unknown < 1:
            return None
        if self.ibd is not None:
            k = tuple(float(x) for x in self.ibd)
        else:
            if self.relationship not in RELATIONSHIPS:
                raise ValueError(f"Unknown relationship '{self.relationship}'. Use one of: {', '.join(RELATIONSHIPS)}")
            k = RELATIONSHIPS[self.relationship]
        if len(k) != 3 or min(k) < 0 or abs(sum(k) - 1.0) > 1e-6:
            raise ValueError("IBD probabilities (k0, k1, k2) must be non-negative and sum to 1")
        return None if k == (1.0, 0.0, 0.0) else k

    def describe(self) -> str:
        parts = list(self.contributors) + [f"U{i+1}" for i in range(self.n_unknown)]
        if self.kinship() is not None:
            rel = self.relationship if self.ibd is None else "relative (k0,k1,k2)=(%g,%g,%g)" % tuple(self.ibd)
            parts[len(self.contributors)] += f" [{rel.replace('_', ' ')} of {self.relative_of}]"
        return " + ".join(parts) if parts else "(no contributors)"


@dataclass
class Case:
    evidence: Profile
    references: Dict[str, Profile]
    freq: FrequencyTable
    hp: Hypothesis
    hd: Hypothesis
    poi: Optional[str] = None           # person of interest (in Hp, not in Hd)
    theta: float = 0.0
    analytical_threshold: float = 50.0
    markers: Optional[List[str]] = None  # restrict to these canonical marker keys
    condition_on_all_references: bool = True  # theta: condition on every typed reference in both hypotheses
    # theta conditioning of the allele sampling: "all" = every typed reference (default, Balding-Nichols with all
    # profiles seen), "poi" = contributors and the person of interest only (LRmix / forensim convention: a typed
    # victim who is not a contributor under Hd is not conditioned on), "none" = contributors only
    theta_conditioning: str = "all"
    # further amplifications (replicates) of the same evidence extract; same genotypes, independent PCRs
    replicates: List[Profile] = field(default_factory=list)
    skipped: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for n in self.hp.contributors + self.hd.contributors:
            if n not in self.references:
                raise ValueError(f"Hypothesis refers to unknown reference '{n}'")
        for h in (self.hp, self.hd):
            if h.relative_of is not None:
                if h.relative_of not in self.references:
                    raise ValueError(f"Relatedness: '{h.relative_of}' is not a loaded reference")
                if h.n_unknown < 1:
                    raise ValueError("Relatedness needs at least one unknown contributor in that hypothesis")
                h.kinship()
        if self.poi is not None and self.poi not in self.references:
            raise ValueError(f"Person of interest '{self.poi}' is not a loaded reference")
        if self.poi is None:
            only_hp = [n for n in self.hp.contributors if n not in self.hd.contributors]
            self.poi = only_hp[0] if len(only_hp) == 1 else None
        if self.theta_conditioning == "poi" and self.poi is None:
            raise ValueError("Theta conditioning on the POI (LRmix convention) needs the person of interest: with more "
                             "than one reference only under Hp, name the POI (e.g. \"poi\": \"Accused\").")

    # ------------------------------------------------------------------
    def used_markers(self) -> List[str]:
        self.skipped = {}
        out = []
        cands = self.markers if self.markers is not None else self.evidence.markers()
        for m in cands:
            if marker_type(m) != "A":
                continue                     # Y-/X-STRs and sex markers are evaluated separately
            if m not in self.evidence.loci:
                self.skipped[m] = "not typed in evidence"
                continue
            if not self.freq.has_marker(m):
                self.skipped[m] = "no allele frequencies"
                continue
            missing = [r for r in self._typed_names() if self.references[r].genotype(m) is None]
            if missing:
                self.skipped[m] = "reference(s) not typed: " + ", ".join(missing)
                continue
            out.append(m)
        return out

    def _typed_names(self) -> List[str]:
        names = list(dict.fromkeys(self.hp.contributors + self.hd.contributors))
        return names

    def display_marker(self, m: str) -> str:
        obs = self.evidence.loci.get(m)
        return obs.marker if obs is not None else self.freq.display_names.get(m, m)

    def locus_freqs(self, m: str) -> Dict[str, float]:
        needed = list(self.evidence.loci[m].alleles)
        for r in self._typed_names():
            needed += self.references[r].genotype(m)
        return self.freq.locus_freqs(m, needed)

    def build(self, hyp: Hypothesis, continuous: bool = False, size_lookup=None,
              override_genotypes: Optional[Dict[str, Dict[str, List[str]]]] = None,
              forward_stutter: bool = False) -> List[LocusSetup]:
        """
        Locus set-ups for a hypothesis.  ``override_genotypes`` lets the
        non-contributor test substitute a random genotype for the POI:
        {ref_name: {marker: [a1, a2]}}.
        """
        out = []
        at = self.analytical_threshold
        # peaks below the analytical threshold are not alleles, for both models (profiles without heights unchanged)
        ev_thr = self.evidence.apply_threshold(at)
        reps_thr = [r.apply_threshold(at) for r in self.replicates]
        kin = hyp.kinship()
        jobs = []
        for m in self.used_markers():
            def geno(name, m=m):
                if override_genotypes and name in override_genotypes:
                    return override_genotypes[name][m]
                return self.references[name].genotype(m)

            known = [geno(n) for n in hyp.contributors]
            mode = self.theta_conditioning if self.condition_on_all_references else "none"
            if mode == "all":
                cond = [geno(n) for n in self._typed_names() if n not in hyp.contributors]
            elif mode == "poi":
                cond = [geno(n) for n in self._typed_names() if n == self.poi and n not in hyp.contributors]
            else:
                cond = []
            obs = ev_thr.loci[m]
            rep_list = []
            for r in reps_thr:
                rl = r.loci.get(m)
                if rl is None:
                    continue                      # locus not typed in this replicate
                rh = rl.heights if (continuous and rl.has_heights()) else None
                if continuous and rh is None and len(rl.alleles) == 0:
                    rh = []
                if continuous and rh is None:
                    raise ValueError(f"Continuous model needs peak heights; replicate {r.name} marker {rl.marker} has none")
                rep_list.append((list(rl.alleles), rh))
            relative = {"genotype": geno(hyp.relative_of), "ibd": kin} if kin is not None else None
            needed = list(obs.alleles) + [a for g in known + cond for a in g] + [a for al, _ in rep_list for a in al] \
                + (list(relative["genotype"]) if relative else [])
            lf = self.freq.locus_freqs(m, needed)
            heights = obs.heights if (continuous and obs.has_heights()) else None
            if continuous and heights is None and len(obs.alleles) == 0:
                heights = []          # locus with no peaks above AT: complete drop-out is evidence too
            if continuous and heights is None:
                raise ValueError(f"Continuous model needs peak heights; marker {obs.marker} has none")
            jobs.append(((m, obs.alleles, heights, known, cond, hyp.n_unknown, lf, self.theta),
                         dict(add_stutter_positions=continuous, size_lookup=size_lookup, replicates=rep_list,
                              relative=relative, forward_stutter=continuous and forward_stutter)))
        # loci are independent: large enumerations are built in parallel threads (NumPy releases the GIL)
        import os
        nthr = min(len(jobs), max(1, min(8, os.cpu_count() or 1)))
        if nthr > 1 and hyp.n_unknown >= 3:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=nthr) as ex:
                out = list(ex.map(lambda j: build_locus(*j[0], **j[1]), jobs))
        else:
            out = [build_locus(*a, **k) for a, k in jobs]
        return out

    def poi_match_probability(self) -> Dict[str, float]:
        """Per-locus random match probability of the POI genotype (theta-corrected,
        conditioned on the POI); 1/product is the upper bound of any LR."""
        res = {}
        if not self.poi:
            return res
        for m in self.used_markers():
            g = self.references[self.poi].genotype(m)
            lf = self.locus_freqs(m)
            res[m] = genotype_match_probability(g, lf, self.theta, conditioned=g)
        return res
