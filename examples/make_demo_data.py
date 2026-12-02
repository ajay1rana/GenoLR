"""
Generate internally consistent demonstration evidence profiles by simulating
from the gamma peak-height model, using the legacy victim / accused references.

    python examples/make_demo_data.py

Writes Demo_*.csv into examples/.  These are simulated data for testing and
training only, not casework.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from genolr.data import read_single_profile, Profile, LocusObservation, write_profiles_csv, allele_numeric  # noqa: E402


def simulate(refs, mx, mu, omega, at, xi=0.0, seed=1, name="Evidence"):
    rng = np.random.default_rng(seed)
    out = Profile(name)
    markers = refs[0].markers()
    for m in markers:
        contrib = {}
        for r, w in zip(refs, mx):
            for a in r.genotype(m):
                contrib[a] = contrib.get(a, 0.0) + w
        if xi > 0:
            st = {}
            for a, v in contrib.items():
                st[a] = st.get(a, 0) + (1 - xi) * v
                n = allele_numeric(a)
                child = ("%g" % (n - 1)) if n is not None else None
                if child:
                    st[child] = st.get(child, 0) + xi * v
            contrib = st
        als, hts = [], []
        for a in sorted(contrib, key=lambda x: allele_numeric(x) or 0):
            shape = contrib[a] / omega ** 2
            y = rng.gamma(shape, mu * omega ** 2)
            if y >= at:
                als.append(a); hts.append(round(float(y)))
        out.loci[m] = LocusObservation(refs[0].loci[m].marker, als, hts)
    return out


if __name__ == "__main__":
    L = os.path.join(HERE, "legacy_v16")
    V = read_single_profile(os.path.join(L, "Victim_Autosomal.csv"))
    A = read_single_profile(os.path.join(L, "Accused_Autosomal.csv"))
    V.name, A.name = "Victim", "Accused"
    write_profiles_csv(os.path.join(HERE, "Demo_Victim.csv"), [V])
    write_profiles_csv(os.path.join(HERE, "Demo_Accused.csv"), [A])
    write_profiles_csv(os.path.join(HERE, "Demo_Mixture_2P.csv"),
                       [simulate([V, A], [0.72, 0.28], 1300, 0.18, 50, seed=3, name="Mixture_2P")])
    write_profiles_csv(os.path.join(HERE, "Demo_LowTemplate_2P.csv"),
                       [simulate([V, A], [0.65, 0.35], 160, 0.30, 50, seed=5, name="LowTemplate_2P")])
    write_profiles_csv(os.path.join(HERE, "Demo_SingleSource_Degraded.csv"),
                       [simulate([A], [1.0], 70, 0.35, 50, seed=9, name="SingleSource")])
    print("demo files written to", HERE)
