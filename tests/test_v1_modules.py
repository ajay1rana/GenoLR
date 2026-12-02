import math
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from genolr.data import FrequencyTable, Profile, LocusObservation, read_single_profile, marker_type
from genolr import haplo, freqlib, exports, noc, analysis


def _p(name, d):
    p = Profile(name)
    for m, a in d.items():
        p.loci[m.upper()] = LocusObservation(m, a)
    return p


def test_marker_types():
    assert marker_type("D3S1358") == "A" and marker_type("DYS391") == "Y" and marker_type("DXS10135") == "X"
    assert marker_type("AMEL") == "O" and marker_type("Yindel") == "O" and marker_type("HPRTB") == "X"


def test_y_statistics_counting_and_bounds():
    ev = _p("E", {"DYS19": ["14"], "DYS390": ["24"], "DYS385": ["11", "14"]})
    db = {f"P{i}": _p(f"P{i}", {"DYS19": ["15"], "DYS390": ["24"], "DYS385": ["11", "14"]}) for i in range(99)}
    db["M"] = _p("M", {"DYS19": ["14"], "DYS390": ["24"], "DYS385": ["14", "11"]})
    r = haplo.y_statistics(ev, db)
    assert r["database_size"] == 100 and r["matches"] == 1
    assert r["p_count"] == 0.01 and r["p_augmented"] == pytest.approx(2 / 101)
    assert r["p_upper"] > 0.01
    del db["M"]
    r0 = haplo.y_statistics(ev, db)
    assert r0["p_upper"] == pytest.approx(1 - 0.05 ** (1 / 99))


def test_x_statistics_male_and_female():
    F = FrequencyTable({"DXS8378": {"10": 0.3, "11": 0.4, "12": 0.3}, "HPRTB": {"12": 0.25, "13": 0.75}})
    male = _p("E", {"DXS8378": ["10"], "HPRTB": ["13"], "AMEL": ["X", "Y"]})
    r = haplo.x_statistics(male, None, F)
    assert r["sex"] == "male" and r["log10_rmp"] == pytest.approx(math.log10(0.3 * 0.75))
    fem = _p("E", {"DXS8378": ["10", "11"], "HPRTB": ["13"], "AMEL": ["X"]})
    r = haplo.x_statistics(fem, None, F)
    assert r["log10_rmp"] == pytest.approx(math.log10(2 * .3 * .4 * .75 ** 2))


def test_frequency_import_long_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(freqlib, "USER_DIR", str(tmp_path / "lib"))
    long = tmp_path / "long.csv"
    long.write_text("Marker,Allele,Frequency\nD3S1358,15,0.3\nD3S1358,16,0.7\nTH01,9.3,1.0\n")
    p = freqlib.import_table(str(long), "Test population", "Testland", "unit test", 100)
    ft = FrequencyTable.from_csv(p)
    assert ft.freqs["D3S1358"]["16"] == pytest.approx(0.7) and ft.freqs["TH01"]["9.3"] == 1.0
    cnt = tmp_path / "cnt.csv"
    cnt.write_text("Locus,Allele,Count\nvWA,16,30\nvWA,17,70\n")
    p2 = freqlib.import_table(str(cnt), "Counts")
    assert FrequencyTable.from_csv(p2).freqs["VWA"]["17"] == pytest.approx(0.7)
    assert "Test population (user)" in freqlib.list_tables()
    bad = tmp_path / "bad.csv"
    bad.write_text("Marker,Allele,Frequency\nTPOX,8,0.5\n")
    with pytest.raises(ValueError):
        freqlib.import_table(str(bad), "bad")


def test_build_table_from_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(freqlib, "USER_DIR", str(tmp_path / "lib"))
    p = freqlib.build_from_profiles([os.path.join(EX, "Demo_Victim.csv"), os.path.join(EX, "Demo_Accused.csv")], "lab db", min_count=1)
    ft = FrequencyTable.from_csv(p)
    assert all(abs(sum(d.values()) - 1) < 1e-9 for d in ft.freqs.values())


def test_bundled_table_listed():
    t = freqlib.list_tables()
    assert any(v["origin"] == "bundled" for v in t.values())


def _demo_result():
    import json
    with open(os.path.join(EX, "case_demo_mixture.json")) as fh:
        cfg = json.load(fh)
    cfg["validation"] = {"non_contributor_n": 0, "mcmc_iter": 0}
    cfg["qualitative"]["dropout_simulation"] = False
    case, cfg = analysis.load_case(cfg, EX)
    return analysis.run(case, cfg)


def test_exports(tmp_path):
    res = _demo_result()
    exports.export_deconvolution(res, str(tmp_path / "dec.xlsx"))
    exports.export_deconvolution(res, str(tmp_path / "dec.csv"))
    from genolr.data import read_profiles_csv
    prof = next(iter(read_profiles_csv(str(tmp_path / "dec.csv")).values()))
    A = read_single_profile(os.path.join(EX, "Demo_Accused.csv"))
    resolved = [k for k, l in prof.loci.items() if l.alleles]
    assert len(resolved) >= 10
    assert all(sorted(prof.loci[k].alleles) == sorted(set(A.genotype(k))) or
               sorted(prof.loci[k].alleles * (2 if len(prof.loci[k].alleles) == 1 else 1)) == sorted(A.genotype(k)) for k in resolved)
    from genolr.match import match_statistics
    F = FrequencyTable.from_csv(os.path.join(EX, "Example_frequencies.csv"))
    ms = match_statistics(read_single_profile(os.path.join(EX, "Demo_Mixture_2P.csv")),
                          {"Victim": read_single_profile(os.path.join(EX, "Demo_Victim.csv")), "Accused": A}, F, ["Victim"], 2)
    exports.export_match_statistics(ms, str(tmp_path / "m.xlsx"))
    exports.export_match_statistics(ms, str(tmp_path / "m.csv"))
    assert (tmp_path / "m.xlsx").stat().st_size > 4000 and "Accused" in (tmp_path / "m.csv").read_text()


def test_noc_suggests_two():
    F = FrequencyTable.from_csv(os.path.join(EX, "Example_frequencies.csv"))
    E = read_single_profile(os.path.join(EX, "Demo_Mixture_2P.csv"))
    r = noc.estimate_noc(E, F, n_max=3)
    assert r["allele_counts"]["min_contributors"] == 2
    assert r["suggested"] == 2
