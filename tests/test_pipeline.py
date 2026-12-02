import json
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from genolr import analysis
from genolr.data import read_profiles_csv, canonical_marker, format_allele
from genolr.validation import verbal, fmt_lr

EX = os.path.join(ROOT, "examples")


def _load(name, **over):
    with open(os.path.join(EX, name)) as fh:
        cfg = json.load(fh)
    cfg = analysis._merge(cfg, over)
    return analysis.load_case(cfg, EX)


def test_marker_and_allele_normalisation():
    assert canonical_marker("THO1") == canonical_marker("TH01")
    assert canonical_marker("Penta E") == canonical_marker("PentaE")
    assert format_allele("16.0") == "16" and format_allele(32.2) == "32.2" and format_allele("9.30") == "9.3"


def test_read_genemapper_layout(tmp_path):
    p = tmp_path / "gm.txt"
    p.write_text("Sample Name\tMarker\tAllele 1\tAllele 2\tAllele 3\tHeight 1\tHeight 2\tHeight 3\n"
                 "S1\tAMEL\tX\tY\t\t500\t480\t\n"
                 "S1\tTH01\t6\t9.3\tOL\t800\t760\t40\n")
    prof = read_profiles_csv(str(p))["S1"]
    assert list(prof.loci) == ["TH01"]
    assert prof.loci["TH01"].alleles == ["6", "9.3"] and prof.loci["TH01"].heights == [800.0, 760.0]


def test_demo_mixture_recovers_mixture_proportion():
    case, cfg = _load("case_demo_mixture.json",
                      validation={"non_contributor_n": 0, "mcmc_iter": 0}, qualitative={"dropout_simulation": False})
    res = analysis.run(case, cfg)
    mx = res["continuous"]["hp_fit"]["params"]["Mx"]
    assert mx[0] == pytest.approx(0.72, abs=0.05)          # simulated with Mx = 0.72 / 0.28
    assert res["continuous"]["log10_lr"] <= res["log10_lr_upper_bound"] + 1e-6
    assert res["qualitative"]["fixed"]["log10_lr"] <= res["log10_lr_upper_bound"] + 1e-6
    assert res["continuous"]["hp_fit"]["converged_same"] >= 2


def test_lr_against_non_contributor_is_low():
    case, cfg = _load("case_demo_mixture.json", validation={"non_contributor_n": 0, "mcmc_iter": 0},
                      continuous={"run": False}, qualitative={"dropout_simulation": False, "sensitivity": False})
    res = analysis.run(case, cfg)
    from genolr.validation import non_contributor_test
    nc = non_contributor_test(case, "qualitative", n=100, observed_log10=res["qualitative"]["fixed"]["log10_lr"])
    assert nc["max"] < 0 and nc["n_exceeding_observed"] == 0


def test_cli_runs(tmp_path):
    out = tmp_path / "r.json"
    pdf = tmp_path / "r.pdf"
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "genolr", "run", os.path.join(EX, "case_legacy_v16.json"), "--quiet",
                        "--json", str(out), "--pdf", str(pdf)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["reported_log10_lr"] > 15
    assert pdf.stat().st_size > 10000


def test_verbal_scale():
    assert "moderate support for Hp" in verbal(1.5)
    assert "extremely strong support for Hp" in verbal(7)
    assert "for Hd" in verbal(-3)
    assert fmt_lr(2.0) == "1.00 x 10^2"


def test_gui_build_config():
    pytest.importorskip("tkinter")
    from genolr.gui import build_config
    st = {"references": [{"name": "V", "in_hp": True, "in_hd": True}, {"name": "S", "in_hp": True, "in_hd": False}],
          "hp_unknowns": "0", "hd_unknowns": "1"}
    cfg = build_config(st)
    assert cfg["hp"]["contributors"] == ["V", "S"]
    assert cfg["hd"]["contributors"] == ["V"] and cfg["hd"]["unknowns"] == 1 and cfg["hd"]["relative_of"] is None
    st.update({"hd_relationship": "full sibling", "hd_relative_of": "S", "forward_stutter": True})
    cfg = build_config(st)
    assert cfg["hd"]["relative_of"] == "S" and cfg["hd"]["relationship"] == "full_sibling"
    assert cfg["continuous"]["forward_stutter"] is True


def test_match_statistics_ranks_true_contributor_first():
    from genolr.data import FrequencyTable, read_single_profile
    from genolr.match import match_statistics
    F = FrequencyTable.from_csv(os.path.join(EX, "Example_frequencies.csv"))
    E = read_single_profile(os.path.join(EX, "Demo_Mixture_2P.csv"))
    V = read_single_profile(os.path.join(EX, "Demo_Victim.csv"))
    A = read_single_profile(os.path.join(EX, "Demo_Accused.csv"))
    S = read_single_profile(os.path.join(EX, "Demo_SingleSource_Degraded.csv"))  # same person as Accused (partial)
    import copy
    stranger = copy.deepcopy(V); stranger.name = "Stranger"
    for l in stranger.loci.values():
        l.alleles = ["99", "99"]
    r = match_statistics(E, {"Victim": V, "Accused": A, "Stranger": stranger}, F, ["Victim"], 2)
    names = [x["reference"] for x in r["rows"]]
    assert names[0] == "Accused" and r["rows"][0]["log10_lr_qual"] > 15
    assert r["rows"][-1]["reference"] == "Stranger" and r["rows"][-1]["log10_lr_qual"] < 0


def test_cli_ce_and_match(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "genolr", "match", "--evidence", os.path.join(EX, "Demo_Mixture_2P.csv"),
                        "--refs", os.path.join(EX, "Demo_Victim.csv"), os.path.join(EX, "Demo_Accused.csv"),
                        "--freq", os.path.join(EX, "Example_frequencies.csv"), "--condition", "Victim"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "Accused" in r.stdout


def test_relatives_replicates_forward_stutter_pipeline(tmp_path):
    """Case file with a sibling alternative under Hd, a replicate amplification and forward stutter, through the CLI
    with JSON and PDF output."""
    with open(os.path.join(EX, "case_demo_mixture.json")) as fh:
        cfg = json.load(fh)
    cfg["hd"].update({"relative_of": "Accused", "relationship": "full_sibling"})
    cfg["replicates"] = [{"file": os.path.join(EX, "Demo_Mixture_2P.csv")}]
    cfg["continuous"].update({"stutter": True, "forward_stutter": True, "n_starts": 3})
    cfg["qualitative"].update({"dropout_simulation": False})
    cfg["validation"] = {"non_contributor_n": 20, "mcmc_iter": 0}
    for k in ("evidence",):
        cfg[k]["file"] = os.path.join(EX, cfg[k]["file"])
    cfg["references"] = {n: os.path.join(EX, f) for n, f in cfg["references"].items()}
    cfg["frequencies"]["file"] = os.path.join(EX, cfg["frequencies"]["file"])
    cp = tmp_path / "case.json"
    cp.write_text(json.dumps(cfg))
    out, pdf = tmp_path / "r.json", tmp_path / "r.pdf"
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "genolr", "run", str(cp), "--quiet", "--json", str(out), "--pdf", str(pdf)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert "full sibling of Accused" in res["hd"] and res["replicates"] == 2
    assert res["continuous"]["settings"]["forward_stutter"] is True and "xf" in res["continuous"]["hp_fit"]["params"]
    base, _ = _load("case_demo_mixture.json")
    sib, _ = _load("case_demo_mixture.json", hd={"relative_of": "Accused", "relationship": "full_sibling"})
    from genolr import qualitative as Q
    assert Q.lr_fixed(sib, 0.1, 0.05).log10_lr < Q.lr_fixed(base, 0.1, 0.05).log10_lr
    assert pdf.stat().st_size > 10000
