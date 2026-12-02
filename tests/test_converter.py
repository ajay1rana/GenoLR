"""CE -> CSV converter: synthetic VeriFiler Plus-like run (ladder + mixture + reference)."""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from genolr import ce, converter, kits
from abif_writer import write_fsa

KIT = "VeriFiler Plus"
DYES = {"blue": 1, "green": 2, "yellow": 3, "red": 4, "purple": 6}      # 5 = LIZ


def scan_of(size):
    return 1500 + 10.5 * size + 0.004 * size ** 2


def gauss(n, c, h, w=4.0):
    x = np.arange(n)
    return h * np.exp(-0.5 * ((x - c) / w) ** 2)


def units(a, rep):
    if a in ("X", "Y"):
        return {"X": 0, "Y": 6}[a]
    v = float(a); n = math.floor(v + 1e-9); mv = round((v - n) * 10)
    return n * rep + mv


def layout():
    """bp position of every ladder allele: markers laid out left to right in each dye."""
    pos = {}
    kd = kits.KIT_DEFS[KIT]
    for col, ms in kd["dyes"]:
        start = 80.0
        for m in ms:
            rep = next(x["repeat"] for x in kd["markers"] if x["name"] == m)
            lad = kd["ladder"][m]
            u0 = min(units(a, rep) for a in lad)
            pos[m] = (col, rep, start, u0)
            start += max(units(a, rep) for a in lad) - u0 + 12
        assert start < 470, (col, start)
    return pos


def bp(m, a, pos):
    col, rep, start, u0 = pos[m]
    return start + units(a, rep) - u0


def write_run(path, name, geno, pos, ladder=False):
    n = 7500
    tr = {d: np.zeros(n) for d in range(1, 7)}
    tr[5] += sum(gauss(n, scan_of(s), 800) for s in ce.SIZE_STANDARDS["GS600_LIZ_(60-460)"])
    if KIT == "VeriFiler Plus":
        tr[1] += gauss(n, scan_of(70), 6000) + gauss(n, scan_of(451), 6000)   # IQCS / IQCL quality sensors
    for m, als in geno.items():
        col, rep = pos[m][0], pos[m][1]
        for a, h in als:
            s = bp(m, a, pos)
            tr[DYES[col]] += gauss(n, scan_of(s), h)
            if not ladder and rep > 1:
                tr[DYES[col]] += gauss(n, scan_of(s - rep), 0.08 * h)        # back stutter
    write_fsa(path, name, {d: np.round(v).astype(int) for d, v in tr.items()},
              {1: "6-FAM", 2: "VIC", 3: "NED", 4: "PET", 5: "LIZ", 6: "SID"}, ndye=6)


def test_convert_run_with_ladder(tmp_path):
    pos = layout()
    kd = kits.KIT_DEFS[KIT]
    write_run(str(tmp_path / "Allelic_Ladder.fsa"), "Ladder", {m: [(a, 1500) for a in kd["ladder"][m]] for m in kd["ladder"]},
              pos, ladder=True)
    rng = np.random.default_rng(3)
    vic = {m: sorted(rng.choice([a for a in kd["ladder"][m]], 2)) for m in kd["ladder"] if m not in ("AMEL", "Yindel")}
    acc = {m: sorted(rng.choice([a for a in kd["ladder"][m]], 2)) for m in vic}
    mix = {}
    for m in vic:
        d = {}
        for a in vic[m]:
            d[a] = d.get(a, 0) + 1400
        for a in acc[m]:
            d[a] = d.get(a, 0) + 600
        mix[m] = list(d.items())
    write_run(str(tmp_path / "Case12_Mixture.fsa"), "Case12_Mixture", mix, pos)
    write_run(str(tmp_path / "Victim_ref.fsa"), "Victim_ref", {m: [(a, 1500 if len(set(v)) == 2 else 3000) for a in set(v)] for m, v in vic.items()}, pos)
    out = tmp_path / "csv"
    res = converter.convert_run([str(p) for p in tmp_path.glob("*.fsa")], out_dir=str(out))
    assert res.kit == KIT, res.report
    roles = {i.sample_name: i.role for i in res.items}
    assert roles == {"Ladder": "ladder", "Case12_Mixture": "evidence", "Victim_ref": "victim"}
    mixi = next(i for i in res.items if i.role == "evidence")
    for m in vic:
        key = converter.canonical_marker(m)
        exp = sorted(set(vic[m]) | set(acc[m]), key=float)
        got = mixi.profile.loci[key].alleles
        assert got == exp, (m, got, exp)          # stutter (8 %) filtered, QC sensors ignored
    files = sorted(os.listdir(out))
    assert "Mixture_Autosomal.csv" in files and "Continuous_Mixture_Evidence.csv" in files and "Victim_Autosomal.csv" in files
    rows = list(csv.reader(open(out / "Continuous_Mixture_Evidence.csv")))
    assert rows[0][:4] == ["SampleName", "Marker", "Allele1", "Height1"] and rows[1][0] == "Mixture"
    assert [r[1] for r in rows[1:]][:3] == ["D3S1358", "vWA", "D16S539"] and "THO1" in [r[1] for r in rows]
    vrows = list(csv.reader(open(out / "Victim_Autosomal.csv")))
    assert vrows[0] == ["SampleName", "Marker", "Allele1", "Allele2"] and all(r[3] for r in vrows[1:])
    # the written files are read back by GenoLR
    from genolr.data import read_single_profile
    p = read_single_profile(str(out / "Continuous_Mixture_Evidence.csv"))
    assert p.has_heights() and len(p.loci) == len(vic)


def test_hid_directory_recovery():
    hid = [os.path.join("/mnt/user-data/uploads", f) for f in os.listdir("/mnt/user-data/uploads") if f.endswith(".hid")] \
        if os.path.isdir("/mnt/user-data/uploads") else []
    if not hid:
        import pytest
        pytest.skip("example .hid files not present")
    for f in hid:
        c = ce.load_ce(f)
        assert not c.protected and c.recovered
        assert c.dye_names[c.size_dye] == "LIZ"
        sz = ce.size_sample(c)
        assert "size map" in sz.standard and ce._loo(sz) < 0.3


import pytest

_DYE_NAMES = {"GlobalFiler / GlobalFiler Express": ["6-FAM", "VIC", "NED", "TAZ", "LIZ", "SID"],
              "PowerPlex Fusion 6C": ["FL-6C", "JOE-6C", "TMR-6C", "CXR-6C", "WEN", "TOM-6C"],
              "Investigator 24plex QS / GO!": ["6-FAM", "BTG", "BTY", "BTR2", "BTO", "BTP"]}


@pytest.mark.parametrize("kit", list(_DYE_NAMES))
def test_other_kits_detect_and_call(tmp_path, kit):
    kd = kits.KIT_DEFS[kit]
    pos = {}
    for col, ms in kd["dyes"]:
        start = 82.0
        for m in ms:
            rep = next(x["repeat"] for x in kd["markers"] if x["name"] == m)
            lad = kd["ladder"][m]
            u0 = min(units(a, rep) for a in lad)
            pos[m] = (col, rep, start, u0)
            start += max(units(a, rep) for a in lad) - u0 + 5

    def run(path, name, geno, ladder=False):
        n = 7500
        tr = {d: np.zeros(n) for d in range(1, 7)}
        tr[5] += sum(gauss(n, scan_of(s), 800) for s in ce.SIZE_STANDARDS["GS600_LIZ_(60-460)"])
        for m, als in geno.items():
            col, rep = pos[m][0], pos[m][1]
            for a, h in als:
                s = bp(m, a, pos)
                tr[DYES[col]] += gauss(n, scan_of(s), h)
                if not ladder and rep > 1:
                    tr[DYES[col]] += gauss(n, scan_of(s - rep), 0.08 * h)
        write_fsa(path, name, {d: np.round(v).astype(int) for d, v in tr.items()},
                  {i + 1: x for i, x in enumerate(_DYE_NAMES[kit])}, ndye=6)

    run(str(tmp_path / "Ladder_run.fsa"), "Ladder", {m: [(a, 1500) for a in kd["ladder"][m]] for m in kd["ladder"]}, True)
    rng = np.random.default_rng(1)
    auto = [m for m in kd["ladder"] if kits.marker_type(m) == "A"]
    g = {m: sorted(set(rng.choice(kd["ladder"][m], 2)), key=float) for m in auto}
    run(str(tmp_path / "S1.fsa"), "S1", {m: [(a, 1200) for a in v] for m, v in g.items()})
    res = converter.convert_run([str(p) for p in tmp_path.glob("*.fsa")])
    assert res.kit == kit
    s = next(i for i in res.items if i.sample_name == "S1")
    for m in auto:
        assert s.profile.loci[converter.canonical_marker(m)].alleles == list(g[m]), m


def _write_gm_files(folder, pos_by_kit):
    """GeneMapper ID-X style Bins and Panels exports with one panel per kit."""
    b = ["Version\tGMID-X v1.0", "Chemistry Kit\tTest"]
    p = ["Version\tGMID-X v1.0", "Kit type: GENOTYPING", "Chemistry Kit\tTest"]
    for pname, (kit, pos) in pos_by_kit.items():
        kd = kits.KIT_DEFS[kit]
        b.append(f"Panel Name\t{pname}")
        p.append(f"Panel\t{pname}\tNone")
        for col, ms in kd["dyes"]:
            for m in ms:
                sizes = [bp(m, a, pos) for a in kd["ladder"][m]]
                b.append(f"Marker Name\t{m}")
                for a, sz in zip(kd["ladder"][m], sizes):
                    b.append(f"{a}\t{sz:.2f}\t0.5\t0.5")
                p.append(f"{m}\t{col}\t{min(sizes) - 3:.1f}\t{max(sizes) + 3:.1f}\t4\t0.0\t\t" + ", ".join(kd["ladder"][m]))
    (folder / "Test_Bins_v1X.txt").write_text("\n".join(b) + "\n")
    (folder / "Test_Panels_v1X.txt").write_text("\n".join(p) + "\n")


def test_bins_library_without_ladder(tmp_path, monkeypatch):
    from genolr import binlib
    monkeypatch.setenv("GENOLR_HOME", str(tmp_path / "home"))
    global KIT
    KIT = "VeriFiler Plus"
    pos = layout()
    gm = tmp_path / "gm"; gm.mkdir()
    _write_gm_files(gm, {"VeriFiler_Plus_v1X": ("VeriFiler Plus", pos)})
    recs, msgs = binlib.import_folder(str(gm))
    assert [r["kit"] for r in recs] == ["VeriFiler Plus"], msgs
    assert binlib.installed()["VeriFiler Plus"]["has_panels"]
    kd = kits.KIT_DEFS[KIT]
    rng = np.random.default_rng(11)
    g = {m: sorted(set(rng.choice(kd["ladder"][m], 2)), key=float) for m in kd["ladder"] if kits.marker_type(m) == "A"}
    run_dir = tmp_path / "run"; run_dir.mkdir()
    write_run(str(run_dir / "Evidence_1.fsa"), "Evidence_1", {m: [(a, 1300) for a in v] for m, v in g.items()}, pos)
    res = converter.convert_run([str(run_dir / "Evidence_1.fsa")])
    assert any("bins/panels library" in r for r in res.report), res.report
    s = res.items[0]
    for m, v in g.items():
        assert s.profile.loci[converter.canonical_marker(m)].alleles == list(v), m
    assert binlib.remove("VeriFiler Plus") and not binlib.installed()


def test_recall_at_higher_min_rfu_drops_minor(tmp_path):
    global KIT
    KIT = "VeriFiler Plus"
    pos = layout()
    kd = kits.KIT_DEFS[KIT]
    write_run(str(tmp_path / "Ladder.fsa"), "Ladder", {m: [(a, 1500) for a in kd["ladder"][m]] for m in kd["ladder"]}, pos, ladder=True)
    rng = np.random.default_rng(2)
    auto = [m for m in kd["ladder"] if kits.marker_type(m) == "A"]
    maj = {m: sorted(set(rng.choice(kd["ladder"][m], 2)), key=float) for m in auto}
    mix = {m: [(a, 9000) for a in maj[m]] + [(a, 1200) for a in set(rng.choice(kd["ladder"][m], 2)) if a not in maj[m]] for m in auto}
    write_run(str(tmp_path / "Ev.fsa"), "Ev", mix, pos)
    lad = ce.load_ce(str(tmp_path / "Ladder.fsa")); ce.size_sample(lad)
    bins, _ = converter.bins_from_ladder(lad, KIT, converter.ConvSettings())
    ev = ce.load_ce(str(tmp_path / "Ev.fsa")); ce.size_sample(ev)
    low = converter.call_sample(ev, bins, converter.ConvSettings(threshold=100), KIT)
    high = converter.call_sample(ev, bins, converter.ConvSettings(threshold=5000), KIT)
    assert sum(len(l.alleles) for l in low.loci.values()) > sum(len(l.alleles) for l in high.loci.values())
    for m in auto:
        assert high.loci[converter.canonical_marker(m)].alleles == maj[m], m


def test_ladder_bins_one_bp_markers_and_csv_roundtrip(tmp_path):
    """Amelogenin / Yindel get fixed bins at the ladder positions (no 1-bp virtual bins), marker ranges
    include the full bin width, and bins written to CSV (with ranges) read back identically."""
    global KIT
    KIT = "VeriFiler Plus"
    pos = layout()
    kd = kits.KIT_DEFS[KIT]
    write_run(str(tmp_path / "Ladder.fsa"), "Ladder", {m: [(a, 1500) for a in kd["ladder"][m]] for m in kd["ladder"]}, pos, ladder=True)
    lad = ce.load_ce(str(tmp_path / "Ladder.fsa")); ce.size_sample(lad)
    bins, warns = converter.bins_from_ladder(lad, KIT, converter.ConvSettings())
    assert [b.allele for b in bins.bins["Yindel"]] == ["1", "2"] and not any("Yindel" in w for w in warns)
    for m in ("AMEL", "Yindel"):
        lo, hi = bins.ranges[m]
        assert all(lo <= b.size - b.left and b.size + b.right <= hi for b in bins.bins[m])
    p = tmp_path / "bins.csv"
    ce.save_bins_csv(bins, str(p))
    b2 = ce.load_bins(str(p))
    assert b2.ranges == {m: (round(a, 2), round(b, 2)) for m, (a, b) in bins.ranges.items()}
    assert b2.dyes == bins.dyes


def test_forced_role_kept_without_bins(tmp_path, monkeypatch):
    monkeypatch.setenv("GENOLR_HOME", str(tmp_path / "home"))
    global KIT
    KIT = "VeriFiler Plus"
    pos = layout()
    write_run(str(tmp_path / "S7.fsa"), "S7", {"D3S1358": [("15", 2000), ("17", 2000)]}, pos)
    res = converter.convert_run([str(tmp_path / "S7.fsa")], force_role="accused")
    assert res.items[0].role == "accused" and not res.items[0].ok and res.bins is None


def test_reference_allele_suggestion():
    from genolr.data import Profile, LocusObservation
    p = Profile("Accused")
    p.loci["D3S1358"] = LocusObservation("D3S1358", ["14", "15", "17"], [900.0, 9000.0, 9500.0])    # stutter 14
    p.loci["VWA"] = LocusObservation("vWA", ["16", "17", "18"], [8000.0, 600.0, 300.0])           # homozygote 16
    p.loci["FGA"] = LocusObservation("FGA", ["22", "24"], [150.0, 18000.0])                       # unbalanced pair
    p.loci["TH01"] = LocusObservation("TH01", ["6", "9"], [5000.0, 4200.0])                       # fine
    assert converter.overloaded_loci(p) == ["D3S1358", "VWA"]
    assert converter.overloaded_loci(p, 0.3) == ["D3S1358", "VWA", "FGA"]
    choice = converter.resolve_reference(p, 0.3)
    assert choice == {"D3S1358": ["17", "15"], "VWA": ["16"], "FGA": ["24"]}
    assert p.loci["D3S1358"].alleles == ["15", "17"] and p.loci["D3S1358"].heights == [9000.0, 9500.0]
    assert p.genotype("VWA") == ["16", "16"] and p.loci["TH01"].alleles == ["6", "9"]
