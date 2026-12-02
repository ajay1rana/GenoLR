import glob
import os

import numpy as np
import pytest

from genolr import binlib, converter, kits
from genolr import ce

UP = "/mnt/user-data/uploads"


def test_kit_from_run_information():
    # Promega J6 runs may carry placeholder dye names that look like an Applied Biosystems kit
    placeholder = ["6-FAM", "VIC", "NED", "PET", "SID", "LIZ"]
    assert kits.detect_kit(placeholder, "PromegaJ6_Fusion6C_2022", "Promega_J6_2022", "WENILS500_2022") == "PowerPlex Fusion 6C"
    assert kits.detect_kit(placeholder, None, None, "GS600_LIZ_(60-460)") == "VeriFiler Plus"
    assert kits.detect_kit(["6-FAM", "VIC", "NED", "TAZ", "SID", "LIZ"], "GlobalFiler_IQC") == "GlobalFiler / GlobalFiler Express"
    assert kits.detect_kit([], "Investigator_24plex_QS") == "Investigator 24plex QS / GO!"
    assert kits.detect_kit([], "PowerPlex_Fusion_5C") == "PowerPlex Fusion"
    # 'J6' is also the Applied Biosystems 6-dye set name: a GlobalFiler run with dye set J6 stays GlobalFiler
    assert kits.detect_kit(["6-FAM", "VIC", "NED", "TAZ", "SID", "LIZ"], None, "J6", "GS600_LIZ_(60-460)") == \
        "GlobalFiler / GlobalFiler Express"


def test_ladder_by_sample_type():
    class C:
        sample_name, path = "A05_run", "x/A05_run_01.hid"
        metadata = {"Sample type": "Allelic Ladder"}
    assert converter.is_ladder_run(C())
    C.metadata = {"Sample type": "Sample"}
    assert not converter.is_ladder_run(C())
    C.sample_name = "VFP_LADDER"
    assert converter.is_ladder_run(C())


def test_builtin_bins_seed_without_replacing(monkeypatch, tmp_path):
    monkeypatch.setenv("GENOLR_HOME", str(tmp_path))
    monkeypatch.delenv("GENOLR_NO_BUILTIN_BINS", raising=False)
    monkeypatch.setattr(binlib, "_seeded", False)
    # the laboratory's own VeriFiler Plus bins are installed first ...
    own = binlib.get_bins  # noqa
    from genolr import ce
    b = ce.load_bins(os.path.join(binlib.BUILTIN_DIR, "GenoLR_VeriFiler_Plus_Bins.csv"))
    binlib.install_binset(b, "VeriFiler Plus", "lab_ladder.hid")
    inst = binlib.installed()                     # ... then the built-in starter bins are added
    assert inst["VeriFiler Plus"]["source"] == "lab_ladder.hid" and not inst["VeriFiler Plus"].get("builtin")
    assert inst["PowerPlex Fusion 6C"]["builtin"] and inst["PowerPlex Fusion 6C"]["n_markers"] >= 26
    assert binlib.kit_status("VeriFiler Plus") == "installed"
    assert binlib.kit_status("PowerPlex Fusion 6C") == "built-in"
    assert binlib.kit_status("GlobalFiler / GlobalFiler Express") == "from ladder"
    assert binlib.kit_status("Identifiler Plus") == "needs files"


def test_reference_rule_two_limits():
    from genolr.data import LocusObservation
    # 2nd peak 37 % of the highest: dropped with the plain 40 % rule, kept with the 30 % non-stutter limit
    loc = LocusObservation("D10S1248", ["13", "14"], [2434, 905])
    assert converter.suggest_reference_alleles(loc, 0.40) == ["13"]
    assert sorted(converter.suggest_reference_alleles(loc, 0.40, het_nonstutter=0.30)) == ["13", "14"]
    # ... but not when it sits one repeat BELOW the highest (back-stutter position)
    loc = LocusObservation("TPOX", ["8", "9"], [600, 1600])
    assert converter.suggest_reference_alleles(loc, 0.40, het_nonstutter=0.30) == ["9"]
    # below 30 %: dropped either way; 3rd peaks always dropped
    loc = LocusObservation("TH01", ["6", "9", "9.3"], [15352, 18322, 236])
    assert sorted(converter.suggest_reference_alleles(loc, 0.40, het_nonstutter=0.30)) == ["6", "9"]


def test_repair_ladder_bins():
    from genolr import ce
    ref = ce.load_bins(os.path.join(binlib.BUILTIN_DIR, "GenoLR_VeriFiler_Plus_Bins.csv"))
    import copy
    b = copy.deepcopy(ref)
    for m in b.bins:                                   # common run shift of +0.3 bp ...
        b.bins[m] = [ce.Bin(x.marker, x.allele, x.size + 0.3, x.left, x.right, x.virtual) for x in b.bins[m]]
    m0 = next(iter(b.bins))                            # ... and one marker one repeat off
    b.bins[m0] = [ce.Bin(x.marker, x.allele, x.size - 4.0, x.left, x.right, x.virtual) for x in b.bins[m0]]
    fixed = converter.repair_ladder_bins(b, ref)
    assert [m for m, _ in fixed] == [m0]
    assert abs(b.bins[m0][0].size - (ref.bins[m0][0].size + 0.3)) < 1e-6


# --- findings from the Fusion 6C validation files (2026-12-01) ---------------------------------------------------

def _gauss_trace(n, peaks):
    y = np.zeros(n)
    x = np.arange(n)
    for pos, h in peaks:
        y += h * np.exp(-0.5 * ((x - pos) / 2.0) ** 2)
    return y


def test_size_dye_ignores_primer_peak_before_standard():
    """A primer/dye blob (> 15,000 RFU) before 60 bp must not set the threshold of the lane-standard channel."""
    std = ce.SIZE_STANDARDS["WEN_ILS500"]
    n = 9000
    sm = np.full(n, -1.0)
    sm[1000:] = np.linspace(20, 520, n - 1000)
    scan_of = lambda s: int(np.argmin(np.abs(sm - s)))
    traces = {d: _gauss_trace(n, [(scan_of(s), 3000) for s in (101.7, 143.3, 197.2, 251.9, 333.1)]) for d in (1, 2, 3, 4, 6)}
    traces[5] = _gauss_trace(n, [(500, 18000)] + [(scan_of(s), 400) for s in std])       # primer peak + ILS 500
    c = ce.CEFile(path="x.hid", metadata={"Size standard": "WEN ILS 500"}, protected=False, traces=traces,
                  dye_names={1: "6-FAM", 2: "VIC", 3: "NED", 4: "PET", 5: "SID", 6: "LIZ"})
    c._file_sizemap = sm
    assert ce._size_dye_from_map(c) == 5


def test_sizing_shift_curved_per_dye(monkeypatch):
    """A sample sized ~1 bp off its ladder (other run / capillary), with a shift that shrinks with size."""
    from genolr import converter as CV
    bins, dyes, ranges = {}, {}, {}
    for i, m in enumerate(["M1", "M2", "M3", "M4", "M5", "M6"]):
        base = 80 + 60 * i
        for dye in (1, 2, 3):
            mm = f"{m}_{dye}"
            bins[mm] = [ce.Bin(mm, str(k), base + 4 * k, 0.5, 0.5) for k in range(10)]
            dyes[mm] = dye
            ranges[mm] = (base - 2, base + 40)
    bs = ce.BinSet("t", bins, dyes, ranges, calibrated=True)
    shift = lambda s: -1.5 + 0.0025 * (s - 80)          # -1.5 bp at 80 bp, -0.6 bp at 440 bp
    fake = []
    for mm, bl in bins.items():
        for b in (bl[2], bl[5]):
            fake.append(ce.Peak(dyes[mm], 0, b.size + shift(b.size), 2000.0, 1.0))
    c = ce.CEFile(path="s.hid", metadata={}, protected=False, traces={1: np.zeros(5), 2: np.zeros(5), 3: np.zeros(5), 4: np.zeros(5)})
    c.size_dye = 4
    monkeypatch.setattr(ce, "find_peaks_all", lambda *a, **k: fake)
    out = CV.sizing_shift(c, bs, 200)
    assert out is not None
    cf, med, agree, n = out
    assert agree == n
    for s in (90.0, 300.0, 430.0):
        assert abs(np.polyval(cf["M1_1"], s) - shift(s)) < 0.1
    # a sample that matches its ladder gives no shift
    fake[:] = [ce.Peak(p.dye, 0, p.size - shift(p.size), p.height, 1.0) for p in fake]
    assert CV.sizing_shift(c, bs, 200) is None


def test_complex_mixture_is_not_called_overloaded():
    from genolr import converter as CV
    from genolr.data import Profile, LocusObservation
    prof = Profile("e", {"D18S51": LocusObservation("D18S51", [str(a) for a in range(12, 20)], [3000.0] * 8),
                         "TH01": LocusObservation("TH01", ["6", "7"], [2000.0, 2000.0])})
    c = ce.CEFile(path="e.hid", metadata={}, protected=False)
    c.peaks = [ce.Peak(1, 0, 100.0, 9000.0, 1.0)]
    it = CV.ConvItem(path="e.hid", ce=c, role="evidence", sample_name="e")
    it.profile = prof
    w = CV.overload_warning(it)
    assert "complex mixture" in w and "OVERLOADED" not in w
    c.peaks.append(ce.Peak(1, 0, 120.0, 31000.0, 1.0))
    assert "OVERLOADED" in CV.overload_warning(it)


def test_inconsistent_sizemap_is_resized_from_standard():
    """Instrument took two primer-region artefacts as 60/65 bp: sizes below ~130 bp compressed. GenoLR must notice
    and re-size from the standard peaks (true 60 bp fragment found from the local spacing)."""
    std = ce.SIZE_STANDARDS["WEN_ILS500"]
    true_scan = lambda b: 3000 + 12.0 * (b - 60)                       # 12 scans / bp
    n = 9500
    ils = [(int(true_scan(b)), 400) for b in std] + [(2400, 700), (2460, 350)]   # two artefacts before 60 bp
    traces = {d: np.zeros(n) for d in (1, 2, 3, 4, 6)}
    traces[5] = _gauss_trace(n, ils)
    knots = [(2400, 60), (2460, 65), (true_scan(65), 80), (true_scan(80), 100), (true_scan(120), 120)] + \
            [(true_scan(b), b) for b in std if b > 120]
    xs, ys = zip(*knots)
    sm = np.interp(np.arange(n), xs, ys, left=-1.0, right=-1.0)
    sm[: 2300] = -1.0
    c = ce.CEFile(path="lad.hid", metadata={"Size standard": "WEN ILS 500"}, protected=False, traces=traces,
                  dye_names={1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f"})
    c._file_sizemap = sm
    c.size_dye = 5
    assert ce.sizemap_inconsistent(c)
    sz = ce.size_sample(c)
    assert sz.max_residual_bp < 0.5
    assert abs(float(sz.size_of(true_scan(80))) - 80) < 0.3 and abs(float(sz.size_of(true_scan(60))) - 60) < 0.3
    assert any("re-sized" in x for x in c.notes)


@pytest.mark.parametrize("n_unknown,theta", [(2, 0.0), (3, 0.01), (4, 0.03)])
def test_pooled_unknowns_equal_full_enumeration(n_unknown, theta):
    from genolr import popgen, qualitative as Q
    freqs = {"8": 0.1, "9": 0.15, "10": 0.2, "11": 0.25, "12": 0.05, "13": 0.08}
    ev = ["8", "9", "11", "12"]
    known = [["9", "11"]]
    cond = [["10", "13"]]                                            # typed non-contributor (theta conditioning)
    pooled = popgen.build_locus("M", ev, None, known, cond, n_unknown, freqs, theta)
    full = popgen.build_locus("M", ev, [500.0] * len(ev), known, cond, n_unknown, freqs, theta)
    assert getattr(pooled, "pooled_unknowns", 0) == n_unknown and full.counts.shape[0] > pooled.counts.shape[0]
    for dk, du, pC in ((0.05, 0.3, 0.05), (0.2, 0.2, 0.0), (0.01, 0.6, 0.1)):
        a = Q.log_likelihood([pooled], [dk], du, pC)
        b = Q.log_likelihood([full], [dk], du, pC)
        assert abs(a - b) < 1e-9
