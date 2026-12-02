import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from genolr import ce
from abif_writer import write_fsa

HID_DIR = "/mnt/user-data/uploads"


def scan_of(size):          # mildly non-linear mobility
    return 1500 + 10.5 * size + 0.004 * size ** 2


def gauss(n, centre, height, w=4.0):
    x = np.arange(n)
    return height * np.exp(-0.5 * ((x - centre) / w) ** 2)


def make_sample(path, alleles):
    n = 7500
    traces = {d: np.zeros(n) for d in range(1, 6)}
    traces[5] += sum(gauss(n, scan_of(s), 800) for s in ce.SIZE_STANDARDS["GS600_LIZ_(60-460)"])
    traces[5] += gauss(n, 400, 3000)            # primer peak before the standard
    for (dye, size, h) in alleles:
        traces[dye] += gauss(n, scan_of(size), h)
    write_fsa(path, "SYN1", {d: np.round(v).astype(int) for d, v in traces.items()},
              {1: "6-FAM", 2: "VIC", 3: "NED", 4: "PET", 5: "LIZ"})


def test_synthetic_fsa_sizing_and_calling(tmp_path):
    p = tmp_path / "s.fsa"
    # marker MK1 on blue: alleles 10 (150 bp) .. 20 (190 bp), 4 bp repeat
    make_sample(str(p), [(1, 158.0, 900), (1, 170.0, 650), (1, 166.0, 60), (2, 224.0, 400), (2, 236.0, 500)])
    bins_csv = tmp_path / "bins.csv"
    rows = ["Marker,Dye,Allele,Size,Left,Right"]
    rows += [f"MK1,B,{a},{150 + 4 * (a - 10):.1f},0.5,0.5" for a in range(10, 21)]
    rows += [f"MK2,G,{a},{210 + 4 * (a - 10):.1f},0.5,0.5" for a in range(10, 16)]
    bins_csv.write_text("\n".join(rows))
    f = ce.load_ce(str(p))
    assert not f.protected
    sz = ce.size_sample(f)
    assert f.size_dye == 5 and sz.matched == sz.expected and sz.max_residual_bp < 0.3
    bins = ce.load_bins(str(bins_csv))
    prof, calls = ce.call_alleles(f, bins, min_height=50)
    mk1 = prof.loci["MK1"]
    assert mk1.alleles == ["12", "14", "15"] and abs(mk1.heights[0] - 900) < 30
    assert prof.loci["MK2"].alleles == []                      # 224 bp: between bins -> off-ladder; 236 bp outside range
    assert any(c["marker"] == "MK2" and c["status"] == "off-ladder" for c in calls)
    prof2, _ = ce.call_alleles(f, bins, min_height=50, stutter_filter=0.15)
    assert prof2.loci["MK1"].alleles == ["12", "15"]           # allele 14 (60 RFU) is n-1 stutter of 15 (650 RFU)


@pytest.mark.skipif(not os.path.isdir(HID_DIR) or not any(f.endswith(".hid") for f in os.listdir(HID_DIR)),
                    reason="example .hid files not present")
def test_protected_hid_metadata():
    """3500 HID files: metadata always read; trace data recovered from the plain directory copies."""
    for f in os.listdir(HID_DIR):
        if f.endswith(".hid"):
            c = ce.load_ce(os.path.join(HID_DIR, f))
            assert c.metadata.get("Sample name")
            assert c.metadata.get("Size standard")
            assert not c.protected and c.recovered and len(c.traces) == 6


def test_calibrated_bins_from_known_genotype(tmp_path):
    # two markers on dye 1 (MKA 4-bp: allele n at 100+4n bp; MKB 3-bp D22S1045-like at 200+3n), one on dye 2
    kit = {"name": "test", "dyes": [("B", ["MKA", "D22S1045"]), ("G", ["MKC"]), ("x", []), ("y", [])]}
    size = {"MKA": lambda a: 100 + 4 * a, "D22S1045": lambda a: 200 + 3 * a, "MKC": lambda a: 150 + 4 * a}

    def peaks(geno):
        out = []
        for m, als in geno.items():
            dye = 1 if m != "MKC" else 2
            for a in als:
                n = int(float(a)); mv = round((float(a) - n) * 10)
                bp = size[m](n) + mv
                out.append((dye, bp, 1000 if len(set(als)) == 2 else 2000))
        return out

    control = {"MKA": ["10", "12"], "D22S1045": ["15", "15"], "MKC": ["8", "11"]}
    make_sample(str(tmp_path / "ctrl.fsa"), peaks(control))
    c = ce.load_ce(str(tmp_path / "ctrl.fsa")); ce.size_sample(c)
    bins, warns = ce.calibrate_bins(c, kit, control)
    assert not [w for w in warns if "No calibration" in w]
    sample = {"MKA": ["9.3", "14"], "D22S1045": ["11", "17"], "MKC": ["8", "8"]}
    make_sample(str(tmp_path / "s.fsa"), peaks(sample))
    s = ce.load_ce(str(tmp_path / "s.fsa")); ce.size_sample(s)
    prof, calls = ce.call_alleles(s, bins, 50)
    assert prof.loci["MKA"].alleles == ["9.3", "14"]
    assert prof.loci["D22S1045"].alleles == ["11", "17"]
    assert prof.loci["MKC"].alleles == ["8"]


@pytest.mark.skipif(not os.path.exists("/home/claude/fsa/09599098-G10-Sample01-105A.fsa"), reason="real 310 file not present")
@pytest.mark.skipif(not os.path.exists("/home/claude/fsa/09599098-G10-Sample01-105A.fsa"), reason="310 example not present")
def test_real_310_file_matrix_and_stored_sizing():
    c = ce.load_ce("/home/claude/fsa/09599098-G10-Sample01-105A.fsa")
    assert any("matrix" in n for n in c.notes)
    s1 = ce.size_sample(c)
    assert s1.source == "file" and c.size_dye == 4
    s2 = ce.size_sample(c, use_file_sizing=False)
    x = np.arange(3500, 7000, 250)
    assert np.max(np.abs(s2.size_of(x) - s1.size_of(x))) < 0.05


RAPIDHIT = "/home/claude/fsa/gfe.fsa"


@pytest.mark.skipif(not os.path.exists(RAPIDHIT), reason="RapidHIT example not present")
def test_rapidhit_channels_by_content_and_unsized_peaks():
    c = ce.load_ce(RAPIDHIT)
    assert c.size_dye == 5 and "swapped" in " ".join(c.notes)
    pk = ce.find_peaks_all(c, 100, allow_unsized=True)
    assert {p.dye for p in pk} == {1, 2, 3, 4, 6}
    blue = sorted(p.scan for p in pk if p.dye == 1 and p.height > 800)
    assert len(blue) == 8          # FAM: allele peaks above 800 RFU (stutters excluded)
