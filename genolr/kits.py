"""
STR kit library: markers, dye channels, marker type (autosomal / Y / X /
other) and repeat length.

The marker lists follow the manufacturers' published kit compositions.  Dye
assignments are given where they are well documented; entries marked
``verified: False`` must be checked against the kit user guide (and can be
corrected in the user kit file, see below) before casework use.

Exact allele size bins are *not* part of this library: they are proprietary
and instrument-dependent.  Allele calling uses either the laboratory's
GeneMapper ID-X / GeneMarker bin export, or bins calibrated by GenoLR from an
allelic-ladder run or a sample with known genotype (positive control).

Users can add or edit kits in ~/.genolr/kits.json (same structure as KITS).
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from .data import canonical_marker

# repeat length (bp) for markers whose repeat unit is not 4 bp
_REPEAT = {"PENTAD": 5, "PENTAE": 5, "D22S1045": 3, "DYS392": 3, "DYS438": 5, "DYS448": 6, "DYS481": 3,
           "DYS643": 5, "DYS549": 4, "DYS19": 4, "DXS10135": 4}

from .data import marker_type, OTHER_MARKERS  # noqa: F401  (re-exported)


def repeat_length(marker: str) -> int:
    return _REPEAT.get(canonical_marker(marker), 4)


def _k(name, maker, kind, dyes, verified=True, size_standard="", note=""):
    return {"name": name, "manufacturer": maker, "type": kind, "dyes": dyes, "verified": verified,
            "size_standard": size_standard, "note": note}


# dyes: list of (dye name, [markers in size order]); dye index = list position + 1
KITS: Dict[str, dict] = {
    "GlobalFiler / GlobalFiler Express": _k(
        "GlobalFiler / GlobalFiler Express", "Thermo Fisher", "autosomal + Y",
        [("6-FAM", ["D3S1358", "vWA", "D16S539", "CSF1PO", "TPOX"]),
         ("VIC", ["Yindel", "AMEL", "D8S1179", "D21S11", "D18S51"]),
         ("NED", ["DYS391", "D2S441", "D19S433", "TH01", "FGA"]),
         ("TAZ", ["D22S1045", "D5S818", "D13S317", "D7S820", "SE33"]),
         ("SID", ["D10S1248", "D1S1656", "D12S391", "D2S1338"]),
         ("LIZ", [])], True, "GS600_LIZ_v2"),
    "VeriFiler Plus": _k(
        "VeriFiler Plus", "Thermo Fisher", "autosomal + Y",
        [("all dyes (load panel)", ["D3S1358", "vWA", "D16S539", "CSF1PO", "TPOX", "Yindel", "AMEL", "D8S1179", "D21S11",
                                    "D18S51", "DYS391", "D2S441", "D19S433", "TH01", "FGA", "D22S1045", "D5S818", "D13S317",
                                    "D7S820", "D6S1043", "D10S1248", "D1S1656", "D12S391", "D2S1338", "Penta E", "Penta D"])],
        False, "GS600_LIZ_v2", "23 autosomal STRs; dye/size order to be taken from the kit panel file"),
    "Identifiler Plus": _k(
        "Identifiler Plus", "Thermo Fisher", "autosomal",
        [("6-FAM", ["D8S1179", "D21S11", "D7S820", "CSF1PO"]),
         ("VIC", ["D3S1358", "TH01", "D13S317", "D16S539", "D2S1338"]),
         ("NED", ["D19S433", "vWA", "TPOX", "D18S51"]),
         ("PET", ["AMEL", "D5S818", "FGA"]), ("LIZ", [])], True, "GS500_LIZ"),
    "NGM SElect": _k(
        "NGM SElect", "Thermo Fisher", "autosomal",
        [("6-FAM", ["D10S1248", "vWA", "D16S539", "D2S1338"]),
         ("VIC", ["AMEL", "D8S1179", "D21S11", "D18S51"]),
         ("NED", ["D22S1045", "D19S433", "TH01", "FGA"]),
         ("PET", ["D2S441", "D3S1358", "D1S1656", "D12S391", "SE33"]), ("LIZ", [])], True, "GS500_LIZ"),
    "Yfiler Plus": _k(
        "Yfiler Plus", "Thermo Fisher", "Y",
        [("6-FAM", ["DYS576", "DYS389I", "DYS635", "DYS389II", "DYS627"]),
         ("VIC", ["DYS460", "DYS458", "DYS19", "YGATAH4", "DYS448", "DYS391"]),
         ("NED", ["DYS456", "DYS390", "DYS438", "DYS392", "DYS518"]),
         ("TAZ", ["DYS570", "DYS437", "DYS385", "DYS449"]),
         ("SID", ["DYS393", "DYS439", "DYS481", "DYF387S1", "DYS533"]), ("LIZ", [])], True, "GS600_LIZ_v2"),
    "PowerPlex Fusion 6C": _k(
        "PowerPlex Fusion 6C", "Promega", "autosomal + Y",
        [("Fluorescein", ["AMEL", "D3S1358", "D1S1656", "D2S441", "D10S1248", "D13S317", "Penta E"]),
         ("JOE", ["D16S539", "D18S51", "D2S1338", "CSF1PO", "Penta D"]),
         ("TMR-ET", ["TH01", "vWA", "D21S11", "D7S820", "D5S818", "TPOX"]),
         ("CXR-ET", ["D8S1179", "D12S391", "D19S433", "SE33"]),
         ("TOM-6C", ["D22S1045", "DYS391", "FGA", "DYS576", "DYS570"]),
         ("WEN", [])], False, "WEN_ILS500"),
    "PowerPlex Fusion": _k(
        "PowerPlex Fusion", "Promega", "autosomal + Y",
        [("Fluorescein", ["AMEL", "D3S1358", "D1S1656", "D2S441", "D10S1248", "D13S317", "Penta E"]),
         ("JOE", ["D16S539", "D18S51", "D2S1338", "CSF1PO", "Penta D"]),
         ("TMR-ET", ["TH01", "vWA", "D21S11", "D7S820", "D5S818", "TPOX", "DYS391"]),
         ("CXR-ET", ["D8S1179", "D12S391", "D19S433", "FGA", "D22S1045"]), ("CC5", [])], False, "ILS500"),
    "PowerPlex 21": _k(
        "PowerPlex 21", "Promega", "autosomal",
        [("Fluorescein", ["AMEL", "D3S1358", "D1S1656", "D6S1043", "D13S317", "Penta E"]),
         ("JOE", ["D16S539", "D18S51", "D2S1338", "CSF1PO", "Penta D"]),
         ("TMR-ET", ["TH01", "vWA", "D21S11", "D7S820", "D5S818", "TPOX"]),
         ("CXR-ET", ["D8S1179", "D12S391", "D19S433", "FGA"]), ("CC5", [])], False, "ILS500"),
    "VersaPlex 27PY": _k(
        "VersaPlex 27PY", "Promega", "autosomal + Y",
        [("all dyes (load panel)", ["AMEL", "D3S1358", "D1S1656", "D2S441", "D10S1248", "D13S317", "Penta E", "D16S539",
                                    "D18S51", "D2S1338", "CSF1PO", "Penta D", "TH01", "vWA", "D21S11", "D7S820", "D5S818",
                                    "TPOX", "D8S1179", "D12S391", "D19S433", "SE33", "D22S1045", "DYS391", "FGA", "DYS576",
                                    "DYS570"])],
        False, "WEN_ILS500", "marker list to be confirmed with the kit panel file"),
    "PowerPlex Y23": _k(
        "PowerPlex Y23", "Promega", "Y",
        [("all dyes (load panel)", ["DYS576", "DYS389I", "DYS448", "DYS389II", "DYS19", "DYS391", "DYS481", "DYS549",
                                    "DYS533", "DYS438", "DYS437", "DYS570", "DYS635", "DYS390", "DYS439", "DYS392", "DYS643",
                                    "DYS393", "DYS458", "DYS385", "DYS456", "YGATAH4"])], False, "ILS500"),
    "Investigator 24plex QS / GO!": _k(
        "Investigator 24plex QS / GO!", "QIAGEN", "autosomal + Y",
        [("all dyes (load panel)", ["AMEL", "TH01", "D3S1358", "vWA", "D21S11", "TPOX", "DYS391", "D1S1656", "D12S391",
                                    "SE33", "D10S1248", "D22S1045", "D19S433", "D8S1179", "D2S1338", "D2S441", "D18S51", "FGA",
                                    "D16S539", "CSF1PO", "D13S317", "D5S818", "D7S820", "QS1", "QS2"])],
        False, "BTO_550", "marker list per QIAGEN handbook; dye order from the panel file"),
    "Investigator Argus X-12 QS": _k(
        "Investigator Argus X-12 QS", "QIAGEN", "X",
        [("all dyes (load panel)", ["AMEL", "DXS10103", "DXS8378", "DXS7132", "DXS10134", "DXS10074", "DXS10101",
                                    "DXS10135", "DXS7423", "DXS10146", "DXS10079", "HPRTB", "DXS10148", "QS1", "QS2"])],
        False, "BTO_550", "X-STRs in four linkage groups"),
    "Custom (from panel file)": _k("Custom (from panel file)", "-", "any", [("all dyes (load panel)", [])], False, ""),
}


def user_kit_file() -> str:
    return os.path.join(os.path.expanduser("~"), ".genolr", "kits.json")


def load_kits() -> Dict[str, dict]:
    kits = dict(KITS)
    p = user_kit_file()
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as fh:
                for k, v in json.load(fh).items():
                    v["dyes"] = [tuple(d) for d in v["dyes"]]
                    kits[k] = v
        except Exception:
            pass
    return kits


def kit_markers(kit: dict) -> List[str]:
    return [m for _, ms in kit["dyes"] for m in ms]


def kit_dye_of(kit: dict) -> Dict[str, int]:
    out = {}
    for i, (_, ms) in enumerate(kit["dyes"], start=1):
        for m in ms:
            out[m] = i
    return out


def kit_from_bins(name: str, bins) -> dict:
    """Kit definition derived from a loaded bin/panel set."""
    by_dye: Dict[int, List[str]] = {}
    for m in bins.markers():
        by_dye.setdefault(bins.dyes.get(m, 1), []).append(m)
    nd = max(by_dye) if by_dye else 1
    dyes = []
    for d in range(1, nd + 1):
        ms = sorted(by_dye.get(d, []), key=lambda m: bins.ranges.get(m, (0, 0))[0])
        dyes.append((f"dye {d}", ms))
    return _k(name, "panel file", "any", dyes, True)


# ----------------------------------------------------------------------------- ladder definitions
# Ladder alleles per marker (manufacturer user guides), used to build allele bins from the allelic
# ladder of the same run.  File: kitdefs/BuiltIn_Kit_Definitions.csv (Kit, Marker, Dye, Repeat_bp,
# Manufacturer_range_bp, Ladder_alleles).  Quality-sensor markers are excluded from allele calling.
import csv as _csv
import os as _os

KITDEF_FILE = _os.path.join(_os.path.dirname(__file__), "kitdefs", "BuiltIn_Kit_Definitions.csv")
QC_MARKERS = {"IQCS", "IQCL", "QS1", "QS2"}
DYE_ORDER = ["blue", "green", "yellow", "red", "purple"]
# size windows (bp) of quality-sensor peaks, by dye colour
QC_WINDOWS = {"VeriFiler Plus": {"blue": [(65, 75), (446, 456)]},
              "Investigator 24plex QS / GO!": {"purple": [(70, 78), (431, 439)]}}


def load_kit_definitions(path: str = KITDEF_FILE) -> Dict[str, dict]:
    """{kit name: {"markers": [{name, dye, repeat, range, ladder, qc}], "dyes": [(colour, [markers])],
    "ladder": {marker: [alleles]}, "qc_windows": {colour: [(lo, hi)]}}}"""
    out: Dict[str, dict] = {}
    if not _os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig") as fh:
        for r in _csv.DictReader(fh):
            k = r["Kit"].strip()
            d = out.setdefault(k, {"name": k, "markers": [], "qc_windows": QC_WINDOWS.get(k, {})})
            rng = (r.get("Manufacturer_range_bp") or "").strip()
            d["markers"].append({"name": r["Marker"].strip(), "dye": r["Dye"].strip().lower(),
                                 "repeat": int(float(r["Repeat_bp"] or 4)),
                                 "range": tuple(float(x) for x in rng.split("-")) if "-" in rng else None,
                                 "ladder": r["Ladder_alleles"].split(),
                                 "qc": r["Marker"].strip().upper() in QC_MARKERS})
    for d in out.values():
        groups = []
        for col in DYE_ORDER:
            ms = [m["name"] for m in d["markers"] if m["dye"] == col and not m["qc"]]
            if ms:
                groups.append((col, ms))
        d["dyes"] = groups
        d["ladder"] = {m["name"]: m["ladder"] for m in d["markers"] if not m["qc"]}
        for m in d["markers"]:
            _REPEAT.setdefault(canonical_marker(m["name"]), m["repeat"])
    return out


KIT_DEFS = load_kit_definitions()


# Kit names as they appear in assay, dye-set, protocol or panel names of a run (checked first, most specific first).
_KIT_WORDS = [
    (("FUSION6C", "FUSION_6C", "FUSION 6C", "F6C", "PPF6C", "PP6C"), "PowerPlex Fusion 6C"),
    (("VERSAPLEX", "27PY"), "VersaPlex 27PY"),
    (("PPY23", "POWERPLEXY23", "POWERPLEX Y23", "PP_Y23"), "PowerPlex Y23"),
    (("FUSION",), "PowerPlex Fusion"),
    (("POWERPLEX21", "POWERPLEX 21", "PP21"), "PowerPlex 21"),
    (("VERIFILER",), "VeriFiler Plus"),
    (("GLOBALFILER", "GFE", "GLOBAL FILER"), "GlobalFiler / GlobalFiler Express"),
    (("YFILER", "YFP"), "Yfiler Plus"),
    (("IDENTIFILER",), "Identifiler Plus"),
    (("NGM",), "NGM SElect"),
    (("24PLEX", "24 PLEX"), "Investigator 24plex QS / GO!"),
    (("ARGUS", "X-12", "X12"), "Investigator Argus X-12 QS"),
]


def detect_kit(dye_names=(), *texts) -> Optional[str]:
    """Guess the kit of a run: first from the assay / dye-set / protocol / panel names stored in the file
    (e.g. 'PromegaJ6_Fusion6C_2022'), then from the dye names. Promega J6 runs often carry placeholder
    dye names (6-FAM, VIC, NED, PET, SID, LIZ) that would otherwise look like an Applied Biosystems kit."""
    t = " ".join(str(x) for x in texts if x).upper()
    for words, kit in _KIT_WORDS:
        if any(w in t for w in words):
            return kit
    if "WEN" in t or "ILS500" in t or "ILS 500" in t or "PROMEGA" in t:   # Promega chemistry, 6 dyes ('J6' alone is also
                                                                            # the Applied Biosystems 6-dye set: not used)
        return "PowerPlex Fusion 6C"
    if "BTO" in t or "QIAGEN" in t:
        return "Investigator 24plex QS / GO!"
    return detect_kit_from_dyes(dye_names)


def detect_kit_from_dyes(dye_names) -> Optional[str]:
    """Guess the kit from the dye names of a run (as in the STR Profile Converter)."""
    s = " ".join(str(x) for x in dye_names).upper()
    if "BTG" in s or "BTY" in s or "BTR" in s or "BTP" in s or "BTO" in s:
        return "Investigator 24plex QS / GO!"
    if any(x in s for x in ("TOM", "CXR", "WEN", "6C")):
        return "PowerPlex Fusion 6C"
    if "TAZ" in s:
        return "GlobalFiler / GlobalFiler Express"
    if "PET" in s:
        return "VeriFiler Plus"
    return None


# The four kits with built-in ladder definitions get their verified dye order from that file, so that
# bins can be calibrated from a ladder or a known genotype without a GeneMapper panel file.
for _k, _d in KIT_DEFS.items():
    if _k in KITS and _d.get("dyes"):
        KITS[_k]["dyes"] = [(col, list(ms)) for col, ms in _d["dyes"]]
        KITS[_k]["verified"] = True
