"""
Capillary-electrophoresis files (.fsa / .hid, Applied Biosystems ABIF format).

Supported
---------
* Instruments: ABI 310 / 3100 / 3130 / 3500 / 3730, SeqStudio, RapidHIT ID
  (and any ABIF writer using the standard data types).
* Raw multi-channel data with the stored multicomponent (spectral) matrix
  (ABI 310 ``MTRX`` tag), or already colour-separated data.
* Sizing: the sizing table stored by GeneScan in the file (``SdPk``) when
  present, otherwise automatic detection of the internal lane standard
  channel and of the standard itself (GS600 LIZ v2, GS500 LIZ/ROX, GS350,
  GS400HD, ILS600, ILS500, ...) by robust matching, then monotone cubic
  interpolation scan -> bp.
* Peak table (dye, size, height, area) with editable marker / allele labels.
* Allele calling: (a) the laboratory's GeneMapper ID-X / GeneMarker bin export
  or a bins CSV, or (b) bins calibrated from an allelic-ladder run or a sample
  of known genotype (positive control) using the kit library.
* .hid files written by the 3500 / 3500xL Data Collection Software v4 (HID):
  the main ABIF directory uses undocumented entry types, but plain copies of
  the directory entries are stored elsewhere in the file. They are recovered
  (same approach as the browser STR Profile Converter and NFI DNANet), so the
  dye channels and the instrument's size map (SMap2) can be read. Files in
  which no readable copy exists are reported as protected and only their
  metadata are read.
"""
from __future__ import annotations

import collections
import csv
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data import Profile, LocusObservation, canonical_marker, format_allele, allele_numeric, OTHER_MARKERS

SIZE_STANDARDS = {
    "GS600_LIZ_v2": [20, 40, 60, 80, 100, 114, 120, 140, 160, 180, 200, 214, 220, 240, 250, 260, 280, 300, 314, 320,
                     340, 360, 380, 400, 414, 420, 440, 460, 480, 500, 514, 520, 540, 560, 580, 600],
    "GS600_LIZ_(60-460)": [60, 80, 100, 114, 120, 140, 160, 180, 200, 214, 220, 240, 250, 260, 280, 300, 314,
                           320, 340, 360, 380, 400, 414, 420, 440, 460],
    "GS500_LIZ": [35, 50, 75, 100, 139, 150, 160, 200, 250, 300, 340, 350, 400, 450, 490, 500],
    "GS500_ROX": [35, 50, 75, 100, 139, 150, 160, 200, 250, 300, 340, 350, 400, 450, 490, 500],
    "GS500(-250)_ROX": [35, 50, 75, 100, 139, 150, 160, 200, 300, 340, 350, 400, 450, 490, 500],
    "GS350_ROX": [35, 50, 75, 100, 139, 150, 160, 200, 250, 300, 340, 350],
    "GS400HD_ROX": [50, 60, 90, 100, 120, 150, 160, 180, 190, 200, 220, 240, 260, 280, 290, 300, 320, 340, 360, 380, 400],
    "ILS600": [60, 80, 100, 120, 140, 160, 180, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 550, 600],
    "ILS500": [60, 65, 80, 100, 120, 140, 160, 180, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500],
    "WEN_ILS500": [60, 65, 80, 100, 120, 140, 160, 180, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500],
    "BTO550": [60, 80, 90, 100, 120, 140, 160, 180, 200, 220, 240, 250, 260, 280, 300, 320, 340, 360, 380, 400, 425,
               450, 475, 500, 525, 550],
}

DYE_COLOURS_BY_NAME = {
    "FAM": "#1f5fd6", "6-FAM": "#1f5fd6", "FL": "#1f5fd6", "FLUORESCEIN": "#1f5fd6", "6FAM": "#1f5fd6",
    "VIC": "#1a9e3a", "JOE": "#1a9e3a", "HEX": "#1a9e3a", "BTG": "#1a9e3a",
    "NED": "#3a3a3a", "TAMRA": "#3a3a3a", "TMR": "#3a3a3a", "TMR-ET": "#3a3a3a", "BTY": "#3a3a3a", "YELLOW": "#3a3a3a",
    "PET": "#d62828", "ROX": "#d62828", "CXR": "#d62828", "CXR-ET": "#d62828", "TAZ": "#d62828", "BTR": "#d62828", "BTR2": "#d62828",
    "SID": "#8e44ad", "TOM": "#8e44ad", "TOM-6C": "#8e44ad", "BTP": "#8e44ad",
    "LIZ": "#f08c00", "CC5": "#f08c00", "WEN": "#f08c00", "BTO": "#f08c00",
}
DEFAULT_DYE_COLOURS = ["#1f5fd6", "#1a9e3a", "#3a3a3a", "#d62828", "#8e44ad", "#f08c00", "#7a7a7a", "#0f766e"]
COLOUR_TO_DYE = {"B": 1, "BLUE": 1, "G": 2, "GREEN": 2, "Y": 3, "YELLOW": 3, "BLACK": 3, "R": 4, "RED": 4,
                 "P": 5, "PURPLE": 5, "O": 6, "ORANGE": 6}
_STANDARD_TYPES = {1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 18, 19, 1024}


# ----------------------------------------------------------------------------- ABIF
@dataclass
class ABIFEntry:
    name: str
    number: int
    etype: int
    esize: int
    count: int
    raw: bytes

    @property
    def key(self) -> str:
        return f"{self.name}{self.number}"


def _entropy(b: bytes) -> float:
    if not b:
        return 0.0
    c = collections.Counter(b)
    n = len(b)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def _valid_type(t: int) -> bool:
    return 1 <= t <= 19 or t == 1024


_ESIZE = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 7: 4, 8: 8, 10: 4, 11: 4, 13: 1, 18: 1, 19: 1}


def read_abif(path: str) -> Dict[str, ABIFEntry]:
    """Read the ABIF directory. Entries whose type is not a documented ABIF type (HID files of the
    3500 Data Collection Software v4) are replaced by a plain copy of the same entry found elsewhere
    in the file, when one exists; recovered keys are listed in the pseudo-entry ``__recovered__``."""
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:4] != b"ABIF":
        raise ValueError(f"{path} is not an ABIF (.fsa/.hid) file")
    _, _, _, _, nel, _, doff = struct.unpack(">4sIHHIII", b[6:30])
    out = {}
    for i in range(nel):
        e = b[doff + i * 28: doff + (i + 1) * 28]
        if len(e) < 24:
            break
        tn, tnum, et, es, ne, ds, do = struct.unpack(">4sIHHIII", e[:24])
        raw = e[20:20 + ds] if ds <= 4 else b[do:do + ds]
        ent = ABIFEntry(tn.decode("latin1"), tnum, et, es, ne, raw)
        out[ent.key] = ent
    bad_names = {e.name for e in out.values() if not _valid_type(e.etype)}
    recovered = []
    L = len(b)
    for nm in sorted(bad_names):
        key_b = nm.encode("latin1")
        p = b.find(key_b, 1)
        while p != -1:
            if p + 28 <= L:
                tnum, et, es, ne, ds, do = struct.unpack(">IHhiii", b[p + 4:p + 24])
                ok = (_valid_type(et) and ds >= 0 and ne >= 0 and 0 <= tnum <= 10000
                      and (et not in _ESIZE or (es == _ESIZE[et] and ds == ne * es)))
                if ok:
                    start = p + 20 if ds <= 4 else do
                    if 0 <= start and start + ds <= L:
                        key = f"{nm}{tnum}"
                        cur = out.get(key)
                        if cur is None or not _valid_type(cur.etype):
                            out[key] = ABIFEntry(nm, tnum, et, es, ne, b[start:start + ds])
                            recovered.append(key)
            p = b.find(key_b, p + 1)
    if recovered:
        out["__recovered__"] = ABIFEntry("__recovered__", 0, 0, 0, len(recovered), ",".join(recovered).encode())
    return out


def decode(ent: ABIFEntry):
    t, r, n = ent.etype, ent.raw, ent.count
    try:
        if t == 4:
            return np.frombuffer(r, dtype=">i2", count=n).astype(np.int32)
        if t == 3:
            return np.frombuffer(r, dtype=">u2", count=n).astype(np.int32)
        if t == 5:
            return np.frombuffer(r, dtype=">i4", count=n)
        if t == 7:
            return np.frombuffer(r, dtype=">f4", count=n)
        if t == 8:
            return np.frombuffer(r, dtype=">f8", count=n)
        if t == 18:
            return r[1:1 + r[0]].decode("latin1", "replace") if r else ""
        if t == 19:
            return r.split(b"\x00")[0].decode("latin1", "replace")
        if t == 2:
            return r.decode("latin1", "replace")
        if t == 1:
            return np.frombuffer(r, dtype=">u1", count=n)
        if t == 13:
            return bool(r[0]) if r else False
        if t == 10:
            y, m, d = struct.unpack(">hBB", r[:4]); return f"{y:04d}-{m:02d}-{d:02d}"
        if t == 11:
            h, mi, s, _ = struct.unpack(">BBBB", r[:4]); return f"{h:02d}:{mi:02d}:{s:02d}"
    except Exception:
        return None
    return None


META_TAGS = [("SpNm1", "Sample name"), ("TUBE1", "Well"), ("CTNM1", "Plate / container"), ("RunN1", "Run name"),
             ("MCHN1", "Instrument"), ("MODL1", "Model"), ("MODF1", "Run module"), ("StdF1", "Size standard"),
             ("SMPL1", "Sample type"), ("LANE1", "Capillary"), ("RUND1", "Run date"), ("RUNT1", "Run time"),
             ("RUND3", "Collection date"), ("RUNT3", "Collection time"), ("SVER1", "Collection software"),
             ("SVER4", "File format"), ("APrN1", "Analysis protocol"), ("GTyp1", "Polymer"), ("InjN1", "Injection"),
             ("InVt1", "Injection voltage (V)"), ("InSc1", "Injection time (s)"), ("Dye#1", "Number of dyes"),
             ("SCAN1", "Scans"), ("MTXF4", "Matrix file"), ("User1", "User"), ("STYP1", "Sample type (run)"),
             ("AsyN1", "Assay"), ("DySN1", "Dye set"), ("RPrN1", "Results group / protocol")]


# ----------------------------------------------------------------------------- data classes
@dataclass
class Sizing:
    standard: str
    scans: List[float]
    sizes: List[float]
    source: str = "auto"                 # 'file' (GeneScan table) or 'auto'
    max_residual_bp: float = 0.0
    matched: int = 0
    expected: int = 0

    def size_of(self, scan) -> np.ndarray:
        from scipy.interpolate import PchipInterpolator
        f = PchipInterpolator(np.array(self.scans, float), np.array(self.sizes, float), extrapolate=True)
        return f(np.asarray(scan, dtype=float))


@dataclass
class Peak:
    dye: int
    scan: int
    size: float
    height: float
    area: float
    marker: str = ""
    allele: str = ""
    status: str = ""             # called / off-ladder / edited / removed / stutter?

    def as_dict(self):
        return {"dye": self.dye, "scan": self.scan, "size": None if self.size != self.size else round(self.size, 2), "height": round(self.height),
                "area": round(self.area), "marker": self.marker, "allele": self.allele, "status": self.status}


@dataclass
class CEFile:
    path: str
    metadata: Dict[str, str]
    protected: bool
    protected_reason: str = ""
    traces: Dict[int, np.ndarray] = field(default_factory=dict)
    dye_names: Dict[int, str] = field(default_factory=dict)
    size_dye: Optional[int] = None
    sizing: Optional[Sizing] = None
    peaks: List[Peak] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    _file_sizing: Optional[Tuple[List[float], List[float]]] = None
    _file_sizemap: Optional[np.ndarray] = None          # per-scan size map written by the instrument (SMap2)
    recovered: bool = False                              # HID directory entries recovered from plain copies

    @property
    def sample_name(self) -> str:
        return self.metadata.get("Sample name") or self.metadata.get("File", "")

    def colour(self, dye: int) -> str:
        n = (self.dye_names.get(dye) or "").upper().replace(" ", "")
        if dye == self.size_dye:
            return "#f08c00"
        return DYE_COLOURS_BY_NAME.get(n, DEFAULT_DYE_COLOURS[(dye - 1) % len(DEFAULT_DYE_COLOURS)])

    def x_bp(self) -> Optional[np.ndarray]:
        if self.sizing is None or not self.traces:
            return None
        n = len(next(iter(self.traces.values())))
        return self.sizing.size_of(np.arange(n))


# ----------------------------------------------------------------------------- loading
def guess_size_channel(ce: "CEFile") -> Optional[int]:
    """Lane-standard channel = the channel with many peaks of uniform height (internal lane standards
    are designed with near-equal peak heights), independent of the dye label."""
    best, bd = None, None
    for d, y in ce.traces.items():
        if len(y) < 100:
            continue
        thr = max(20.0, 0.05 * float(np.percentile(y, 99.9)))
        pk = detect_peaks(y, thr, 8)
        if len(pk) < 8:
            continue
        h = np.array([v for _, v in pk])
        top = h[h > 0.3 * np.median(np.sort(h)[-min(len(h), 20):])]
        if len(top) < 8:
            continue
        cv = float(np.std(top) / np.mean(top))
        score = len(top) * (1.0 - min(cv, 1.0))
        if best is None or score > best:
            best, bd = score, d
    return bd


def detect_size_standard(text: str) -> Optional[str]:
    """Size-standard key from the file's size-standard name and dye names (e.g. 'GS600_LIZ_(60-460)')."""
    t = (text or "").upper()
    if "BTO" in t:
        return "BTO550"
    if "WEN" in t or "ILS500" in t.replace(" ", "") or "ILS 500" in t:
        return "WEN_ILS500"
    if "ILS600" in t.replace(" ", ""):
        return "ILS600"
    if "600" in t and "460" in t:
        return "GS600_LIZ_(60-460)"
    if "600" in t:
        return "GS600_LIZ_v2"
    if "500" in t and "250" in t:
        return "GS500(-250)_ROX"
    if "500" in t and "LIZ" in t:
        return "GS500_LIZ"
    if "500" in t and "ROX" in t:
        return "GS500_ROX"
    if "400HD" in t.replace(" ", ""):
        return "GS400HD_ROX"
    if "350" in t:
        return "GS350_ROX"
    return None


def _size_dye_from_map(ce: "CEFile") -> Optional[int]:
    """With an instrument size map, the lane-standard channel is the one whose peaks fall on the
    fragment sizes of the standard (content-based, independent of the dye labels). A channel is scored by
    the standard fragments it hits minus its peaks that fall between them, so that a ladder channel with
    many peaks, or an overloaded sample whose pull-up hides small standard peaks, cannot win by chance."""
    key = detect_size_standard(ce.metadata.get("Size standard", "")) or "GS600_LIZ_(60-460)"
    std = np.array(SIZE_STANDARDS[key], float)
    sm = ce._file_sizemap
    scores = []
    for d, y in ce.traces.items():
        # threshold from the size range of the standard only: a primer / dye peak before the first fragment (often > 15,000 RFU
        # in Promega WEN runs) would otherwise hide a weak lane standard
        n = min(len(y), len(sm))
        ys = np.asarray(y[:n])[(sm[:n] >= std[0] - 5) & (sm[:n] <= std[-1] + 5)]
        thr = max(20.0, 0.05 * float(np.percentile(ys if ys.size > 100 else y, 99.9)))
        pk = [s for s, _ in detect_peaks(y, thr, 8) if s < len(sm) and sm[s] > 0]
        if not pk:
            continue
        sizes = sm[pk]
        hits = sum(1 for v in std if np.min(np.abs(sizes - v)) < 0.6)
        inr = [x for x in sizes if std[0] - 5 <= x <= std[-1] + 5]
        miss = sum(1 for x in inr if np.min(np.abs(std - x)) >= 0.6)
        scores.append((hits - miss, hits, d))
    if not scores:
        return None
    scores.sort(reverse=True)
    sc, hits, d = scores[0]
    second = scores[1][1] if len(scores) > 1 else 0
    if hits >= 0.7 * len(std) or (hits >= 0.35 * len(std) and sc > 0 and hits >= 2 * second):
        return d
    return None


def baseline_correct(y: np.ndarray, window: int = 251) -> np.ndarray:
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    base = uniform_filter1d(minimum_filter1d(y, size=window), size=window)
    return y - base


def load_ce(path: str) -> CEFile:
    tags = read_abif(path)
    meta = {"File": path.replace("\\", "/").split("/")[-1]}
    for key, label in META_TAGS:
        if key in tags:
            v = decode(tags[key])
            if v is not None and v != "":
                if isinstance(v, np.ndarray):
                    v = ", ".join(str(x) for x in v[:4])
                meta[label] = str(v).strip()
    rec = tags.pop("__recovered__", None)
    data_keys = [k for k in tags if k.startswith("DATA")]
    nonstd = sorted(k for k in data_keys if tags[k].etype not in _STANDARD_TYPES)
    hi_entropy = [k for k in data_keys if tags[k].etype == 4 and tags[k].count > 1000 and _entropy(tags[k].raw) > 7.9]
    ce = CEFile(path, meta, protected=bool(nonstd or hi_entropy))
    if rec is not None and any(k.startswith("DATA") for k in rec.raw.decode().split(",")) and not ce.protected:
        ce.recovered = True
        ce.notes.append("HID file: the dye channels were read from plain copies of the ABIF directory inside the file "
                        "(the main directory uses undocumented entry types).")
    if ce.protected:
        ce.protected_reason = (
            "The trace data in this file are stored in a protected (encrypted) format written by the 3500 Series "
            "Data Collection Software v4 for HID. Only the sample information can be read; the signal can be "
            "opened only in GeneMapper ID-X. Export the genotype table there (Sample Name, Marker, Allele 1..n, "
            "Height 1..n) and import it with 'Import profiles'.")
        return ce

    ndye = int(decode(tags["Dye#1"])[0]) if "Dye#1" in tags else 4
    raw_ids = [1, 2, 3, 4, 105, 106, 107, 108][:ndye]
    ana_ids = [9, 10, 11, 12, 205, 206, 207, 208][:ndye]
    n_raw = tags["DATA1"].count if "DATA1" in tags else None
    analysed = all(f"DATA{i}" in tags and tags[f"DATA{i}"].etype == 4 and
                   (n_raw is None or tags[f"DATA{i}"].count == n_raw) for i in ana_ids)
    src = ana_ids if analysed else raw_ids
    mats = [decode(tags[f"DATA{i}"]).astype(float) for i in src if f"DATA{i}" in tags]
    if len(mats) < ndye:
        raise ValueError(f"{meta['File']}: expected {ndye} dye channels, found {len(mats)}")
    Y = np.array(mats)
    if not analysed:
        Y = np.array([baseline_correct(y) for y in Y])
        mtx = next((k for k in tags if k.startswith("MTRX")), None)
        if mtx is not None and tags[mtx].count == ndye * ndye:
            M = decode(tags[mtx]).reshape(ndye, ndye) / 1000.0
            Y = M @ Y
            ce.notes.append(f"Raw channels colour-separated with the stored matrix ({meta.get('Matrix file', mtx)}).")
        else:
            ce.notes.append("Channel data used as stored in the file (no colour-correction matrix in the file).")
    for d in range(1, ndye + 1):
        ce.traces[d] = Y[d - 1]
        nm = tags.get(f"DyeN{d}")
        ce.dye_names[d] = (str(decode(nm) or "").strip() or f"dye {d}") if nm is not None else f"dye {d}"
    # per-scan size map written by the instrument (3500 / HID files)
    n_scans = len(next(iter(ce.traces.values())))
    if "SMap2" in tags and tags["SMap2"].etype == 8 and tags["SMap2"].count == n_scans:
        sm = decode(tags["SMap2"])
        if sm is not None and np.sum(sm > 0) > 100:
            ce._file_sizemap = np.array(sm, float)
    ce.size_dye = _size_dye_from_map(ce) if ce._file_sizemap is not None else None
    if ce.size_dye is None:
        ce.size_dye = guess_size_channel(ce)
        # an allelic ladder also has many peaks of uniform height: when a channel is labelled as a
        # lane-standard dye, keep it unless the content-based channel matches a size standard better
        named = [d for d, n in ce.dye_names.items() if any(x in (n or "").upper() for x in ("LIZ", "WEN", "BTO", "CC5", "ROX"))]
        if named and ce.size_dye not in named:
            key = detect_size_standard(ce.metadata.get("Size standard", ""))
            stds = {key: SIZE_STANDARDS[key]} if key else SIZE_STANDARDS
            b_named = _best_standard_on_channel(ce, named[-1], stds)
            if b_named is not None and b_named[5] == b_named[6] and b_named[7] < 0.5 and b_named[8] == 0:
                ce.size_dye = named[-1]            # labelled channel is a clean, complete standard: accept at once
            else:
                b_guess = _best_standard_on_channel(ce, ce.size_dye, stds)
                if b_named is not None and (b_guess is None or b_named[0] >= b_guess[0] - 0.5):
                    ce.size_dye = named[-1]
    std_names = ("LIZ", "ROX", "CC5", "WEN", "BTO", "CXR")
    nm = (ce.dye_names.get(ce.size_dye) or "").upper()
    if ce.size_dye is not None and not any(x in nm for x in std_names):
        other = [d for d, n in ce.dye_names.items() if any(x in (n or "").upper() for x in std_names)]
        if other:
            ce.notes.append(f"The lane-standard peaks are in the channel labelled '{ce.dye_names[ce.size_dye]}', and the channel "
                            f"labelled '{ce.dye_names[other[0]]}' contains sample peaks: the dye labels in this file appear swapped "
                            "(seen in RapidHIT files). Channels are shown by content.")
            ce.dye_names[ce.size_dye], ce.dye_names[other[0]] = ce.dye_names[other[0]], ce.dye_names[ce.size_dye]
    # GeneScan sizing table stored in the file
    if "SdPk1" in tags and "Sd#P1" in tags:
        try:
            n = int(decode(tags["Sd#P1"])[0])
            arr = np.frombuffer(tags["SdPk1"].raw[:n * 8], ">i2").reshape(n, 4)
            sizes, scans = arr[:, 0].astype(float), arr[:, 2].astype(float)
            if n >= 5 and np.all(np.diff(sizes) > 0) and np.all(np.diff(scans) > 0):
                ce._file_sizing = (list(scans), list(sizes))
        except Exception:
            pass
    return ce


# ----------------------------------------------------------------------------- peaks
def detect_peaks(y: np.ndarray, min_height: float, min_distance: int = 5):
    from scipy.signal import find_peaks
    idx, _ = find_peaks(y, height=min_height, distance=min_distance, prominence=min_height * 0.5)
    return [(int(i), float(y[i])) for i in idx]


def _area(y, i):
    h = y[i]
    l = i
    while l > 0 and y[l - 1] < y[l] and y[l] > 0.05 * h:
        l -= 1
    r = i
    while r < len(y) - 1 and y[r + 1] < y[r] and y[r] > 0.05 * h:
        r += 1
    return float(np.clip(y[l:r + 1], 0, None).sum())


# ----------------------------------------------------------------------------- sizing
def _match_standard(cands: List[Tuple[int, float]], sizes: List[float], rng=None,
                    max_skip: int = 2, lam: float = 2.5, skip_pen: float = 1.5) -> Optional[Tuple[list, list, float, int]]:
    """
    Dynamic-programming alignment of standard fragment sizes to candidate peak
    scans.  Each step matches standard peak k to candidate j coming from
    (k', i) with k' < k (at most ``max_skip`` standard peaks skipped) and i < j.
    Score: +1 per matched peak, minus lam * |log(slope ratio)| where slope is
    scans per bp of consecutive segments (mobility changes smoothly), minus a
    penalty for skipped standard peaks.  Returns (sizes, scans, mean residual, n).
    """
    # align from the large-fragment end backwards: mobility is smooth there,
    # while the primer region at the start is crowded with artefact peaks
    sc = -np.array([c[0] for c in cands], float)[::-1]
    S = -np.array(sizes, float)[::-1]
    K, N = len(S), len(sc)
    if N < 5 or K < 5:
        return None
    NEG = -1e18
    score = np.full((K, N), NEG)
    slope = np.zeros((K, N))
    back: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for k in range(min(K, max_skip + 2)):
        for j in range(N):
            score[k, j] = 1.0 - skip_pen * k
    for k in range(1, K):
        for j in range(N):
            best, arg, bsl = score[k, j], None, 0.0
            for kp in range(max(0, k - 1 - max_skip), k):
                for i in range(j):
                    if score[kp, i] <= NEG / 2:
                        continue
                    sl = (sc[j] - sc[i]) / (S[k] - S[kp])
                    if not (1.0 < sl < 60.0):
                        continue
                    pen = lam * abs(math.log(sl / slope[kp, i])) if slope[kp, i] > 0 else 0.0
                    v = score[kp, i] + 1.0 - pen - skip_pen * (k - kp - 1)
                    if v > best:
                        best, arg, bsl = v, (kp, i), sl
            if arg is not None:
                score[k, j], slope[k, j] = best, bsl
                back[(k, j)] = arg
    # best end state among the last few standard peaks
    cand_end = [(score[k, j] - skip_pen * (K - 1 - k), k, j) for k in range(max(0, K - 1 - max_skip), K) for j in range(N)]
    v, k, j = max(cand_end)
    path = [(k, j)]
    while (k, j) in back:
        k, j = back[(k, j)]
        path.append((k, j))
    if len(path) < 5:
        return None
    msz = [-S[k] for k, _ in path]          # back to ascending sizes
    msc = [-sc[j] for _, j in path]
    # leave-one-out local quadratic residual (in scans)
    res = []
    for i in range(len(msz)):
        nb = [q for q in range(max(0, i - 2), min(len(msz), i + 3)) if q != i]
        if len(nb) >= 3:
            cf = np.polyfit([msz[q] for q in nb], [msc[q] for q in nb], 2)
            res.append(abs(np.polyval(cf, msz[i]) - msc[i]))
    return msz, msc, float(np.median(res)) if res else 0.0, len(path)


def _extend(pairs, S, sc):
    """Grow a matched set outward / into gaps using local quadratic prediction from neighbours."""
    m = dict(pairs)                                   # standard index -> candidate index
    changed = True
    while changed:
        changed = False
        for k in range(len(S)):
            if k in m:
                continue
            nb = sorted(m, key=lambda q: abs(q - k))[:4]
            if len(nb) < 3:
                continue
            xs = S[nb]; ys = sc[[m[q] for q in nb]]
            coef = np.polyfit(xs, ys, 2 if len(nb) >= 4 else 1)
            pred = np.polyval(coef, S[k])
            loc = abs(np.polyval(np.polyder(coef), S[k]))
            gap = min(abs(S[k] - S[q]) for q in nb)
            tol = max(3.0, 0.2 * loc * min(10.0, gap))
            lo = max((m[q] for q in m if q < k), default=-1)
            hi = min((m[q] for q in m if q > k), default=len(sc))
            options = [j for j in range(lo + 1, hi) if abs(sc[j] - pred) <= tol and j not in m.values()]
            if options:
                m[k] = min(options, key=lambda j: abs(sc[j] - pred))
                changed = True
    return sorted(m.items())


def _assign(pred, sc, tol):
    pairs = []
    used = set()
    for k, p in enumerate(pred):
        j = int(np.argmin(np.abs(sc - p)))
        if abs(sc[j] - p) <= tol and j not in used:
            pairs.append((k, j))
            used.add(j)
    # enforce monotonic order
    out = []
    last = -1
    for k, j in pairs:
        if j > last:
            out.append((k, j)); last = j
    return out


def sizemap_inconsistent(ce: CEFile) -> Optional[str]:
    """Check the instrument size map against the lane standard: between consecutive standard fragments the
    number of scans per bp changes smoothly. A jump (e.g. an artefact peak taken as the 60 bp fragment, which
    compresses all sizes below ~130 bp) shows as an interval whose rate differs > 35 % from its neighbours.
    Returns a description of the problem, or None when the map is consistent (or cannot be checked)."""
    sm = ce._file_sizemap
    if sm is None or ce.size_dye not in ce.traces:
        return None
    key = detect_size_standard(ce.metadata.get("Size standard", ""))
    if not key:
        return None
    std = np.array(SIZE_STANDARDS[key], float)
    y = np.asarray(ce.traces[ce.size_dye], float)
    n = min(len(y), len(sm))
    rng_mask = (sm[:n] >= std[0] - 5) & (sm[:n] <= std[-1] + 5)
    if rng_mask.sum() < 100:
        return None
    thr = max(20.0, 0.1 * float(np.percentile(y[:n][rng_mask], 99.9)))
    pts = []
    for sc, _ in detect_peaks(y, thr, 8):
        if sc < n and sm[sc] > 0:
            d = np.abs(std - sm[sc])
            i = int(np.argmin(d))
            if d[i] < 0.6:
                pts.append((float(std[i]), sc))
    pts = sorted(dict(pts).items())
    if len(pts) < 6:
        return None
    rate = [((s2 - s1) / (b2 - b1), b1, b2) for (b1, s1), (b2, s2) in zip(pts, pts[1:]) if b2 > b1]
    for i, (r, b1, b2) in enumerate(rate):
        nb = [rate[j][0] for j in (i - 1, i + 1) if 0 <= j < len(rate)]
        if nb and all(abs(r / x - 1) > 0.35 for x in nb):
            return (f"the instrument size map is inconsistent between {b1:g} and {b2:g} bp ({r:.1f} scans/bp against "
                    f"{', '.join(f'{x:.1f}' for x in nb)} on either side) - a lane-standard peak was probably mis-assigned")
    return None


def size_anchored(ce: CEFile, standard: str) -> Optional[Sizing]:
    """Re-size a run whose size map has a mis-assigned standard fragment: keep the long, consistent upper part
    of the instrument's assignment and walk down (and up) the standard, predicting each next fragment's scan
    from the local scans-per-bp and taking the detected peak nearest the prediction. Primer / dye artefacts
    before the first fragment are thereby not taken as the 60 / 65 bp peaks."""
    sm = ce._file_sizemap
    std = list(map(float, SIZE_STANDARDS[standard]))
    y = np.asarray(ce.traces[ce.size_dye], float)
    n = min(len(y), len(sm))
    msk = (sm[:n] >= std[0] - 5) & (sm[:n] <= std[-1] + 5)
    if msk.sum() < 100:
        return None
    thr = max(15.0, 0.08 * float(np.percentile(y[:n][msk], 99.5)))
    peaks = np.array([sc for sc, _ in detect_peaks(y, thr, 8)], float)
    if len(peaks) < 8:
        return None
    # anchor: the size-map assignment of fragments >= 120 bp, where rates are consistent
    anc = {}
    for b in std:
        if b < 120:
            continue
        cand = [sc for sc in peaks if sc < n and sm[int(sc)] > 0 and abs(sm[int(sc)] - b) < 0.6]
        if cand:
            anc[b] = cand[0]
    if len(anc) < 5:
        return None
    pts = dict(anc)

    def walk(order):
        for b in order:
            known = sorted(pts.items())
            near = sorted(known, key=lambda t: abs(t[0] - b))[:3]
            xs, ys = np.array([t[0] for t in near]), np.array([t[1] for t in near])
            pred = float(np.polyval(np.polyfit(xs, ys, 1), b))
            rate = abs((ys.max() - ys.min()) / (xs.max() - xs.min())) if np.ptp(xs) else 10.0
            tol = max(6.0, 1.5 * rate)
            c = peaks[np.abs(peaks - pred) <= tol]
            if len(c):
                pts[b] = float(c[np.argmin(np.abs(c - pred))])

    walk([b for b in sorted(std, reverse=True) if b < min(anc)])
    walk([b for b in sorted(std) if b > max(anc) and b not in pts])
    items = sorted(pts.items())
    sizes = [b for b, _ in items]
    scans = [sc for _, sc in items]
    if len(items) < 0.7 * len(std) or np.any(np.diff(scans) <= 0):
        return None
    sz = Sizing(standard, scans, sizes, "auto", 0.0, len(items), len(std))
    sz.max_residual_bp = _loo(sz)
    return sz


def size_sample(ce: CEFile, standard: Optional[str] = None, custom_sizes: Optional[List[float]] = None,
                min_height: Optional[float] = None, use_file_sizing: bool = True, seed: int = 1) -> Sizing:
    """Find the lane-standard channel and size the run."""
    if ce.protected:
        raise ValueError(ce.protected_reason)
    rng = np.random.default_rng(seed)
    if use_file_sizing and ce._file_sizing and not custom_sizes and not standard:
        scans, sizes = ce._file_sizing
        ce.size_dye = _guess_size_dye_by_content(ce, scans)
        sz = Sizing("stored in file (GeneScan)", scans, sizes, "file", 0.0, len(sizes), len(sizes))
        sz.max_residual_bp = _loo(sz)
        ce.sizing = sz
        return sz
    bad_map = sizemap_inconsistent(ce) if ce._file_sizemap is not None and not custom_sizes else None
    if bad_map:
        note = f"Sizing: {bad_map}; the run was re-sized from the lane-standard peaks by GenoLR."
        if note not in ce.notes:
            ce.notes.append(note)
    if use_file_sizing and ce._file_sizemap is not None and not custom_sizes and not standard and not bad_map:
        sz = sizing_from_sizemap(ce)
        if sz is not None:
            ce.sizing = sz
            return sz
    file_std = detect_size_standard(ce.metadata.get("Size standard", ""))
    if bad_map and not standard and file_std:
        standard = file_std
        sz = size_anchored(ce, file_std)
        if sz is not None and sz.max_residual_bp < 1.0:
            ce.sizing = sz
            return sz
    if ce._file_sizemap is not None and not custom_sizes and standard and standard == file_std and not bad_map:
        sz = sizing_from_sizemap(ce)          # the instrument already sized the run with this standard
        if sz is not None:
            ce.sizing = sz
            return sz
    try:
        sz = _size_auto(ce, standard, custom_sizes, min_height, rng)
        if ce._file_sizemap is not None and not custom_sizes:
            # cross-check with the instrument's own sizing: a misaligned standard is replaced by the size map
            sm = ce._file_sizemap
            dev = [abs(float(sm[int(round(sc))]) - sz_) for sc, sz_ in zip(sz.scans, sz.sizes)
                   if 0 <= int(round(sc)) < len(sm) and sm[int(round(sc))] > 0]
            if dev and max(dev) > 1.0 and not bad_map:
                mp = sizing_from_sizemap(ce)
                if mp is not None:
                    note = (f"Automatic lane-standard matching differed from the instrument sizing by up to {max(dev):.1f} bp; "
                            "the instrument's size map was used.")
                    if note not in ce.notes:
                        ce.notes.append(note)
                    ce.sizing = mp
                    return mp
        return sz
    except ValueError as e:
        if ce._file_sizemap is not None and not custom_sizes:
            if bad_map:
                ce.notes.append("GenoLR could not re-size the run either; the instrument's size map was kept - check the "
                                "lane standard in the electropherogram.")
            sz = sizing_from_sizemap(ce)
            if sz is not None:
                note = "Automatic lane-standard matching was not reliable; the instrument's size map was used."
                if note not in ce.notes:
                    ce.notes.append(note)
                ce.sizing = sz
                return sz
        raise


def _size_auto(ce: CEFile, standard, custom_sizes, min_height, rng) -> Sizing:
    stds = {"custom": list(custom_sizes)} if custom_sizes else (
        {standard: SIZE_STANDARDS[standard]} if standard in SIZE_STANDARDS else SIZE_STANDARDS)
    best = None
    chans = [ce.size_dye] if ce.size_dye in ce.traces else list(ce.traces)
    for d in chans:
        b = _best_standard_on_channel(ce, d, stds, min_height, rng)
        if b is not None and (best is None or b[0] > best[0]):
            best = b
    if best is None or best[5] < 6 or best[5] < 0.8 * best[6] or best[7] > 1.0:
        hint = (f" (best candidate {best[2]} on dye {best[1]}: {best[5]}/{best[6]} peaks, {best[8]} unexplained)" if best else "")
        raise ValueError("The internal lane standard could not be recognised" + hint +
                         ". Choose the size standard used, or enter its fragment sizes (Custom).")
    _, d, name, msz, msc, n, ntot, _, _ = best
    ce.size_dye = d
    sz = Sizing(name, list(map(float, msc)), list(map(float, msz)), "auto", 0.0, n, ntot)
    sz.max_residual_bp = _loo(sz)
    if n < ntot and sz.max_residual_bp > 1.5:
        raise ValueError(f"The internal lane standard could not be recognised reliably (best: {name} on dye {d}, {n}/{ntot} "
                         f"peaks, interpolation error {sz.max_residual_bp:.1f} bp). Choose the size standard used, or "
                         "enter its fragment sizes (Custom).")
    ce.sizing = sz
    if n < ntot:
        ce.notes.append(f"Lane standard {name}: {n} of {ntot} peaks matched.")
    return sz


def _best_standard_on_channel(ce: CEFile, d: int, stds: Dict[str, List[float]], min_height: Optional[float] = None, rng=None):
    """Best size-standard alignment on one channel: (score, dye, name, sizes, scans, n, n_std, residual_bp, extra)."""
    y = ce.traces[d]
    pk = detect_peaks(y, min_height or max(20.0, 0.02 * float(np.percentile(y, 99.9))), min_distance=8)
    if len(pk) < 5:
        return None
    hs = np.array([h for _, h in pk])
    top = np.sort(hs)[-min(len(hs), 30):]
    ref = float(np.median(top))
    cands = [p for p in pk if 0.25 * ref < p[1] < 3 * ref]
    best = None
    for name, sizes in stds.items():
        if not (0.6 * len(sizes) <= len(cands) <= 4 * len(sizes)):
            continue
        m = _match_standard(cands, sizes, rng)
        if m is None:
            continue
        msz, msc, res, n = m
        lo, hi = min(msc), max(msc)
        extra = sum(1 for sc_, _ in cands if lo <= sc_ <= hi) - n          # unexplained peaks inside the standard
        spb = (hi - lo) / max(1e-9, (max(msz) - min(msz)))                 # scans per bp
        res_bp = res / max(spb, 1e-9)
        score = 10.0 * n / len(sizes) - 8.0 * extra / max(n, 1) - 4.0 * res_bp
        if best is None or score > best[0]:
            best = (score, d, name, msz, msc, n, len(sizes), res_bp, extra)
    return best


def sizing_from_sizemap(ce: CEFile) -> Optional[Sizing]:
    """Sizing from the instrument's per-scan size map (SMap2): knots every 2 bp of the monotone part."""
    sm = ce._file_sizemap
    if sm is None:
        return None
    idx = np.where(sm > 0)[0]
    if len(idx) < 100:
        return None
    scans, sizes, last = [], [], -1e9
    for i in idx:
        v = float(sm[i])
        if v >= last + 2.0:
            scans.append(float(i)); sizes.append(v); last = v
    if len(scans) < 10 or np.any(np.diff(sizes) <= 0):
        return None
    std = ce.metadata.get("Size standard", "size standard")
    sz = Sizing(f"instrument size map ({std})", scans, sizes, "file", 0.0, 0, 0)
    note = f"Sized with the size map stored by the instrument software ({std})."
    if note not in ce.notes:
        ce.notes.append(note)
    return sz


def _loo(sz: Sizing, lo: float = 60.0, hi: float = 460.0) -> float:
    """Largest leave-one-out interpolation error (bp) for interior standard peaks in the STR range."""
    loo = []
    for i in range(1, len(sz.sizes) - 1):
        if not (lo <= sz.sizes[i] <= hi):
            continue
        s2 = Sizing(sz.standard, [x for j, x in enumerate(sz.scans) if j != i], [x for j, x in enumerate(sz.sizes) if j != i])
        loo.append(abs(float(s2.size_of(sz.scans[i])) - sz.sizes[i]))
    return float(max(loo)) if loo else 0.0


def _guess_size_dye_by_content(ce: CEFile, scans) -> int:
    best, bd = -1, max(ce.traces)
    for d, y in ce.traces.items():
        v = float(np.mean([y[int(s)] for s in scans if 0 <= int(s) < len(y)]))
        if v > best:
            best, bd = v, d
    return bd


def find_peaks_all(ce: CEFile, min_height: float = 50.0, size_range=(40.0, 520.0), allow_unsized: bool = False) -> List[Peak]:
    """Peaks of all sample dyes.  If the run is not sized and allow_unsized is True, peaks are
    returned with size = NaN (positions in scans) so that they can still be displayed and labelled."""
    if ce.sizing is None and not allow_unsized:
        size_sample(ce)
    out = []
    for d, y in ce.traces.items():
        if d == ce.size_dye:
            continue
        for s, h in detect_peaks(y, min_height):
            if ce.sizing is None:
                out.append(Peak(d, s, float("nan"), h, _area(y, s), status="unsized"))
                continue
            sz = float(ce.sizing.size_of(s))
            if size_range[0] <= sz <= size_range[1]:
                out.append(Peak(d, s, sz, h, _area(y, s)))
    # pull-up flag: peak at the same scan in another dye that is > 10x taller
    for p in out:
        for q in out:
            if q is not p and q.dye != p.dye and abs(q.scan - p.scan) <= 2 and q.height > 10 * p.height:
                p.status = "pull-up?"
    ce.peaks = out
    return out


# ----------------------------------------------------------------------------- bins
@dataclass
class Bin:
    marker: str
    allele: str
    size: float
    left: float
    right: float
    virtual: bool = False


@dataclass
class BinSet:
    name: str
    bins: Dict[str, List[Bin]]
    dyes: Dict[str, int]
    ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    offsets: Dict[str, float] = field(default_factory=dict)
    calibrated: bool = False            # True when derived by GenoLR from a ladder / known genotype

    def markers(self) -> List[str]:
        return list(self.bins.keys())

    def channel(self, marker: str, ce: "CEFile") -> int:
        """Channel of ``ce`` that carries ``marker``. Bin dyes are colour positions (1 = blue, 2 = green,
        3 = yellow, 4 = red, 5 = purple, ...), mapped to the run's sample channels in order with the
        lane-standard channel skipped (e.g. 3500 6-dye files: purple/SID is channel 106 after LIZ 105)."""
        pos = self.dyes.get(marker, 1)
        sd = [d for d in sorted(ce.traces) if d != ce.size_dye]
        return sd[pos - 1] if 1 <= pos <= len(sd) else pos


def _isnum(s: str) -> bool:
    try:
        float(s); return True
    except ValueError:
        return False


def read_bins_panels(bins_path: str, panels_path: Optional[str] = None) -> "collections.OrderedDict[str, BinSet]":
    """All panels of a GeneMapper ID-X Bins export (+ Panels export), or a bins CSV
    (Marker, Dye, Allele, Size, Left, Right[, Virtual]).  Returns {panel name: BinSet}; files without
    panel sections give one entry named after the file."""
    with open(bins_path, encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    first = text.splitlines()[0] if text else ""
    fname = bins_path.replace("\\", "/").split("/")[-1]
    P: "collections.OrderedDict[str, dict]" = collections.OrderedDict()

    def panel(nm):
        return P.setdefault(nm, {"bins": collections.OrderedDict(), "dyes": {}, "ranges": {}})
    if "marker" in first.lower() and "size" in first.lower() and "," in first:
        cur = panel(fname)
        for r in csv.DictReader(text.splitlines()):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            m = r["marker"]
            cur["bins"].setdefault(m, []).append(Bin(m, format_allele(r["allele"]), float(r["size"]), float(r.get("left") or 0.5),
                                                     float(r.get("right") or 0.5), r.get("virtual", "").lower() in ("1", "true", "yes", "virtual")))
            if r.get("dye"):
                cur["dyes"][m] = COLOUR_TO_DYE.get(r["dye"].upper(), int(r["dye"]) if r["dye"].isdigit() else 1)
            if r.get("rangelo") and r.get("rangehi") and _isnum(r["rangelo"]) and _isnum(r["rangehi"]):
                cur["ranges"][m] = (float(r["rangelo"]), float(r["rangehi"]))
    else:
        cur, marker = None, None
        for line in text.splitlines():
            parts = [p.strip() for p in line.split("\t")]
            if not parts or not parts[0]:
                continue
            key = parts[0].lower()
            if key == "panel name" and len(parts) > 1:
                cur = panel(parts[1]); marker = None; continue
            if key == "marker name" and len(parts) > 1:
                cur = cur or panel(fname)
                marker = parts[1]; cur["bins"].setdefault(marker, []); continue
            if key in ("chemistry kit", "version", "binset name") or marker is None:
                continue
            if len(parts) < 2 or not _isnum(parts[1]):
                continue
            left = float(parts[2]) if len(parts) > 2 and _isnum(parts[2]) else 0.5
            right = float(parts[3]) if len(parts) > 3 and _isnum(parts[3]) else 0.5
            cur["bins"][marker].append(Bin(marker, format_allele(parts[0]), float(parts[1]), left, right,
                                           any(p.lower() == "virtual" for p in parts[4:])))
    if panels_path:
        pan_cur = None
        with open(panels_path, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                parts = [p.strip() for p in line.split("\t")]
                if not parts or not parts[0]:
                    continue
                if parts[0].lower() == "panel" and len(parts) > 1:
                    pan_cur = parts[1]; continue
                if len(parts) >= 4 and parts[1].upper() in COLOUR_TO_DYE:
                    targets = [P[pan_cur]] if pan_cur in P else [v for v in P.values() if parts[0] in v["bins"]]
                    for t in targets:
                        if parts[0] in t["bins"]:
                            t["dyes"][parts[0]] = COLOUR_TO_DYE[parts[1].upper()]
                            if _isnum(parts[2]) and _isnum(parts[3]):
                                t["ranges"][parts[0]] = (float(parts[2]), float(parts[3]))
    out: "collections.OrderedDict[str, BinSet]" = collections.OrderedDict()
    for nm, d in P.items():
        bins = collections.OrderedDict((m, bl) for m, bl in d["bins"].items() if bl)
        if not bins:
            continue
        for m, bl in bins.items():
            if m not in d["ranges"]:
                d["ranges"][m] = (min(b.size - b.left for b in bl) - 1, max(b.size + b.right for b in bl) + 1)
            d["dyes"].setdefault(m, 1)
        out[nm] = BinSet(nm if nm != fname else fname, bins, d["dyes"], d["ranges"])
    if not out:
        raise ValueError(f"No bins found in {fname}")
    return out


def load_bins(bins_path: str, panels_path: Optional[str] = None, panel: Optional[str] = None) -> BinSet:
    """GeneMapper ID-X Bins (+ Panels) export, or CSV Marker,Dye,Allele,Size,Left,Right[,Virtual].
    When the file holds several panels, ``panel`` selects one (exact or partial name); otherwise the
    panel with the most markers is used."""
    sets = read_bins_panels(bins_path, panels_path)
    if panel:
        for nm, b in sets.items():
            if nm == panel:
                return b
        for nm, b in sets.items():
            if panel.lower() in nm.lower():
                return b
        raise ValueError(f"Panel '{panel}' not found; panels in the file: {', '.join(sets)}")
    return max(sets.values(), key=lambda b: len(b.bins))


def save_bins_csv(bins: BinSet, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Marker", "Dye", "Allele", "Size", "Left", "Right", "Virtual", "RangeLo", "RangeHi"])
        for m, bl in bins.bins.items():
            lo, hi = bins.ranges.get(m, (None, None))
            for b in bl:
                w.writerow([m, bins.dyes[m], b.allele, round(b.size, 2), b.left, b.right, int(b.virtual),
                            "" if lo is None else round(lo, 2), "" if hi is None else round(hi, 2)])


def _dye_index_for_kit(ce: CEFile) -> List[int]:
    """Sample dyes in channel order, excluding the lane-standard channel."""
    return [d for d in sorted(ce.traces) if d != ce.size_dye]


def calibrate_bins(ce: CEFile, kit: dict, genotype: Dict[str, List[str]], name: str = "calibrated",
                   min_height: float = 50.0, extend: int = 12,
                   exclude: Optional[Dict[int, List[Tuple[float, float]]]] = None,
                   min_size: float = 40.0) -> Tuple[BinSet, List[str]]:
    """
    Build virtual bins for every marker of ``kit`` from a run whose alleles are
    known (allelic ladder: all ladder alleles; or a control / reference sample
    of known genotype).  Peaks of each dye are assigned in size order to the
    known alleles of the kit markers in that dye; each marker then gets a
    linear allele -> bp model (slope fixed to the repeat length when only one
    allele is available) and bins at every allele +/- ``extend`` repeats,
    including .1/.2/.3 micro-variants.  Returns the bins and a list of warnings.
    """
    from .kits import repeat_length
    if ce.sizing is None:
        size_sample(ce)
    warnings: List[str] = []
    sample_dyes = _dye_index_for_kit(ce)
    kit_dyes = [(dn, ms) for dn, ms in kit["dyes"] if ms]
    if len(kit_dyes) > len(sample_dyes):
        raise ValueError(f"Kit has {len(kit_dyes)} dyes with markers but the run has {len(sample_dyes)} sample dyes")
    gkeys = {canonical_marker(k): v for k, v in genotype.items()}
    peaks = find_peaks_all(ce, min_height)
    bins: Dict[str, List[Bin]] = collections.OrderedDict()
    dyes: Dict[str, int] = {}
    ranges: Dict[str, Tuple[float, float]] = {}
    for (dname, markers), d in zip(kit_dyes, sample_dyes):
        expected = []           # (marker, allele) in size order
        for m in markers:
            als = gkeys.get(canonical_marker(m))
            if not als:
                continue
            uniq = sorted(set(als), key=lambda a: (allele_numeric(a) is None, allele_numeric(a) or 0, a))
            expected += [(m, a) for a in uniq]
        win = (exclude or {}).get(d, [])
        dp = sorted([p for p in peaks if p.dye == d and p.size >= min_size
                     and not any(lo <= p.size <= hi for lo, hi in win)], key=lambda p: p.scan)
        # drop stutter-like peaks (< 30 % of a peak 1 repeat larger)
        clean = [p for p in dp if not any(q.height > p.height / 0.3 and 2.0 < q.size - p.size < 6.5 for q in dp)]
        if len(clean) < len(expected):
            warnings.append(f"{dname}: {len(clean)} peaks for {len(expected)} expected alleles - calibration incomplete")
            continue
        chosen = sorted(sorted(clean, key=lambda p: -p.height)[:len(expected)], key=lambda p: p.size)
        refs: Dict[str, List[Tuple[str, float]]] = collections.OrderedDict()
        for (m, a), p in zip(expected, chosen):
            refs.setdefault(m, []).append((a, p.size))
        order = [m for m in markers if m in refs]
        for i, m in enumerate(order):
            rep = repeat_length(m)
            # 1-bp "repeat" markers (Yindel, Amelogenin): fixed bins at the observed ladder positions only
            pts = [(allele_numeric(a) if rep > 1 else None, s, a) for a, s in refs[m]]
            num = [(v, s) for v, s, _ in pts if v is not None]
            bl: List[Bin] = []
            if num:
                if len(num) >= 2:
                    x = np.array([_bp_units(v, rep) for v, _ in num]); y = np.array([s for _, s in num])
                    slope = float(np.polyfit(x, y, 1)[0])
                    if not (0.8 < slope < 1.2):
                        warnings.append(f"{m}: spacing {slope:.2f} bp per bp unit - check calibration")
                        slope = 1.0
                    icpt = float(np.mean(y - slope * x))
                    # follow the observed allele positions exactly (mobility is not perfectly linear over
                    # long loci): interpolate the residuals of the linear model between known alleles
                    order_x = np.argsort(x)
                    rx, ry = x[order_x], (y - (icpt + slope * x))[order_x]
                else:
                    slope, icpt = 1.0, num[0][1] - _bp_units(num[0][0], rep)
                    rx, ry = np.array([0.0]), np.array([0.0])
                lo_a = int(min(v for v, _ in num)) - extend
                hi_a = int(max(v for v, _ in num)) + extend
                for n in range(max(1, lo_a), hi_a + 1):
                    for mv in range(0, rep):
                        lab = str(n) if mv == 0 else f"{n}.{mv}"
                        xb = n * rep + mv
                        sz = icpt + slope * xb + float(np.interp(xb, rx, ry))
                        bl.append(Bin(m, lab, sz, 0.5, 0.5, virtual=(lab not in [a for a, _ in refs[m]])))
                # consistency of within-marker spacing
                for (v1, s1), (v2, s2) in zip(num, num[1:]):
                    exp = (_bp_units(v2, rep) - _bp_units(v1, rep)) * slope
                    if abs((s2 - s1) - exp) > 1.5:
                        warnings.append(f"{m}: alleles {v1}/{v2} are {s2 - s1:.1f} bp apart (expected {exp:.1f})")
            for v, s, a in pts:
                if v is None:
                    bl.append(Bin(m, a, s, 0.75, 0.75, False))
            bins[m] = sorted(bl, key=lambda b: b.size)
            dyes[m] = sample_dyes.index(d) + 1
        # marker ranges: cut half-way between neighbouring markers
        for i, m in enumerate(order):
            lo = min(b.size - b.left for b in bins[m]); hi = max(b.size + b.right for b in bins[m])
            if i > 0:
                prev_hi = max(s for _, s in refs[order[i - 1]])
                lo = max(lo, (prev_hi + min(s for _, s in refs[m])) / 2)
            if i < len(order) - 1:
                nxt_lo = min(s for _, s in refs[order[i + 1]])
                hi = min(hi, (max(s for _, s in refs[m]) + nxt_lo) / 2)
            ranges[m] = (lo, hi)
            bins[m] = [b for b in bins[m] if lo <= b.size <= hi]
    missing = [m for _, ms in kit_dyes for m in ms if m not in bins]
    if missing:
        warnings.append("No calibration for: " + ", ".join(missing))
    return BinSet(name, bins, dyes, ranges, calibrated=True), warnings


def _bp_units(v: float, rep: int) -> float:
    n = math.floor(v + 1e-9)
    mv = round((v - n) * 10)
    return n * rep + mv


def ladder_offsets(ladder: CEFile, bins: BinSet, min_height: float = 100.0) -> Dict[str, float]:
    pk = find_peaks_all(ladder, min_height)
    offs = {}
    for m, bl in bins.bins.items():
        lo, hi = bins.ranges[m]
        ch = bins.channel(m, ladder)
        cand = [p for p in pk if p.dye == ch and lo - 3 <= p.size <= hi + 3]
        diffs = []
        for b in bl:
            if b.virtual:
                continue
            near = [p.size - b.size for p in cand if abs(p.size - b.size) < 1.5]
            if near:
                diffs.append(min(near, key=abs))
        if len(diffs) >= 3:
            offs[m] = float(np.median(diffs))
    bins.offsets = offs
    return offs


def call_alleles(ce: CEFile, bins: BinSet, min_height: float = 50.0, stutter_filter: float = 0.0) -> Tuple[Profile, List[dict]]:
    """Label every peak inside a marker range with the nearest bin; build the profile."""
    peaks = find_peaks_all(ce, min_height)
    chan = {m: bins.channel(m, ce) for m in bins.bins}
    for p in peaks:
        for m, bl in bins.bins.items():
            if p.dye != chan[m]:
                continue
            lo, hi = bins.ranges[m]
            sz = p.size - bins.offsets.get(m, 0.0)
            if not (lo <= sz <= hi):
                continue
            hit = [b for b in bl if b.size - b.left <= sz <= b.size + b.right]
            p.marker = m
            if hit:
                b = min(hit, key=lambda b: abs(b.size - sz))
                p.allele = b.allele
                p.status = ("called" if not bins.calibrated else "called (calibrated bins)") + (" - virtual bin" if b.virtual and not bins.calibrated else "")
            else:
                p.allele = "OL"
                p.status = "off-ladder"
    if stutter_filter > 0:
        mark_stutter(peaks, stutter_filter)
    return peaks_to_profile(ce, peaks, list(bins.bins.keys())), [p.as_dict() for p in peaks if p.marker]


SATURATION_RFU = 25000.0       # peaks at or above this height are treated as (near) off-scale


def apply_filters(ce: CEFile, peaks: List[Peak], bins: BinSet, back: float = 0.15, forward: float = 0.0,
                  pullup: float = 0.0, minus_a: bool = False, marker_back: Optional[Dict[str, float]] = None,
                  double_back: float = 0.05, marker_forward: Optional[Dict[str, float]] = None,
                  saturation: float = SATURATION_RFU) -> None:
    """Artefact filters on called peaks (status set to 'removed (...)'):
    back stutter (n-1 repeat, < back x parent; per-marker overrides), forward stutter (n+1 repeat),
    -A (1 bp shorter, < 15 %), and pull-up (< pullup x a peak of another dye at the same scan)."""
    from .kits import repeat_length
    mb = {canonical_marker(k): v for k, v in (marker_back or {}).items()}
    mf = {canonical_marker(k): v for k, v in (marker_forward or {}).items()}
    by = collections.defaultdict(list)
    dye_peaks = collections.defaultdict(list)
    for p in peaks:
        if p.marker and p.allele:
            by[p.marker].append(p)
        if p.size == p.size:
            dye_peaks[p.dye].append(p)
    for m, lst in by.items():
        rep = repeat_length(m)
        b = mb.get(canonical_marker(m), back)
        for c in lst:
            why = None
            # the parent peak may belong to the neighbouring marker of the same dye
            for q in dye_peaks[c.dye]:
                if q is c:
                    continue
                rq = repeat_length(q.marker) if q.marker else rep
                bq = mb.get(canonical_marker(q.marker), back) if q.marker else b
                sat = 2.0 if q.height >= saturation else 1.0      # ratios are underestimated for off-scale parents
                fw = mf.get(canonical_marker(m), forward)
                if (b > 0 or bq > 0) and c.height < sat * max(b, bq) * q.height and \
                        min(abs((q.size - rep) - c.size), abs((q.size - rq) - c.size)) <= 0.6:
                    why = "back stutter"
                elif double_back > 0 and c.height < sat * double_back * q.height and \
                        min(abs((q.size - 2 * rep) - c.size), abs((q.size - 2 * rq) - c.size)) <= 0.6:
                    why = "n-2 stutter"
                elif fw > 0 and abs((q.size + rep) - c.size) <= 0.6 and c.height < sat * fw * q.height:
                    why = "forward stutter"
                elif minus_a and abs((q.size - 1) - c.size) <= 0.4 and c.height < 0.15 * q.height:
                    why = "-A"
                if why:
                    break
            if why is None:
                # an off-scale peak is often split into two tops ~0.2-1 bp apart: keep only the taller one
                for q in dye_peaks[c.dye]:
                    if q is not c and q.height >= saturation and abs(q.size - c.size) <= 1.2 and \
                            (c.height < q.height or (c.height == q.height and c.scan > q.scan)):
                        why = "split off-scale peak"; break
            if why is None and pullup > 0:
                for q in peaks:
                    sat_q = q.height >= saturation          # off-scale peaks are broad / split: wider window
                    if q.dye != c.dye and abs(q.scan - c.scan) <= (5.0 if sat_q else 2.5) and \
                            c.height < (0.5 if sat_q else pullup) * q.height:
                        why = "pull-up"; break
            if why:
                c.status = f"removed ({why})"


def mark_stutter(peaks: List[Peak], ratio: float):
    by = collections.defaultdict(dict)
    for p in peaks:
        if p.marker and p.allele not in ("", "OL"):
            by[p.marker][p.allele] = p
    for m, d in by.items():
        for a, p in d.items():
            v = allele_numeric(a)
            if v is None:
                continue
            par = d.get(format_allele(v + 1))
            if par is not None and p.height < ratio * par.height:
                p.status = "removed (stutter filter)"


def peaks_to_profile(ce: CEFile, peaks: List[Peak], markers: Optional[List[str]] = None) -> Profile:
    prof = Profile(ce.sample_name)
    found: Dict[str, Dict[str, float]] = collections.OrderedDict()
    names: Dict[str, str] = {}
    for m in markers or []:
        found.setdefault(canonical_marker(m), {}); names[canonical_marker(m)] = m
    for p in peaks:
        if not p.marker or not p.allele or p.allele == "OL" or p.status.startswith("removed"):
            continue
        k = canonical_marker(p.marker)
        names.setdefault(k, p.marker)
        d = found.setdefault(k, {})
        d[p.allele] = max(d.get(p.allele, 0.0), p.height)
    for k, d in found.items():
        als = sorted(d, key=lambda a: (allele_numeric(a) is None, allele_numeric(a) or 0, a))
        prof.loci[k] = LocusObservation(names[k], als, [round(d[a]) for a in als])
    return prof


def write_peak_table(path: str, ce: CEFile) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Sample Name", "Dye", "Dye name", "Scan", "Size (bp)", "Height (RFU)", "Area", "Marker", "Allele", "Status"])
        for p in sorted(ce.peaks, key=lambda p: (p.dye, p.size)):
            w.writerow([ce.sample_name, p.dye, ce.dye_names.get(p.dye, ""), p.scan, round(p.size, 2), round(p.height),
                        round(p.area), p.marker, p.allele, p.status])
