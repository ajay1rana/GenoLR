"""
Data structures and file I/O for GenoLR.

Supported input formats
-----------------------
* Frequency tables in the "wide" layout used by most probabilistic genotyping software:
  first column ``Allele``, one column per marker.
* Evidence / reference profiles in GeneMapper ID-X style table layout: ``Sample Name`` (or ``SampleName``), ``Marker`` (or ``Locus``),
  ``Allele 1..n`` (or ``Allele1..n``) and optionally ``Height 1..n``.

No attempt is made to call alleles from raw capillary electrophoresis traces
(.fsa / .hid).  Allele calling needs sizing against an internal lane standard,
an allelic ladder and kit-specific bin sets; it must be done in the CE analysis
software (GeneMapper ID-X, GeneMarker HID, OSIRIS, ...) and exported as a table.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Sex / quality markers (never used in any LR).
OTHER_MARKERS = {"AMEL", "AMELOGENIN", "YINDEL", "QS1", "QS2", "IQCS", "IQCL"}
NON_STR_MARKERS = OTHER_MARKERS          # backwards compatible name


def marker_type(marker: str) -> str:
    """'A' autosomal STR, 'Y' Y-chromosome STR, 'X' X-chromosome STR, 'O' other (sex / quality markers)."""
    k = canonical_marker(marker)
    if k in OTHER_MARKERS or k.startswith("QS") or "INDEL" in k:
        return "O"
    if k.startswith(("DYS", "DYF", "YGATA", "GATAH4")):
        return "Y"
    if k.startswith(("DXS", "HPRTB", "GATA172", "GATA31", "GATA165")):
        return "X"
    return "A"

_LOCUS_ALIASES = {
    "THO1": "TH01",
    "TH1": "TH01",
    "PENTAE": "PENTAE",
    "PENTAD": "PENTAD",
    "VWA": "VWA",
    "SE33": "SE33",
}


def canonical_marker(name: str) -> str:
    """Canonical marker key used for matching between files (case/spacing insensitive)."""
    s = re.sub(r"[\s_\-\.]", "", str(name)).upper()
    return _LOCUS_ALIASES.get(s, s)


def format_allele(val) -> str:
    """Normalise allele designations: 16.0 -> '16', '9.30' -> '9.3', ' X ' -> 'X'."""
    if val is None:
        return ""
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return ""
    try:
        f = float(s)
        if math.isnan(f):
            return ""
        if abs(f - round(f)) < 1e-9:
            return str(int(round(f)))
        return ("%.1f" % f).rstrip("0").rstrip(".")
    except ValueError:
        return s


def allele_numeric(a: str) -> Optional[float]:
    try:
        return float(a)
    except (TypeError, ValueError):
        return None


@dataclass
class LocusObservation:
    """Alleles (and optionally peak heights) observed at one marker of one sample."""
    marker: str
    alleles: List[str] = field(default_factory=list)
    heights: Optional[List[float]] = None

    def has_heights(self) -> bool:
        return self.heights is not None and len(self.heights) == len(self.alleles)


@dataclass
class Profile:
    """A sample: evidence (possibly with peak heights) or a reference genotype."""
    name: str
    loci: Dict[str, LocusObservation] = field(default_factory=dict)  # key = canonical marker

    def markers(self) -> List[str]:
        return list(self.loci.keys())

    def has_heights(self) -> bool:
        return any(l.has_heights() for l in self.loci.values())

    def genotype(self, marker_key: str) -> Optional[List[str]]:
        """Reference genotype as a 2-element list (homozygotes duplicated)."""
        obs = self.loci.get(marker_key)
        if obs is None or not obs.alleles:
            return None
        als = list(obs.alleles)
        if len(als) == 1:
            als = als * 2
        if len(als) != 2:
            raise ValueError(f"Reference '{self.name}' has {len(als)} alleles at {obs.marker}; a reference must have 1 or 2.")
        return als

    def apply_threshold(self, at: float) -> "Profile":
        """Return a copy with peaks below the analytical threshold removed."""
        out = Profile(self.name)
        for k, l in self.loci.items():
            if l.has_heights():
                keep = [(a, h) for a, h in zip(l.alleles, l.heights) if h >= at]
                out.loci[k] = LocusObservation(l.marker, [a for a, _ in keep], [h for _, h in keep])
            else:
                out.loci[k] = LocusObservation(l.marker, list(l.alleles), None)
        return out

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "loci": {
                l.marker: {"alleles": l.alleles, "heights": l.heights} for l in self.loci.values()
            },
        }

    @staticmethod
    def from_dict(d: dict) -> "Profile":
        p = Profile(d["name"])
        for m, v in d["loci"].items():
            p.loci[canonical_marker(m)] = LocusObservation(m, [format_allele(a) for a in v["alleles"]], v.get("heights"))
        return p


class FrequencyTable:
    """
    Allele frequencies per marker.

    Parameters
    ----------
    freqs : {canonical_marker: {allele: frequency}}
    min_freq : frequency given to alleles absent from the table ("rare allele" / "minimum" frequency).
    normalize : rescale each marker to sum to 1 after adding rare alleles
        (optional normalisation).
    """

    def __init__(self, freqs: Dict[str, Dict[str, float]], min_freq: float = 0.001,
                 normalize: bool = False, source: str = "", display_names: Optional[Dict[str, str]] = None):
        self.freqs = {k: dict(v) for k, v in freqs.items()}
        self.min_freq = float(min_freq)
        self.normalize = bool(normalize)
        self.source = source
        self.display_names = display_names or {k: k for k in freqs}
        self._added: Dict[str, Dict[str, float]] = {}

    def markers(self) -> List[str]:
        return list(self.freqs.keys())

    def has_marker(self, marker_key: str) -> bool:
        return marker_key in self.freqs

    def locus_freqs(self, marker_key: str, needed_alleles: List[str]) -> Dict[str, float]:
        """
        Frequencies at a marker for all table alleles plus any needed allele
        missing from the table (assigned ``min_freq``), optionally normalised.
        """
        if marker_key not in self.freqs:
            raise KeyError(f"Marker {marker_key} not in frequency table")
        f = {a: v for a, v in self.freqs[marker_key].items() if v > 0}
        for a in needed_alleles:
            if a not in f:
                f[a] = self.min_freq
                self._added.setdefault(marker_key, {})[a] = self.min_freq
        if self.normalize:
            s = sum(f.values())
            f = {a: v / s for a, v in f.items()}
        return f

    def added_alleles(self) -> Dict[str, Dict[str, float]]:
        """Alleles that were not in the table and received min_freq (for the report)."""
        return {k: dict(v) for k, v in self._added.items()}

    @staticmethod
    def from_csv(path: str, min_freq: float = 0.001, normalize: bool = False) -> "FrequencyTable":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        if not rows:
            raise ValueError("Empty frequency file")
        header = [h.strip() for h in rows[0]]
        if header[0].lower() not in ("allele", "alleles"):
            raise ValueError("Frequency table must have 'Allele' as its first column (wide format)")
        freqs: Dict[str, Dict[str, float]] = {}
        names: Dict[str, str] = {}
        for j, col in enumerate(header[1:], start=1):
            key = canonical_marker(col)
            if key in OTHER_MARKERS or not key:
                continue
            names[key] = col
            d = {}
            for r in rows[1:]:
                if j >= len(r) or not r[0].strip():
                    continue
                v = r[j].strip()
                if v in ("", "NA", "nan"):
                    continue
                try:
                    fv = float(v)
                except ValueError:
                    continue
                if fv > 0:
                    d[format_allele(r[0])] = fv
            if d:
                freqs[key] = d
        return FrequencyTable(freqs, min_freq=min_freq, normalize=normalize, source=path, display_names=names)


_ALLELE_COL = re.compile(r"^allele\s*_?\s*(\d+)$", re.I)
_HEIGHT_COL = re.compile(r"^height\s*_?\s*(\d+)$", re.I)


def read_profiles_csv(path: str, sep: Optional[str] = None) -> Dict[str, Profile]:
    """
    Read one or more samples from a GeneMapper-style tables.

    Returns {sample_name: Profile}.  Empty allele cells, 'OL' (off-ladder) calls and
    non-STR markers (Amelogenin, Y-indel, quality sensors) are skipped.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    if sep is None:
        first = text.splitlines()[0] if text else ""
        sep = "\t" if first.count("\t") > first.count(",") else ","
    reader = csv.reader(text.splitlines(), delimiter=sep)
    rows = list(reader)
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [h.strip() for h in rows[0]]
    lower = [h.lower().replace(" ", "") for h in header]

    def find(*names):
        for n in names:
            if n in lower:
                return lower.index(n)
        return None

    i_sample = find("samplename", "sample", "sampleid", "sample_name")
    i_marker = find("marker", "locus", "markername")
    if i_marker is None:
        raise ValueError(f"{path}: no 'Marker' or 'Locus' column found")
    acols, hcols = {}, {}
    for j, h in enumerate(header):
        m = _ALLELE_COL.match(h.strip())
        if m:
            acols[int(m.group(1))] = j
        m = _HEIGHT_COL.match(h.strip())
        if m:
            hcols[int(m.group(1))] = j
    if not acols:
        raise ValueError(f"{path}: no 'Allele 1..n' columns found")

    profiles: Dict[str, Profile] = {}
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        r = r + [""] * (len(header) - len(r))
        sname = r[i_sample].strip() if i_sample is not None else "Sample"
        marker = r[i_marker].strip()
        key = canonical_marker(marker)
        if not key or key in OTHER_MARKERS:
            continue
        als, hts, any_h = [], [], False
        for idx in sorted(acols):
            a = format_allele(r[acols[idx]])
            if not a or a.upper() in ("OL", "?"):
                continue
            h = None
            if idx in hcols:
                hv = r[hcols[idx]].strip()
                if hv not in ("", "NA", "nan"):
                    h = float(hv)
                    any_h = True
            als.append(a)
            hts.append(h)
        prof = profiles.setdefault(sname, Profile(sname))
        if any_h:
            if any(h is None for h in hts):
                raise ValueError(f"{path}: sample {sname} marker {marker} has alleles without peak heights")
            prof.loci[key] = LocusObservation(marker, als, [float(h) for h in hts])
        else:
            prof.loci[key] = LocusObservation(marker, als, None)
    return profiles


def read_single_profile(path: str, name: Optional[str] = None) -> Profile:
    profs = read_profiles_csv(path)
    if name:
        if name not in profs:
            raise ValueError(f"Sample '{name}' not in {path}; found {list(profs)}")
        return profs[name]
    if len(profs) != 1:
        raise ValueError(f"{path} contains {len(profs)} samples {list(profs)}; specify which one to use")
    return next(iter(profs.values()))


def write_profiles_csv(path: str, profiles: List[Profile]) -> None:
    nmax = max((len(l.alleles) for p in profiles for l in p.loci.values()), default=2)
    with_h = any(p.has_heights() for p in profiles)
    header = ["Sample Name", "Marker"] + [f"Allele {i+1}" for i in range(nmax)]
    if with_h:
        header += [f"Height {i+1}" for i in range(nmax)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for p in profiles:
            for l in p.loci.values():
                row = [p.name, l.marker] + l.alleles + [""] * (nmax - len(l.alleles))
                if with_h:
                    hs = [("%g" % h) for h in (l.heights or [])]
                    row += hs + [""] * (nmax - len(hs))
                w.writerow(row)
