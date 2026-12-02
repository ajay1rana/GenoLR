"""
One-step conversion of capillary-electrophoresis runs (.fsa / .hid) to profile CSV files.

Python port of the workflow of the browser tool *STR Profile Converter* (bundled in
``genolr/tools/STR_Profile_Converter.html``):

1. load every file of a run (samples, references and the allelic ladder);
2. detect the allelic ladder (file / sample name), the kit (dye names) and the size standard;
3. size every run (instrument size map / stored sizing table, or automatic lane-standard matching);
4. build the allele bins from the ladder of the same run with the built-in ladder definitions
   (or use the laboratory's GeneMapper Bins/Panels files), with virtual bins for microvariants;
5. call alleles and apply the artefact filters (back / forward stutter, -A, pull-up, off-ladder);
6. write the CSV files in the laboratory layout:
   ``<Label>_Autosomal.csv``  (SampleName, Marker, Allele1..n; references with 2 columns) and
   ``Continuous_<Label>_Evidence.csv`` (SampleName, Marker, Allele1, Height1, ...).

GeneMapper ID-X exported genotype tables (.txt / .csv) can be included in the same batch.
"""
from __future__ import annotations

import csv
import copy
import os

import numpy as np
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import ce as CE
from .data import Profile, LocusObservation, canonical_marker, marker_type, allele_numeric, read_profiles_csv
from .kits import KIT_DEFS, detect_kit_from_dyes, detect_kit, DYE_ORDER

DEFAULT_ORDER = ["D3S1358", "vWA", "D16S539", "CSF1PO", "D6S1043", "D8S1179", "D21S11", "D18S51", "D5S818", "D2S441",
                 "D19S433", "FGA", "D10S1248", "D22S1045", "D1S1656", "D13S317", "D7S820", "PentaE", "PentaD", "THO1",
                 "D12S391", "D2S1338", "TPOX", "SE33"]
OUT_NAME = {"TH01": "THO1", "PENTAE": "PentaE", "PENTAD": "PentaD", "VWA": "vWA"}
ROLE_LABEL = {"evidence": "Mixture", "victim": "Victim", "accused": "Accused", "reference": "Reference",
              "ladder": "Ladder", "ignore": "Ignored"}


@dataclass
class ConvSettings:
    kit: Optional[str] = None                 # None = detect from dye names
    size_standard: Optional[str] = None       # None = stored sizing / auto; key of ce.SIZE_STANDARDS
    custom_sizes: Optional[List[float]] = None
    threshold: float = 50.0                   # analytical threshold (RFU)
    ladder_threshold: float = 30.0
    back_stutter: float = 0.15
    forward_stutter: float = 0.05
    pullup: float = 0.05
    minus_a: bool = False
    marker_stutter: Dict[str, float] = field(default_factory=dict)
    marker_forward: Dict[str, float] = field(default_factory=lambda: {"D22S1045": 0.10})   # trinucleotide: more n+1
    double_back: float = 0.05
    drop_ol: bool = True
    autosomal_only: bool = True
    th01_as_tho1: bool = True
    marker_order: List[str] = field(default_factory=lambda: list(DEFAULT_ORDER))
    min_cols_evidence: int = 4
    min_cols_continuous: int = 6
    continuous_for_references: bool = False
    bins_path: Optional[str] = None
    panels_path: Optional[str] = None
    use_library: bool = True                  # use installed GeneMapper bins/panels for the detected kit


@dataclass
class ConvItem:
    path: str
    sample_name: str
    role: str = "evidence"
    label: str = ""
    ce: Optional[CE.CEFile] = None
    profile: Optional[Profile] = None
    status: str = ""
    ok: bool = False
    files: List[str] = field(default_factory=list)


@dataclass
class ConvResult:
    items: List[ConvItem]
    kit: Optional[str]
    bins: Optional[CE.BinSet]
    report: List[str]
    out_dir: Optional[str] = None
    files: List[str] = field(default_factory=list)

    def by_role(self, role: str) -> List[ConvItem]:
        return [i for i in self.items if i.role == role and i.ok]


# ----------------------------------------------------------------------------- roles
def is_ladder_name(name: str) -> bool:
    return bool(re.search(r"ladder|allelic|(^|[_\s-])AL([_\s-]|\d|$)", name, re.I))


def is_ladder_run(c) -> bool:
    """A run is the allelic ladder when the instrument recorded it so (sample type 'Allelic Ladder') or its
    sample / file name says so."""
    md = getattr(c, "metadata", {}) or {}
    typ = f"{md.get('Sample type', '')} {md.get('Sample type (run)', '')}"
    return "LADDER" in typ.upper() or is_ladder_name(f"{getattr(c, 'sample_name', '')} {os.path.basename(getattr(c, 'path', '') or '')}")


def guess_role(name: str) -> str:
    n = name.lower()
    if is_ladder_name(name):
        return "ladder"
    if re.search(r"victim|\bvic\b|_v\d|deceased", n):
        return "victim"
    if re.search(r"accused|suspect|\bacc\b|_s\d|_a\d", n):
        return "accused"
    if re.search(r"negative|positive|blank|\bneg\b|\bpos\b|reagent|\brb\b|\bntc\b|control|2800m|9947|007", n):
        return "ignore"
    return "evidence"


# ----------------------------------------------------------------------------- core
def _load(path: str) -> List[ConvItem]:
    ext = os.path.splitext(path)[1].lower()
    base = os.path.basename(path)
    if ext in (".fsa", ".hid", ".ab1"):
        try:
            c = CE.load_ce(path)
        except Exception as e:
            return [ConvItem(path, base, "ignore", status=f"Not readable: {e}")]
        name = c.sample_name or os.path.splitext(base)[0]
        role = "ladder" if is_ladder_run(c) else guess_role(name + " " + base)
        return [ConvItem(path, name, role, ce=c)]
    # GeneMapper ID-X exported table or profile CSV
    try:
        profs = read_profiles_csv(path)
    except Exception as e:
        return [ConvItem(path, base, "ignore", status=f"Not a recognised file: {e}")]
    out = []
    for name, prof in profs.items():
        it = ConvItem(path, name, guess_role(name), profile=prof, ok=True,
                      status=f"Imported {len(prof.loci)} markers from table")
        out.append(it)
    return out


def _size(c: CE.CEFile, st: ConvSettings, ladder: bool = False) -> str:
    if st.custom_sizes:
        sz = CE.size_sample(c, custom_sizes=st.custom_sizes)
    elif st.size_standard:
        sz = CE.size_sample(c, standard=st.size_standard, use_file_sizing=False)
    else:
        try:
            sz = CE.size_sample(c)
        except ValueError:
            key = CE.detect_size_standard(c.metadata.get("Size standard", "") + " " + " ".join(c.dye_names.values()))
            if not key:
                raise
            sz = CE.size_sample(c, standard=key, use_file_sizing=False)
    if sz.matched:
        return f"sized with {sz.standard} ({sz.matched}/{sz.expected} standard peaks, max LOO error {sz.max_residual_bp:.2f} bp)"
    return f"sized with the {sz.standard}"


def _sample_dye_for_colour(c: CE.CEFile, colour: str) -> Optional[int]:
    dyes = [d for d in sorted(c.traces) if d != c.size_dye]
    i = DYE_ORDER.index(colour) if colour in DYE_ORDER else None
    return dyes[i] if i is not None and i < len(dyes) else None


SATURATION_RFU = 29000.0


def overload_warning(it) -> str:
    """Warn when a sample is overloaded: peaks at the detector limit in several dyes cause pull-up, split
    peaks and spurious (often microvariant) calls, so the allele count no longer reflects the contributors."""
    c = it.ce
    if c is None or it.profile is None:
        return ""
    sat = [p for p in c.peaks if p.height >= SATURATION_RFU and p.dye != c.size_dye]
    sat_dyes = {p.dye for p in sat}
    str_loci = [l for k, l in it.profile.loci.items() if l.alleles and marker_type(k) == "A"]
    mac = max((len(l.alleles) for l in str_loci), default=0)
    n_al = sum(len(l.alleles) for l in str_loci) or 1
    mv = sum(1 for l in str_loci for a in l.alleles if "." in a) / n_al
    if it.role in ("victim", "accused", "reference"):
        if len(sat) >= 3 or mac >= 4:
            return (f"{it.sample_name}: reference with {len(sat)} peak(s) at the detector limit, up to {mac} peaks at a marker; "
                    "the 1-2 genotype peaks are chosen by height - check the chosen alleles at saturated markers.")
        return ""
    if (len(sat) >= 3 and len(sat_dyes) >= 2) or (mac >= 8 and (sat or mv > 0.15)) or (mv > 0.25 and mac >= 6):
        return (f"{it.sample_name}: OVERLOADED profile - {len(sat)} peak(s) at the detector limit in {len(sat_dyes)} dye(s), up to "
                f"{mac} alleles at a marker, {mv:.0%} microvariant calls. Pull-up and split peaks give extra calls: re-inject "
                "with less DNA, or review the electropherogram (Delete all labels below RFU) before any LR - check.")
    if mac >= 7:
        return (f"{it.sample_name}: complex mixture - up to {mac} alleles at a marker without saturated peaks (at least "
                f"{(mac + 1) // 2} contributors); check stutter and low peaks before setting the number of contributors.")
    return ""


def repair_ladder_bins(bins: CE.BinSet, ref: CE.BinSet, tol: float = 1.0) -> List[Tuple[str, float]]:
    """Cross-check bins built from a run's ladder against trusted bins of the same kit (library). A marker
    whose bins sit more than ``tol`` bp away from where all other markers put them (after the common
    run-to-run shift) has a mis-assigned ladder (e.g. one repeat off); its bins are replaced in place by
    the reference bins moved by the common shift. Returns (marker, offset) of the markers replaced."""
    offs = {}
    for m, bl in bins.bins.items():
        rb = ref.bins.get(m)
        if not rb:
            continue
        r = {b.allele: b.size for b in rb}
        d = [b.size - r[b.allele] for b in bl if b.allele in r]
        if len(d) >= 2:
            offs[m] = float(np.median(d))
    if len(offs) < 4:
        return []
    shift = float(np.median(list(offs.values())))
    bad = [(m, o) for m, o in offs.items() if abs(o - shift) > tol]
    for m, o in bad:
        bins.bins[m] = [CE.Bin(b.marker, b.allele, b.size + shift, b.left, b.right, b.virtual) for b in ref.bins[m]]
        if m in ref.ranges:
            lo, hi = ref.ranges[m]
            bins.ranges[m] = (lo + shift, hi + shift)
    return bad


def bins_from_ladder(ladder: CE.CEFile, kit_name: str, st: ConvSettings) -> Tuple[CE.BinSet, List[str]]:
    kd = KIT_DEFS[kit_name]
    kit = {"name": kit_name, "dyes": kd["dyes"]}
    excl = {}
    for col, wins in kd.get("qc_windows", {}).items():
        d = _sample_dye_for_colour(ladder, col)
        if d is not None:
            excl[d] = wins
    bins, warns = CE.calibrate_bins(ladder, kit, kd["ladder"], name=f"{kit_name} bins from ladder {ladder.sample_name}",
                                    min_height=st.ladder_threshold, extend=2, exclude=excl, min_size=60.0)
    # sanity: compare with manufacturer size ranges when known
    for m in kd["markers"]:
        if m["range"] and m["name"] in bins.ranges:
            lo, hi = bins.ranges[m["name"]]
            real = [b.size for b in bins.bins[m["name"]] if not b.virtual]
            if real and (abs(min(real) - m["range"][0]) > 6 or abs(max(real) - m["range"][1]) > 6):
                warns.append(f"{m['name']}: ladder alleles at {min(real):.0f}-{max(real):.0f} bp, manufacturer range "
                             f"{m['range'][0]:.0f}-{m['range'][1]:.0f} bp - check the ladder")
    return bins, warns


def _qc_exclude(c: CE.CEFile, kit_name: Optional[str]):
    out = {}
    if kit_name and kit_name in KIT_DEFS:
        for col, wins in KIT_DEFS[kit_name].get("qc_windows", {}).items():
            d = _sample_dye_for_colour(c, col)
            if d is not None:
                out[d] = wins
    return out


def sizing_shift(c: CE.CEFile, bins: CE.BinSet, min_height: float) -> Optional[Tuple[Dict[str, tuple], float, int, int]]:
    """Sizing shift of a sample against the ladder bins, or None. A sample sized apart from its ladder (other
    run or capillary, failed size-standard fit) turns most alleles into '.x' microvariants. The shift of the
    clear peaks is fitted per dye as a straight line in size (it often shrinks with fragment length) and
    returned per marker as polynomial coefficients (shift = polyval(coef, size); quadratic when the dye has
    enough peaks over > 150 bp, as the shift is often curved), with the median shift and the agreement count.
    Reported only when at least 3 dyes and 70 % of the peaks agree with the fit within 0.35 bp."""
    import statistics
    peaks = CE.find_peaks_all(c, 3 * min_height)
    chan = {m: bins.channel(m, c) for m in bins.bins}
    by_dye: Dict[int, List[Tuple[float, float]]] = {}
    for p in peaks:
        for m, bl in bins.bins.items():
            if p.dye != chan[m]:
                continue
            lo, hi = bins.ranges[m]
            sz = p.size - bins.offsets.get(m, 0.0)
            real = [b.size for b in bl if not b.virtual] or [b.size for b in bl]
            if not (lo <= sz <= hi) or not real:
                continue
            ref = min(real, key=lambda x: abs(x - sz))
            if abs(ref - sz) < 2.5:
                by_dye.setdefault(p.dye, []).append((sz, sz - ref))
            break
    alld = [d for v in by_dye.values() for _, d in v]
    if len(alld) < 15 or len(by_dye) < 3 or abs(statistics.median(alld)) < 0.5:
        return None
    fits = {}
    for dye, v in by_dye.items():
        x = np.array([a for a, _ in v]); y = np.array([d for _, d in v])
        deg = 2 if len(v) >= 7 and np.ptp(x) > 150 else 1 if len(v) >= 4 and np.ptp(x) > 50 else 0
        if deg:
            cf = np.polyfit(x, y, deg)
            keep = np.abs(y - np.polyval(cf, x)) <= 0.35
            if keep.sum() >= 2 * deg + 2:
                cf = np.polyfit(x[keep], y[keep], deg)
        else:
            cf = np.array([float(np.median(y))])
        fits[dye] = tuple(float(t) for t in cf)
    agree = sum(1 for dye, v in by_dye.items() for a, d in v if abs(d - np.polyval(fits[dye], a)) <= 0.35)
    if agree < 0.7 * len(alld):
        return None
    med = statistics.median(alld)
    out = {m: fits.get(chan[m], (med,)) for m in bins.bins}
    return out, med, agree, len(alld)


def call_sample(c: CE.CEFile, bins: CE.BinSet, st: ConvSettings, kit_name: Optional[str] = None) -> Profile:
    sh = sizing_shift(c, bins, st.threshold)
    if sh:
        shift, med, agree, n = sh
        bins = copy.deepcopy(bins)
        vals = []
        for m, bl in bins.bins.items():
            cf = shift[m]
            for b in bl:
                dv = float(np.polyval(cf, b.size))
                b.size += dv
                vals.append(dv)
            lo, hi = bins.ranges[m]
            bins.ranges[m] = (lo + float(np.polyval(cf, lo)), hi + float(np.polyval(cf, hi)))
        lo_, hi_ = min(vals), max(vals)
        c.notes.append(f"Sizing shift: the peaks are {lo_:+.2f} to {hi_:+.2f} bp (median {med:+.2f}) from the ladder bins "
                       f"({agree} of {n} clear peaks fit a per-dye curve), so most alleles would be called as '.x' microvariants. "
                       "The bins were moved accordingly for this sample - check against a ladder of the same run and capillary.")
    prof, _ = CE.call_alleles(c, bins, st.threshold)
    excl = _qc_exclude(c, kit_name)
    for p in c.peaks:
        if p.dye in excl and any(lo <= p.size <= hi for lo, hi in excl[p.dye]):
            p.marker, p.allele, p.status = "", "", "quality sensor"
    CE.apply_filters(c, c.peaks, bins, back=st.back_stutter, forward=st.forward_stutter, pullup=st.pullup,
                     minus_a=st.minus_a, marker_back=st.marker_stutter, double_back=st.double_back,
                     marker_forward=st.marker_forward)
    if not st.drop_ol:
        for p in c.peaks:
            if p.allele == "OL":
                p.status = "off-ladder (kept)"
    return CE.peaks_to_profile(c, c.peaks, list(bins.bins.keys()))


def convert_run(paths: List[str], settings: Optional[ConvSettings] = None, roles: Optional[Dict[str, str]] = None,
                labels: Optional[Dict[str, str]] = None, out_dir: Optional[str] = None,
                bins: Optional[CE.BinSet] = None, force_role: Optional[str] = None,
                bins_by_kit: Optional[Dict[str, CE.BinSet]] = None, taken_labels=None) -> ConvResult:
    """Convert all files of one run. ``roles`` / ``labels`` map file names or sample names to a role
    (evidence, victim, accused, reference, ladder, ignore) / CSV label; ``force_role`` gives every file
    that is not an allelic ladder the same role (the role chosen before import). Bins, in order of
    priority: ``bins`` (loaded by the user) > installed library bins (+ ladder offsets) > bins built from
    the ladder in this selection > ``bins_by_kit`` (bins of an earlier import in this session) >
    library bins without a ladder. Writes CSV files when out_dir is given; ``taken_labels`` are labels
    already in use (e.g. samples loaded earlier), so that new files get unique names."""
    st = settings or ConvSettings()
    items: List[ConvItem] = []
    for p in paths:
        items.extend(_load(p))
    if force_role:
        for it in items:
            if it.role != "ladder":
                it.role = force_role
    for it in items:
        key_opts = (os.path.basename(it.path), it.sample_name)
        for k in key_opts:
            if roles and k in roles:
                it.role = roles[k]
            if labels and k in labels:
                it.label = labels[k]
    report: List[str] = []
    # kit
    kit = st.kit
    ce_items = [i for i in items if i.ce is not None and not i.ce.protected]
    if not kit and ce_items:
        c0 = ce_items[0].ce
        md = c0.metadata
        kit = detect_kit(c0.dye_names.values(), md.get("Assay"), md.get("Dye set"), md.get("Results group / protocol"),
                         md.get("Analysis protocol"), md.get("Size standard"))
        report.append(f"Kit detected from the run information (assay {md.get('Assay') or '-'}, dye set "
                      f"{md.get('Dye set') or '-'}, size standard {md.get('Size standard') or '-'}): {kit}" if kit else
                      "Kit could not be detected from the run; choose the kit.")
    # size every CE file
    for it in ce_items:
        try:
            it.status = _size(it.ce, st, it.role == "ladder")
            CE.find_peaks_all(it.ce, st.ladder_threshold if it.role == "ladder" else st.threshold)
        except Exception as e:
            it.ce.sizing = None
            it.status = f"Sizing failed: {e}"
    for it in items:
        if it.ce is not None and it.ce.protected:
            it.status = it.ce.protected_reason
    # bins
    if bins is None and st.bins_path:
        bins = CE.load_bins(st.bins_path, st.panels_path)
        report.append(f"Bins loaded from {os.path.basename(st.bins_path)} ({len(bins.bins)} markers)")
    ladder = next((i for i in ce_items if i.role == "ladder" and i.ce.sizing is not None), None)
    lib = None
    lib_from_ladder = False
    if bins is None and st.use_library and kit:
        from . import binlib
        try:
            lib = binlib.get_bins(kit)
            lib_from_ladder = "ladder" in str((binlib.installed().get(kit) or {}).get("origin", ""))
        except Exception as e:
            report.append(f"Bins library entry for {kit} could not be read: {e}")
    lib_ref = lib            # kept to cross-check bins built from this run's ladder
    if lib is not None and lib_from_ladder and ladder is not None and kit in KIT_DEFS:
        lib = None          # library bins that GenoLR built from another ladder: this run's own ladder is better
    if bins is None and lib is not None and ladder is not None:
        bins = lib
        report.append(f"Bins from the bins/panels library: {lib.name} ({len(lib.bins)} markers)")
    if bins is None and ladder is None and bins_by_kit and kit in bins_by_kit:
        bins = bins_by_kit[kit]
        report.append(f"Bins of this session reused: {bins.name}")
    if bins is None and ladder is None and lib is not None:
        bins = lib
        report.append(f"Bins from the bins/panels library: {lib.name} ({len(lib.bins)} markers). No allelic ladder "
                      "in this selection: bins used without run-specific offsets - review calls near bin edges.")
    if bins is not None and ladder is not None:
        offs = CE.ladder_offsets(ladder.ce, bins)
        report.append("Bin offsets from the ladder: " + ", ".join(f"{m} {v:+.2f}" for m, v in offs.items()))
        ladder.status += " - used for bin offsets"
    elif bins is None and ladder is not None and kit in KIT_DEFS:
        try:
            bins, warns = bins_from_ladder(ladder.ce, kit, st)
            report.append(f"Bins built from the allelic ladder '{ladder.sample_name}' for {kit}: "
                          f"{len(bins.bins)} markers")
            report.extend(f"Ladder {ladder.sample_name}: {n}" for n in ladder.ce.notes if n.startswith("Sizing:"))
            if lib_ref is not None:
                # the library bins (verified against real ladders) are a better check than the published ranges:
                # keep a range / spacing warning only for markers that disagree with the library
                agree = {m for m in bins.bins if m in lib_ref.bins}
                fixed = repair_ladder_bins(bins, lib_ref)
                bad = {m for m, _ in fixed}
                warns = [w for w in warns if w.split(":")[0] not in (agree - bad)]
                report.extend(warns)
                for m, off in fixed:
                    report.append(f"{m}: the ladder peaks were assigned {off:+.2f} bp away from the library bins (probably a "
                                  f"missing or extra ladder peak); the library bins were used for {m} instead - check this ladder.")
            else:
                report.extend(warns)
            ladder.status += " - used to build the allele bins"
            ladder.ok = True
        except Exception as e:
            report.append(f"Ladder calibration failed: {e}")
    if bins is None and any(i.role not in ("ladder", "ignore") for i in ce_items):
        report.append("No allele bins: add the allelic ladder of the same run (file name containing 'ladder'), "
                      "or the GeneMapper Bins/Panels files, so that peaks can be named as alleles.")
    # call alleles
    for it in ce_items:
        if it.role in ("ladder", "ignore") or it.ce.sizing is None:
            continue
        if bins is None:
            it.status += " - no bins, alleles not called"
            continue
        it.profile = call_sample(it.ce, bins, st, kit)
        report.extend(f"{it.sample_name}: {n}" for n in it.ce.notes if n.startswith("Sizing"))
        warn = overload_warning(it)
        if warn:
            report.append(warn)
            if "OVERLOADED" in warn:
                it.status += " - OVERLOADED, review before LR"
        if ladder is not None and it is not ladder:
            d1 = (ladder.ce.metadata.get("Run date") or "")[:10]
            d2 = (it.ce.metadata.get("Run date") or "")[:10]
            if d1 and d2 and d1 != d2:
                report.append(f"{it.sample_name}: run date {d2} differs from the allelic ladder's ({d1}); the ladder may be "
                              "from another run - check the bins (offsets) or import the ladder of the same run.")
        it.profile.name = it.sample_name
        n = sum(1 for l in it.profile.loci.values() if l.alleles)
        it.ok = n > 0
        it.status += f" - {n} markers with alleles"
        if it.ce.recovered:
            it.status = "HID read - " + it.status
    res = ConvResult(items, kit, bins, report, out_dir)
    if out_dir:
        write_csvs(res, st, out_dir, taken_labels)
    return res


# ----------------------------------------------------------------------------- CSV output
def _out_marker(name: str, st: ConvSettings) -> str:
    k = canonical_marker(name)
    if k == "TH01":
        return "THO1" if st.th01_as_tho1 else "TH01"
    return OUT_NAME.get(k, name.replace(" ", ""))


def final_rows(prof: Profile, st: ConvSettings) -> List[Tuple[str, List[Tuple[str, Optional[float]]]]]:
    rows = {}
    names = []
    for k, loc in prof.loci.items():
        if st.autosomal_only and marker_type(loc.marker) != "A":
            continue
        nm = _out_marker(loc.marker, st)
        hs = loc.heights or [None] * len(loc.alleles)
        calls = sorted(zip(loc.alleles, hs), key=lambda t: (allele_numeric(t[0]) is None, allele_numeric(t[0]) or 0, t[0]))
        rows[nm] = calls
        names.append(nm)
    order = []
    for m in st.marker_order:
        nm = _out_marker(m, st)
        if nm in rows and nm not in order:
            order.append(nm)
    order += [m for m in names if m not in order]
    return [(m, rows[m]) for m in order]


def csv_alleles(label: str, rows, reference: bool, min_cols: int = 4) -> str:
    K = 2 if reference else max(min_cols, max((len(c) for _, c in rows), default=0))
    if reference:
        K = max(2, max((len(c) for _, c in rows), default=0))
    out = [",".join(["SampleName", "Marker"] + [f"Allele{i}" for i in range(1, K + 1)])]
    for m, calls in rows:
        al = [a for a, _ in calls]
        if reference and len(al) == 1:
            al = [al[0], al[0]]
        out.append(",".join([label, m] + [al[i] if i < len(al) else "" for i in range(K)]))
    return "\n".join(out) + "\n"


def csv_continuous(label: str, rows, min_cols: int = 6) -> str:
    K = max(min_cols, max((len(c) for _, c in rows), default=0))
    hdr = ["SampleName", "Marker"]
    for i in range(1, K + 1):
        hdr += [f"Allele{i}", f"Height{i}"]
    out = [",".join(hdr)]
    for m, calls in rows:
        line = [label, m]
        for i in range(K):
            if i < len(calls):
                a, h = calls[i]
                line += [a, "" if h is None else str(int(round(h)))]
            else:
                line += ["", ""]
        out.append(",".join(line))
    return "\n".join(out) + "\n"


def write_csvs(res: ConvResult, st: ConvSettings, out_dir: str, taken_labels=None) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    usable = [i for i in res.items if i.ok and i.profile is not None and i.role not in ("ladder", "ignore")]
    for i in usable:
        i.label = re.sub(r"[,\s]+", "_", i.label or ROLE_LABEL.get(i.role, "Sample"))
    taken = set(taken_labels or ())
    written = []
    for i in usable:
        base, lab, k = i.label, i.label, 2
        while lab in taken:            # Mixture, Mixture2, Mixture3 ...
            lab = f"{base}{k}"; k += 1
        taken.add(lab)
        i.label = lab
        ref = i.role != "evidence"
        rows = final_rows(i.profile, st)
        f1 = os.path.join(out_dir, f"{lab}_Autosomal.csv")
        with open(f1, "w", newline="", encoding="utf-8") as fh:
            fh.write(csv_alleles(lab, rows, ref, st.min_cols_evidence))
        i.files = [f1]
        if not ref or st.continuous_for_references:
            f2 = os.path.join(out_dir, f"Continuous_{lab}_{'Reference' if ref else 'Evidence'}.csv")
            with open(f2, "w", newline="", encoding="utf-8") as fh:
                fh.write(csv_continuous(lab, rows, st.min_cols_continuous))
            i.files.append(f2)
        written += i.files
        if i.ce is not None:
            CE.write_peak_table(os.path.join(out_dir, f"PeakTable_{lab}.csv"), i.ce)
    for i in res.items:          # sized runs without allele calls: peak table (bp, RFU) for manual review
        if i not in usable and i.ce is not None and i.ce.sizing is not None and i.role != "ignore":
            nm = re.sub(r"[^\w.-]+", "_", i.sample_name)
            CE.write_peak_table(os.path.join(out_dir, f"PeakTable_{nm}.csv"), i.ce)
    import datetime
    with open(os.path.join(out_dir, "Conversion_report.txt"), "a", encoding="utf-8") as fh:
        fh.write(f"===== CE -> CSV conversion {datetime.datetime.now().isoformat(timespec='seconds')} =====\n"
                 + "\n".join(res.report) + "\n")
        for i in res.items:
            fh.write(f"{os.path.basename(i.path)} | {i.sample_name} | {i.role} | {i.label} | {i.status}\n")
        fh.write("\n")
    res.files = written
    res.out_dir = out_dir
    return written


def profile_for_analysis(item: ConvItem, st: ConvSettings) -> Profile:
    """Profile as written to the CSV (autosomal markers, laboratory marker names), for direct use in a case."""
    prof = Profile(item.label or item.sample_name)
    for m, calls in final_rows(item.profile, st):
        hs = [h for _, h in calls]
        prof.loci[canonical_marker(m)] = LocusObservation(
            m, [a for a, _ in calls], [float(h) for h in hs] if all(h is not None for h in hs) else None)
    return prof


# ----------------------------------------------------------------------------- reference genotypes
def _back_stutter_pos(tall: str, small: str) -> bool:
    """True when ``small`` is one repeat below ``tall`` (n-1, where back stutter appears)."""
    a, b = allele_numeric(tall), allele_numeric(small)
    return a is not None and b is not None and abs((a - b) - 1.0) < 1e-6


def suggest_reference_alleles(loc: LocusObservation, het_balance: float = 0.30, n_max: int = 2,
                              het_nonstutter: Optional[float] = None) -> List[str]:
    """Alleles to keep for a single-source reference: the highest peak, plus the second highest when it is
    at least ``het_balance`` x the highest (heterozygote), else a homozygote. With ``het_nonstutter`` (e.g.
    0.30 with het_balance 0.40) a second peak between the two limits is still kept when it is not one repeat
    below the highest peak (a back-stutter position cannot explain a peak of that size elsewhere)."""
    hs = loc.heights or [0.0] * len(loc.alleles)
    order = sorted(zip(loc.alleles, hs), key=lambda t: -(t[1] or 0.0))
    keep = [order[0][0]]
    if n_max >= 2 and len(order) > 1:
        h1, h2 = (order[0][1] or 0.0), (order[1][1] or 0.0)
        if h2 >= het_balance * h1 or (het_nonstutter is not None and h2 >= het_nonstutter * h1
                                      and not _back_stutter_pos(order[0][0], order[1][0])):
            keep.append(order[1][0])
    return keep


def overloaded_loci(prof: Profile, het_balance: Optional[float] = None) -> List[str]:
    """Marker keys where a reference profile has more than two alleles; with ``het_balance``, also loci with
    two alleles whose smaller peak is below that fraction of the larger (probably an artefact)."""
    out = []
    for k, l in prof.loci.items():
        n = len(set(l.alleles))
        if n > 2:
            out.append(k)
        elif het_balance and n == 2 and l.heights and len(l.heights) == 2 and max(l.heights) > 0 \
                and min(l.heights) < het_balance * max(l.heights):
            out.append(k)
    return out


def apply_allele_choice(prof: Profile, choice: Dict[str, List[str]]) -> Profile:
    """Keep only the chosen alleles (with their heights) at the markers in ``choice``."""
    for k, keep in choice.items():
        loc = prof.loci.get(k)
        if loc is None or not keep:
            continue
        hs = loc.heights or [None] * len(loc.alleles)
        pairs = [(a, h) for a, h in zip(loc.alleles, hs) if a in keep]
        if not pairs:
            continue
        loc.alleles = [a for a, _ in pairs]
        loc.heights = [h for _, h in pairs] if loc.heights is not None else None
    return prof


def resolve_reference(prof: Profile, het_balance: float = 0.30, n_max: int = 2,
                      het_nonstutter: Optional[float] = None) -> Dict[str, List[str]]:
    """Automatic choice for every overloaded locus (highest 1-2 peaks); applied in place, returned."""
    choice = {k: suggest_reference_alleles(prof.loci[k], het_balance, n_max, het_nonstutter)
              for k in overloaded_loci(prof, het_balance)}
    apply_allele_choice(prof, choice)
    return choice
