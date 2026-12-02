"""
Bins & panels library: GeneMapper ID-X Bins / Panels files installed once per kit and used
automatically (one-click conversion, EPG allele calling) whenever that kit is detected.

The files themselves are the manufacturers' (Thermo Fisher, Promega, QIAGEN) and are not
distributed with GenoLR; they are downloaded by the laboratory from the manufacturer or exported
from GeneMapper ID-X (Panel Manager > Export Panels / Export Bin Set).

Library folder: ``~/.genolr/binlib`` (override with the environment variable GENOLR_HOME).
One sub-folder per kit holds the original files and ``meta.json``.

Built-in starter bins (``genolr/binlib_builtin``) are bins that GenoLR built from allelic ladder runs
(not manufacturer files). They are copied into the library the first time it is used, only for kits
that have no entry yet, so a laboratory's own installed bins are never replaced. Every run imported
together with its allelic ladder is still called with bins built from that ladder.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

from . import ce as CE
from .kits import KITS

_ALIASES = [  # (regex on panel / file name, GenoLR kit name)
    (r"global\s*_?filer", "GlobalFiler / GlobalFiler Express"),
    (r"veri\s*_?filer.*plus|vfp", "VeriFiler Plus"),
    (r"identifiler.*plus", "Identifiler Plus"),
    (r"ngm.*select", "NGM SElect"),
    (r"y\s*_?filer.*plus", "Yfiler Plus"),
    (r"fusion.*6c|fusion_?6", "PowerPlex Fusion 6C"),
    (r"fusion", "PowerPlex Fusion"),
    (r"powerplex.*21|pp21", "PowerPlex 21"),
    (r"versaplex.*27|27py", "VersaPlex 27PY"),
    (r"y23", "PowerPlex Y23"),
    (r"24\s*_?plex", "Investigator 24plex QS / GO!"),
    (r"argus.*x.?12|x-?12", "Investigator Argus X-12 QS"),
]


BUILTIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "binlib_builtin")
BUILTIN = [  # kit, file, origin
    ("PowerPlex Fusion 6C", "GenoLR_PowerPlex_Fusion_6C_Bins.csv",
     "built-in: built by GenoLR from a PowerPlex Fusion 6C allelic ladder (3500, POP-4, WEN ILS 500)"),
    ("VeriFiler Plus", "GenoLR_VeriFiler_Plus_Bins.csv",
     "built-in: built by GenoLR from a VeriFiler Plus allelic ladder (3500, POP-4, GS600 LIZ v2)"),
]
_seeded = False


def seed_builtin(force: bool = False) -> List[str]:
    """Copy the built-in starter bins into the library for kits without an entry (all kits if ``force``
    is set for that kit by the user: 'Restore built-in'). Returns the kits added."""
    global _seeded
    added = []
    h = home()
    for kit, fn, origin in BUILTIN:
        src = os.path.join(BUILTIN_DIR, fn)
        d = os.path.join(h, _slug(kit))
        if not os.path.exists(src) or (os.path.exists(os.path.join(d, "meta.json")) and not force):
            continue
        try:
            b = CE.load_bins(src)
            meta = install_binset(b, kit, fn)
            meta["origin"] = origin
            meta["builtin"] = True
            with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
            added.append(kit)
        except Exception:
            pass
    _seeded = True
    return added


def kit_status(kit: str, inst: Optional[Dict[str, dict]] = None) -> str:
    """How GenoLR gets the bins of a kit: 'installed', 'built-in', 'from ladder' (built automatically from
    the allelic ladder of each run) or 'needs files' (install the manufacturer's Bins/Panels files or
    build them once from a ladder run with a panel file)."""
    from .kits import KIT_DEFS
    m = (inst if inst is not None else installed()).get(kit)
    if m:
        return "built-in" if m.get("builtin") else "installed"
    return "from ladder" if kit in KIT_DEFS else "needs files"


def home() -> str:
    base = os.environ.get("GENOLR_HOME") or os.path.join(os.path.expanduser("~"), ".genolr")
    h = os.path.join(base, "binlib")
    old = os.path.join(os.path.expanduser("~"), ".arlrmix", "binlib")      # library of the former name (ARLRmix)
    if not os.environ.get("GENOLR_HOME") and not os.path.isdir(h) and os.path.isdir(old):
        try:
            shutil.copytree(old, h)
        except OSError:
            return old
    return h


def kit_for_panel(name: str) -> Optional[str]:
    n = (name or "").lower()
    for rx, kit in _ALIASES:
        if re.search(rx, n):
            return kit
    norm = re.sub(r"[^a-z0-9]", "", n)
    for k in KITS:
        kk = re.sub(r"[^a-z0-9]", "", k.split("/")[0].lower())
        if kk and kk in norm:
            return k
    return None


def _slug(kit: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", kit).strip("_")


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def install(bins_path: str, panels_path: Optional[str] = None, kit: Optional[str] = None,
            panel: Optional[str] = None) -> List[dict]:
    """Install bins (+ panels). Each panel of the file whose kit can be recognised (or the chosen
    ``kit`` / ``panel``) is stored. Returns the meta records written."""
    sets = CE.read_bins_panels(bins_path, panels_path)
    chosen: List[Tuple[str, str]] = []           # (panel, kit)
    if panel:
        b = CE.load_bins(bins_path, panels_path, panel)
        chosen = [(b.name, kit or kit_for_panel(b.name) or kit_for_panel(os.path.basename(bins_path)) or "")]
    elif kit:
        cand = [nm for nm in sets if kit_for_panel(nm) == kit] or \
               [max(sets, key=lambda nm: len(sets[nm].bins))]
        chosen = [(cand[0], kit)]
    else:
        for nm in sets:
            k = kit_for_panel(nm) or (kit_for_panel(os.path.basename(bins_path)) if len(sets) == 1 else None)
            if k and k not in [c[1] for c in chosen]:
                chosen.append((nm, k))
    if not chosen or not all(k for _, k in chosen):
        raise ValueError("The kit of these bins could not be recognised from the panel names "
                         f"({', '.join(sets)}); choose the kit.")
    out = []
    for pnl, k in chosen:
        d = os.path.join(home(), _slug(k))
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        bdst = os.path.join(d, os.path.basename(bins_path))
        shutil.copy2(bins_path, bdst)
        pdst = None
        if panels_path:
            pdst = os.path.join(d, os.path.basename(panels_path))
            if os.path.abspath(pdst) != os.path.abspath(bdst):
                shutil.copy2(panels_path, pdst)
        b = CE.load_bins(bdst, pdst, pnl)
        n_real = sum(1 for bl in b.bins.values() for x in bl if not x.virtual)
        meta = {"kit": k, "panel": pnl, "bins_file": os.path.basename(bdst),
                "panels_file": os.path.basename(pdst) if pdst else None,
                "markers": list(b.bins), "n_markers": len(b.bins), "n_bins": n_real,
                "has_panels": bool(pdst), "installed": datetime.datetime.now().isoformat(timespec="seconds"),
                "sha256_bins": _sha(bdst), "sha256_panels": _sha(pdst) if pdst else None,
                "source": os.path.abspath(bins_path)}
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        out.append(meta)
    return out


def install_binset(bins: CE.BinSet, kit: str, source: str = "") -> dict:
    """Store bins built by GenoLR (e.g. from the allelic ladder of a run) as the library bins of ``kit``."""
    d = os.path.join(home(), _slug(kit))
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    fn = f"GenoLR_{_slug(kit)}_Bins.csv"
    CE.save_bins_csv(bins, os.path.join(d, fn))
    n_real = sum(1 for bl in bins.bins.values() for x in bl if not x.virtual)
    meta = {"kit": kit, "panel": fn, "bins_file": fn, "panels_file": None, "markers": list(bins.bins),
            "n_markers": len(bins.bins), "n_bins": n_real, "has_panels": True,
            "installed": datetime.datetime.now().isoformat(timespec="seconds"),
            "sha256_bins": _sha(os.path.join(d, fn)), "sha256_panels": None,
            "source": source or bins.name, "origin": "built by GenoLR from an allelic ladder run"}
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def _is_bins_file(path: str) -> bool:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.read(20000).lower()
    except OSError:
        return False
    return "marker name" in head or ("marker" in head and "size" in head and "allele" in head and "," in head)


def _is_panels_file(path: str) -> bool:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            head = fh.read(20000)
    except OSError:
        return False
    return bool(re.search(r"^Panel\t", head, re.M)) or ("Kit type" in head and "Marker Name" not in head)


def import_folder(folder: str) -> Tuple[List[dict], List[str]]:
    """Install every GeneMapper Bins file found in ``folder`` (recursively), each paired with the Panels
    file of the same name stem (``..._Bins_...`` / ``..._Panels_...``) or any Panels file covering its markers."""
    files = []
    for root, _, fs in os.walk(folder):
        for f in fs:
            if f.lower().endswith((".txt", ".csv")):
                files.append(os.path.join(root, f))
    bins_files = [f for f in files if _is_bins_file(f)]
    panel_files = [f for f in files if f not in bins_files and _is_panels_file(f)]
    done, msgs = [], []
    for bf in bins_files:
        stem = re.sub(r"bins?", "", os.path.basename(bf), flags=re.I).lower()
        pf = next((p for p in panel_files if re.sub(r"panels?", "", os.path.basename(p), flags=re.I).lower() == stem), None)
        if pf is None:
            try:
                markers = set(CE.load_bins(bf).bins)
                pf = next((p for p in panel_files if markers & set(_panel_markers(p))), None)
            except Exception:
                pf = None
        try:
            recs = install(bf, pf)
            done += recs
            msgs += [f"Installed {r['kit']}: panel {r['panel']} ({r['n_markers']} markers, {r['n_bins']} bins)"
                     f"{'' if r['has_panels'] else ' - no Panels file found (dye colours assumed blue)'}" for r in recs]
        except Exception as e:
            msgs.append(f"{os.path.basename(bf)}: {e}")
    if not bins_files:
        msgs.append("No GeneMapper Bins files found in the folder.")
    return done, msgs


def _panel_markers(path: str) -> List[str]:
    out = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            p = line.split("\t")
            if len(p) >= 2 and p[1].strip().upper() in CE.COLOUR_TO_DYE:
                out.append(p[0].strip())
    return out


def installed() -> Dict[str, dict]:
    out = {}
    h = home()
    if not _seeded and not os.environ.get("GENOLR_NO_BUILTIN_BINS"):
        seed_builtin()
    if not os.path.isdir(h):
        return out
    for d in sorted(os.listdir(h)):
        mp = os.path.join(h, d, "meta.json")
        if os.path.exists(mp):
            try:
                with open(mp, encoding="utf-8") as fh:
                    m = json.load(fh)
                m["folder"] = os.path.join(h, d)
                out[m["kit"]] = m
            except Exception:
                pass
    return out


def get_bins(kit: str) -> Optional[CE.BinSet]:
    m = installed().get(kit)
    if not m:
        return None
    b = CE.load_bins(os.path.join(m["folder"], m["bins_file"]),
                     os.path.join(m["folder"], m["panels_file"]) if m.get("panels_file") else None, m["panel"])
    b.name = f"{kit} - {m['panel']} (bins library)"
    return b


def remove(kit: str) -> bool:
    m = installed().get(kit)
    if not m:
        return False
    shutil.rmtree(m["folder"])
    return True
