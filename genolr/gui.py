"""
GenoLR desktop application (Tkinter).

    python -m genolr.gui        or   genolr-gui

Layout: header bar, colour tool-bar, case explorer on the left, tabbed work
area, status bar.  The window is sized to fit the screen (laptop friendly).
All calculations are delegated to the genolr engine (same numbers as the
command line); long calculations run in a background thread.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import collections
import os
import queue
import threading
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

from . import __version__
from . import analysis
from .data import (FrequencyTable, Profile, LocusObservation, read_profiles_csv, write_profiles_csv,
                   canonical_marker, format_allele)
from .validation import fmt_lr, verbal

# ---------------------------------------------------------------- palette
C_HEAD = "#0b4f4a"      # deep teal header
C_HEAD2 = "#9be7d8"
C_BG = "#eef4f3"        # window background
C_PANEL = "#ffffff"
C_SIDE = "#f6faf9"
C_TEXT = "#16302d"
C_MUTED = "#5b6f6c"
C_LINE = "#cfdedb"
ACCENTS = {"teal": "#0f766e", "indigo": "#4f46e5", "amber": "#d97706", "rose": "#e11d48", "green": "#16a34a",
           "sky": "#0284c7", "violet": "#7c3aed", "slate": "#475569", "orange": "#ea580c", "cyan": "#0891b2",
           "pink": "#db2777", "lime": "#65a30d"}
FONT = ("Segoe UI", 9)
FONT_B = ("Segoe UI", 9, "bold")
FONT_H = ("Segoe UI", 11, "bold")
FONT_BIG = ("Segoe UI", 18, "bold")
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".genolr_settings.json")
HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")


@dataclass
class Sample:
    name: str
    profile: Profile
    role: str = "evidence"           # evidence | reference
    source: str = ""
    ce: object = None                # CEFile when imported from .fsa/.hid
    calls: list = field(default_factory=list)


def CE_peaks_profile(smp, bins):
    from . import ce as CE
    prof = CE.peaks_to_profile(smp.ce, smp.ce.peaks, list(bins.bins) if bins else None)
    prof.name = smp.name
    return prof


REL_LABELS = {"unrelated": "unrelated", "full sibling": "full_sibling", "parent / child": "parent_child",
              "half sibling": "half_sibling", "grandparent / grandchild": "grandparent_grandchild",
              "uncle-aunt / nephew-niece": "uncle_aunt_nephew_niece", "first cousin": "first_cousin"}


def build_config(state: dict) -> dict:
    """Analysis configuration from the GUI state (pure function, unit-tested)."""
    hp = [r["name"] for r in state["references"] if r.get("in_hp")]
    hd = [r["name"] for r in state["references"] if r.get("in_hd")]
    return {
        "case_id": state.get("case_id", ""),
        "lab": state.get("lab", {}),
        "hp": {"contributors": hp, "unknowns": int(state.get("hp_unknowns", 0))},
        "hd": {"contributors": hd, "unknowns": int(state.get("hd_unknowns", 1)),
               "relative_of": (state.get("hd_relative_of") or None)
               if REL_LABELS.get(state.get("hd_relationship", "unrelated"), "unrelated") != "unrelated" else None,
               "relationship": REL_LABELS.get(state.get("hd_relationship", "unrelated"), "unrelated")},
        "theta": float(state.get("theta", 0.01)),
        "theta_conditioning": {"POI only (LRmix convention)": "poi", "contributors only": "none"}.get(
            state.get("theta_mode", "all typed persons"), "all"),
        "analytical_threshold": float(state.get("at", 50)),
        "qualitative": {"run": bool(state.get("run_qual", True)), "dropout": float(state.get("dropout", 0.1)),
                        "dropin": float(state.get("dropin", 0.05)), "mle": True, "per_contributor": True, "sensitivity": True,
                        "dropout_simulation": bool(state.get("dropout_sim", False)), "n_sim": 500},
        "continuous": {"run": bool(state.get("run_cont", True)), "dropin": float(state.get("dropin", 0.05)),
                       "lambda": float(state.get("lambda", 0.01)), "stutter": bool(state.get("stutter", False)),
                       "forward_stutter": bool(state.get("forward_stutter", False)),
                       "degradation": bool(state.get("degradation", False)), "kit_file": state.get("kit_file") or None,
                       "n_starts": int(state.get("n_starts", 6))},
        "validation": {"non_contributor_n": 0, "mcmc_iter": 0},
        "bayesian": {"run": bool(state.get("run_bayes", False)), "n_iter": int(state.get("mcmc_iter", 2000)),
                     "n_chains": int(state.get("mcmc_chains", 3)), "is_draws": int(state.get("is_draws", 2000))},
    }


# ---------------------------------------------------------------- small widgets
class Scrollable(tk.Frame):
    """Vertically scrollable frame (keeps tall panels usable on small screens)."""

    def __init__(self, parent, bg=C_PANEL, **kw):
        super().__init__(parent, bg=bg, **kw)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.inner.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.inner.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


def card(parent, title, color=ACCENTS["teal"]):
    """White panel with a coloured title strip."""
    outer = tk.Frame(parent, bg=C_PANEL, highlightbackground=C_LINE, highlightthickness=1)
    strip = tk.Frame(outer, bg=color, height=24)
    strip.pack(fill="x")
    tk.Label(strip, text=title, bg=color, fg="white", font=FONT_B, anchor="w", padx=8).pack(fill="x", ipady=2)
    body = tk.Frame(outer, bg=C_PANEL, padx=8, pady=6)
    body.pack(fill="both", expand=True)
    return outer, body


def cbutton(parent, text, color, cmd, width=None, big=False):
    b = tk.Button(parent, text=text, command=cmd, bg=color, fg="white", activebackground=_shade(color, -25),
                  activeforeground="white", relief="flat", bd=0, cursor="hand2",
                  font=("Segoe UI", 10, "bold") if big else FONT_B, padx=10, pady=5 if big else 3)
    if width:
        b.configure(width=width)
    b.bind("<Enter>", lambda e: b.configure(bg=_shade(color, -18)))
    b.bind("<Leave>", lambda e: b.configure(bg=color))
    return b


def _shade(hexcol, pct):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    f = (100 + pct) / 100
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c * f))) for c in (r, g, b))


class Tile(tk.Frame):
    """Tool-bar tile: coloured rounded icon with a short glyph and a caption."""

    def __init__(self, parent, glyph, caption, color, cmd):
        super().__init__(parent, bg=C_BG, cursor="hand2")
        self.cv = tk.Canvas(self, width=40, height=34, bg=C_BG, highlightthickness=0)
        self.cv.pack(pady=(3, 0))
        self.color = color
        self._draw(color)
        self.cv.create_text(20, 17, text=glyph, fill="white", font=("Segoe UI", 9, "bold"), tags="g")
        lab = tk.Label(self, text=caption, bg=C_BG, fg=C_TEXT, font=("Segoe UI", 8), justify="center")
        lab.pack(padx=3, pady=(1, 3))
        for w in (self, self.cv, lab):
            w.bind("<Button-1>", lambda e: cmd())
            w.bind("<Enter>", lambda e: self._hover(True))
            w.bind("<Leave>", lambda e: self._hover(False))

    def _draw(self, col):
        self.cv.delete("bg")
        r, x0, y0, x1, y1 = 7, 2, 1, 38, 33
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r,
               x0, y0 + r, x0, y0]
        self.cv.create_polygon(pts, smooth=True, fill=col, outline="", tags="bg")
        self.cv.tag_lower("bg")

    def _hover(self, on):
        self.configure(bg="#dcebe8" if on else C_BG)
        self.cv.configure(bg="#dcebe8" if on else C_BG)
        for w in self.winfo_children():
            if isinstance(w, tk.Label):
                w.configure(bg="#dcebe8" if on else C_BG)


class PlotPanel(tk.Frame):
    """Matplotlib figure embedded in Tk, with zoom/pan tool-bar."""

    def __init__(self, parent, figsize=(8, 3.2)):
        super().__init__(parent, bg=C_PANEL)
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.fig = Figure(figsize=figsize, dpi=96, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        tb = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def new(self, nrows=1, ncols=1, **kw):
        self.fig.clear()
        axes = self.fig.subplots(nrows, ncols, **kw)
        return axes

    def draw(self):
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()


def tree(parent, cols, widths=None, height=8, headings=None):
    fr = tk.Frame(parent, bg=C_PANEL)
    tv = ttk.Treeview(fr, columns=cols, show="headings", height=height)
    for i, c in enumerate(cols):
        tv.heading(c, text=(headings or cols)[i])
        tv.column(c, width=(widths[i] if widths else 100), anchor="center", stretch=True)
    ys = ttk.Scrollbar(fr, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=ys.set)
    tv.pack(side="left", fill="both", expand=True)
    ys.pack(side="right", fill="y")
    tv.tag_configure("odd", background="#f3f8f7")
    tv.tag_configure("good", foreground="#15803d")
    tv.tag_configure("bad", foreground="#be123c")
    return fr, tv


def fill(tv, rows):
    tv.delete(*tv.get_children())
    for i, r in enumerate(rows):
        tags = ("odd",) if i % 2 else ()
        if isinstance(r, tuple) and len(r) == 2 and isinstance(r[1], str) and r[1] in ("good", "bad"):
            r, extra = r
            tags = tags + (extra,)
        tv.insert("", "end", values=r, tags=tags)


# ======================================================================
from .shortcut import APP_ID


def _set_windows_app_id():
    """Windows groups task-bar buttons by 'AppUserModelID'. Without one the window belongs to python(w).exe
    and the task bar shows the Python icon. With its own ID the task bar uses the GenoLR window icon."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:
            pass


class App(tk.Tk):
    def __init__(self):
        _set_windows_app_id()                       # must come before the first window is created
        super().__init__(className="GenoLR")        # Linux: matches StartupWMClass of the menu entry
        from . import __build__
        self.title(f"GenoLR {__version__} (build {__build__})  |  Forensic DNA probabilistic genotyping")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1440, sw - 40), min(800, sh - 100)          # fits laptop screens incl. task-bar
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+10")
        self.minsize(1080, 620)
        self.configure(bg=C_BG)
        self._set_icon()
        self.bind_all("<F1>", lambda e: self.shortcuts_help())
        self.settings = self._load_settings()
        self.samples: "OrderedDict[str, Sample]" = OrderedDict()
        self.freq_path = ""
        self.freq_embedded: Optional[dict] = None
        self.bins = None
        self._user_bins = None            # bins loaded explicitly by the user (toolbar / library 'use')
        self._bins_cache = {}             # kit -> bins built or used in this session
        self._csv_dirs = {}               # run folder -> CSV output folder of this session
        self.v_imp_role = tk.StringVar(value="evidence")
        self.v_ref_auto = tk.BooleanVar(value=False)   # references: keep the highest 1-2 peaks without asking
        self.v_het = tk.StringVar(value="40")          # 2nd peak kept if >= this % of the highest ...
        self.v_het2 = tk.StringVar(value="30")         # ... or >= this % when not one repeat below it (not back stutter)
        self.v_ev_rfu = tk.StringVar(value="50")       # evidence: peaks below this are filtered before the LR
        self._after_lr = None                          # action after the LR (one-click report)
        self.result = None
        self.result_cfg = None
        self.match_result = None
        self.bayes_result = None
        self.nc_result = None
        self.q = queue.Queue()
        self.busy = False
        self._vars()
        self._style()
        self._menu()
        self._header()
        self._toolbar()
        self._statusbar()          # packed before the body so it is never squeezed off-screen
        self._body()
        self._update_import_status()
        self.after(120, self._poll)
        self.after(1000, self._clock)
        self.after(1500, self._offer_shortcut)

    # ------------------------------------------------------------ setup
    def _vars(self):
        S = lambda v: tk.StringVar(value=v)
        B = lambda v: tk.BooleanVar(value=v)
        self.v = {
            "case_id": S("CASE-" + datetime.date.today().strftime("%Y%m%d")), "description": S(""),
            "theta": S("0.01"), "theta_mode": S("all typed persons"), "at": S("50"), "dropout": S("0.10"), "dropin": S("0.05"), "lambda": S("0.01"),
            "min_freq": S("0.001"), "hp_unknowns": S("0"), "hd_unknowns": S("1"), "n_starts": S("6"),
            "kit_file": S(""), "evidence": S(""), "analysis_type": S("mixture"),
            "mcmc_iter": S("2000"), "mcmc_chains": S("3"), "is_draws": S("2000"),
            "nc_n": S("200"), "nc_model": S("qualitative"), "ms_n": S("2"), "ms_model": S("qualitative"),
            "stutter_pct": S("15"), "db_file": S(os.path.join(os.path.expanduser("~"), "GenoLR_database.csv")),
            "db_model": S("qualitative"), "db_category": S("Accused"),
            "kit": S("GlobalFiler / GlobalFiler Express"), "freq_choice": S(""), "size_std": S("Auto"),
            "ce_min_height": S("50"), "y_db": S(""), "y_theta": S("0"), "x_freq": S(""), "x_sex": S("auto"),
            "x_ref": S(""), "dec_threshold": S("0.95"), "noc_max": S("4"),
            "hd_relationship": S("unrelated"), "hd_relative_of": S(""), "replicates": S(""),
        }
        self.b = {"normalize": B(False), "run_qual": B(True), "run_cont": B(True), "stutter": B(False),
                  "forward_stutter": B(False), "degradation": B(False), "dropout_sim": B(False), "run_bayes": B(False)}
        self.ref_flags: Dict[str, Dict[str, tk.BooleanVar]] = {}
        self.ms_cond: Dict[str, tk.BooleanVar] = {}
        self.dye_vars = {d: B(True) for d in range(1, 9)}
        from .kits import load_kits
        self.kits = load_kits()
        self.freq_meta = {}
        self.noc_result = None
        self.y_result = None
        self.x_result = None
        self.calibration_warnings = []

    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", font=FONT, background=C_PANEL)
        st.configure("TNotebook", background=C_BG, borderwidth=0, tabmargins=(2, 2, 2, 0))
        st.configure("TNotebook.Tab", padding=(10, 4), background="#d7e7e4", foreground=C_TEXT, font=FONT_B)
        st.map("TNotebook.Tab", background=[("selected", ACCENTS["teal"])], foreground=[("selected", "white")])
        st.configure("Treeview", rowheight=21, font=FONT, fieldbackground="white", background="white")
        st.configure("Treeview.Heading", font=FONT_B, background="#d9ebe7", foreground=C_TEXT, relief="flat")
        st.map("Treeview", background=[("selected", "#99d5cb")], foreground=[("selected", C_TEXT)])
        st.configure("TCheckbutton", background=C_PANEL, font=FONT)
        st.configure("TRadiobutton", background=C_PANEL, font=FONT)
        st.configure("Side.Treeview", rowheight=21, background=C_SIDE, fieldbackground=C_SIDE)
        st.configure("TCombobox", padding=2)
        st.configure("TEntry", padding=2)

    def _menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="New case", command=self.new_case)
        f.add_command(label="Open casework...", command=self.open_casework)
        f.add_command(label="Save casework...", command=self.save_casework)
        f.add_separator()
        f.add_command(label="Import profiles (CSV / TXT)...", command=self.import_profiles)
        f.add_command(label="Quick import as Evidence (.hid / .fsa -> CSV)...", command=lambda: self.one_click_ce("evidence"))
        f.add_command(label="Quick import as Victim (.hid / .fsa -> CSV)...", command=lambda: self.one_click_ce("victim"))
        f.add_command(label="Quick import as Accused (.hid / .fsa -> CSV)...", command=lambda: self.one_click_ce("accused"))
        f.add_command(label="Quick import allelic ladder / whole run (auto roles)...", command=lambda: self.one_click_ce("auto"))
        f.add_command(label="Import CE files (.fsa / .hid)...", command=self.import_ce)
        f.add_command(label="Load frequency table...", command=self.load_frequencies)
        f.add_command(label="Load bins / panels (allele calling)...", command=self.load_bins)
        f.add_command(label="Load allelic ladder (.fsa)...", command=self.load_ladder)
        f.add_separator()
        f.add_command(label="Load demo case", command=self.load_demo)
        f.add_separator()
        f.add_command(label="Exit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        a = tk.Menu(m, tearoff=0)
        a.add_command(label="Calculate LR", command=self.run_lr)
        a.add_command(label="Match statistics (all references)", command=self.run_match)
        a.add_command(label="Bayesian MCMC", command=self.run_bayes)
        a.add_command(label="Non-contributor test", command=self.run_nc)
        a.add_command(label="Sensitivity analysis", command=self.run_sensitivity)
        m.add_cascade(label="Analysis", menu=a)
        t = tk.Menu(m, tearoff=0)
        t.add_command(label="Laboratory & officer settings...", command=self.edit_settings)
        t.add_command(label="Export selected sample as CSV...", command=self.export_sample)
        t.add_command(label="STR Profile Converter (browser version)...", command=self.open_browser_converter)
        t.add_command(label="Bins & panels library (all kits)...", command=self.bins_library)
        t.add_command(label="Reference alleles: choose genotype (>2 alleles at a locus)...", command=self.resolve_reference_alleles)
        m.add_cascade(label="Tools", menu=t)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Keyboard and mouse shortcuts   F1", command=self.shortcuts_help)
        h.add_command(label="Quick guide", command=self.quick_guide)
        h.add_command(label="Create desktop shortcut", command=self.make_shortcut)
        h.add_command(label="About GenoLR", command=lambda: messagebox.showinfo(
            "About", f"GenoLR {__version__}\nOpen-source probabilistic genotyping in Python\n"
                     "Semi-continuous and continuous models,\nBayesian MCMC, match statistics, CE import."))
        m.add_cascade(label="Help", menu=h)
        self.config(menu=m)

    def _header(self):
        hd = tk.Frame(self, bg=C_HEAD, height=46)
        hd.pack(fill="x")
        hd.pack_propagate(False)
        logo = tk.Canvas(hd, width=34, height=34, bg=C_HEAD, highlightthickness=0)
        logo.pack(side="left", padx=(10, 6), pady=6)
        for i, c in enumerate(("#34d399", "#60a5fa", "#fbbf24", "#f87171")):
            logo.create_rectangle(4 + i * 7, 26 - (i + 1) * 5, 9 + i * 7, 30, fill=c, outline="")
        box = tk.Frame(hd, bg=C_HEAD)
        box.pack(side="left")
        self.lbl_lab = tk.Label(box, text=self.settings.get("lab", "") or "GenoLR", bg=C_HEAD, fg="white", font=FONT_H, anchor="w")
        self.lbl_lab.pack(anchor="w")
        tk.Label(box, text=f"GenoLR {__version__}  -  qualitative & continuous LR  |  Bayesian MCMC  |  match statistics  |  CE import",
                 bg=C_HEAD, fg=C_HEAD2, font=("Segoe UI", 8), anchor="w").pack(anchor="w")
        right = tk.Frame(hd, bg=C_HEAD)
        right.pack(side="right", padx=10)
        tk.Label(right, text="Case:", bg=C_HEAD, fg=C_HEAD2, font=FONT_B).pack(side="left")
        tk.Entry(right, textvariable=self.v["case_id"], width=28, font=FONT_B, bg="#0f625c", fg="white",
                 insertbackground="white", relief="flat").pack(side="left", padx=6, ipady=3)

    def _toolbar(self):
        tb = tk.Frame(self, bg=C_BG)
        tb.pack(fill="x", padx=6, pady=(2, 0))
        A = ACCENTS
        groups = [
            [("NEW", "New\ncase", A["slate"], self.new_case), ("OPN", "Open", A["sky"], self.open_casework),
             ("SAV", "Save", A["cyan"], self.save_casework)],
            [("1-CLK", "Quick import\n(role chosen)", A["pink"], self.one_click_ce),
             ("LR+R", "LR + report\n(one click)", A["green"], self.quick_lr_report),
             ("CSV", "Import\nprofiles", A["teal"], self.import_profiles), ("CE", "Import\n.fsa/.hid", A["indigo"], self.import_ce),
             ("FRQ", "Allele\nfrequencies", A["lime"], self.load_frequencies), ("BIN", "Bins /\npanels", A["slate"], self.load_bins)],
            [("LR", "Calculate\nLR", A["green"], self.run_lr), ("M", "Match\nstatistics", A["orange"], self.run_match),
             ("MC", "Bayesian\nMCMC", A["violet"], self.run_bayes), ("DC", "Deconvo-\nlution", A["cyan"], lambda: self.nb.select(self.tab_dec)),
             ("NC", "Non-contr.\ntest", A["pink"], self.run_nc)],
            [("EPG", "Electro-\npherogram", A["indigo"], lambda: self.nb.select(self.tab_epg)),
             ("DB", "Database\nsearch", A["amber"], lambda: self.nb.select(self.tab_db)),
             ("PDF", "Report\n(PDF)", A["rose"], self.export_pdf)],
        ]
        for gi, g in enumerate(groups):
            for glyph, cap, col, cmd in g:
                Tile(tb, glyph, cap, col, cmd).pack(side="left", padx=1)
            if gi < len(groups) - 1:
                tk.Frame(tb, bg=C_LINE, width=1).pack(side="left", fill="y", padx=6, pady=6)
        self.lbl_mode = tk.Label(tb, text="", bg=C_BG, fg=C_MUTED, font=FONT)
        self.lbl_mode.pack(side="right", padx=8)

    def _body(self):
        pw = ttk.Panedwindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=6, pady=4)
        side = tk.Frame(pw, bg=C_SIDE, highlightbackground=C_LINE, highlightthickness=1)
        main = tk.Frame(pw, bg=C_BG)
        pw.add(side, weight=0)
        pw.add(main, weight=1)
        self._sidebar(side)
        self.nb = ttk.Notebook(main)
        self.nb.pack(fill="both", expand=True)
        mk = lambda: tk.Frame(self.nb, bg=C_BG)
        self.tab_over, self.tab_setup, self.tab_epg, self.tab_alle, self.tab_res, self.tab_match, \
            self.tab_bayes, self.tab_dec, self.tab_val, self.tab_db, self.tab_rep, self.tab_lin = (mk() for _ in range(12))
        for t, n in ((self.tab_over, "Overview"), (self.tab_setup, "Analysis setup"), (self.tab_epg, "EPG / CE files"),
                     (self.tab_alle, "Alleles"), (self.tab_res, "LR results"), (self.tab_match, "Match statistics"),
                     (self.tab_bayes, "Bayesian MCMC"), (self.tab_dec, "Deconvolution"), (self.tab_val, "Validation"),
                     (self.tab_lin, "Y / X-STR"), (self.tab_db, "Database"), (self.tab_rep, "Report")):
            self.nb.add(t, text=n)
        self._tab_overview()
        self._tab_setup()
        self._tab_epg()
        self._tab_alleles()
        self._tab_results()
        self._tab_match()
        self._tab_bayes()
        self._tab_dec()
        self._tab_validation()
        self._tab_db()
        self._tab_report()
        self._tab_lineage()

    def _sidebar(self, side):
        qi = tk.Frame(side, bg=C_SIDE, highlightbackground=ACCENTS["pink"], highlightthickness=1)
        qi.pack(fill="x", padx=6, pady=(6, 4))
        tk.Label(qi, text="QUICK IMPORT  .hid / .fsa \u2192 CSV", bg=C_SIDE, fg=ACCENTS["pink"], font=FONT_B,
                 anchor="w").pack(fill="x", padx=6, pady=(4, 0))
        cbutton(qi, "\U0001F4CF  Load allelic ladder (once per run)", ACCENTS["indigo"], self.quick_load_ladder).pack(fill="x", padx=6, pady=(3, 3))
        tk.Label(qi, text="1. Import as:", bg=C_SIDE, fg=C_MUTED, font=("Segoe UI", 8), anchor="w").pack(fill="x", padx=6)
        rg = tk.Frame(qi, bg=C_SIDE); rg.pack(fill="x", padx=4)
        for i, (val, txt, col) in enumerate(self.IMPORT_ROLES):
            tk.Radiobutton(rg, text=txt, value=val, variable=self.v_imp_role, indicatoron=0, selectcolor=col,
                           bg=C_PANEL, activebackground=col, font=("Segoe UI", 8, "bold"), relief="ridge", bd=1,
                           padx=2, pady=2, cursor="hand2").grid(row=i // 3, column=i % 3, sticky="we", padx=1, pady=1)
        for c in range(3):
            rg.columnconfigure(c, weight=1)
        tk.Label(qi, text="2. Select the file(s) of that role:", bg=C_SIDE, fg=C_MUTED,
                 font=("Segoe UI", 8), anchor="w").pack(fill="x", padx=6)
        cbutton(qi, "\u26a1  Import \u2192 CSV \u2192 ready", ACCENTS["pink"], self.one_click_ce).pack(fill="x", padx=6, pady=(2, 2))
        er = tk.Frame(qi, bg=C_SIDE); er.pack(fill="x", padx=6, pady=(2, 0))
        tk.Label(er, text="Evidence: ignore peaks below", bg=C_SIDE, font=("Segoe UI", 8)).pack(side="left")
        sp = ttk.Spinbox(er, from_=1, to=10000, increment=25, textvariable=self.v_ev_rfu, width=6,
                         command=self._ev_rfu_changed)
        sp.pack(side="left", padx=3)
        sp.bind("<Return>", lambda e: self._ev_rfu_changed()); sp.bind("<FocusOut>", lambda e: self._ev_rfu_changed())
        tk.Label(er, text="RFU", bg=C_SIDE, font=("Segoe UI", 8)).pack(side="left")
        tk.Checkbutton(qi, text="References: keep 1-2 peaks automatically (rule: Tools > Reference alleles)", variable=self.v_ref_auto, bg=C_SIDE,
                       activebackground=C_SIDE, font=("Segoe UI", 7), anchor="w").pack(fill="x", padx=4)
        self.lbl_imp = tk.Label(qi, text="", bg=C_SIDE, fg=C_MUTED, font=("Segoe UI", 7), anchor="w", justify="left",
                                wraplength=210)
        self.lbl_imp.pack(fill="x", padx=6, pady=(0, 4))
        hdr = tk.Frame(side, bg=C_SIDE); hdr.pack(fill="x", padx=8, pady=(6, 1))
        tk.Label(hdr, text="CASE EXPLORER", bg=C_SIDE, fg=C_HEAD, font=FONT_B, anchor="w").pack(side="left")
        tk.Label(hdr, text="right-click / Del", bg=C_SIDE, fg=C_MUTED, font=("Segoe UI", 7)).pack(side="right")
        # action buttons sit ABOVE the list, so they stay visible however many profiles are imported
        bf = tk.Frame(side, bg=C_SIDE)
        bf.pack(fill="x", padx=6, pady=(0, 3))
        cbutton(bf, "\u21c4  Evidence \u2194 Reference", ACCENTS["teal"], self._toggle_role).grid(
            row=0, column=0, columnspan=3, sticky="we", padx=1, pady=1)
        cbutton(bf, "Victim", ACCENTS["amber"], lambda: self._set_role("victim")).grid(row=1, column=0, sticky="we", padx=1, pady=1)
        cbutton(bf, "Accused", ACCENTS["rose"], lambda: self._set_role("accused")).grid(row=1, column=1, sticky="we", padx=1, pady=1)
        cbutton(bf, "Other ref.", ACCENTS["indigo"], lambda: self._set_role("reference")).grid(row=1, column=2, sticky="we", padx=1, pady=1)
        cbutton(bf, "Rename", ACCENTS["slate"], self._rename).grid(row=2, column=0, sticky="we", padx=1, pady=1)
        cbutton(bf, "\u2715 Remove", "#9f1239", self._remove).grid(row=2, column=1, sticky="we", padx=1, pady=1)
        cbutton(bf, "Clear all", "#7f1d1d", self._clear_all).grid(row=2, column=2, sticky="we", padx=1, pady=1)
        for c in range(3):
            bf.columnconfigure(c, weight=1)
        # labels at the bottom are packed before the list, so the list takes only the space left over
        self.lbl_bins_side = tk.Label(side, text="Bins: not loaded", bg=C_SIDE, fg=C_MUTED, font=("Segoe UI", 8),
                                      anchor="w", wraplength=220, justify="left")
        self.lbl_bins_side.pack(side="bottom", fill="x", padx=8, pady=(0, 6))
        self.lbl_freq_side = tk.Label(side, text="Frequencies: not loaded", bg=C_SIDE, fg=C_MUTED, font=("Segoe UI", 8),
                                      anchor="w", wraplength=220, justify="left")
        self.lbl_freq_side.pack(side="bottom", fill="x", padx=8, pady=(0, 2))
        self.tv_side = ttk.Treeview(side, show="tree", style="Side.Treeview", height=10, selectmode="extended")
        self.tv_side.column("#0", width=215)
        self.tv_side.pack(fill="both", expand=True, padx=6)
        self.tv_side.bind("<<TreeviewSelect>>", lambda e: self._side_select())
        self.tv_side.bind("<Double-1>", lambda e: (self._side_select(), self.nb.select(self.tab_alle)))
        for key in ("<Delete>", "<BackSpace>"):
            self.tv_side.bind(key, lambda e: self._remove())
        self.tv_side.bind("<F2>", lambda e: self._rename())
        for btn in ("<Button-3>", "<Button-2>"):
            self.tv_side.bind(btn, self._side_menu)

    def _statusbar(self):
        sb = tk.Frame(self, bg="#dfeae8", height=22)
        sb.pack(fill="x", side="bottom")
        self.dot = tk.Canvas(sb, width=14, height=14, bg="#dfeae8", highlightthickness=0)
        self.dot.pack(side="left", padx=(8, 2))
        self._dot("#16a34a")
        self.status = tk.StringVar(value="Ready - load frequencies and profiles (File menu) or try File > Load demo case.")
        tk.Label(sb, textvariable=self.status, bg="#dfeae8", fg=C_TEXT, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)
        self.lbl_clock = tk.Label(sb, text="", bg="#dfeae8", fg=C_MUTED, font=("Segoe UI", 8))
        self.lbl_clock.pack(side="right", padx=8)
        self.lbl_stat2 = tk.Label(sb, text="", bg="#dfeae8", fg=C_MUTED, font=("Segoe UI", 8))
        self.lbl_stat2.pack(side="right", padx=8)
        self.pbar = ttk.Progressbar(sb, mode="indeterminate", length=120)
        self.pbar.pack(side="right", padx=6)

    def _dot(self, col):
        self.dot.delete("all")
        self.dot.create_oval(2, 2, 12, 12, fill=col, outline="")

    def _clock(self):
        self.lbl_clock.configure(text=f"User: {self.settings.get('examiner') or os.environ.get('USERNAME', '')}   "
                                      f"{datetime.datetime.now().strftime('%d-%b-%Y %H:%M')}")
        self.after(30000, self._clock)

    # ------------------------------------------------------------ tabs
    def _tab_overview(self):
        f = self.tab_over
        top = tk.Frame(f, bg=C_BG)
        top.pack(fill="both", expand=True, padx=8, pady=6)
        o1, b1 = card(top, "Case information", ACCENTS["teal"])
        o1.pack(side="left", fill="both", expand=True, padx=(0, 4))
        rows = [("Case number", "case_id"), ("Description", "description")]
        for i, (lab, key) in enumerate(rows):
            tk.Label(b1, text=lab, bg=C_PANEL, font=FONT).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Entry(b1, textvariable=self.v[key], width=48).grid(row=i, column=1, sticky="we", pady=2, padx=4)
        self.lbl_officer = tk.Label(b1, text="", bg=C_PANEL, fg=C_MUTED, font=FONT, justify="left", anchor="w")
        self.lbl_officer.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 2))
        cbutton(b1, "Laboratory & officer settings", ACCENTS["slate"], self.edit_settings).grid(row=3, column=0, columnspan=2, sticky="w")
        self._refresh_officer()
        o2, b2 = card(top, "Quick start", ACCENTS["indigo"])
        o2.pack(side="left", fill="both", expand=True, padx=4)
        steps = ["1  Load the allele-frequency table (Allele + one column per marker).",
                 "2  Import evidence and reference profiles: GeneMapper-style tables (CSV/TXT)",
                 "    or .fsa files with a bins/panels file (allele calling).",
                 "3  In 'Analysis setup' pick the evidence, tick references under Hp / Hd, set unknowns.",
                 "4  Calculate LR - semi-continuous and continuous (peak heights).",
                 "5  Match statistics for every reference, Bayesian MCMC, deconvolution, validation.",
                 "6  Export the PDF report and save the casework (.json)."]
        for s in steps:
            tk.Label(b2, text=s, bg=C_PANEL, fg=C_TEXT, font=FONT, anchor="w", justify="left").pack(fill="x")
        cbutton(b2, "Load demo case", ACCENTS["indigo"], self.load_demo).pack(anchor="w", pady=(8, 0))
        o3, b3 = card(f, "Samples in this case", ACCENTS["cyan"])
        o3.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        fr, self.tv_over = tree(b3, ("name", "role", "loci", "heights", "source"), [150, 90, 50, 70, 520], height=7,
                                headings=("Sample", "Role", "Loci", "Heights", "Source / CE information"))
        fr.pack(fill="both", expand=True)

    def _tab_setup(self):
        f = self.tab_setup
        left = Scrollable(f, bg=C_BG)
        left.pack(side="left", fill="both", expand=True, padx=(8, 4), pady=6)
        right = tk.Frame(f, bg=C_BG, width=380)
        right.pack(side="left", fill="y", padx=(4, 8), pady=6)
        right.pack_propagate(False)
        L = left.inner

        o, b = card(L, "Analysis type & evidence", ACCENTS["teal"])
        o.pack(fill="x", pady=(0, 6))
        for i, (t, v) in enumerate((("Single source", "single"), ("Mixture", "mixture"))):
            ttk.Radiobutton(b, text=t, value=v, variable=self.v["analysis_type"], command=self._analysis_type).grid(row=0, column=i, sticky="w", padx=(0, 12))
        tk.Label(b, text="Evidence sample", bg=C_PANEL, font=FONT_B).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.cmb_ev = ttk.Combobox(b, textvariable=self.v["evidence"], width=34, state="readonly")
        self.cmb_ev.grid(row=1, column=1, columnspan=2, sticky="w", pady=(6, 0))
        self.cmb_ev.bind("<<ComboboxSelected>>", lambda e: self._ev_changed())
        self.lbl_ev_info = tk.Label(b, text="", bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8))
        self.lbl_ev_info.grid(row=2, column=0, columnspan=4, sticky="w")
        tk.Label(b, text="Replicate amplifications", bg=C_PANEL).grid(row=3, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(b, textvariable=self.v["replicates"], width=36, state="readonly").grid(row=3, column=1, columnspan=2, sticky="w", pady=(4, 0))
        cbutton(b, "Choose replicates...", ACCENTS["slate"], self.choose_replicates).grid(row=3, column=3, padx=(10, 0), pady=(4, 0))
        cbutton(b, "Estimate number of contributors", ACCENTS["cyan"], self.run_noc).grid(row=1, column=3, padx=(10, 0), pady=(6, 0))

        o, b = card(L, "STR kit & population allele frequencies", ACCENTS["lime"])
        o.pack(fill="x", pady=(0, 6))
        tk.Label(b, text="STR kit", bg=C_PANEL, font=FONT_B).grid(row=0, column=0, sticky="w")
        self.cmb_kit = ttk.Combobox(b, textvariable=self.v["kit"], values=list(self.kits), width=36, state="readonly")
        self.cmb_kit.grid(row=0, column=1, sticky="w", padx=4)
        self.cmb_kit.bind("<<ComboboxSelected>>", lambda e: self._kit_changed())
        self.lbl_kit = tk.Label(b, text="", bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8), wraplength=520, justify="left", anchor="w")
        self.lbl_kit.grid(row=1, column=0, columnspan=4, sticky="w")
        tk.Label(b, text="Frequency table", bg=C_PANEL, font=FONT_B).grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.cmb_freq = ttk.Combobox(b, textvariable=self.v["freq_choice"], width=36, state="readonly")
        self.cmb_freq.grid(row=2, column=1, sticky="w", padx=4, pady=(6, 0))
        self.cmb_freq.bind("<<ComboboxSelected>>", lambda e: self._freq_selected())
        fb = tk.Frame(b, bg=C_PANEL)
        fb.grid(row=2, column=2, columnspan=2, sticky="w", pady=(6, 0))
        cbutton(fb, "Import table...", ACCENTS["lime"], self.import_freq_table).pack(side="left", padx=2)
        cbutton(fb, "Build from profiles...", ACCENTS["slate"], self.build_freq_table).pack(side="left", padx=2)
        self.lbl_freqinfo = tk.Label(b, text="", bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8), wraplength=520, justify="left", anchor="w")
        self.lbl_freqinfo.grid(row=3, column=0, columnspan=4, sticky="w")
        self._refresh_freq_list()
        self._kit_changed()

        o, b = card(L, "Propositions  (tick each reference under Hp and/or Hd)", ACCENTS["indigo"])
        o.pack(fill="x", pady=(0, 6))
        self.ref_grid = tk.Frame(b, bg=C_PANEL)
        self.ref_grid.pack(fill="x")
        uf = tk.Frame(b, bg=C_PANEL)
        uf.pack(fill="x", pady=(6, 0))
        tk.Label(uf, text="Unknowns under Hp", bg=C_PANEL).pack(side="left")
        ttk.Spinbox(uf, from_=0, to=4, width=4, textvariable=self.v["hp_unknowns"]).pack(side="left", padx=(4, 16))
        tk.Label(uf, text="Unknowns under Hd", bg=C_PANEL).pack(side="left")
        ttk.Spinbox(uf, from_=0, to=4, width=4, textvariable=self.v["hd_unknowns"]).pack(side="left", padx=4)
        rf = tk.Frame(b, bg=C_PANEL)
        rf.pack(fill="x", pady=(4, 0))
        tk.Label(rf, text="Under Hd, U1 is", bg=C_PANEL).pack(side="left")
        ttk.Combobox(rf, textvariable=self.v["hd_relationship"], state="readonly", width=24,
                     values=list(REL_LABELS)).pack(side="left", padx=4)
        tk.Label(rf, text="of", bg=C_PANEL).pack(side="left")
        self.cmb_relof = ttk.Combobox(rf, textvariable=self.v["hd_relative_of"], state="readonly", width=18)
        self.cmb_relof.pack(side="left", padx=4)
        for k in ("hd_relationship", "hd_relative_of"):
            self.v[k].trace_add("write", lambda *a: self._hyp_text())
        self.lbl_hyp = tk.Label(b, text="", bg=C_PANEL, fg=ACCENTS["indigo"], font=FONT_B, justify="left", anchor="w")
        self.lbl_hyp.pack(fill="x", pady=(4, 0))
        self.lbl_ready = tk.Label(b, text="", bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8), justify="left", anchor="w",
                                  wraplength=620)
        self.lbl_ready.pack(fill="x", pady=(4, 0))
        for k in ("hp_unknowns", "hd_unknowns"):
            self.v[k].trace_add("write", lambda *a: self._hyp_text())

        o, b = card(L, "Parameters", ACCENTS["amber"])
        o.pack(fill="x", pady=(0, 6))
        items = [("Theta (Fst)", "theta"), ("Analytical threshold (RFU)", "at"), ("Drop-out Pr(D) (semi-continuous)", "dropout"),
                 ("Drop-in Pr(C)", "dropin"), ("Drop-in height rate lambda", "lambda"), ("Rare-allele frequency", "min_freq"),
                 ("Optimiser starts", "n_starts")]
        for i, (lab, key) in enumerate(items):
            r, c = divmod(i, 2)
            tk.Label(b, text=lab, bg=C_PANEL).grid(row=r, column=c * 2, sticky="w", pady=2)
            ttk.Entry(b, textvariable=self.v[key], width=9).grid(row=r, column=c * 2 + 1, sticky="w", padx=(4, 18), pady=2)
        ttk.Checkbutton(b, text="Normalise frequencies after adding rare alleles", variable=self.b["normalize"]).grid(row=4, column=0, columnspan=4, sticky="w")
        tk.Label(b, text="Theta conditioned on", bg=C_PANEL).grid(row=5, column=0, sticky="w", pady=2)
        cb = ttk.Combobox(b, textvariable=self.v["theta_mode"], state="readonly", width=34,
                          values=["all typed persons", "POI only (LRmix convention)", "contributors only"])
        cb.grid(row=5, column=1, columnspan=3, sticky="w", padx=(4, 0), pady=2)

        o, b = card(L, "Models", ACCENTS["violet"])
        o.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(b, text="Semi-continuous (alleles only)", variable=self.b["run_qual"]).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(b, text="Drop-out estimation by simulation", variable=self.b["dropout_sim"]).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(b, text="Continuous (peak heights)", variable=self.b["run_cont"]).grid(row=1, column=0, sticky="w")
        sf = tk.Frame(b, bg=C_PANEL)
        sf.grid(row=1, column=1, sticky="w")
        ttk.Checkbutton(sf, text="Backward stutter", variable=self.b["stutter"]).pack(side="left")
        ttk.Checkbutton(sf, text="Forward stutter", variable=self.b["forward_stutter"]).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(b, text="Degradation (kit fragment sizes):", variable=self.b["degradation"]).grid(row=2, column=0, sticky="w")
        kf = tk.Frame(b, bg=C_PANEL)
        kf.grid(row=2, column=1, sticky="we")
        ttk.Entry(kf, textvariable=self.v["kit_file"], width=26).pack(side="left")
        ttk.Button(kf, text="...", width=3, command=lambda: self._pick(self.v["kit_file"])).pack(side="left", padx=2)
        ttk.Checkbutton(b, text="Bayesian MCMC (integrated LR) with the LR run", variable=self.b["run_bayes"]).grid(row=3, column=0, sticky="w")

        rb = tk.Frame(L, bg=C_BG)
        rb.pack(fill="x", pady=(2, 8))
        cbutton(rb, "\u26a1 LR + REPORT (one click)", ACCENTS["pink"], self.quick_lr_report, big=True).pack(side="left", padx=(0, 6))
        cbutton(rb, "  CALCULATE LIKELIHOOD RATIO  ", ACCENTS["green"], self.run_lr, big=True).pack(side="left")
        cbutton(rb, "Match statistics (all references)", ACCENTS["orange"], self.run_match, big=True).pack(side="left", padx=6)

        # right: result card
        self.res_card = tk.Frame(right, bg=ACCENTS["slate"], padx=12, pady=10)
        self.res_card.pack(fill="x")
        self.lbl_res_t = tk.Label(self.res_card, text="LIKELIHOOD RATIO", bg=ACCENTS["slate"], fg="white", font=FONT_B)
        self.lbl_res_t.pack(anchor="w")
        self.lbl_res = tk.Label(self.res_card, text="-", bg=ACCENTS["slate"], fg="white", font=FONT_BIG)
        self.lbl_res.pack(anchor="w")
        self.lbl_res_v = tk.Label(self.res_card, text="Run an analysis to see the result", bg=ACCENTS["slate"], fg="white",
                                  font=FONT, wraplength=340, justify="left")
        self.lbl_res_v.pack(anchor="w")
        o, b = card(right, "Summary", ACCENTS["teal"])
        o.pack(fill="both", expand=True, pady=(6, 0))
        fr, self.tv_sum = tree(b, ("item", "value"), [170, 170], height=12, headings=("Item", "Value"))
        fr.pack(fill="both", expand=True)

    def _tab_epg(self):
        f = self.tab_epg
        r1 = tk.Frame(f, bg=C_BG)
        r1.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(r1, text="CE sample", bg=C_BG, font=FONT_B).pack(side="left")
        self.cmb_epg = ttk.Combobox(r1, width=24, state="readonly")
        self.cmb_epg.pack(side="left", padx=4)
        self.cmb_epg.bind("<<ComboboxSelected>>", lambda e: self._epg_sample_changed())
        tk.Label(r1, text="Kit", bg=C_BG, font=FONT_B).pack(side="left", padx=(8, 0))
        ttk.Combobox(r1, textvariable=self.v["kit"], values=list(self.kits), width=26, state="readonly").pack(side="left", padx=4)
        tk.Label(r1, text="Size standard", bg=C_BG, font=FONT_B).pack(side="left", padx=(8, 0))
        from .ce import SIZE_STANDARDS
        ttk.Combobox(r1, textvariable=self.v["size_std"], values=["Auto", "Stored in file"] + list(SIZE_STANDARDS) + ["Custom..."],
                     width=20, state="readonly").pack(side="left", padx=4)
        tk.Label(r1, text="Min RFU", bg=C_BG).pack(side="left", padx=(8, 0))
        e_rfu = ttk.Entry(r1, textvariable=self.v["ce_min_height"], width=6)
        e_rfu.pack(side="left", padx=4)
        e_rfu.bind("<Return>", lambda e: self._rfu_changed())
        e_rfu.bind("<FocusOut>", lambda e: self._rfu_changed())
        r2 = tk.Frame(f, bg=C_BG)
        r2.pack(fill="x", padx=8, pady=2)
        cbutton(r2, "Quick import \u2192 CSV \u2192 case", ACCENTS["pink"], self.one_click_ce).pack(side="left", padx=2)
        cbutton(r2, "Bins library", ACCENTS["teal"], self.bins_library).pack(side="left", padx=2)
        cbutton(r2, "1  Size & detect peaks", ACCENTS["indigo"], self.ce_size).pack(side="left", padx=2)
        cbutton(r2, "2a  Load bins / panels", ACCENTS["slate"], self.load_bins).pack(side="left", padx=2)
        cbutton(r2, "2b  Calibrate bins (ladder / known genotype)", ACCENTS["violet"], self.ce_calibrate).pack(side="left", padx=2)
        cbutton(r2, "3  Call alleles", ACCENTS["green"], self.ce_call).pack(side="left", padx=2)
        cbutton(r2, "Use profile in case", ACCENTS["teal"], self.ce_use_profile).pack(side="left", padx=2)
        cbutton(r2, "Export peak table", ACCENTS["cyan"], self.ce_export_peaks).pack(side="left", padx=2)
        cbutton(r2, "Export profile CSV", ACCENTS["amber"], self.ce_export_profile).pack(side="left", padx=2)
        self.dye_bar = tk.Frame(f, bg=C_BG)
        self.dye_bar.pack(fill="x", padx=8)
        self.lbl_epg = tk.Label(f, text="Import .fsa files (toolbar 'Import .fsa/.hid'), then size, calibrate or load bins, and call alleles. "
                                         "Click a peak to label / correct it.", bg=C_BG, fg=C_MUTED, font=("Segoe UI", 8),
                                anchor="w", justify="left", wraplength=1100)
        self.lbl_epg.pack(fill="x", padx=8)
        nav = tk.Frame(f, bg=C_BG)
        nav.pack(fill="x", padx=8, pady=(2, 0))
        tk.Label(nav, text="Zoom to marker", bg=C_BG, font=FONT_B).pack(side="left")
        self.cmb_epg_marker = ttk.Combobox(nav, width=12, state="readonly")
        self.cmb_epg_marker.pack(side="left", padx=3)
        self.cmb_epg_marker.bind("<<ComboboxSelected>>", lambda e: self._epg_zoom_marker(self.cmb_epg_marker.get()))
        tk.Label(nav, text="Panel", bg=C_BG, font=FONT_B).pack(side="left", padx=(8, 0))
        self.cmb_epg_panel = ttk.Combobox(nav, width=16, state="readonly")
        self.cmb_epg_panel.pack(side="left", padx=3)
        self.cmb_epg_panel.bind("<<ComboboxSelected>>", lambda e: self._epg_set_panel(self.cmb_epg_panel.get()))
        cbutton(nav, "\u25c0", ACCENTS["slate"], lambda: self._epg_pan(-0.5)).pack(side="left", padx=(8, 1))
        cbutton(nav, "\u25b6", ACCENTS["slate"], lambda: self._epg_pan(0.5)).pack(side="left", padx=1)
        cbutton(nav, "Zoom in", ACCENTS["slate"], lambda: self._epg_zoom(0.6)).pack(side="left", padx=1)
        cbutton(nav, "Zoom out", ACCENTS["slate"], lambda: self._epg_zoom(1.7)).pack(side="left", padx=1)
        cbutton(nav, "Full view (Esc)", ACCENTS["teal"], self._epg_full_view).pack(side="left", padx=(1, 6))
        cbutton(nav, "Delete below RFU...", "#9f1239", lambda: self._epg_delete_below_ask()).pack(side="left", padx=(0, 6))
        self.var_epg_filtered = tk.BooleanVar(value=False)
        tk.Checkbutton(nav, text="Show filtered peaks", variable=self.var_epg_filtered, bg=C_BG,
                       command=self.draw_epg).pack(side="left", padx=(0, 6))
        tk.Label(nav, text="wheel = zoom \u00b7 drag = zoom to a range \u00b7 Ctrl+wheel = peak height \u00b7 double-click a panel = "
                           "show it alone \u00b7 click a peak = select (Ctrl/Shift = add; Shift-drag = select a range) \u00b7 Del = delete label \u00b7 Ctrl+Z = undo",
                 bg=C_BG, fg=C_MUTED, font=("Segoe UI", 7)).pack(side="left")
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(2, 6))
        a = tk.Frame(pw, bg=C_PANEL); b = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=3); pw.add(b, weight=1)
        self.plot_epg = PlotPanel(a, (8, 4.2))
        self.plot_epg.pack(fill="both", expand=True)
        try:
            cv = self.plot_epg.canvas
            cv.mpl_connect("button_press_event", self._epg_press)
            cv.mpl_connect("button_release_event", self._epg_release)
            cv.mpl_connect("motion_notify_event", self._epg_motion)
            cv.mpl_connect("scroll_event", self._epg_scroll)
            w = cv.get_tk_widget()
            for key in ("<Delete>", "<BackSpace>"):
                w.bind(key, lambda e: self._epg_delete_selected())
            w.bind("<Escape>", lambda e: self._epg_full_view())
            w.bind("<Control-z>", lambda e: self._epg_undo())
            w.bind("<Left>", lambda e: self._epg_pan(-0.25))
            w.bind("<Right>", lambda e: self._epg_pan(0.25))
        except Exception:
            pass
        # controls are packed at the bottom FIRST, so they keep their full size and the peak table takes the rest
        self.var_epg_labelled = tk.BooleanVar(value=False)
        tk.Checkbutton(b, text="Table: labelled peaks only", variable=self.var_epg_labelled, bg=C_PANEL,
                       command=self._epg_refresh).pack(side="bottom", anchor="w")
        pb = tk.Frame(b, bg=C_PANEL)
        pb.pack(side="bottom", fill="x")
        cbutton(pb, "Delete label (Del)", ACCENTS["rose"], self._epg_delete_selected).grid(row=0, column=0, sticky="we", padx=1, pady=1)
        cbutton(pb, "Undo (Ctrl+Z)", ACCENTS["slate"], self._epg_undo).grid(row=0, column=1, sticky="we", padx=1, pady=1)
        cbutton(pb, "Edit label", ACCENTS["amber"], self._edit_peak_from_table).grid(row=0, column=2, sticky="we", padx=1, pady=1)
        cbutton(pb, "Add peak", ACCENTS["slate"], self._add_manual_peak).grid(row=1, column=0, sticky="we", padx=1, pady=1)
        cbutton(pb, "Restore all labels", ACCENTS["indigo"], self._epg_restore_all).grid(row=1, column=1, sticky="we", padx=1, pady=1)
        cbutton(pb, "Use profile in case", ACCENTS["teal"], self.ce_use_profile).grid(row=1, column=2, sticky="we", padx=1, pady=1)
        # third row of the same grid: delete every label below an RFU value at once
        rf = tk.Frame(pb, bg=ACCENTS["rose"])
        rf.grid(row=2, column=0, sticky="nswe", padx=1, pady=1)
        tk.Label(rf, text="Below", bg=ACCENTS["rose"], fg="white", font=FONT_B).pack(side="left", padx=(6, 3))
        self.var_epg_cut = tk.StringVar(value="200")
        e_cut = tk.Entry(rf, textvariable=self.var_epg_cut, width=6, font=FONT_B, justify="center", relief="flat")
        e_cut.pack(side="left", fill="y", pady=3)
        e_cut.bind("<Return>", lambda e: self._epg_delete_below())
        e_cut.bind("<Up>", lambda e: self._epg_cut_step(50))
        e_cut.bind("<Down>", lambda e: self._epg_cut_step(-50))
        tk.Label(rf, text="RFU", bg=ACCENTS["rose"], fg="white", font=FONT_B).pack(side="left", padx=(3, 6))
        cbutton(pb, "Delete all below RFU", "#9f1239", self._epg_delete_below).grid(row=2, column=1, sticky="nswe", padx=1, pady=1)
        self.var_epg_cut_view = tk.BooleanVar(value=False)
        tk.Checkbutton(pb, text="in view only", variable=self.var_epg_cut_view, bg=ACCENTS["slate"], fg="white",
                       selectcolor=ACCENTS["slate"], activebackground=ACCENTS["slate"], activeforeground="white",
                       font=FONT_B, relief="flat", bd=0, anchor="center").grid(row=2, column=2, sticky="nswe", padx=1, pady=1)
        for c_ in range(3):
            pb.columnconfigure(c_, weight=1)
        fr, self.tv_peaks = tree(b, ("dye", "size", "h", "m", "a", "st"), [36, 56, 52, 78, 44, 80], height=12,
                                 headings=("Dye", "bp", "RFU", "Marker", "Allele", "Status"))
        self.tv_peaks.configure(selectmode="extended")
        fr.pack(side="top", fill="both", expand=True)
        self.tv_peaks.bind("<Double-1>", lambda e: self._edit_peak_from_table())
        self.tv_peaks.bind("<<TreeviewSelect>>", lambda e: self._epg_table_select())
        for key in ("<Delete>", "<BackSpace>"):
            self.tv_peaks.bind(key, lambda e: self._epg_delete_selected())
        self.tv_peaks.bind("<Control-z>", lambda e: self._epg_undo())
        self._epg_axes = {}
        self._epg_sel = set()          # id() of selected peaks
        self._epg_solo = None          # dye shown alone
        self._epg_xlim = None          # current size range (None = full run)
        self._epg_ylim = {}            # dye -> top of the y axis set with Ctrl+wheel
        self._epg_undo_stack = []
        self._epg_drag = None
        self._epg_rowpeak = {}
        self._epg_quiet = False

    def _tab_alleles(self):
        f = self.tab_alle
        bar = tk.Frame(f, bg=C_BG)
        bar.pack(fill="x", padx=8, pady=6)
        tk.Label(bar, text="Sample", bg=C_BG, font=FONT_B).pack(side="left")
        self.cmb_alle = ttk.Combobox(bar, width=30, state="readonly")
        self.cmb_alle.pack(side="left", padx=4)
        self.cmb_alle.bind("<<ComboboxSelected>>", lambda e: self.show_alleles())
        cbutton(bar, "Apply AT filter", ACCENTS["teal"], self.apply_at).pack(side="left", padx=3)
        tk.Label(bar, text="Stutter %", bg=C_BG).pack(side="left", padx=(8, 2))
        ttk.Entry(bar, textvariable=self.v["stutter_pct"], width=5).pack(side="left")
        cbutton(bar, "Apply stutter filter", ACCENTS["cyan"], self.apply_stutter).pack(side="left", padx=3)
        cbutton(bar, "Edit locus", ACCENTS["amber"], self.edit_locus).pack(side="left", padx=3)
        cbutton(bar, "Export CSV", ACCENTS["slate"], self.export_sample).pack(side="left", padx=3)
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        a = tk.Frame(pw, bg=C_PANEL); b = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(b, weight=2)
        fr, self.tv_alle = tree(a, ("marker", "alleles", "heights"), [90, 140, 160], height=20, headings=("Marker", "Alleles", "Heights (RFU)"))
        fr.pack(fill="both", expand=True)
        self.tv_alle.bind("<Double-1>", lambda e: self.edit_locus())
        tk.Label(b, text="Evidence vs references  (+ allele present in evidence, - absent)", bg=C_PANEL, fg=C_HEAD, font=FONT_B,
                 anchor="w").pack(fill="x", padx=4, pady=2)
        self.cmp_frame = tk.Frame(b, bg=C_PANEL)
        self.cmp_frame.pack(fill="both", expand=True)
        self.tv_cmp = None

    def _tab_results(self):
        f = self.tab_res
        top = tk.Frame(f, bg=C_BG)
        top.pack(fill="x", padx=8, pady=6)
        self.txt_res = tk.Text(top, height=9, font=("Consolas", 9), bg=C_PANEL, relief="flat", wrap="word",
                               highlightbackground=C_LINE, highlightthickness=1)
        self.txt_res.pack(fill="x")
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        a = tk.Frame(pw, bg=C_PANEL); b = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(b, weight=2)
        fr, self.tv_loc = tree(a, ("marker", "qfix", "qmle", "cont"), [90, 80, 80, 80], height=18,
                               headings=("Locus", "Qual. fixed", "Qual. MLE", "Continuous"))
        fr.pack(fill="both", expand=True)
        self.plot_res = PlotPanel(b, (6, 3.6))
        self.plot_res.pack(fill="both", expand=True)

    def _tab_match(self):
        f = self.tab_match
        o, b = card(f, "Match statistics - every reference tested as a possible contributor", ACCENTS["orange"])
        o.pack(fill="x", padx=8, pady=6)
        tk.Label(b, text="Assume present under both propositions (conditioning):", bg=C_PANEL, font=FONT_B).grid(row=0, column=0, sticky="w")
        self.ms_cond_frame = tk.Frame(b, bg=C_PANEL)
        self.ms_cond_frame.grid(row=0, column=1, columnspan=5, sticky="w")
        tk.Label(b, text="Number of contributors", bg=C_PANEL).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(b, from_=1, to=4, width=4, textvariable=self.v["ms_n"]).grid(row=1, column=1, sticky="w")
        tk.Label(b, text="Model", bg=C_PANEL).grid(row=1, column=2, sticky="e", padx=(12, 4))
        ttk.Combobox(b, textvariable=self.v["ms_model"], values=["qualitative", "qualitative + continuous"], width=24,
                     state="readonly").grid(row=1, column=3, sticky="w")
        cbutton(b, "Run match statistics", ACCENTS["orange"], self.run_match).grid(row=1, column=4, padx=10)
        cbutton(b, "Export (Excel / CSV)", ACCENTS["slate"], self.export_match).grid(row=1, column=5, padx=4)
        self.lbl_cpi = tk.Label(b, text="", bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8))
        self.lbl_cpi.grid(row=2, column=0, columnspan=6, sticky="w")
        pw = ttk.Panedwindow(f, orient="vertical")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        a = tk.Frame(pw, bg=C_PANEL); c = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(c, weight=1)
        fr, self.tv_match = tree(a, ("ref", "loci", "alle", "miss", "lq", "lc", "rmp", "concl"),
                                 [120, 45, 80, 160, 80, 80, 75, 380], height=7,
                                 headings=("Reference", "Loci", "Alleles seen", "Loci with missing alleles", "log10 LR qual",
                                           "log10 LR cont", "log10 RMP", "Conclusion"))
        fr.pack(fill="both", expand=True)
        self.plot_match = PlotPanel(c, (8, 2.6))
        self.plot_match.pack(fill="both", expand=True)

    def _tab_bayes(self):
        f = self.tab_bayes
        o, b = card(f, "Bayesian MCMC - parameters integrated over their prior (continuous model)", ACCENTS["violet"])
        o.pack(fill="x", padx=8, pady=6)
        for i, (lab, key) in enumerate((("Iterations per chain", "mcmc_iter"), ("Chains", "mcmc_chains"), ("Importance draws", "is_draws"))):
            tk.Label(b, text=lab, bg=C_PANEL).grid(row=0, column=i * 2, sticky="w")
            ttk.Entry(b, textvariable=self.v[key], width=7).grid(row=0, column=i * 2 + 1, sticky="w", padx=(4, 14))
        cbutton(b, "Run Bayesian MCMC", ACCENTS["violet"], self.run_bayes).grid(row=0, column=6, padx=8)
        tk.Label(b, text="Priors: Mx ~ Dirichlet(1); mu ~ log-uniform(10, 1e5) RFU; omega ~ U(0.01, 1.5); beta ~ U(0,1); "
                         "xi ~ U(0, 0.5). Uses the propositions and settings of 'Analysis setup'.",
                 bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8)).grid(row=1, column=0, columnspan=7, sticky="w", pady=(4, 0))
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        a = tk.Frame(pw, bg=C_PANEL); c = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(c, weight=2)
        self.lbl_bayes = tk.Label(a, text="", bg=C_PANEL, fg=C_TEXT, font=FONT_B, justify="left", anchor="w", wraplength=380)
        self.lbl_bayes.pack(fill="x", padx=4, pady=4)
        fr, self.tv_bayes = tree(a, ("h", "p", "mean", "ci", "rhat", "ess"), [35, 55, 70, 120, 50, 50], height=14,
                                 headings=("H", "Param", "Mean", "95% interval", "R-hat", "ESS"))
        fr.pack(fill="both", expand=True)
        self.plot_bayes = PlotPanel(c, (7, 4))
        self.plot_bayes.pack(fill="both", expand=True)

    def _tab_dec(self):
        f = self.tab_dec
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=6)
        a = tk.Frame(pw, bg=C_PANEL); b = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(b, weight=1)
        tk.Label(a, text="Deconvolution: genotype probabilities of unknown contributors", bg=C_PANEL, fg=C_HEAD, font=FONT_B).pack(anchor="w")
        db_ = tk.Frame(a, bg=C_PANEL); db_.pack(fill="x")
        tk.Label(db_, text="Report genotype if probability >=", bg=C_PANEL).pack(side="left")
        ttk.Entry(db_, textvariable=self.v["dec_threshold"], width=5).pack(side="left", padx=3)
        cbutton(db_, "Export (Excel)", ACCENTS["slate"], lambda: self.export_deconvolution("xlsx")).pack(side="left", padx=2)
        cbutton(db_, "Save profile CSV", ACCENTS["amber"], lambda: self.export_deconvolution("csv")).pack(side="left", padx=2)
        cbutton(db_, "Add to case as reference", ACCENTS["teal"], self.add_deconvoluted).pack(side="left", padx=2)
        fr, self.tv_dec = tree(a, ("h", "m", "u", "g", "p"), [40, 90, 60, 110, 90], height=11,
                               headings=("Prop.", "Locus", "Unknown", "Genotype", "Probability"))
        fr.pack(fill="both", expand=True)
        tk.Label(a, text="Observed vs model-fitted peak heights (Hp)", bg=C_PANEL, fg=C_HEAD, font=FONT_B).pack(anchor="w", pady=(6, 0))
        fr, self.tv_fit = tree(a, ("m", "a", "o", "e", "r"), [90, 60, 80, 80, 70], height=8,
                               headings=("Locus", "Allele", "Observed", "Fitted", "Obs/Fit"))
        fr.pack(fill="both", expand=True)
        self.plot_dec = PlotPanel(b, (5, 4))
        self.plot_dec.pack(fill="both", expand=True)

    def _tab_validation(self):
        f = self.tab_val
        o, b = card(f, "Non-contributor test & sensitivity", ACCENTS["pink"])
        o.pack(fill="x", padx=8, pady=6)
        tk.Label(b, text="Random non-contributors N", bg=C_PANEL).grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v["nc_n"], width=7).grid(row=0, column=1, padx=4)
        ttk.Combobox(b, textvariable=self.v["nc_model"], values=["qualitative", "continuous"], width=12, state="readonly").grid(row=0, column=2, padx=4)
        cbutton(b, "Run non-contributor test", ACCENTS["pink"], self.run_nc).grid(row=0, column=3, padx=6)
        cbutton(b, "Sensitivity: Pr(D) and theta", ACCENTS["sky"], self.run_sensitivity).grid(row=0, column=4, padx=6)
        self.lbl_val = tk.Label(b, text="", bg=C_PANEL, fg=C_TEXT, font=FONT, anchor="w", justify="left")
        self.lbl_val.grid(row=1, column=0, columnspan=6, sticky="w", pady=(4, 0))
        self.plot_val = PlotPanel(f, (9, 3.6))
        self.plot_val.pack(fill="both", expand=True, padx=8, pady=(0, 6))

    def _tab_db(self):
        f = self.tab_db
        o, b = card(f, "Reference database (GeneMapper-format CSV + register)", ACCENTS["amber"])
        o.pack(fill="x", padx=8, pady=6)
        tk.Label(b, text="Database file", bg=C_PANEL).grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v["db_file"], width=60).grid(row=0, column=1, columnspan=3, sticky="we", padx=4)
        cbutton(b, "Browse", ACCENTS["slate"], lambda: self._pick(self.v["db_file"], save=True)).grid(row=0, column=4)
        cbutton(b, "Open / refresh", ACCENTS["sky"], self.db_refresh).grid(row=0, column=5, padx=4)
        tk.Label(b, text="Category", bg=C_PANEL).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(b, textvariable=self.v["db_category"], values=["Accused", "Victim", "Convict", "Missing person",
                                                                    "Relative", "Elimination (staff)", "Crime scene", "Other"],
                     width=18).grid(row=1, column=1, sticky="w", padx=4)
        cbutton(b, "Add selected sample", ACCENTS["green"], self.db_add).grid(row=1, column=2, padx=4, sticky="w")
        cbutton(b, "Remove from database", ACCENTS["rose"], self.db_remove).grid(row=1, column=3, padx=4, sticky="w")
        tk.Label(b, text="Search model", bg=C_PANEL).grid(row=2, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.v["db_model"], values=["qualitative", "continuous", "allele match (single source)"],
                     width=26, state="readonly").grid(row=2, column=1, sticky="w", padx=4)
        cbutton(b, "Search evidence against database", ACCENTS["amber"], self.db_search).grid(row=2, column=2, columnspan=2, padx=4, sticky="w")
        pw = ttk.Panedwindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        a = tk.Frame(pw, bg=C_PANEL); c = tk.Frame(pw, bg=C_PANEL)
        pw.add(a, weight=1); pw.add(c, weight=1)
        tk.Label(a, text="Profiles in database", bg=C_PANEL, fg=C_HEAD, font=FONT_B).pack(anchor="w")
        fr, self.tv_db = tree(a, ("id", "name", "cat", "case", "loci", "date"), [70, 120, 90, 120, 40, 80], height=12,
                              headings=("ID", "Name", "Category", "Case", "Loci", "Added"))
        fr.pack(fill="both", expand=True)
        tk.Label(c, text="Search results", bg=C_PANEL, fg=C_HEAD, font=FONT_B).pack(anchor="w")
        fr, self.tv_dbres = tree(c, ("rank", "name", "loci", "score"), [40, 160, 50, 160], height=12,
                                 headings=("#", "Profile", "Loci", "log10 LR / matches"))
        fr.pack(fill="both", expand=True)

    def _tab_report(self):
        f = self.tab_rep
        bar = tk.Frame(f, bg=C_BG)
        bar.pack(fill="x", padx=8, pady=6)
        cbutton(bar, "Export PDF report", ACCENTS["rose"], self.export_pdf).pack(side="left")
        cbutton(bar, "Export results (.json)", ACCENTS["slate"], self.export_json).pack(side="left", padx=6)
        cbutton(bar, "Save casework", ACCENTS["cyan"], self.save_casework).pack(side="left")
        self.txt_rep = tk.Text(f, font=("Consolas", 9), bg=C_PANEL, relief="flat", wrap="word",
                               highlightbackground=C_LINE, highlightthickness=1)
        self.txt_rep.pack(fill="both", expand=True, padx=8, pady=(0, 6))

    # ------------------------------------------------------------ helpers
    def _pick(self, var, save=False):
        if save:
            p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        else:
            p = filedialog.askopenfilename(filetypes=[("Tables", "*.csv *.txt *.tsv"), ("All files", "*.*")])
        if p:
            var.set(p)

    def _load_settings(self) -> dict:
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {"lab": "", "examiner": "", "designation": ""}

    def edit_settings(self):
        win = tk.Toplevel(self)
        win.title("Laboratory & officer")
        win.configure(bg=C_PANEL, padx=12, pady=10)
        vs = {}
        for i, (lab, key) in enumerate((("Laboratory / institution", "lab"), ("Reporting officer", "examiner"),
                                        ("Designation", "designation"))):
            tk.Label(win, text=lab, bg=C_PANEL).grid(row=i, column=0, sticky="w", pady=3)
            vs[key] = tk.StringVar(value=self.settings.get(key, ""))
            ttk.Entry(win, textvariable=vs[key], width=60).grid(row=i, column=1, pady=3, padx=6)

        def ok():
            self.settings = {k: v.get() for k, v in vs.items()}
            try:
                with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
                    json.dump(self.settings, fh, indent=2)
            except Exception:
                pass
            self.lbl_lab.configure(text=self.settings.get("lab") or "GenoLR")
            self._refresh_officer()
            win.destroy()
        cbutton(win, "Save", ACCENTS["teal"], ok).grid(row=3, column=1, sticky="e", pady=(8, 0))

    def _refresh_officer(self):
        s = self.settings
        self.lbl_officer.configure(text=f"Laboratory: {s.get('lab') or '-'}\nReporting officer: {s.get('examiner') or '-'}"
                                        f"{', ' + s['designation'] if s.get('designation') else ''}")

    def _log(self, msg):
        self.status.set(msg)

    def _bg(self, label, work, done):
        """Run work() in a thread; done(result) is called in the GUI thread."""
        if self.busy:
            messagebox.showinfo("Busy", "A calculation is already running.")
            return
        self.busy = True
        self._dot("#f59e0b")
        self.pbar.start(12)
        self.status.set(label + " ...")

        def runner():
            try:
                r = work(lambda m: self.q.put(("log", m)))
                self.q.put(("done", (done, r)))
            except (ValueError, KeyError) as e:
                self.q.put(("error", (str(e), "")))
            except Exception as e:
                self.q.put(("error", (str(e), traceback.format_exc())))
        threading.Thread(target=runner, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.status.set(payload)
                elif kind == "done":
                    self._finish()
                    done, r = payload
                    try:
                        done(r)
                    except Exception:
                        messagebox.showerror("Display error", traceback.format_exc())
                elif kind == "error":
                    self._finish(error=True)
                    msg, tb = payload
                    messagebox.showerror("Calculation failed", msg + (("\n\nDetails:\n" + tb[-1500:]) if tb else ""))
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _finish(self, error=False):
        self.busy = False
        self.pbar.stop()
        self._dot("#dc2626" if error else "#16a34a")
        if error:
            self.status.set("Error - see message")

    # ------------------------------------------------------------ samples
    def _add_sample(self, s: Sample):
        name = s.name or "Sample"
        base, k = name, 2
        while name in self.samples:
            name = f"{base}_{k}"; k += 1
        s.name = name
        s.profile.name = name
        self.samples[name] = s

    def _refresh_samples(self):
        tv = self.tv_side
        keep = [i for i in tv.selection() if i.startswith("s::")]
        tv.delete(*tv.get_children())
        n_ev = sum(1 for s in self.samples.values() if s.role == "evidence")
        ev = tv.insert("", "end", iid="__ev", text=f"Evidence ({n_ev})", open=True)
        rf = tv.insert("", "end", iid="__rf", text=f"References ({len(self.samples) - n_ev})", open=True)
        for s in self.samples.values():
            tag = " [CE]" if s.ce is not None else ""
            sub = getattr(s, "sub_role", None)
            if s.role == "reference" and s.name in self.ref_flags:
                hp, hd = self.ref_flags[s.name]["hp"].get(), self.ref_flags[s.name]["hd"].get()
                sub = "victim" if (hp and hd) else ("accused" if hp else (sub if sub in ("victim", "accused") else "other"))
            lab = {"victim": "  \u00b7 Victim", "accused": "  \u00b7 Accused", "other": "", "reference": ""}.get(sub, "")
            tv.insert(ev if s.role == "evidence" else rf, "end", iid="s::" + s.name, text=f"{s.name}{tag}{lab}")
        keep = [i for i in keep if tv.exists(i)]
        if keep:
            tv.selection_set(keep)
        res = tv.insert("", "end", iid="__res", text="Results", open=True)
        if self.result:
            tv.insert(res, "end", iid="r::lr", text=f"LR  {fmt_lr(self.result.get('reported_log10_lr') or 0)}")
        if self.match_result:
            tv.insert(res, "end", iid="r::ms", text=f"Match statistics ({len(self.match_result['rows'])})")
        if self.bayes_result:
            tv.insert(res, "end", iid="r::mc", text="Bayesian MCMC")
        evs = [s.name for s in self.samples.values() if s.role == "evidence"]
        names = list(self.samples)
        self.cmb_ev["values"] = evs
        if self.v["evidence"].get() not in evs:
            self.v["evidence"].set(evs[0] if evs else "")
        self.cmb_epg["values"] = names
        if hasattr(self, "cmb_xref"):
            self.cmb_xref["values"] = [""] + [x.name for x in self.samples.values() if x.role == "reference"]
        self.cmb_alle["values"] = names
        if names and not self.cmb_alle.get():
            self.cmb_alle.set(names[0])
        if names and not self.cmb_epg.get():
            self.cmb_epg.set(evs[0] if evs else names[0])
        rows = []
        for s in self.samples.values():
            src = s.source
            if s.ce is not None:
                md = s.ce.metadata
                src = f"{md.get('File', '')} | well {md.get('Well', '-')} | {md.get('Size standard', '')} | " + \
                      ("PROTECTED trace data (metadata only)" if s.ce.protected else f"{len(s.calls)} peaks called")
            rows.append((s.name, s.role, len([l for l in s.profile.loci.values() if l.alleles]),
                         "yes" if s.profile.has_heights() else "no", src))
        fill(self.tv_over, rows)
        self._refresh_refs()
        self._ev_changed()
        self.lbl_stat2.configure(text=f"Freq: {os.path.basename(self.freq_path) or '-'} | samples: {len(self.samples)} | "
                                      f"theta {self.v['theta'].get()} | AT {self.v['at'].get()} RFU")

    def _selected_sample(self) -> Optional[Sample]:
        sel = self.tv_side.selection()
        if sel and sel[0].startswith("s::"):
            return self.samples.get(sel[0][3:])
        n = self.cmb_alle.get()
        return self.samples.get(n)

    def _side_select(self):
        sel = self.tv_side.selection()
        if not sel:
            return
        iid = sel[0]
        if iid.startswith("s::"):
            n = iid[3:]
            self.cmb_alle.set(n); self.cmb_epg.set(n)
            self.show_alleles()
        elif iid == "r::lr":
            self.nb.select(self.tab_res)
        elif iid == "r::ms":
            self.nb.select(self.tab_match)
        elif iid == "r::mc":
            self.nb.select(self.tab_bayes)

    def _selected_samples(self) -> List[Sample]:
        """All profiles selected in the Case explorer (Ctrl/Shift-click selects several)."""
        out = [self.samples[i[3:]] for i in self.tv_side.selection() if i.startswith("s::") and i[3:] in self.samples]
        if not out:
            s = self._selected_sample()
            out = [s] if s else []
        return out

    def _set_role(self, role):
        """Evidence / Victim (Hp and Hd) / Accused (Hp) / Other reference (neither; tick Hp/Hd in Analysis setup)."""
        sel = self._selected_samples()
        if not sel:
            messagebox.showinfo("Profile role", "Select one or more profiles in the Case explorer first."); return
        for s in sel:
            self._place(s, role, quiet=len(sel) > 1)
        if len(sel) > 1:
            self.status.set(f"{len(sel)} profiles set as {role}.")

    def _toggle_role(self):
        """Move the selected profile(s) from Evidence to References or back. A profile moved back to the
        references gets the reference role it had before (victim / accused / other)."""
        sel = self._selected_samples()
        if not sel:
            messagebox.showinfo("Evidence \u2194 Reference", "Select the profile(s) to move in the Case explorer first."); return
        moved = []
        for s in sel:
            if s.role == "evidence":
                prev = getattr(s, "prev_ref_role", None) or "reference"
                self._place(s, prev, quiet=True)
                moved.append(f"{s.name} \u2192 {'other reference' if prev == 'reference' else prev}")
            else:
                s.prev_ref_role = getattr(s, "sub_role", None) if getattr(s, "sub_role", None) in ("victim", "accused") else None
                self._place(s, "evidence", quiet=True)
                moved.append(f"{s.name} \u2192 evidence")
        self.status.set("Moved: " + "; ".join(moved))

    def _place(self, s, role, quiet=False):
        s.role = "evidence" if role == "evidence" else "reference"
        s.sub_role = role
        self._refresh_samples()
        if role == "evidence":
            self.v["evidence"].set(s.name)
        elif s.name in self.ref_flags:
            self.ref_flags[s.name]["hp"].set(role in ("victim", "accused"))
            self.ref_flags[s.name]["hd"].set(role == "victim")
        if role != "evidence" and self.v["evidence"].get() == s.name:
            evs = [x.name for x in self.samples.values() if x.role == "evidence"]
            self.v["evidence"].set(evs[0] if evs else "")
        self._update_unknowns(); self._hyp_text(); self._ev_changed()
        self._refresh_samples()
        self.result = None
        if not quiet:
            self.status.set(f"{s.name} set as {dict(evidence='evidence', victim='victim (Hp and Hd)', accused='accused (Hp)', reference='other reference').get(role, role)}.")

    def _side_menu(self, event):
        """Right-click menu of the Case explorer."""
        iid = self.tv_side.identify_row(event.y)
        if iid and iid.startswith("s::") and iid not in self.tv_side.selection():
            self.tv_side.selection_set(iid)
        if not self._selected_samples():
            return
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="Evidence \u2194 Reference", command=self._toggle_role)
        m.add_separator()
        m.add_command(label="Set as evidence", command=lambda: self._set_role("evidence"))
        m.add_command(label="Set as victim (Hp and Hd)", command=lambda: self._set_role("victim"))
        m.add_command(label="Set as accused (Hp)", command=lambda: self._set_role("accused"))
        m.add_command(label="Set as other reference", command=lambda: self._set_role("reference"))
        m.add_separator()
        m.add_command(label="Show alleles", command=lambda: (self._side_select(), self.nb.select(self.tab_alle)))
        m.add_command(label="Show electropherogram", command=lambda: (self._side_select(), self.nb.select(self.tab_epg)))
        m.add_command(label="Rename...   F2", command=self._rename)
        m.add_command(label="Remove   Del", command=self._remove)
        try:
            m.tk_popup(event.x_root, event.y_root)
        finally:
            m.grab_release()

    def _rename(self):
        s = self._selected_sample()
        if not s:
            return
        new = simpledialog.askstring("Rename", "New name:", initialvalue=s.name, parent=self)
        if new and new != s.name:
            if new in self.samples:
                messagebox.showerror("Rename", "Name already used"); return
            old = s.name
            self.samples = OrderedDict((new if k == old else k, v) for k, v in self.samples.items())
            s.name = new; s.profile.name = new
            if old in self.ref_flags:
                self.ref_flags[new] = self.ref_flags.pop(old)
            if self.v["evidence"].get() == old:
                self.v["evidence"].set(new)
            self._refresh_samples()
            try:
                self.tv_side.selection_set("s::" + new)
            except Exception:
                pass

    def _drop_samples(self, names):
        for n in names:
            self.samples.pop(n, None)
            self.ref_flags.pop(n, None)
        if self.v["evidence"].get() not in self.samples:
            evs = [x.name for x in self.samples.values() if x.role == "evidence"]
            self.v["evidence"].set(evs[0] if evs else "")
        self.result = None
        self._refresh_samples()
        try:
            self._update_unknowns(); self._hyp_text(); self._ev_changed()
        except Exception:
            pass

    def _remove(self):
        sel = self._selected_samples()
        if not sel:
            messagebox.showinfo("Remove", "Select the profile(s) to remove (evidence, victim, accused or reference)."); return
        if len(sel) == 1:
            s = sel[0]
            kind = getattr(s, "sub_role", None) or s.role
            q = f"Remove the {kind} profile '{s.name}' from the case?"
        else:
            q = f"Remove these {len(sel)} profiles from the case?\n\n" + "\n".join(f"\u2022 {s.name}" for s in sel[:15]) + \
                ("\n..." if len(sel) > 15 else "")
        if not messagebox.askyesno("Remove", q + "\n\n(Files on disk, including the CSV files, are not deleted.)"):
            return
        self._drop_samples([s.name for s in sel])
        self.status.set(f"Removed {len(sel)} profile(s): " + ", ".join(s.name for s in sel[:6]) + ("..." if len(sel) > 6 else ""))

    def _clear_all(self):
        if not self.samples:
            return
        if not messagebox.askyesno("Clear all", f"Remove all {len(self.samples)} profiles from the case and start again?\n\n"
                                                "(Files on disk are not deleted.)"):
            return
        self._drop_samples(list(self.samples))
        self.status.set("All profiles removed - import the evidence and the references.")

    def _refresh_refs(self):
        for w in self.ref_grid.winfo_children():
            w.destroy()
        refs = [s for s in self.samples.values() if s.role == "reference"]
        old = self.ref_flags
        self.ref_flags = {}
        hdrs = ("Reference", "in Hp", "in Hd", "Loci")
        for j, h in enumerate(hdrs):
            tk.Label(self.ref_grid, text=h, bg="#e6f1ef", font=FONT_B, padx=6).grid(row=0, column=j, sticky="we")
        if not refs:
            tk.Label(self.ref_grid, text="No reference samples yet (import profiles, then mark them as Reference)",
                     bg=C_PANEL, fg=C_MUTED).grid(row=1, column=0, columnspan=4, sticky="w")
        for i, s in enumerate(refs, start=1):
            hp = old.get(s.name, {}).get("hp", tk.BooleanVar(value=True))
            hd = old.get(s.name, {}).get("hd", tk.BooleanVar(value=False))
            self.ref_flags[s.name] = {"hp": hp, "hd": hd}
            tk.Label(self.ref_grid, text=s.name, bg=C_PANEL, anchor="w").grid(row=i, column=0, sticky="w", padx=6)
            ttk.Checkbutton(self.ref_grid, variable=hp, command=self._hyp_text).grid(row=i, column=1)
            ttk.Checkbutton(self.ref_grid, variable=hd, command=self._hyp_text).grid(row=i, column=2)
            tk.Label(self.ref_grid, text=str(len(s.profile.loci)), bg=C_PANEL).grid(row=i, column=3)
        for w in self.ms_cond_frame.winfo_children():
            w.destroy()
        oldc = self.ms_cond
        self.ms_cond = {}
        for s in refs:
            v = oldc.get(s.name, tk.BooleanVar(value=False))
            self.ms_cond[s.name] = v
            ttk.Checkbutton(self.ms_cond_frame, text=s.name, variable=v).pack(side="left", padx=4)
        self._hyp_text()

    def _hyp_text(self):
        hp = [n for n, f in self.ref_flags.items() if f["hp"].get()]
        hd = [n for n, f in self.ref_flags.items() if f["hd"].get()]
        try:
            uh, ud = int(self.v["hp_unknowns"].get()), int(self.v["hd_unknowns"].get())
        except ValueError:
            return
        sh = " + ".join(hp + [f"U{i+1}" for i in range(uh)]) or "-"
        ud_l = [f"U{i+1}" for i in range(ud)]
        rel = self.v["hd_relationship"].get()
        if ud_l and rel != "unrelated" and self.v["hd_relative_of"].get():
            ud_l[0] += f" ({rel} of {self.v['hd_relative_of'].get()})"
        sd = " + ".join(hd + ud_l) or "-"
        try:
            self.cmb_relof["values"] = list(self.ref_flags)
        except Exception:
            pass
        warn = ""
        if len(hp) + uh != len(hd) + ud:
            warn = "\n(!) Different number of contributors under Hp and Hd"
        self.lbl_hyp.configure(text=f"Hp: {sh}\nHd: {sd}{warn}")
        try:
            self._show_readiness()
        except Exception:
            pass

    def _analysis_type(self):
        refs = list(self.ref_flags)
        if self.v["analysis_type"].get() == "single":
            poi = [n for n in refs if self.ref_flags[n]["hp"].get() and not self.ref_flags[n]["hd"].get()]
            keep = poi[0] if poi else (refs[0] if refs else None)
            for n in refs:
                self.ref_flags[n]["hp"].set(n == keep); self.ref_flags[n]["hd"].set(False)
            for v in self.ms_cond.values():
                v.set(False)
            self.v["hp_unknowns"].set("0"); self.v["hd_unknowns"].set("1")
            self.v["ms_n"].set("1")
        else:
            self.v["ms_n"].set("2")
        self._hyp_text()

    def _ev_changed(self):
        s = self.samples.get(self.v["evidence"].get())
        if not s:
            self.lbl_ev_info.configure(text="")
            return
        p = s.profile
        mx = max((len(l.alleles) for l in p.loci.values()), default=0)
        self.lbl_ev_info.configure(text=f"{len(p.loci)} loci, max {mx} alleles per locus (>= {math.ceil(mx / 2)} contributors), "
                                        f"peak heights: {'yes' if p.has_heights() else 'no - continuous model unavailable'}")

    # ------------------------------------------------------------ import
    def import_profiles(self):
        paths = filedialog.askopenfilenames(title="Profiles (GeneMapper-style tables)",
                                            filetypes=[("Tables", "*.csv *.txt *.tsv"), ("All files", "*.*")])
        if not paths:
            return
        n = 0
        for p in paths:
            try:
                profs = read_profiles_csv(p)
            except Exception as e:
                messagebox.showerror("Import", f"{os.path.basename(p)}: {e}")
                continue
            for name, prof in profs.items():
                ref_like = all(len(l.alleles) <= 2 for l in prof.loci.values()) and not prof.has_heights()
                role = "reference" if ref_like and self.samples else "evidence"
                if ref_like and any(k in name.lower() for k in ("ref", "accused", "suspect", "victim", "poi")):
                    role = "reference"
                self._add_sample(Sample(name, prof, role, os.path.basename(p)))
                n += 1
        self._refresh_samples()
        self.status.set(f"Imported {n} profile(s). Check roles (Evidence / Reference) in the case explorer.")

    def load_frequencies(self, path=None, meta=None):
        path = path or filedialog.askopenfilename(title="Allele frequency table", filetypes=[("CSV", "*.csv *.txt"), ("All", "*.*")])
        if not path:
            return
        self.freq_meta = dict(meta or {"name": os.path.basename(path)})
        self.freq_meta.pop("path", None)
        try:
            ft = FrequencyTable.from_csv(path)
        except Exception as e:
            messagebox.showerror("Frequencies", str(e)); return
        self.freq_path = path
        self.freq_embedded = {"freqs": ft.freqs, "names": ft.display_names}
        self.lbl_freq_side.configure(text=f"Frequencies: {self.freq_meta.get('name')} ({len(ft.freqs)} markers)", fg=ACCENTS["green"])
        if hasattr(self, "lbl_freqinfo"):
            m = self.freq_meta
            self.lbl_freqinfo.configure(text=f"{len(ft.freqs)} markers"
                                        + (f"; population: {m['population']}" if m.get("population") else "")
                                        + (f"; N = {m['n']}" if m.get("n") else "")
                                        + (f"; source: {m['source']}" if m.get("source") else ""))
        self._refresh_samples()

    def _freq(self) -> FrequencyTable:
        if not self.freq_embedded:
            raise ValueError("Load an allele-frequency table first (toolbar: Allele frequencies).")
        return FrequencyTable(self.freq_embedded["freqs"], min_freq=float(self.v["min_freq"].get()),
                              normalize=self.b["normalize"].get(), source=self.freq_path,
                              display_names=self.freq_embedded.get("names"))

    # ------------------------------------------------------------ kits & frequency library
    def _kit(self) -> dict:
        return self.kits.get(self.v["kit"].get()) or next(iter(self.kits.values()))

    def _kit_changed(self):
        k = self._kit()
        from .kits import kit_markers
        from .data import marker_type
        ms = kit_markers(k)
        n = {t: sum(1 for m in ms if marker_type(m) == t) for t in "AYXO"}
        txt = (f"{k['manufacturer']} - {n['A']} autosomal, {n['Y']} Y-STR, {n['X']} X-STR, {n['O']} other markers; "
               f"{len([d for d in k['dyes'] if d[1]])} dye(s) with markers; size standard {k.get('size_standard') or '-'}.")
        if not k.get("verified"):
            txt += "  Dye assignment / order not verified: load the kit panel/bins file or check against the kit manual."
        if k.get("note"):
            txt += "  " + k["note"]
        self.lbl_kit.configure(text=txt, fg=C_MUTED if k.get("verified") else ACCENTS["orange"])

    def _refresh_freq_list(self):
        from . import freqlib
        self.freq_lib = freqlib.list_tables()
        self.cmb_freq["values"] = list(self.freq_lib)
        if hasattr(self, "cmb_xfreq"):
            self.cmb_xfreq["values"] = list(self.freq_lib)

    def _freq_selected(self):
        meta = self.freq_lib.get(self.v["freq_choice"].get())
        if meta:
            self.load_frequencies(meta["path"], meta)

    def import_freq_table(self):
        from . import freqlib
        p = filedialog.askopenfilename(title="Frequency table (wide: Allele + markers, or long: Marker, Allele, Frequency/Count)",
                                       filetypes=[("Tables", "*.csv *.txt *.tsv"), ("All", "*.*")])
        if not p:
            return
        win = tk.Toplevel(self); win.title("Import frequency table"); win.configure(bg=C_PANEL, padx=12, pady=10)
        vs = {}
        for i, (lab, key, val) in enumerate((("Name in library", "name", os.path.splitext(os.path.basename(p))[0]),
                                             ("Population", "pop", ""), ("Source / citation", "src", ""), ("Sample size N", "n", ""))):
            tk.Label(win, text=lab, bg=C_PANEL).grid(row=i, column=0, sticky="w", pady=3)
            vs[key] = tk.StringVar(value=val)
            ttk.Entry(win, textvariable=vs[key], width=60).grid(row=i, column=1, pady=3, padx=6)

        def ok():
            try:
                n = int(vs["n"].get()) if vs["n"].get().strip() else None
                path = freqlib.import_table(p, vs["name"].get(), vs["pop"].get(), vs["src"].get(), n)
            except Exception as e:
                messagebox.showerror("Import frequency table", str(e), parent=win); return
            win.destroy()
            self._refresh_freq_list()
            name = next((k for k, v in self.freq_lib.items() if v["path"] == path), None)
            if name:
                self.v["freq_choice"].set(name); self._freq_selected()
            self.status.set(f"Frequency table imported into the library: {path}")
        cbutton(win, "Import", ACCENTS["lime"], ok).grid(row=4, column=1, sticky="e", pady=(8, 0))

    def build_freq_table(self):
        from . import freqlib
        files = filedialog.askopenfilenames(title="Reference profiles (single-source, one person per sample)",
                                            filetypes=[("Tables", "*.csv *.txt"), ("All", "*.*")])
        if not files:
            return
        name = simpledialog.askstring("Build frequency table", "Name for the new table:", initialvalue="Laboratory database", parent=self)
        if not name:
            return
        pop = simpledialog.askstring("Build frequency table", "Population description:", initialvalue="", parent=self) or ""
        try:
            path = freqlib.build_from_profiles(list(files), name, pop)
        except Exception as e:
            messagebox.showerror("Build frequency table", str(e)); return
        self._refresh_freq_list()
        self.status.set(f"Frequency table built by allele counting: {path}")

    def run_noc(self):
        ev = self.samples.get(self.v["evidence"].get())
        if not ev:
            messagebox.showinfo("Number of contributors", "Choose the evidence sample first."); return
        try:
            freq = self._freq()
        except Exception as e:
            messagebox.showerror("Number of contributors", str(e)); return
        known = {n: self.samples[n].profile for n, f in self.ref_flags.items() if f["hp"].get() and f["hd"].get()}
        from . import noc
        theta, at, pc = float(self.v["theta"].get()), float(self.v["at"].get()), float(self.v["dropin"].get())
        nmax = int(self.v["noc_max"].get())

        def work(log):
            return noc.estimate_noc(ev.profile, freq, known, nmax, theta, at, pc, float(self.v["lambda"].get()),
                                    self.b["stutter"].get(), progress=log)

        def done(r):
            self.noc_result = r
            lines = [f"Maximum allele count: {r['allele_counts']['max_alleles']} -> at least {r['allele_counts']['min_contributors']} contributor(s)",
                     f"Model: {r['model']}; assumed present: {', '.join(r['known']) or 'none'}", ""]
            for row in r["rows"]:
                if "error" in row:
                    lines.append(f"N={row['n']}: {row['error']}")
                else:
                    lines.append(f"N={row['n']}:  log-lik {row['loglik']:.1f}   BIC {row['bic']:.1f}" +
                                 (f"   gain vs N-1: 10^{row['log10_gain']:.1f}" if "log10_gain" in row else "") +
                                 (f"   Mx {row['mx']}" if "mx" in row else ""))
            lines += ["", f"Suggested number of contributors (lowest BIC): {r['suggested']}"]
            if r["suggested"] and messagebox.askyesno("Number of contributors", "\n".join(lines) +
                                                      "\n\nSet the unknowns so both propositions have this number of contributors?"):
                hp = sum(1 for f in self.ref_flags.values() if f["hp"].get())
                hd = sum(1 for f in self.ref_flags.values() if f["hd"].get())
                self.v["hp_unknowns"].set(str(max(0, r["suggested"] - hp)))
                self.v["hd_unknowns"].set(str(max(0, r["suggested"] - hd)))
                self.v["ms_n"].set(str(r["suggested"]))
            self.status.set(f"Number of contributors: suggested {r['suggested']}")
        self._bg("Estimating number of contributors", work, done)

    def _ce_sample(self, quiet=False) -> Optional[Sample]:
        smp = self.samples.get(self.cmb_epg.get())
        if smp is None or smp.ce is None:
            if not quiet:
                messagebox.showinfo("Electropherogram", "Select a sample imported from an .fsa/.hid file.")
            return None
        if smp.ce.protected:
            if not quiet:
                messagebox.showinfo("Electropherogram", smp.ce.protected_reason)
            return None
        return smp

    def _size(self, smp: Sample):
        from . import ce as CE
        choice = self.v["size_std"].get()
        c = smp.ce
        if choice == "Stored in file":
            if not c._file_sizing and c._file_sizemap is None:
                raise ValueError("This file contains no stored sizing table; choose 'Auto' or the size standard.")
            CE.size_sample(c)
        elif choice == "Auto":
            CE.size_sample(c)
        elif choice == "Custom...":
            txt = simpledialog.askstring("Custom size standard", "Fragment sizes in bp, comma separated:",
                                         initialvalue=getattr(self, "_custom_sizes", ""), parent=self)
            if not txt:
                raise ValueError("No sizes given")
            self._custom_sizes = txt
            CE.size_sample(c, custom_sizes=[float(x) for x in txt.replace(";", ",").split(",") if x.strip()])
        else:
            CE.size_sample(c, standard=choice, use_file_sizing=False)
        CE.find_peaks_all(c, float(self.v["ce_min_height"].get()))

    def ce_size(self):
        smp = self._ce_sample()
        if not smp:
            return
        try:
            self._size(smp)
        except Exception as e:
            from . import ce as CE
            smp.ce.sizing = None
            CE.find_peaks_all(smp.ce, float(self.v["ce_min_height"].get()), allow_unsized=True)
            messagebox.showwarning("Sizing", str(e) + "\n\nThe electropherogram is shown in scan units; peaks can still be "
                                                    "labelled by clicking them and exported as a profile CSV.")
        self._epg_refresh()

    def load_bins(self):
        from . import ce as CE
        p = filedialog.askopenfilename(title="Bins file (GeneMapper ID-X Bins export, or CSV Marker,Dye,Allele,Size,Left,Right)",
                                       filetypes=[("Bins", "*.txt *.csv"), ("All", "*.*")])
        if not p:
            return
        panels = None
        if p.lower().endswith(".txt") and messagebox.askyesno("Panels", "Also load the matching GeneMapper Panels file (dye colours and marker ranges)?"):
            panels = filedialog.askopenfilename(title="Panels file", filetypes=[("Panels", "*.txt"), ("All", "*.*")]) or None
        try:
            self.bins = CE.load_bins(p, panels)
            self._user_bins = self.bins
        except Exception as e:
            messagebox.showerror("Bins", str(e)); return
        self.lbl_bins_side.configure(text=f"Bins: {self.bins.name} ({len(self.bins.bins)} markers)", fg=ACCENTS["green"])
        self.status.set("Bins loaded - press 'Call alleles'.")

    def load_ladder(self):
        from . import ce as CE
        if not self.bins:
            messagebox.showinfo("Ladder", "Load the bins file first."); return
        p = filedialog.askopenfilename(title="Allelic ladder run (.fsa)", filetypes=[("CE", "*.fsa *.hid"), ("All", "*.*")])
        if not p:
            return
        try:
            lad = CE.load_ce(p)
            if lad.protected:
                raise ValueError(lad.protected_reason)
            CE.size_sample(lad)
            offs = CE.ladder_offsets(lad, self.bins)
        except Exception as e:
            messagebox.showerror("Ladder", str(e)); return
        messagebox.showinfo("Ladder", f"Bin offsets estimated for {len(offs)} markers.")

    def ce_calibrate(self):
        """Virtual bins from this run, using the known genotype of the sample (positive control / reference)
        or the allele list of an allelic ladder."""
        from . import ce as CE
        smp = self._ce_sample()
        if not smp:
            return
        if smp.ce.sizing is None:
            messagebox.showinfo("Calibrate", "Size the run first (step 1)."); return
        kit = self._kit()
        if not [d for d in kit["dyes"] if d[1]] or kit["dyes"][0][0].startswith("all dyes"):
            messagebox.showerror("Calibrate", "The selected kit has no verified dye order in the library. Load the kit's "
                                              "bins/panels file instead (step 2a), or add the kit to ~/.genolr/kits.json."); return
        win = tk.Toplevel(self); win.title("Calibrate bins"); win.configure(bg=C_PANEL, padx=12, pady=10)
        tk.Label(win, text=f"Run: {smp.name}   kit: {kit['name']}", bg=C_PANEL, font=FONT_B).grid(row=0, column=0, columnspan=2, sticky="w")
        tk.Label(win, text="Known genotype of this run (control / reference / ladder allele list):", bg=C_PANEL).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 2))
        src = tk.StringVar(value="")
        names = [n for n, x in self.samples.items() if x.ce is None]
        from .kits import KIT_DEFS
        LADDER = "This run is the ALLELIC LADDER (built-in allele list)"
        extra = [LADDER] if kit["name"] in KIT_DEFS else []
        if extra:
            src.set(LADDER if any(w in smp.name.lower() for w in ("ladder", "allelic")) else "")
        cmb = ttk.Combobox(win, textvariable=src, values=extra + names + ["From file..."], width=52, state="readonly")
        cmb.grid(row=2, column=0, sticky="w")
        tk.Label(win, text="File format: Sample Name, Marker, Allele 1..n (a ladder may list all its alleles in one row per marker).",
                 bg=C_PANEL, fg=C_MUTED, font=("Segoe UI", 8)).grid(row=3, column=0, columnspan=2, sticky="w")

        def ok():
            v = src.get()
            if v == "From file...":
                fp = filedialog.askopenfilename(parent=win, filetypes=[("Tables", "*.csv *.txt"), ("All", "*.*")])
                if not fp:
                    return
                prof = next(iter(read_profiles_csv(fp).values()))
            elif v in self.samples:
                prof = self.samples[v].profile
            elif v == LADDER:
                prof = None
            else:
                return
            from . import converter as CV
            try:
                if prof is None:
                    st = CV.ConvSettings(ladder_threshold=min(50.0, float(self.v["ce_min_height"].get())))
                    bins, warns = CV.bins_from_ladder(smp.ce, kit["name"], st)
                else:
                    geno = {l.marker: list(l.alleles) for l in prof.loci.values() if l.alleles}
                    bins, warns = CE.calibrate_bins(smp.ce, kit, geno, name=f"calibrated on {smp.name}",
                                                    min_height=float(self.v["ce_min_height"].get()),
                                                    exclude=CV._qc_exclude(smp.ce, kit["name"]), min_size=60.0)
            except Exception as e:
                messagebox.showerror("Calibrate", str(e), parent=win); return
            win.destroy()
            self.bins = bins
            self._bins_cache[kit["name"]] = bins
            self.calibration_warnings = warns
            self.lbl_bins_side.configure(text=f"Bins: calibrated on {smp.name} ({len(bins.bins)} markers)", fg=ACCENTS["violet"])
            msg = f"Virtual bins created for {len(bins.bins)} markers from {smp.name}."
            if warns:
                msg += "\n\nCheck:\n- " + "\n- ".join(warns[:12])
            msg += "\n\nCalls made with calibrated bins are provisional and must be reviewed in the electropherogram."
            messagebox.showinfo("Calibrate", msg)
            self.ce_call(all_samples=True)
        cbutton(win, "Calibrate", ACCENTS["violet"], ok).grid(row=4, column=0, sticky="e", pady=(8, 0))

    def ce_call(self, all_samples=False):
        from . import ce as CE
        if not self.bins:
            messagebox.showinfo("Call alleles", "Load bins (2a) or calibrate them (2b) first."); return
        targets = [x for x in self.samples.values() if x.ce is not None and not x.ce.protected] if all_samples else [self._ce_sample()]
        n = 0
        for smp in targets:
            if smp is None:
                continue
            try:
                if smp.ce.sizing is None:
                    self._size(smp)
                self._recall(smp, keep_edits=False)
            except Exception as e:
                messagebox.showerror("Call alleles", f"{smp.name}: {e}"); continue
            n += 1
        self._refresh_samples()
        self._epg_refresh()
        self.status.set(f"Alleles called for {n} run(s). Review the labels; click a peak to correct it.")

    def _rfu_changed(self):
        """Min RFU edited: re-call the shown run at once (hand edits kept) so the EPG, the allele table and the
        profile used in the case all follow the new threshold."""
        smp = self._ce_sample(quiet=True)
        if not smp or self.bins is None or smp.ce is None or smp.ce.sizing is None:
            return
        old = getattr(smp, "called_at", None)
        if old is not None and abs(old - self._min_rfu()) < 1e-9:
            return
        self._recall(smp, keep_edits=True)
        self._refresh_samples(); self._epg_refresh()
        self._update_unknowns(); self._hyp_text(); self._ev_changed()
        self.status.set(f"{smp.name}: alleles re-called at Min RFU {self._min_rfu():g} "
                        f"({sum(1 for l in smp.profile.loci.values() if l.alleles)} markers); the case uses the updated profile.")

    def _rebuild_profile(self, smp: Sample):
        from . import ce as CE
        from . import converter as CV
        smp.profile = CE.peaks_to_profile(smp.ce, smp.ce.peaks, list(self.bins.bins) if self.bins else None)
        smp.profile.name = smp.name
        if smp.role == "reference" and getattr(smp, "ref_choice", None):
            CV.apply_allele_choice(smp.profile, smp.ref_choice)
        smp.calls = [p.as_dict() for p in smp.ce.peaks if p.marker]
        smp.source = (smp.source or "") + ("" if smp.source.endswith("(edited)") else " (edited)")

    def _min_rfu(self) -> float:
        try:
            return max(1.0, float(self.v["ce_min_height"].get()))
        except ValueError:
            return 50.0

    def _recall(self, smp: Sample, keep_edits: bool = True):
        """(Re-)call the alleles of a run at the current Min RFU with the artefact filters; labels edited by
        hand (status 'edited' / 'added manually' / 'removed (artefact)') are kept when keep_edits is True."""
        from . import converter as CV
        at = self._min_rfu()
        manual = [p for p in (smp.ce.peaks or []) if p.status in ("edited", "added manually", "removed (artefact)",
                                                                  "removed (analyst)")] if keep_edits else []
        kit = self.v["kit"].get()
        CV.call_sample(smp.ce, self.bins, CV.ConvSettings(threshold=at), kit)
        for m in manual:
            twin = next((p for p in smp.ce.peaks if p.dye == m.dye and abs(p.scan - m.scan) <= 2), None)
            if twin is not None:
                twin.marker, twin.allele, twin.status = m.marker, m.allele, m.status
            elif not m.status.startswith("removed") and m.height >= at:
                smp.ce.peaks.append(m)
        smp.profile = CE_peaks_profile(smp, self.bins)
        if smp.role == "reference" and getattr(smp, "ref_choice", None):
            CV.apply_allele_choice(smp.profile, smp.ref_choice)
        smp.calls = [p.as_dict() for p in smp.ce.peaks if p.marker]
        smp.called_at = at

    def ce_use_profile(self):
        """Put the run's profile into the case at once, re-called at the current Min RFU if it was changed,
        with the role chosen here (evidence / victim / accused / other reference)."""
        smp = self._ce_sample()
        if not smp:
            return
        changed = ""
        if self.bins is not None and smp.ce is not None and smp.ce.sizing is not None:
            old = getattr(smp, "called_at", None)
            if old is None or abs(old - self._min_rfu()) > 1e-9:
                self._recall(smp, keep_edits=True)
                changed = f" (re-called at Min RFU {self._min_rfu():g}" + (f", was {old:g})" if old is not None else ")")
        if not [l for l in smp.profile.loci.values() if l.alleles]:
            messagebox.showinfo("Use profile", f"No alleles above Min RFU {self._min_rfu():g} in {smp.name}."); return
        cur = "evidence" if smp.role == "evidence" else ("victim" if smp.name in self.ref_flags and self.ref_flags[smp.name]["hd"].get() else
                                                            "accused" if smp.name in self.ref_flags else "evidence")
        self._ask_role(smp, cur, changed)

    def _ask_role(self, smp, current, changed):
        win = tk.Toplevel(self); win.title("Use profile in case"); win.configure(bg=C_PANEL, padx=14, pady=10)
        win.transient(self); win.grab_set()
        n = sum(1 for l in smp.profile.loci.values() if l.alleles)
        tk.Label(win, text=f"{smp.name}: {n} markers with alleles{changed}", bg=C_PANEL, font=FONT_B).pack(anchor="w")
        tk.Label(win, text="Use this profile as:", bg=C_PANEL).pack(anchor="w", pady=(6, 4))
        bar = tk.Frame(win, bg=C_PANEL); bar.pack(fill="x")
        for role, label, col in (("evidence", "Evidence", ACCENTS["teal"]), ("victim", "Victim", ACCENTS["amber"]),
                                 ("accused", "Accused", ACCENTS["rose"]), ("reference", "Other reference", ACCENTS["indigo"])):
            b = cbutton(bar, label + ("  \u2713" if role == current else ""), col,
                        lambda r=role: (win.destroy(), self._apply_profile(smp, r, changed)))
            b.pack(side="left", padx=3)

    def _apply_profile(self, smp, role, changed=""):
        from . import converter as CV
        smp.role = "evidence" if role == "evidence" else "reference"
        smp.sub_role = role
        if not (smp.source or "").endswith("(edited)") and changed:
            smp.source = (smp.source or "") + " (edited)"
        self._refresh_samples()
        if role == "evidence":
            self.v["evidence"].set(smp.name)
        elif smp.name in self.ref_flags:
            self.ref_flags[smp.name]["hp"].set(role in ("victim", "accused"))
            self.ref_flags[smp.name]["hd"].set(role == "victim")
        self._update_unknowns()
        self._hyp_text(); self._ev_changed()
        # keep the CSV files of this session in step with the profile now used
        self._write_session_csv(smp, role)
        self.result = None
        have_ev = any(s.role == "evidence" and s.profile.loci for s in self.samples.values())
        have_ref = any(s.role == "reference" for s in self.samples.values())
        nxt = "Ready: press 'Calculate LR'." if have_ev and have_ref else "Now add the " + ("references." if have_ev else "evidence.")
        self.status.set(f"{smp.name} set as {role}{changed}. {nxt}")
        self._toast(f"{smp.name} is now the {role}", [f"{sum(1 for l in smp.profile.loci.values() if l.alleles)} markers{changed}", nxt])
        self._epg_refresh()
        if have_ev and have_ref:
            self.nb.select(self.tab_setup)

    def _write_session_csv(self, smp, role):
        """Rewrite the CSV files of a profile in this session's CSV folder, so that the files always match
        the profile used for the LR (after a role change or label edits)."""
        from . import converter as CV
        out = next(iter(self._csv_dirs.values()), None)
        if not out:
            return
        try:
            rows = CV.final_rows(smp.profile, CV.ConvSettings())
            with open(os.path.join(out, f"{smp.name}_Autosomal.csv"), "w", newline="", encoding="utf-8") as fh:
                fh.write(CV.csv_alleles(smp.name, rows, role != "evidence"))
            if role == "evidence":
                with open(os.path.join(out, f"Continuous_{smp.name}_Evidence.csv"), "w", newline="", encoding="utf-8") as fh:
                    fh.write(CV.csv_continuous(smp.name, rows))
        except OSError:
            pass

    def ce_export_peaks(self):
        from . import ce as CE
        smp = self._ce_sample()
        if not smp:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{smp.name}_peaks.csv", filetypes=[("CSV", "*.csv")])
        if p:
            CE.write_peak_table(p, smp.ce)
            self.status.set("Peak table written: " + p)

    def ce_export_profile(self):
        smp = self._ce_sample()
        if not smp:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{smp.name}_profile.csv", filetypes=[("CSV", "*.csv")])
        if p:
            write_profiles_csv(p, [smp.profile])
            self.status.set("Profile (alleles + heights, GeneMapper layout) written: " + p)

    def _epg_dye_order(self, c):
        """Dye panels top to bottom: the marker dyes in order, the size standard last."""
        return [d for d in sorted(c.traces) if d != c.size_dye] + ([c.size_dye] if c.size_dye in c.traces else [])

    def _epg_sample_changed(self):
        smp = self.samples.get(self.cmb_epg.get())
        for w in self.dye_bar.winfo_children():
            w.destroy()
        self._epg_sel, self._epg_solo, self._epg_xlim, self._epg_ylim = set(), None, None, {}
        self._epg_undo_stack = []
        if smp is not None and smp.ce is not None and not smp.ce.protected:
            names = ["All dyes"] + [smp.ce.dye_names.get(d, f"dye {d}") + (" (size std)" if d == smp.ce.size_dye else "")
                                    for d in self._epg_dye_order(smp.ce)]
            self.cmb_epg_panel.configure(values=names); self.cmb_epg_panel.set("All dyes")
            self.cmb_epg_marker.configure(values=list(self.bins.ranges) if self.bins else [])
            self.cmb_epg_marker.set("")
            for d in self._epg_dye_order(smp.ce):
                nm = smp.ce.dye_names.get(d, f"dye {d}") + (" (size std)" if d == smp.ce.size_dye else "")
                tk.Checkbutton(self.dye_bar, text=nm, variable=self.dye_vars[d], bg=C_BG, fg=smp.ce.colour(d), selectcolor="white",
                               activebackground=C_BG, font=FONT_B, command=self.draw_epg).pack(side="left", padx=3)
        self._epg_refresh()

    def _epg_refresh(self):
        smp = self.samples.get(self.cmb_epg.get())
        tv = self.tv_peaks
        self._epg_quiet = True
        tv.delete(*tv.get_children())
        self._epg_rowpeak = {}
        if smp is not None and smp.ce is not None:
            only = self.var_epg_labelled.get() if hasattr(self, "var_epg_labelled") else False
            order = {d: i for i, d in enumerate(self._epg_dye_order(smp.ce))}
            n = 0
            for p in sorted(smp.ce.peaks, key=lambda p: (order.get(p.dye, 99), p.size if p.size == p.size else p.scan)):
                if only and not p.marker:
                    continue
                iid = f"p{id(p)}"
                self._epg_rowpeak[iid] = p
                tags = ("odd",) if n % 2 else ()
                if p.status.startswith(("off", "removed", "pull")):
                    tags += ("bad",)
                elif p.allele:
                    tags += ("good",)
                tv.insert("", "end", iid=iid, tags=tags, values=(
                    p.dye, f"{p.size:.2f}" if p.size == p.size else f"scan {p.scan}", f"{p.height:.0f}", p.marker, p.allele, p.status))
                n += 1
            keep = [f"p{i}" for i in self._epg_sel if f"p{i}" in self._epg_rowpeak]
            if keep:
                tv.selection_set(keep); tv.see(keep[0])
        self._epg_quiet = False
        self.draw_epg()

    def _peak_by_row(self):
        smp = self._ce_sample(quiet=True)
        sel = self.tv_peaks.selection()
        if not smp or not sel or sel[0] not in self._epg_rowpeak:
            return None, None
        return smp, self._epg_rowpeak[sel[0]]

    def _epg_table_select(self):
        if self._epg_quiet:
            return
        new = {id(self._epg_rowpeak[i]) for i in self.tv_peaks.selection() if i in self._epg_rowpeak}
        if new == self._epg_sel:
            return
        self._epg_sel = new
        smp = self._ce_sample(quiet=True)
        if smp is not None and smp.ce is not None and smp.ce.sizing is not None and self._epg_sel:
            p = next(p for p in smp.ce.peaks if id(p) in self._epg_sel)
            lo, hi = self._epg_xlim or self._epg_full_x(smp.ce)
            if not lo <= p.size <= hi:              # bring the selected peak into view
                w = hi - lo
                self._epg_xlim = (p.size - w / 2, p.size + w / 2)
        self.draw_epg()

    def _epg_sync_table(self):
        self._epg_quiet = True
        ids = [f"p{i}" for i in self._epg_sel if f"p{i}" in self._epg_rowpeak]
        self.tv_peaks.selection_set(ids)
        if ids:
            self.tv_peaks.see(ids[0])
        self._epg_quiet = False

    def _epg_selected_peaks(self, smp):
        return [p for p in smp.ce.peaks if id(p) in self._epg_sel]

    def _epg_delete_selected(self):
        """Delete the allele labels of the selected peaks (allele, stutter, pull-up, spike...). The peak stays
        in the trace, marked 'removed (analyst)', and is left out of the profile used for the LR."""
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None:
            return
        sel = [p for p in self._epg_selected_peaks(smp) if not p.status.startswith("removed")]
        if not sel:
            self.status.set("Select one or more labelled peaks (click them in the electropherogram or the table), then press Delete.")
            return
        self._epg_undo_stack.append([(p, p.marker, p.allele, p.status, p.height) for p in sel])
        for p in sel:
            p.status = "removed (analyst)"
        self._epg_edited(smp, "Deleted " + ", ".join(f"{p.marker or 'dye ' + str(p.dye)} {p.allele or f'{p.size:.1f} bp'}" for p in sel[:8])
                         + ("..." if len(sel) > 8 else ""))

    def _epg_delete_below_ask(self):
        v = simpledialog.askfloat("Delete labels below RFU", "Delete all labels below (RFU):", parent=self,
                                  initialvalue=float(self.var_epg_cut.get() or 200), minvalue=1)
        if v:
            self.var_epg_cut.set(f"{v:g}")
            self._epg_delete_below(cut=v)

    def _epg_cut_step(self, d):
        try:
            v = float(self.var_epg_cut.get())
        except ValueError:
            v = 200.0
        self.var_epg_cut.set(f"{max(1, v + d):g}")
        return "break"

    def _epg_delete_below(self, cut=None, in_view=None, confirm=True):
        """Delete at once the labels of all peaks (alleles, stutter, pull-up, noise) below an RFU value, in the
        whole profile or only in the panels / size range in view. Size-standard peaks are never touched.
        One step: Ctrl+Z restores all of them."""
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None:
            return
        try:
            cut = float(self.var_epg_cut.get() if cut is None else cut)
        except ValueError:
            messagebox.showerror("Delete below RFU", "Enter a number (RFU)."); return
        if in_view is None:
            in_view = bool(self.var_epg_cut_view.get())
        c = smp.ce
        sized = c.sizing is not None
        dyes = set(self._epg_axes.values()) if in_view and self._epg_axes else set(c.traces)
        dyes.discard(c.size_dye)
        lo, hi = (self._epg_xlim or self._epg_full_x(c)) if in_view else (-1e9, 1e9)
        hit = [p for p in c.peaks if p.dye in dyes and p.allele and not p.status.startswith("removed")
               and p.height < cut and lo <= (p.size if sized else p.scan) <= hi]
        if not hit:
            self.status.set(f"No labelled peaks below {cut:g} RFU" + (" in view." if in_view else ".")); return
        by_m = collections.Counter(p.marker or f"dye {p.dye}" for p in hit)
        if confirm:
            lst = ", ".join(f"{m} ({n})" for m, n in by_m.most_common(12)) + (" ..." if len(by_m) > 12 else "")
            if not messagebox.askyesno("Delete below RFU", f"Delete {len(hit)} label(s) below {cut:g} RFU "
                                                           f"{'in the view' if in_view else 'in the whole profile'} of {smp.name}?\n\n{lst}"
                                                           "\n\nCtrl+Z (Undo) restores them."):
                return
        self._epg_undo_stack.append([(p, p.marker, p.allele, p.status, p.height) for p in hit])
        for p in hit:
            p.status = "removed (analyst)"
        self._epg_sel = set()
        self._epg_edited(smp, f"Deleted {len(hit)} label(s) below {cut:g} RFU at {len(by_m)} marker(s)")

    def _epg_undo(self):
        smp = self._ce_sample(quiet=True)
        if not smp or not self._epg_undo_stack:
            self.status.set("Nothing to undo."); return
        last = self._epg_undo_stack.pop()
        for p, m, a, st, h in last:
            p.marker, p.allele, p.status, p.height = m, a, st, h
            if st == "_new":
                try:
                    smp.ce.peaks.remove(p)
                except ValueError:
                    pass
        self._epg_sel = {id(x[0]) for x in last}
        self._epg_edited(smp, f"Undone: {len(last)} label change(s)")

    def _epg_restore_all(self):
        """Call the run again with the automatic filters, discarding every label edit of this sample."""
        smp = self._ce_sample()
        if not smp or smp.ce is None or self.bins is None:
            return
        if not messagebox.askyesno("Restore all labels", f"Discard all label edits of {smp.name} and call its alleles again "
                                                         f"at Min RFU {self._min_rfu():g}?"):
            return
        self._recall(smp, keep_edits=False)
        self._epg_sel, self._epg_undo_stack = set(), []
        self._epg_edited(smp, "All labels restored", rebuild=False)

    def _epg_edited(self, smp, what, rebuild=True):
        """After any label change: rebuild the profile, keep the session CSV files in step and tell the user
        that the LR will now use the edited profile."""
        if rebuild:
            self._rebuild_profile(smp)
        self.result = None
        try:
            self._write_session_csv(smp, getattr(smp, "sub_role", None) or smp.role)
        except Exception:
            pass
        self._epg_refresh(); self._refresh_samples()
        try:
            self._ev_changed()
        except Exception:
            pass
        n = sum(1 for l in smp.profile.loci.values() if l.alleles)
        self.status.set(f"{smp.name}: {what}. Profile now {n} markers; the LR will use the edited profile (Ctrl+Z undoes).")

    def _epg_full_x(self, c):
        if c.sizing is None:
            n = len(next(iter(c.traces.values())))
            return (0, n)
        return (max(40, min(c.sizing.sizes) - 10), min(520, max(c.sizing.sizes) + 10))

    def _epg_zoom(self, factor, centre=None):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None:
            return
        flo, fhi = self._epg_full_x(smp.ce)
        lo, hi = self._epg_xlim or (flo, fhi)
        c = (lo + hi) / 2 if centre is None else centre
        w = max(3.0, (hi - lo) * factor)
        if w >= (fhi - flo):
            self._epg_xlim = None
        else:
            lo2 = min(max(flo, c - (c - lo) * factor), fhi - w)
            self._epg_xlim = (lo2, lo2 + w)
        self.draw_epg()

    def _epg_pan(self, frac):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None or self._epg_xlim is None:
            return
        flo, fhi = self._epg_full_x(smp.ce)
        lo, hi = self._epg_xlim
        d = (hi - lo) * frac
        d = max(flo - lo, min(fhi - hi, d))
        self._epg_xlim = (lo + d, hi + d)
        self.draw_epg()

    def _epg_full_view(self):
        self._epg_xlim, self._epg_solo, self._epg_ylim = None, None, {}
        try:
            self.cmb_epg_panel.set("All dyes"); self.cmb_epg_marker.set("")
        except Exception:
            pass
        self.draw_epg()

    def _epg_zoom_marker(self, m):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None or not self.bins or m not in self.bins.ranges:
            return
        lo, hi = self.bins.ranges[m]
        pad = max(2.0, 0.08 * (hi - lo))
        self._epg_xlim = (lo - pad, hi + pad)
        self._epg_solo = self.bins.channel(m, smp.ce)      # show the marker's own dye panel
        try:
            names = list(self.cmb_epg_panel.cget("values"))
            self.cmb_epg_panel.set(names[1 + self._epg_dye_order(smp.ce).index(self._epg_solo)])
        except Exception:
            pass
        self.draw_epg()

    def _epg_set_panel(self, name):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None:
            return
        names = list(self.cmb_epg_panel.cget("values"))
        i = names.index(name) if name in names else 0
        self._epg_solo = None if i == 0 else self._epg_dye_order(smp.ce)[i - 1]
        self.draw_epg()

    def _epg_peak_at(self, smp, ax, event):
        """Labelled (or any) peak of this panel nearest to the click, within a few pixels."""
        d = self._epg_axes.get(ax)
        sized = smp.ce.sizing is not None
        cand = [p for p in smp.ce.peaks if p.dye == d and (p.size == p.size or not sized)]
        if not cand:
            return None
        to_px = ax.transData.transform
        best, bd = None, 1e9
        for p in cand:
            xp = p.size if sized else p.scan
            px, py = to_px((xp, p.height))
            dist = abs(px - event.x) + 0.25 * max(0.0, abs(py - event.y) - 12)   # x matters most; label sits above the peak
            if dist < bd:
                best, bd = p, dist
        return best if bd <= 10 else None

    def _edit_peak_from_table(self):
        smp, p = self._peak_by_row()
        if p is not None:
            self._label_dialog(smp, p)

    def _clear_peak_label(self):
        self._epg_delete_selected()

    def _add_manual_peak(self):
        from .ce import Peak
        smp = self._ce_sample()
        if not smp:
            return
        txt = simpledialog.askstring("Add peak", "Dye number, size in bp (or scan number if not sized), height (RFU)  e.g.  1, 152.3, 420", parent=self)
        if not txt:
            return
        try:
            d, sz, h = [float(x) for x in txt.split(",")]
        except ValueError:
            messagebox.showerror("Add peak", "Enter three numbers separated by commas"); return
        if smp.ce.sizing is None:
            p = Peak(int(d), int(sz), float("nan"), h, 0.0, status="added manually")
        else:
            p = Peak(int(d), 0, sz, h, 0.0, status="added manually")
        p._new = True
        smp.ce.peaks.append(p)
        self._label_dialog(smp, p)

    def _label_dialog(self, smp: Sample, p):
        from .kits import kit_markers, kit_dye_of
        kit = self._kit()
        markers = list(self.bins.bins) if self.bins else kit_markers(kit)
        dye_of = (self.bins.dyes if self.bins else kit_dye_of(kit))
        same = [m for m in markers if dye_of.get(m) in (None, p.dye)] or markers
        win = tk.Toplevel(self); win.title("Label peak"); win.configure(bg=C_PANEL, padx=12, pady=10)
        where = f"{p.size:.2f} bp" if p.size == p.size else f"scan {p.scan}"
        tk.Label(win, text=f"{smp.name}: dye {p.dye} ({smp.ce.dye_names.get(p.dye, '')}), {where}, {p.height:.0f} RFU",
                 bg=C_PANEL, font=FONT_B).grid(row=0, column=0, columnspan=2, sticky="w")
        mv = tk.StringVar(value=p.marker or (same[0] if same else "")); av = tk.StringVar(value=p.allele)
        hv = tk.StringVar(value=f"{p.height:.0f}")
        tk.Label(win, text="Marker", bg=C_PANEL).grid(row=1, column=0, sticky="w")
        ttk.Combobox(win, textvariable=mv, values=same, width=18).grid(row=1, column=1, sticky="w", pady=2)
        tk.Label(win, text="Allele", bg=C_PANEL).grid(row=2, column=0, sticky="w")
        ttk.Entry(win, textvariable=av, width=10).grid(row=2, column=1, sticky="w", pady=2)
        tk.Label(win, text="Height (RFU)", bg=C_PANEL).grid(row=3, column=0, sticky="w")
        ttk.Entry(win, textvariable=hv, width=10).grid(row=3, column=1, sticky="w", pady=2)

        def save(kind):
            self._epg_undo_stack.append([(p, p.marker, p.allele, "_new" if getattr(p, "_new", False) else p.status, p.height)])
            p._new = False
            if kind == "artefact":
                p.marker, p.allele, p.status = p.marker or mv.get(), "", "removed (artefact)"
            else:
                p.marker, p.allele = mv.get().strip(), format_allele(av.get())
                try:
                    p.height = float(hv.get())
                except ValueError:
                    pass
                p.status = "edited"
            win.destroy()
            self._epg_sel = {id(p)}
            self._epg_edited(smp, f"Label set: {p.marker} {p.allele}" if kind != "artefact" else "Marked as artefact")
        bb = tk.Frame(win, bg=C_PANEL); bb.grid(row=4, column=0, columnspan=2, pady=(8, 0), sticky="e")
        cbutton(bb, "Save label", ACCENTS["green"], lambda: save("label")).pack(side="left", padx=2)
        cbutton(bb, "Mark as artefact", ACCENTS["rose"], lambda: save("artefact")).pack(side="left", padx=2)

    def _epg_toolbar_busy(self):
        tb = getattr(self.plot_epg.canvas, "toolbar", None)
        return tb is not None and bool(getattr(tb, "mode", ""))

    def _epg_press(self, event):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None or event.inaxes not in self._epg_axes or event.xdata is None or self._epg_toolbar_busy():
            return
        try:
            self.plot_epg.canvas.get_tk_widget().focus_set()
        except Exception:
            pass
        ax = event.inaxes
        p = self._epg_peak_at(smp, ax, event)
        if event.button == 3:
            self._epg_menu(event, smp, ax, p); return
        if event.button != 1:
            return
        if event.dblclick:
            if p is not None:
                self._label_dialog(smp, p)
            else:                                   # double-click on a panel: show it alone / all panels again
                d = self._epg_axes[ax]
                self._epg_solo = None if self._epg_solo == d else d
                try:
                    names = list(self.cmb_epg_panel.cget("values"))
                    self.cmb_epg_panel.set("All dyes" if self._epg_solo is None else names[1 + self._epg_dye_order(smp.ce).index(d)])
                except Exception:
                    pass
                self.draw_epg()
            return
        add = bool(event.key) and any(k in str(event.key) for k in ("control", "shift", "ctrl"))
        if p is not None:
            if add:
                self._epg_sel ^= {id(p)}
            else:
                self._epg_sel = {id(p)}
            self._epg_sync_table(); self.draw_epg()
            where = f"{p.size:.2f} bp" if p.size == p.size else f"scan {p.scan}"
            self.status.set(f"Selected {p.marker or 'peak'} {p.allele} ({where}, {p.height:.0f} RFU, {p.status or 'called'}). "
                            "Delete = remove label, double-click = edit.")
            return
        self._epg_drag = (ax, event.xdata, add)

    def _epg_motion(self, event):
        if not self._epg_drag or event.inaxes is not self._epg_drag[0] or event.xdata is None:
            return
        ax, x0 = self._epg_drag[0], self._epg_drag[1]
        span = getattr(self, "_epg_span", None)
        try:
            if span is not None:
                span.remove()
        except Exception:
            pass
        self._epg_span = ax.axvspan(min(x0, event.xdata), max(x0, event.xdata), color="#fde68a", alpha=0.5, zorder=0)
        self.plot_epg.canvas.draw_idle()

    def _epg_release(self, event):
        drag, self._epg_drag = self._epg_drag, None
        self._epg_span = None
        if not drag:
            return
        ax, x0, add = drag
        x1 = event.xdata if (event.inaxes is ax and event.xdata is not None) else x0
        smp = self._ce_sample(quiet=True)
        if smp is None:
            return
        sized = smp.ce.sizing is not None
        if abs(x1 - x0) >= (1.0 if sized else 15) and add:
            # Shift/Ctrl-drag: select every labelled peak of this panel inside the range (e.g. a row of artefacts)
            d = self._epg_axes.get(ax)
            lo, hi = min(x0, x1), max(x0, x1)
            got = {id(p) for p in smp.ce.peaks if p.dye == d and p.allele and not p.status.startswith("removed")
                   and lo <= (p.size if sized else p.scan) <= hi}
            self._epg_sel |= got
            self._epg_sync_table()
            self.status.set(f"{len(self._epg_sel)} peak(s) selected - press Delete to remove their labels.")
        elif abs(x1 - x0) >= (1.0 if sized else 15):
            self._epg_xlim = (min(x0, x1), max(x0, x1))
        elif not add:
            self._epg_sel = set(); self._epg_sync_table()
        self.draw_epg()

    def _epg_scroll(self, event):
        smp = self._ce_sample(quiet=True)
        if not smp or smp.ce is None or event.inaxes not in self._epg_axes or event.xdata is None:
            return
        up = event.button == "up" or getattr(event, "step", 0) > 0
        key = str(event.key or "")
        if "control" in key or "ctrl" in key:            # peak height (y) of this panel only
            d = self._epg_axes[event.inaxes]
            top = event.inaxes.get_ylim()[1]
            self._epg_ylim[d] = max(20.0, top * (0.7 if up else 1.4))
            self.draw_epg()
        elif "shift" in key:
            self._epg_pan(-0.15 if up else 0.15)
        else:
            self._epg_zoom(0.7 if up else 1.4, centre=event.xdata)

    def _epg_menu(self, event, smp, ax, p):
        d = self._epg_axes[ax]
        m = tk.Menu(self, tearoff=0)
        if p is not None:
            if id(p) not in self._epg_sel:
                self._epg_sel = {id(p)}; self._epg_sync_table(); self.draw_epg()
            m.add_command(label=f"Delete label  {p.marker} {p.allele}".rstrip(), command=self._epg_delete_selected)
            m.add_command(label="Edit label...", command=lambda: self._label_dialog(smp, p))
            m.add_separator()
        mk = None
        if self.bins is not None and smp.ce.sizing is not None:
            mk = next((k for k, (lo, hi) in self.bins.ranges.items() if lo <= event.xdata <= hi and self.bins.channel(k, smp.ce) == d), None)
        if mk:
            m.add_command(label=f"Zoom to {mk}", command=lambda: self._epg_zoom_marker(mk))
        m.add_command(label="Show this panel alone" if self._epg_solo != d else "Show all panels",
                      command=lambda: (setattr(self, "_epg_solo", None if self._epg_solo == d else d), self.draw_epg()))
        m.add_command(label="Full view", command=self._epg_full_view)
        m.add_separator()
        m.add_command(label="Delete all labels below RFU...", command=self._epg_delete_below_ask)
        m.add_command(label="Undo last change", command=self._epg_undo)
        try:
            m.tk_popup(int(self.winfo_pointerx()), int(self.winfo_pointery()))
        finally:
            m.grab_release()

    def import_ce(self):
        from . import ce as CE
        paths = filedialog.askopenfilenames(title="Capillary electrophoresis files",
                                            filetypes=[("CE files", "*.fsa *.hid"), ("All files", "*.*")])
        if not paths:
            return
        from . import converter as CV
        protected, ok, errs, unsized = [], [], [], []
        ladders = []
        for p in paths:
            try:
                c = CE.load_ce(p)
                if CV.is_ladder_run(c):          # the allelic ladder builds the bins; it is not a profile of the case
                    ladders.append(p)
                    continue
                r0 = CV.guess_role((c.sample_name or "") + " " + os.path.basename(p))
                s = Sample(c.sample_name or os.path.basename(p), Profile(c.sample_name),
                           "reference" if r0 in ("victim", "accused") else "evidence", os.path.basename(p), ce=c)
                s.sub_role = r0 if r0 in ("victim", "accused") else "evidence"
                if c.protected:
                    protected.append(os.path.basename(p))
                else:
                    try:
                        CE.size_sample(c)
                        CE.find_peaks_all(c, float(self.v["ce_min_height"].get()))
                        bins_use = self.bins or self._library_bins_for(c)
                        if bins_use:
                            prof, calls = CE.call_alleles(c, bins_use, float(self.v["ce_min_height"].get()))
                            prof.name = s.name
                            s.profile, s.calls = prof, calls
                        ok.append(os.path.basename(p))
                    except ValueError as e:
                        c.sizing = None
                        CE.find_peaks_all(c, float(self.v["ce_min_height"].get()), allow_unsized=True)
                        unsized.append(f"{os.path.basename(p)}: {e}")
                self._add_sample(s)
            except Exception as e:
                errs.append(f"{os.path.basename(p)}: {e}")
        self._refresh_samples()
        msg = []
        if ladders:
            msg.append("Allelic ladder recognised (" + ", ".join(os.path.basename(x) for x in ladders) + "): it is used to "
                       "build the allele bins and is not added to the case.")
            self.after(200, lambda: self._load_ladder_path(ladders[0]))
        if ok:
            msg.append(f"Sized {len(ok)} file(s)." + ("" if (self.bins or ladders) else " In the 'EPG / CE' tab load bins or calibrate them from a "
                                                                    "ladder / control run, then call alleles."))
        if unsized:
            msg.append("Imported but NOT sized (lane standard not recognised). The electropherogram is shown in scan units; choose "
                       "the size standard or enter its fragment sizes ('Custom...') in the 'EPG / CE' tab, or label the peaks "
                       "manually by clicking them:\n" + "\n".join(unsized))
        if protected:
            msg.append(f"{len(protected)} file(s) have PROTECTED trace data (3500 Data Collection v4 HID format): "
                       + ", ".join(protected[:5]) + ("..." if len(protected) > 5 else "") +
                       "\n\nThe sample information (name, well, run, size standard, kit) was read and is shown in the Overview, "
                       "but the electropherogram signal is encrypted and can only be opened by GeneMapper ID-X. "
                       "Analyse these files in GeneMapper ID-X, export the Genotypes table (Sample Name, Marker, Allele 1..n, "
                       "Height 1..n) and import it with 'Import profiles' - the heights are then used for both the "
                       "qualitative and the continuous LR.")
        if errs:
            msg.append("Errors:\n" + "\n".join(errs))
        if msg:
            messagebox.showinfo("CE import", "\n\n".join(msg))
        ce_names = [x.name for x in self.samples.values() if x.ce is not None and not x.ce.protected]
        if ce_names:
            self.cmb_epg.set(ce_names[-1]); self._epg_sample_changed()
            self.nb.select(self.tab_epg)
        else:
            self.nb.select(self.tab_over)

    # ------------------------------------------------------------ one-click CE -> CSV -> case
    IMPORT_ROLES = (("evidence", "Evidence", "#ccfbf1"), ("victim", "Victim", "#fef3c7"),
                    ("accused", "Accused", "#ffe4e6"), ("reference", "Other ref.", "#e0e7ff"),
                    ("auto", "Auto", "#f1f5f9"))

    def one_click_ce(self, role=None):
        """One click: choose the role first (sidebar 'Import as'), select the .hid/.fsa file(s); GenoLR sizes
        them, calls the alleles (bins from the ladder in the selection, from an earlier import of the session
        or from the bins library), writes the CSV files and sets the profile up as evidence / victim / accused."""
        from . import converter as CV
        from .kits import KIT_DEFS
        from .ce import SIZE_STANDARDS
        role = role or self.v_imp_role.get()
        rname = dict((r, n) for r, n, _ in self.IMPORT_ROLES).get(role, role)
        hint = "" if self._bins_cache or self._user_bins else " - also select the ALLELIC LADDER of the run"
        paths = filedialog.askopenfilenames(
            title=f"Import as {rname}: select the .hid / .fsa file(s){hint}",
            filetypes=[("CE files and genotype tables", "*.fsa *.hid *.ab1 *.txt *.csv"), ("All files", "*.*")])
        if not paths:
            return
        try:
            at = float(self.v["ce_min_height"].get())
        except ValueError:
            at = 50.0
        choice = self.v["size_std"].get()
        if role == "evidence":
            at = self._ev_rfu()
            self.v["at"].set(f"{at:g}")
        st = CV.ConvSettings(threshold=at, size_standard=choice if choice in SIZE_STANDARDS else None,
                             custom_sizes=[float(x) for x in getattr(self, "_custom_sizes", "").replace(";", ",").split(",")
                                           if x.strip()] if choice == "Custom..." else None)
        folder = os.path.dirname(paths[0])
        out = self._csv_dirs.get(folder)
        if out is None:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out = os.path.join(folder, f"GenoLR_CSV_{stamp}")
            try:
                os.makedirs(out, exist_ok=True)
            except OSError:
                out = os.path.join(os.path.expanduser("~"), f"GenoLR_CSV_{stamp}")
            self._csv_dirs[folder] = out
        gui_kit = self.v["kit"].get()
        kw = dict(out_dir=out, bins=self._user_bins, force_role=None if role == "auto" else role,
                  bins_by_kit=dict(self._bins_cache), taken_labels=set(self.samples))

        def work(log):
            res = CV.convert_run(list(paths), st, **kw)
            if res.kit is None and gui_kit in KIT_DEFS:
                st.kit = gui_kit
                res = CV.convert_run(list(paths), st, **kw)
            return res

        self._bg(f"Importing {len(paths)} file(s) as {rname}", work, lambda res: self._one_click_done(res, st, role))

    def _one_click_done(self, res, st, role="auto"):
        from . import converter as CV
        if res.bins is not None:
            if res.kit:
                self._bins_cache[res.kit] = res.bins
                lad = next((i for i in res.items if i.role == "ladder" and i.ok), None)
                if lad is not None:
                    try:
                        self._remember_ladder_bins(res.bins, res.kit, lad.path, ask_replace=False)
                    except Exception:
                        pass
            self.bins = res.bins
            self.lbl_bins_side.configure(text=f"Bins: {res.bins.name} ({len(res.bins.bins)} markers)", fg=ACCENTS["green"])
        loaded = []
        for it in res.items:
            if not it.ok or it.role in ("ladder", "ignore") or it.profile is None:
                continue
            prof = CV.profile_for_analysis(it, st)
            calls = [p.as_dict() for p in it.ce.peaks if p.marker] if it.ce is not None else []
            smp = Sample(it.label or it.sample_name, prof, "evidence" if it.role == "evidence" else "reference",
                         os.path.basename(it.files[0]) if it.files else it.path, ce=it.ce, calls=calls)
            smp.called_at = st.threshold
            smp.sub_role = it.role
            self._add_sample(smp)
            loaded.append((smp.name, it.role, it))
        pending = []
        for it in res.items:      # runs without allele calls: placed by the chosen role, ready for calling in the EPG tab
            if not it.ok and it.ce is not None and it.role not in ("ladder", "ignore") and not it.ce.protected:
                nm = it.sample_name
                smp = Sample(nm, Profile(nm), "evidence" if it.role == "evidence" else "reference", os.path.basename(it.path), ce=it.ce)
                self._add_sample(smp)
                pending.append((smp.name, it.role))
        if res.kit and res.kit in self.kits:
            self.v["kit"].set(res.kit)
        self._refresh_samples()
        evs = [n for n, r, _ in loaded if r == "evidence"]
        if evs:
            self.v["evidence"].set(evs[0])
        for n, r in [(n, r) for n, r, _ in loaded] + pending:
            if n in self.ref_flags:
                self.ref_flags[n]["hp"].set(r in ("victim", "accused"))
                self.ref_flags[n]["hd"].set(r == "victim")
        refs_new = [n for n, r, _ in loaded if r != "evidence"]
        over = [n for n in refs_new if CV.overloaded_loci(self.samples[n].profile, self._het_balance())]
        if over and self.v_ref_auto.get():
            for n in over:
                smp = self.samples[n]
                smp.ref_choice = CV.resolve_reference(smp.profile, self._het_balance(), het_nonstutter=self._het_nonstutter())
                self._write_ref_csv(smp)
            over = []
        self._update_unknowns()
        self._hyp_text(); self._ev_changed()
        self._update_import_status()
        if over:
            self.after(300, lambda: self.resolve_reference_alleles(None))
        ladder_only = not loaded and any(i.role == "ladder" and i.ok for i in res.items)
        if loaded:
            last = loaded[-1][0]
            try:
                self.tv_side.selection_set("s::" + last); self.tv_side.see("s::" + last)
                self.cmb_epg.set(last); self._epg_sample_changed()
            except Exception:
                pass
            have_ev = any(s.role == "evidence" and s.profile.loci for s in self.samples.values())
            have_ref = any(s.role == "reference" for s in self.samples.values())
            nxt = ("Ready: press 'Calculate LR'." if have_ev and have_ref else
                   "Next: import the " + ("references (Victim / Accused)." if have_ev else "evidence."))
            summary = "; ".join(f"{n} ({sum(1 for l in self.samples[n].profile.loci.values() if l.alleles)} markers)"
                                for n, _, i in loaded)
            self.status.set(f"Imported {summary}. {nxt}")
            self._toast("Imported and converted to CSV",
                        [f"\u2713 {n}  \u2190 {os.path.basename(i.path)}  ({sum(1 for l in self.samples[n].profile.loci.values() if l.alleles)} markers)"
                         for n, _, i in loaded] + [f"CSV folder: {res.out_dir}", nxt],
                        folder=res.out_dir, details=self._conv_details(res))
            self.nb.select(self.tab_setup if have_ev and have_ref else self.tab_epg)
        elif ladder_only:
            self.status.set(f"Allelic ladder loaded: {res.kit} bins ready. Now import the evidence / victim / accused files.")
            self._toast("Ladder loaded", [f"{res.kit}: allele bins built from the ladder.",
                                          "Choose 'Import as' and import the samples of this run."],
                        details=self._conv_details(res))
        else:
            if pending:
                try:
                    self.cmb_epg.set(pending[-1][0]); self._epg_sample_changed()
                except Exception:
                    pass
            self._conv_problem(res)

    def _ev_rfu(self) -> float:
        try:
            v = float(self.v_ev_rfu.get())
        except (ValueError, AttributeError):
            v = 50.0
        v = max(1.0, v)                 # any threshold the laboratory has validated (default 50 RFU)
        try:
            self.v_ev_rfu.set(f"{v:g}")
        except AttributeError:
            pass
        return v

    def _ev_rfu_changed(self):
        """Evidence RFU preset changed: becomes the analytical threshold, and evidence runs are re-called (or
        their peaks below it removed) so that the LR uses only peaks at or above it."""
        at = self._ev_rfu()
        self.v["at"].set(f"{at:g}")
        n = 0
        for smp in self.samples.values():
            if smp.role != "evidence":
                continue
            if smp.ce is not None and smp.ce.sizing is not None and self.bins is not None:
                if abs((getattr(smp, "called_at", None) or -1) - at) > 1e-9:
                    old = self.v["ce_min_height"].get()
                    self.v["ce_min_height"].set(f"{at:g}")
                    try:
                        self._recall(smp, keep_edits=True)
                    finally:
                        self.v["ce_min_height"].set(old)
                    n += 1
            elif smp.profile.has_heights():
                smp.profile = smp.profile.apply_threshold(at)
                n += 1
        self.result = None
        try:
            self._update_unknowns(); self._hyp_text(); self._ev_changed(); self._epg_refresh()
        except Exception:
            pass
        self.status.set(f"Evidence peaks below {at:g} RFU are ignored (analytical threshold {at:g} RFU)"
                        + (f"; {n} evidence profile(s) updated." if n else "."))

    def _het_balance(self) -> float:
        try:
            return min(0.95, max(0.01, float(self.v_het.get()) / 100.0))
        except (ValueError, AttributeError):
            return 0.40

    def _het_nonstutter(self):
        """Lower limit for a 2nd reference peak that is not in the back-stutter position (None = not used)."""
        try:
            v = float(self.v_het2.get()) / 100.0
            return min(self._het_balance(), max(0.01, v)) if v > 0 else None
        except (ValueError, AttributeError):
            return None

    def _write_ref_csv(self, smp):
        from . import converter as CV
        out = next(iter(self._csv_dirs.values()), None)
        if not out:
            return
        try:
            rows = CV.final_rows(smp.profile, CV.ConvSettings())
            with open(os.path.join(out, f"{smp.name}_Autosomal.csv"), "w", newline="", encoding="utf-8") as fh:
                fh.write(CV.csv_alleles(smp.name, rows, True))
        except OSError:
            pass

    def resolve_reference_alleles(self, names=None, then=None):
        """Choose the genotype of reference samples at loci with more than two alleles; peak heights (RFU)
        are shown and the highest one or two peaks are suggested."""
        from . import converter as CV
        hb = self._het_balance()
        names = names or [n for n, s in self.samples.items() if s.role == "reference" and CV.overloaded_loci(s.profile, hb)]
        names = [n for n in names if n in self.samples]
        if not names:
            messagebox.showinfo("Reference alleles", "No reference has more than two alleles at any locus."); return
        old_win = getattr(self, "_ref_win", None)          # one chooser at a time, listing every reference to resolve
        try:
            if old_win is not None and old_win.winfo_exists():
                old_win.destroy()
        except Exception:
            pass
        win = tk.Toplevel(self); win.title("Reference alleles: choose the genotype"); win.geometry("760x560")
        self._ref_win = win
        win.configure(bg=C_PANEL); win.transient(self)
        tk.Label(win, text="These reference profiles have more than two alleles, or a very unbalanced second peak, at some\n"
                           "loci (stutter, pull-up, off-scale signal or a low threshold). Tick the alleles that form the\n"
                           "genotype (one = homozygote); the peak height (RFU) is shown and the highest 1-2 are suggested.",
                 bg=C_PANEL, justify="left", font=FONT).pack(anchor="w", padx=10, pady=(8, 4))
        ctl = tk.Frame(win, bg=C_PANEL); ctl.pack(fill="x", padx=10)
        tk.Label(ctl, text="2nd peak kept if >=", bg=C_PANEL).pack(side="left")
        ttk.Entry(ctl, textvariable=self.v_het, width=4).pack(side="left", padx=2)
        tk.Label(ctl, text="% of the highest, or >=", bg=C_PANEL).pack(side="left")
        ttk.Entry(ctl, textvariable=self.v_het2, width=4).pack(side="left", padx=2)
        tk.Label(ctl, text="% when it is not one repeat below it (back-stutter position)", bg=C_PANEL).pack(side="left")
        outer = tk.Frame(win, bg=C_PANEL); outer.pack(fill="both", expand=True, padx=10, pady=6)
        cv = tk.Canvas(outer, bg="white", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        inner = tk.Frame(cv, bg="white")
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=inner, anchor="nw"); cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        state = {}                                   # (sample, marker) -> {allele: BooleanVar}
        row = 0
        for n in names:
            smp = self.samples[n]
            tk.Label(inner, text=n, bg="white", fg=ACCENTS["indigo"], font=FONT_B).grid(row=row, column=0, sticky="w", pady=(6, 2), padx=4)
            row += 1
            for k in CV.overloaded_loci(smp.profile, hb):
                loc = smp.profile.loci[k]
                hs = loc.heights or [0.0] * len(loc.alleles)
                sug = CV.suggest_reference_alleles(loc, self._het_balance(), het_nonstutter=self._het_nonstutter())
                tk.Label(inner, text=loc.marker, bg="white", font=FONT_B, width=10, anchor="w").grid(row=row, column=0, sticky="w", padx=4)
                vars_ = {}
                for j, (a, h) in enumerate(sorted(zip(loc.alleles, hs), key=lambda t: -(t[1] or 0))):
                    v = tk.BooleanVar(value=a in sug)
                    tk.Checkbutton(inner, text=f"{a}   {int(round(h or 0)):,} RFU", variable=v, bg="white",
                                   anchor="w").grid(row=row, column=1 + j, sticky="w", padx=6)
                    vars_[a] = (v, h or 0.0)
                state[(n, k)] = vars_
                row += 1

        def preset(nmax):
            for (n, k), vars_ in state.items():
                keep = CV.suggest_reference_alleles(self.samples[n].profile.loci[k], self._het_balance(), nmax, self._het_nonstutter())
                for a, (v, _) in vars_.items():
                    v.set(a in keep)

        def apply():
            bad = [f"{n} {self.samples[n].profile.loci[k].marker}" for (n, k), vars_ in state.items()
                   if not 1 <= sum(v.get() for v, _ in vars_.values()) <= 2]
            if bad:
                messagebox.showerror("Reference alleles", "Tick one or two alleles at:\n" + "\n".join(bad), parent=win); return
            for n in names:
                smp = self.samples[n]
                choice = {k: [a for a, (v, _) in vars_.items() if v.get()] for (nn, k), vars_ in state.items() if nn == n}
                CV.apply_allele_choice(smp.profile, choice)
                smp.ref_choice = {**(getattr(smp, "ref_choice", None) or {}), **choice}
                if smp.ce is not None:
                    for p in smp.ce.peaks:
                        key = canonical_marker(p.marker) if p.marker else None
                        if key in choice and p.allele and p.allele not in choice[key] and not p.status.startswith("removed"):
                            p.status = "removed (not in reference genotype)"
                self._write_ref_csv(smp)
            win.destroy()
            self._refresh_samples(); self._update_unknowns(); self._hyp_text(); self._ev_changed()
            try:
                self._epg_refresh()
            except Exception:
                pass
            self.status.set("Reference genotypes set: " + ", ".join(names) + ".")
            if then:
                self.after(100, then)

        bar = tk.Frame(win, bg=C_PANEL); bar.pack(fill="x", padx=10, pady=8)
        cbutton(bar, "Suggest (highest 1-2)", ACCENTS["teal"], lambda: preset(2)).pack(side="left", padx=2)
        cbutton(bar, "Highest 2 everywhere", ACCENTS["indigo"], lambda: [preset(2), [list(vs.values())[1][0].set(True) for vs in state.values() if len(vs) > 1]]).pack(side="left", padx=2)
        cbutton(bar, "Highest 1 everywhere", ACCENTS["slate"], lambda: preset(1)).pack(side="left", padx=2)
        cbutton(bar, "Apply" + (" and continue" if then else ""), ACCENTS["green"], apply).pack(side="right", padx=2)
        cbutton(bar, "Cancel", ACCENTS["slate"], win.destroy).pack(side="right", padx=2)

    def quick_load_ladder(self):
        """Select the allelic ladder run: bins for the kit are built at once and used for every following
        import of this session, and stored in the bins library (kept for later runs without a ladder)."""
        p = filedialog.askopenfilename(title="Allelic ladder of the run (.hid / .fsa)",
                                       filetypes=[("CE files", "*.hid *.fsa"), ("All files", "*.*")])
        if p:
            self._load_ladder_path(p)

    def _remember_ladder_bins(self, bins, kit, source, ask_replace=True) -> str:
        """Save ladder bins in the library: at once when the kit has no bins yet or only the built-in
        starter bins; the laboratory's own installed bins are replaced only after asking."""
        from . import binlib
        st_ = binlib.kit_status(kit)
        if st_ in ("installed",):
            if not ask_replace or not messagebox.askyesno(
                    "Bins library", f"The bins library already holds your bins for {kit}.\n\nReplace them with the bins "
                                    f"built from this ladder ({os.path.basename(source)})?\n\n(Choose 'No' to keep them; this "
                                    "run is called with its own ladder either way.)", default="no"):
                return "kept"
        binlib.install_binset(bins, kit, os.path.basename(source))
        return "saved"

    def _library_bins_for(self, c):
        """Bins library entry for the kit of a CE run (detected from its assay, dye set and dyes)."""
        from . import binlib
        from .kits import detect_kit
        try:
            md = c.metadata
            kit = detect_kit(c.dye_names.values(), md.get("Assay"), md.get("Dye set"),
                             md.get("Results group / protocol"), md.get("Analysis protocol"), md.get("Size standard"))
            b = binlib.get_bins(kit) if kit else None
            if b is not None:
                self.bins = b
                self.lbl_bins_side.configure(text=f"Bins: {b.name} ({len(b.bins)} markers)", fg=ACCENTS["green"])
            return b
        except Exception:
            return None

    def _load_ladder_path(self, p):
        from . import converter as CV
        st = CV.ConvSettings(threshold=self._min_rfu())

        def work(log):
            return CV.convert_run([p], st, roles={os.path.basename(p): "ladder"})

        def done(res):
            if res.bins is None or not res.kit:
                messagebox.showerror("Allelic ladder", "No bins could be built from this run.\n\n" + self._conv_details(res)); return
            self._bins_cache[res.kit] = res.bins
            self.bins = res.bins
            if res.kit in self.kits:
                self.v["kit"].set(res.kit)
            self.lbl_bins_side.configure(text=f"Bins: {res.bins.name} ({len(res.bins.bins)} markers)", fg=ACCENTS["green"])
            saved = self._remember_ladder_bins(res.bins, res.kit, p)
            self._update_import_status()
            warn = [r for r in res.report if "check" in r.lower()]
            self._toast("Allelic ladder loaded",
                        [f"{res.kit}: {len(res.bins.bins)} markers, bins built from '{res.items[0].sample_name}'.",
                         "Saved in the bins library." if saved == "saved" else "Your library bins were kept.",
                         "Now choose 'Import as' and import the samples of this run."] + warn[:3],
                        details=self._conv_details(res))
            self.status.set(f"Ladder loaded: {res.kit} bins ready. Choose 'Import as' and import the samples.")
        self._bg("Building bins from the allelic ladder", work, done)

    def _update_unknowns(self):
        evn = self.v["evidence"].get()
        if evn not in self.samples:
            return
        ev = self.samples[evn].profile
        noc = max(1, math.ceil(max((len(l.alleles) for l in ev.loci.values()), default=2) / 2))
        if noc > 4:                      # noise at a very low threshold: leave the unknowns to the analyst
            return
        n_hp = sum(1 for f in self.ref_flags.values() if f["hp"].get())
        n_hd = sum(1 for f in self.ref_flags.values() if f["hd"].get())
        self.v["hp_unknowns"].set(str(max(0, noc - n_hp)))
        self.v["hd_unknowns"].set(str(max(0, max(noc, n_hp) - n_hd)))

    def _update_import_status(self):
        if not hasattr(self, "lbl_imp"):
            return
        if self._user_bins is not None:
            t, c = f"Bins: {self._user_bins.name}", ACCENTS["green"]
        elif self._bins_cache:
            t, c = "Bins ready: " + ", ".join(k.split(" /")[0] for k in self._bins_cache), ACCENTS["green"]
        else:
            from . import binlib
            inst = binlib.installed()
            t = ("Bins library: " + ", ".join(k.split(" /")[0] for k in inst)) if inst else \
                "No bins yet: press 'Load allelic ladder' first"
            c = ACCENTS["green"] if inst else ACCENTS["amber"]
        self.lbl_imp.configure(text=t, fg=c)

    def _conv_details(self, res):
        lines = [f"Output folder: {res.out_dir}", ""] + list(res.report) + [""]
        for it in res.items:
            lines.append(f"\u2022 {os.path.basename(it.path)} | {it.sample_name} [{it.role}{' -> ' + it.label if it.label and it.ok else ''}]  {it.status}")
        return "\n".join(lines)

    def _conv_problem(self, res):
        txt = self._conv_details(res) + ("\n\nNo profile could be produced. Include the allelic ladder of the same run, "
                                         "install the kit's GeneMapper Bins/Panels (Tools > Bins & panels library), or load bins "
                                         "(toolbar 'Bins / panels'). Sized runs are shown in the 'EPG / CE files' tab.")
        win = tk.Toplevel(self); win.title("Import: no profile produced"); win.geometry("900x380")
        bar = tk.Frame(win); bar.pack(side="bottom", fill="x")      # buttons first: always visible
        t = tk.Text(win, wrap="word", font=("Consolas", 9)); t.pack(fill="both", expand=True); t.insert("1.0", txt)
        cbutton(bar, "Bins & panels library...", ACCENTS["teal"], lambda: (win.destroy(), self.bins_library())).pack(side="left", padx=4, pady=4)
        cbutton(bar, "Close", ACCENTS["slate"], win.destroy).pack(side="right", padx=4, pady=4)
        self.nb.select(self.tab_epg)

    def _toast(self, title, lines, folder=None, details=None, ms=9000):
        """Small non-blocking notice in the lower right corner; closes by itself."""
        win = tk.Toplevel(self)
        win.overrideredirect(True)
        win.configure(bg=ACCENTS["teal"])
        fr = tk.Frame(win, bg=C_PANEL); fr.pack(fill="both", expand=True, padx=2, pady=2)
        tk.Label(fr, text=title, bg=C_PANEL, fg=ACCENTS["teal"], font=FONT_B, anchor="w").pack(fill="x", padx=10, pady=(8, 2))
        for ln in lines:
            tk.Label(fr, text=ln, bg=C_PANEL, fg=C_HEAD, font=FONT, anchor="w", justify="left", wraplength=460).pack(fill="x", padx=10)
        bar = tk.Frame(fr, bg=C_PANEL); bar.pack(fill="x", padx=8, pady=6)
        if folder:
            cbutton(bar, "Open CSV folder", ACCENTS["teal"], lambda: self._open_path(folder)).pack(side="left", padx=2)
        if details:
            def show():
                w = tk.Toplevel(self); w.title("Import details"); w.geometry("900x360")
                t = tk.Text(w, wrap="word", font=("Consolas", 9)); t.pack(fill="both", expand=True); t.insert("1.0", details)
            cbutton(bar, "Details", ACCENTS["slate"], show).pack(side="left", padx=2)
        cbutton(bar, "\u2715", ACCENTS["slate"], win.destroy).pack(side="right", padx=2)
        self.update_idletasks()
        w, h = 500, win.winfo_reqheight()
        x = self.winfo_rootx() + self.winfo_width() - w - 24
        y = self.winfo_rooty() + self.winfo_height() - h - 48
        win.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")
        win.after(ms, lambda: win.winfo_exists() and win.destroy())

    # ------------------------------------------------------------ bins & panels library
    def bins_library(self):
        """Install GeneMapper ID-X Bins / Panels files once per kit; they are used automatically."""
        from . import binlib
        from .kits import KITS
        win = tk.Toplevel(self)
        win.title("Bins & panels library")
        win.geometry("1080x470")
        tk.Label(win, text="Bins listed here are used automatically for the detected kit (one-click import and allele calling). "
                           "A run imported together with its allelic ladder is always called with bins built from that ladder, "
                           "and a new ladder is saved here for its kit. Built-in = starter bins that GenoLR built from a "
                           "ladder run; replace them with your own ladder or GeneMapper files at any time.",
                 wraplength=1050, justify="left").pack(anchor="w", padx=8, pady=6)
        cols = ("kit", "status", "panel", "markers", "panels", "installed")
        tv = ttk.Treeview(win, columns=cols, show="headings", height=12)
        for c, w in zip(cols, (250, 90, 220, 70, 80, 160)):
            tv.heading(c, text=c.capitalize()); tv.column(c, width=w, anchor="w")
        tv.pack(fill="both", expand=True, padx=8)

        STATUS = {"installed": "\u2713 installed", "built-in": "\u2713 built-in",
                  "from ladder": "from each run's ladder", "needs files": "add files / ladder"}
        tv.tag_configure("ok", foreground="#166534"); tv.tag_configure("lad", foreground="#1d4ed8")
        tv.tag_configure("need", foreground="#9a3412")
        tv.column("status", width=150)

        def refresh():
            tv.delete(*tv.get_children())
            inst = binlib.installed()
            for k in [k for k in KITS if not k.startswith("Custom")] + [k for k in inst if k not in KITS]:
                m = inst.get(k)
                st_ = binlib.kit_status(k, inst)
                tv.insert("", "end", iid=k, tags=({"installed": "ok", "built-in": "ok", "from ladder": "lad"}.get(st_, "need"),),
                          values=(k, STATUS[st_], m["panel"] if m else "", m["n_markers"] if m else "",
                                  ("yes" if m["has_panels"] else "no") if m else "",
                                  (m["installed"] if m else "")))

        def restore():
            k = sel_kit()
            kits = [x for x, _, _ in binlib.BUILTIN]
            if k not in kits:
                messagebox.showinfo("Bins library", "Built-in bins exist for: " + ", ".join(kits) + ".\nSelect one of these kits.",
                                    parent=win); return
            if messagebox.askyesno("Bins library", f"Replace the current {k} bins with the built-in bins?", parent=win):
                binlib.remove(k)
                binlib.seed_builtin()
                refresh(); self._update_import_status()

        def sel_kit():
            s_ = tv.selection()
            return s_[0] if s_ else None

        def add():
            k = sel_kit()
            b = filedialog.askopenfilename(parent=win, title=f"Bins file{' for ' + k if k else ''} (GeneMapper ID-X Bins export)",
                                           filetypes=[("Bins", "*.txt *.csv"), ("All", "*.*")])
            if not b:
                return
            p = filedialog.askopenfilename(parent=win, title="Matching Panels file (Cancel if none)",
                                           filetypes=[("Panels", "*.txt"), ("All", "*.*")]) or None
            try:
                recs = binlib.install(b, p, k)
            except Exception as e:
                messagebox.showerror("Bins library", str(e), parent=win); return
            refresh()
            messagebox.showinfo("Bins library", "\n".join(f"Installed {r['kit']}: {r['panel']} ({r['n_markers']} markers)"
                                                          for r in recs), parent=win)

        def add_folder():
            d = filedialog.askdirectory(parent=win, title="Folder with GeneMapper Bins and Panels files (all kits)")
            if not d:
                return
            _, msgs = binlib.import_folder(d)
            refresh(); self._update_import_status()
            messagebox.showinfo("Bins library", "\n".join(msgs), parent=win)

        def rem():
            k = sel_kit()
            if k and messagebox.askyesno("Bins library", f"Remove the bins of {k}?", parent=win):
                binlib.remove(k); refresh(); self._update_import_status()

        def use():
            k = sel_kit()
            b = binlib.get_bins(k) if k else None
            if b is None:
                messagebox.showinfo("Bins library", "Select an installed kit.", parent=win); return
            self.bins = b
            self._user_bins = b
            self.lbl_bins_side.configure(text=f"Bins: {b.name} ({len(b.bins)} markers)", fg=ACCENTS["green"])
            self._update_import_status()
            self.status.set(f"Bins of {k} loaded from the library - press 'Call alleles'.")

        bar = tk.Frame(win); bar.pack(fill="x", padx=8, pady=6)
        def from_ladder():
            win.destroy(); self.quick_load_ladder()
        cbutton(bar, "Import folder (all kits)...", ACCENTS["pink"], add_folder).pack(side="left", padx=2)
        cbutton(bar, "Build from allelic ladder run...", ACCENTS["violet"], from_ladder).pack(side="left", padx=2)
        cbutton(bar, "Add bins + panels for selected kit...", ACCENTS["teal"], add).pack(side="left", padx=2)
        cbutton(bar, "Use for this session", ACCENTS["indigo"], use).pack(side="left", padx=2)
        cbutton(bar, "Restore built-in", ACCENTS["green"], restore).pack(side="left", padx=2)
        cbutton(bar, "Remove", ACCENTS["slate"], rem).pack(side="left", padx=2)
        cbutton(bar, "Open library folder", ACCENTS["slate"], lambda: (os.makedirs(binlib.home(), exist_ok=True),
                                                                      self._open_path(binlib.home()))).pack(side="left", padx=2)
        cbutton(bar, "Close", ACCENTS["slate"], win.destroy).pack(side="right", padx=2)
        refresh()

    def _open_path(self, path):
        import subprocess, sys as _sys
        try:
            if _sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif _sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            messagebox.showinfo("Open", f"{path}\n\n({e})")

    def open_browser_converter(self):
        import webbrowser
        p = os.path.join(os.path.dirname(__file__), "tools", "STR_Profile_Converter.html")
        if not os.path.exists(p):
            messagebox.showerror("Converter", f"Not found: {p}"); return
        webbrowser.open("file://" + os.path.abspath(p).replace("\\", "/"))

    def load_demo(self):
        ex = EXAMPLES
        if not os.path.isdir(ex):
            messagebox.showerror("Demo", f"Examples folder not found: {ex}"); return
        self.samples.clear()
        self.load_frequencies(os.path.join(ex, "Example_frequencies.csv"))
        for f, role in (("Demo_Mixture_2P.csv", "evidence"), ("Demo_LowTemplate_2P.csv", "evidence"),
                        ("Demo_SingleSource_Degraded.csv", "evidence"), ("Demo_Victim.csv", "reference"),
                        ("Demo_Accused.csv", "reference")):
            for name, prof in read_profiles_csv(os.path.join(ex, f)).items():
                self._add_sample(Sample(name, prof, role, f))
        self._refresh_samples()
        self.v["evidence"].set("Mixture_2P")
        if "Victim" in self.ref_flags:
            self.ref_flags["Victim"]["hd"].set(True)
        self.v["hd_unknowns"].set("1"); self.v["hp_unknowns"].set("0")
        self.v["case_id"].set("DEMO-2P-001")
        self._hyp_text(); self._ev_changed()
        self.status.set("Demo case loaded: 2-person mixture, Victim + Accused references. Press 'Calculate LR'.")
        self.nb.select(self.tab_setup)

    # ------------------------------------------------------------ allele table / filters
    def show_alleles(self):
        s = self.samples.get(self.cmb_alle.get())
        if not s:
            return
        rows = [(l.marker, ", ".join(l.alleles) or "-", ", ".join("%g" % h for h in l.heights) if l.heights else "")
                for l in s.profile.loci.values()]
        fill(self.tv_alle, rows)
        # comparison grid: evidence vs every reference
        for w in self.cmp_frame.winfo_children():
            w.destroy()
        ev = self.samples.get(self.v["evidence"].get())
        refs = [r for r in self.samples.values() if r.role == "reference"]
        if not ev or not refs:
            tk.Label(self.cmp_frame, text="Select an evidence sample and import references to compare.", bg=C_PANEL,
                     fg=C_MUTED).pack(anchor="w", padx=4)
            return
        cols = ["marker", "ev"] + [f"r{i}" for i in range(len(refs))]
        heads = ["Marker", f"Evidence: {ev.name}"] + [r.name for r in refs]
        fr, tv = tree(self.cmp_frame, cols, [80, 170] + [110] * len(refs), height=20, headings=heads)
        fr.pack(fill="both", expand=True)
        rows = []
        for m, l in ev.profile.loci.items():
            row = [l.marker, ", ".join(l.alleles) or "-"]
            for r in refs:
                g = r.profile.genotype(m) if m in r.profile.loci else None
                if not g:
                    row.append("n/t"); continue
                row.append(" ".join(f"{a}{'+' if a in l.alleles else '-'}" for a in dict.fromkeys(g)))
            rows.append(tuple(row))
        fill(tv, rows)

    def apply_at(self):
        s = self.samples.get(self.cmb_alle.get())
        if not s or not s.profile.has_heights():
            messagebox.showinfo("AT filter", "Select a sample with peak heights."); return
        at = float(self.v["at"].get())
        new = s.profile.apply_threshold(at)
        self._add_sample(Sample(f"{s.name}_AT{int(at)}", new, s.role, f"{s.name} filtered at {at:g} RFU"))
        self._refresh_samples()
        self.status.set(f"Created filtered copy of {s.name} (peaks < {at:g} RFU removed).")

    def apply_stutter(self):
        s = self.samples.get(self.cmb_alle.get())
        if not s or not s.profile.has_heights():
            messagebox.showinfo("Stutter filter", "Select a sample with peak heights."); return
        pct = float(self.v["stutter_pct"].get()) / 100.0
        new = Profile(s.name)
        removed = 0
        for k, l in s.profile.loci.items():
            h = dict(zip(l.alleles, l.heights))
            keep = []
            for a in l.alleles:
                try:
                    par = format_allele(float(a) + 1)
                except ValueError:
                    par = None
                if par in h and h[a] < pct * h[par]:
                    removed += 1
                    continue
                keep.append(a)
            new.loci[k] = LocusObservation(l.marker, keep, [h[a] for a in keep])
        self._add_sample(Sample(f"{s.name}_SF{int(pct * 100)}", new, s.role, f"{s.name}: n-1 stutter filter {pct:.0%}"))
        self._refresh_samples()
        self.status.set(f"Stutter filter removed {removed} peak(s); copy created. (Do not filter when the continuous stutter model is on.)")

    def edit_locus(self):
        s = self.samples.get(self.cmb_alle.get())
        sel = self.tv_alle.selection()
        if not s or not sel:
            messagebox.showinfo("Edit", "Select a sample and a locus row."); return
        marker = self.tv_alle.item(sel[0])["values"][0]
        key = canonical_marker(marker)
        l = s.profile.loci[key]
        a = simpledialog.askstring("Edit locus", f"{marker} alleles (comma separated):", initialvalue=", ".join(l.alleles), parent=self)
        if a is None:
            return
        als = [format_allele(x) for x in a.split(",") if x.strip()]
        hts = None
        if l.heights is not None or s.profile.has_heights():
            h = simpledialog.askstring("Edit locus", f"{marker} peak heights (same order):",
                                       initialvalue=", ".join("%g" % x for x in (l.heights or [])), parent=self)
            if h is None:
                return
            hts = [float(x) for x in h.split(",") if x.strip()]
            if len(hts) != len(als):
                messagebox.showerror("Edit", "Number of heights must equal number of alleles"); return
        s.profile.loci[key] = LocusObservation(l.marker, als, hts)
        s.source += " (edited)"
        self.show_alleles()
        self._refresh_samples()

    def export_sample(self):
        s = self.samples.get(self.cmb_alle.get()) or self._selected_sample()
        if not s:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{s.name}.csv", filetypes=[("CSV", "*.csv")])
        if p:
            write_profiles_csv(p, [s.profile])
            self.status.set(f"Exported {s.name} to {p}")

    # ------------------------------------------------------------ EPG
    def draw_epg(self):
        s = self.samples.get(self.cmb_epg.get())
        if not s:
            return
        P = self.plot_epg
        self._epg_axes = {}
        if s.ce is not None and not s.ce.protected and s.ce.traces:
            c = s.ce
            dyes = [d for d in self._epg_dye_order(c) if self.dye_vars[d].get()]
            if self._epg_solo in c.traces:
                dyes = [self._epg_solo]
            if not dyes:
                return
            axes = P.new(len(dyes), 1, sharex=True)
            axes = list(axes) if hasattr(axes, "__len__") else [axes]
            x = c.x_bp()
            xlo, xhi = self._epg_xlim or self._epg_full_x(c)
            sel = self._epg_sel
            show_filtered = bool(getattr(self, "var_epg_filtered", None) and self.var_epg_filtered.get())
            for ax, d in zip(axes, dyes):
                self._epg_axes[ax] = d
                y = c.traces[d]
                xx = np.asarray(x if x is not None else np.arange(len(y)), float)
                ax.plot(xx, y, color=c.colour(d), lw=0.8)
                ax.set_ylabel(c.dye_names.get(d, f"dye {d}") + (" (size std)" if d == c.size_dye else ""), fontsize=7)
                if self.bins and x is not None and d != c.size_dye:
                    for m, (lo, hi) in self.bins.ranges.items():
                        if self.bins.channel(m, c) == d and hi >= xlo and lo <= xhi:
                            ax.axvspan(lo, hi, color="#e6f1ef", zorder=0)
                            ax.text(min(max((lo + hi) / 2, xlo), xhi), 1.0, m, transform=ax.get_xaxis_transform(), ha="center",
                                    va="bottom", fontsize=6 if len(dyes) > 2 else 8, color=C_HEAD, clip_on=False)
                for p in c.peaks:
                    if p.dye != d:
                        continue
                    xp = p.size if x is not None else p.scan
                    if not (xlo <= xp <= xhi):
                        continue
                    picked = id(p) in sel
                    if picked:
                        ax.plot([xp], [p.height], "o", ms=11, mfc="none", mec="#f59e0b", mew=2, zorder=5)
                    auto_removed = p.status.startswith("removed") and p.status not in ("removed (analyst)", "removed (artefact)")
                    if auto_removed and not picked and not show_filtered:
                        continue                    # stutter / pull-up removed by the filters: hidden unless asked for
                    if p.allele:
                        deleted = p.status.startswith("removed")
                        bad = deleted or p.status.startswith("off") or p.allele == "OL"
                        ax.annotate(("\u2715 " if deleted else "") + p.allele, (xp, p.height), fontsize=6.5 if len(dyes) > 2 else 8,
                                    ha="center", xytext=(0, 3), textcoords="offset points",
                                    color="#9ca3af" if deleted else ("#be123c" if bad else "#111"), fontweight="bold",
                                    bbox=dict(boxstyle="round,pad=0.15", fc="#fde68a" if picked else ("#f1f5f9" if deleted else
                                                                                                    "#fff7ed" if bad else "#ecfdf5"),
                                              ec="#f59e0b" if picked else "none"))
                    elif p.status.startswith("removed"):
                        ax.plot([xp], [p.height], "x", color="#be123c", ms=4)
                if d == c.size_dye and c.sizing is not None and (xhi - xlo) <= 160:     # fragment sizes when zoomed in
                    for sz in c.sizing.sizes:
                        if xlo <= sz <= xhi:
                            ax.annotate(f"{sz:g}", (sz, 0), fontsize=5.5, ha="center", xytext=(0, 2), textcoords="offset points",
                                        color="#9a5b00")
                vis = (xx >= xlo) & (xx <= xhi)
                ymax = max([p.height for p in c.peaks if p.dye == d and xlo <= (p.size if x is not None else p.scan) <= xhi
                            and p.height == p.height] + [float(np.max(y[vis])) if vis.any() else 1.0, 50.0])
                top = self._epg_ylim.get(d, ymax * 1.25)
                ax.set_ylim(-0.03 * top, top)
                ax.tick_params(labelsize=7)
            axes[-1].set_xlim(xlo, xhi)
            axes[-1].set_xlabel("size (bp)" if x is not None else "scan number (run not sized)", fontsize=8)
            sz = c.sizing
            info = f"{c.metadata.get('File', '')}  |  {c.metadata.get('Instrument', c.metadata.get('Model', ''))}  |  "
            info += ((f"sizing: {sz.standard} ({sz.matched}/{sz.expected} standard peaks; leave-one-out check {sz.max_residual_bp:.2f} bp)"
                      if sz.expected else f"sizing: {sz.standard}")
                     if sz else "NOT SIZED - choose the size standard and press 'Size & detect peaks'")
            info += "  |  " + " ".join(c.notes)
            if self.bins is not None and self.bins.calibrated:
                info += "  |  calibrated bins: calls are provisional, review every label"
            self.lbl_epg.configure(text=info)
        else:
            p = s.profile
            ax = P.new()
            loci = list(p.loci.values())
            pal = ["#1f5fd6", "#1a9e3a", "#2b2b2b", "#d62828", "#8e44ad"]
            xpos = 0
            ticks, labels = [], []
            for i, l in enumerate(loci):
                col = pal[(i * 5 // max(1, len(loci))) % len(pal)]
                n = max(1, len(l.alleles))
                for j, a in enumerate(l.alleles):
                    h = l.heights[j] if l.heights else 1.0
                    ax.bar(xpos + j, h, color=col, width=0.8)
                    ax.text(xpos + j, h, a, ha="center", va="bottom", fontsize=6)
                ticks.append(xpos + (n - 1) / 2); labels.append(l.marker)
                xpos += n + 1.2
            ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=60, fontsize=7)
            ax.set_ylabel("RFU" if p.has_heights() else "allele present", fontsize=8)
            if p.has_heights():
                ax.axhline(float(self.v["at"].get()), color="#be123c", ls="--", lw=0.8)
            ax.set_title(f"{s.name} - allele table view" + ("" if s.ce is None else " (CE trace data protected)"), fontsize=9)
            self.lbl_epg.configure(text=(s.ce.protected_reason + "  " if s.ce is not None and s.ce.protected else "")
                                   + "Peak heights shown as bars; dashed line = analytical threshold.")
        P.draw()

    # ------------------------------------------------------------ analysis
    def _state(self) -> dict:
        st = {k: v.get() for k, v in self.v.items()}
        st.update({k: v.get() for k, v in self.b.items()})
        st["references"] = [{"name": n, "in_hp": f["hp"].get(), "in_hd": f["hd"].get()} for n, f in self.ref_flags.items()]
        st["lab"] = {"name": self.settings.get("lab", ""), "examiner": self.settings.get("examiner", ""),
                     "designation": self.settings.get("designation", "")}
        return st

    def _make_case(self):
        ev = self.samples.get(self.v["evidence"].get())
        if not ev:
            raise ValueError("Choose the evidence sample in 'Analysis setup'.")
        if not [l for l in ev.profile.loci.values() if l.alleles]:
            raise ValueError("The evidence has no alleles (protected CE file? import the GeneMapper export instead).")
        cfg = build_config(self._state())
        cfg["frequency_meta"] = dict(self.freq_meta)
        refs = {n: s.profile for n, s in self.samples.items() if s.role == "reference"}
        reps = [self.samples[n].profile for n in self._replicate_names() if n in self.samples and n != ev.name]
        case, cfg = analysis.case_from_profiles(ev.profile, refs, self._freq(), cfg, replicates=reps)
        if not case.used_markers():
            raise ValueError("No markers in common between evidence, references and frequency table: " + str(case.skipped))
        return case, cfg

    def _replicate_names(self):
        return [x.strip() for x in self.v["replicates"].get().split(";") if x.strip()]

    def choose_replicates(self):
        """Tick other evidence samples that are further PCR amplifications of the same extract."""
        ev = self.v["evidence"].get()
        cands = [s.name for s in self.samples.values() if s.role == "evidence" and s.name != ev]
        if not cands:
            messagebox.showinfo("Replicates", "Import the replicate amplification(s) as further evidence samples first.")
            return
        w = tk.Toplevel(self); w.title("Replicate amplifications"); w.configure(bg=C_PANEL)
        tk.Label(w, text=f"Replicates of {ev} (same extract, separate PCRs):", bg=C_PANEL, font=FONT_B).pack(anchor="w", padx=10, pady=(10, 4))
        cur = set(self._replicate_names())
        vs = {}
        for n in cands:
            vs[n] = tk.BooleanVar(value=n in cur)
            ttk.Checkbutton(w, text=n, variable=vs[n]).pack(anchor="w", padx=16)

        def ok():
            self.v["replicates"].set("; ".join(n for n, v in vs.items() if v.get()))
            w.destroy()
        cbutton(w, "OK", ACCENTS["indigo"], ok).pack(pady=10)

    def _refs_need_resolving(self, then=None) -> bool:
        """References with more than two alleles at a locus: open the allele chooser and stop (True)."""
        from . import converter as CV
        bad = {n: CV.overloaded_loci(s.profile) for n, s in self.samples.items() if s.role == "reference"}
        bad = {n: v for n, v in bad.items() if v}
        if not bad:
            return False
        self.resolve_reference_alleles(list(bad), then=then)
        return True

    # ------------------------------------------------------------ readiness and one-click LR + report
    def _readiness(self):
        """(items, problems): checklist of what the LR needs."""
        items, problems = [], []
        evn = self.v["evidence"].get()
        ev = self.samples.get(evn)
        if ev and [l for l in ev.profile.loci.values() if l.alleles]:
            n = sum(1 for l in ev.profile.loci.values() if l.alleles)
            items.append(f"\u2713 Evidence {evn} ({n} markers{', peak heights' if ev.profile.has_heights() else ''})")
        else:
            problems.append("import or select the evidence (Quick import: Evidence)")
        hp = [n for n, f in self.ref_flags.items() if f["hp"].get()]
        hd = [n for n, f in self.ref_flags.items() if f["hd"].get()]
        poi = [n for n in hp if n not in hd]
        if poi:
            items.append("\u2713 Person of interest: " + ", ".join(poi))
        else:
            problems.append("add the accused (person of interest: in Hp, not in Hd)")
        if hd:
            items.append("\u2713 Conditioned on: " + ", ".join(hd))
        try:
            uh, ud = int(self.v["hp_unknowns"].get()), int(self.v["hd_unknowns"].get())
            if len(hp) + uh != len(hd) + ud:
                problems.append("Hp and Hd must have the same number of contributors")
            if ev:
                mxa = max((len(l.alleles) for l in ev.profile.loci.values()), default=2)
                need = max(1, math.ceil(mxa / 2))
                if need > 4:
                    problems.append(f"the evidence has up to {mxa} peaks at a marker - probably noise: raise "
                                    "'Evidence: ignore peaks below ... RFU' (Quick import box) or review the EPG")
                elif len(hp) + uh < need:
                    problems.append(f"the evidence needs at least {need} contributors (increase the unknowns)")
        except ValueError:
            problems.append("number of unknowns")
        if self.freq_embedded:
            items.append("\u2713 Frequencies: " + (self.freq_meta.get("name") or os.path.basename(self.freq_path or "") or "loaded"))
        else:
            problems.append("load an allele-frequency table")
        try:
            items.append(f"AT {float(self.v['at'].get()):g} RFU")
        except ValueError:
            problems.append("analytical threshold")
        return items, problems

    def _show_readiness(self):
        items, problems = self._readiness()
        txt = "   ".join(items)
        if problems:
            self.lbl_ready.configure(text=txt + "\nTo do: " + "; ".join(problems), fg=ACCENTS["rose"])
        else:
            self.lbl_ready.configure(text=txt + "\n\u2713 Ready: press '\u26a1 LR + REPORT' or 'Calculate likelihood ratio'.",
                                     fg=ACCENTS["green"])

    def quick_lr_report(self):
        """One click: check the case, fix the obvious (models, reference genotypes, number of unknowns),
        calculate the LR with both models and write the PDF report next to the case files."""
        if self._refs_need_resolving(then=self.quick_lr_report):
            return
        evn = self.v["evidence"].get()
        ev = self.samples.get(evn)
        if ev:
            self.b["run_qual"].set(True)
            self.b["run_cont"].set(bool(ev.profile.has_heights()))
            hp = sum(1 for f in self.ref_flags.values() if f["hp"].get())
            hd = sum(1 for f in self.ref_flags.values() if f["hd"].get())
            need = max(1, math.ceil(max((len(l.alleles) for l in ev.profile.loci.values()), default=2) / 2))
            try:
                uh, ud = int(self.v["hp_unknowns"].get()), int(self.v["hd_unknowns"].get())
            except ValueError:
                uh, ud = 0, 0
            if need <= 4 and (hp + uh < need or hp + uh != hd + ud):
                n = max(need, hp + uh, hd + ud)
                self.v["hp_unknowns"].set(str(max(0, n - hp))); self.v["hd_unknowns"].set(str(max(0, n - hd)))
        _, problems = self._readiness()
        if problems:
            messagebox.showwarning("LR + report", "Before the LR can be calculated:\n\n- " + "\n- ".join(problems)); return
        self._after_lr = self._auto_report
        self.run_lr()

    def _report_dir(self):
        d = next(iter(self._csv_dirs.values()), None)
        if d and os.path.isdir(d):
            return d
        evn = self.v["evidence"].get()
        src = getattr(self.samples.get(evn), "ce", None)
        if src is not None and os.path.isdir(os.path.dirname(src.path)):
            return os.path.dirname(src.path)
        return os.path.expanduser("~")

    def _auto_report(self):
        res = self.result
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.v["case_id"].get()) or "case"
        p = os.path.join(self._report_dir(), f"GenoLR_Report_{safe}_{datetime.datetime.now():%Y%m%d_%H%M}.pdf")
        ok = self._write_report(p)
        main = res.get("reported_log10_lr")
        lines = [f"LR = {fmt_lr(main)}   (log10 LR = {main:.2f}, {res['reported_model']} model)" if main is not None else "LR not available",
                 res.get("verbal", "")]
        q, c = res.get("qualitative"), res.get("continuous")
        if q:
            lines.append(f"Semi-continuous: log10 LR {q.get('reported', q.get('mle', q['fixed']))['log10_lr']:.2f} (Pr(D) per contributor)")
        if c:
            lines.append(f"Continuous: log10 LR {c['log10_lr']:.2f}")
        if ok:
            lines.append("Report: " + p)
        self._toast("LR calculated" + (" and report written" if ok else ""), lines,
                    folder=os.path.dirname(p) if ok else None, ms=15000)
        if ok:
            self._open_path(p)

    def run_lr(self):
        if self._refs_need_resolving(then=self.run_lr):
            return
        try:
            case, cfg = self._make_case()
        except Exception as e:
            self._after_lr = None
            messagebox.showerror("Analysis setup", str(e)); return
        if cfg["continuous"]["run"] and not case.evidence.has_heights():
            cfg["continuous"]["run"] = False
        self.lbl_mode.configure(text=f"Hp: {case.hp.describe()}   |   Hd: {case.hd.describe()}")

        def work(log):
            return analysis.run(case, cfg, progress=log), cfg, case

        self._bg("Calculating likelihood ratio", work, self._show_lr)

    def _show_lr(self, payload):
        res, cfg, case = payload
        self.result, self.result_cfg, self.case = res, cfg, case
        if "_bayes_obj" in res:
            self.bayes_result = res["_bayes_obj"]
            self._show_bayes(self.bayes_result)
        main = res.get("reported_log10_lr")
        col = ACCENTS["green"] if (main or 0) > 0 else ACCENTS["rose"]
        for w in (self.res_card, self.lbl_res_t, self.lbl_res, self.lbl_res_v):
            w.configure(bg=col)
        self.lbl_res_t.configure(text=f"LIKELIHOOD RATIO  ({res['reported_model']} model)")
        self.lbl_res.configure(text=f"LR = {fmt_lr(main)}" if main is not None else "-")
        self.lbl_res_v.configure(text=f"log10 LR = {main:.2f}\n{res['verbal']}" if main is not None else "")
        q, c = res.get("qualitative"), res.get("continuous")
        rows = [("Hp", res["hp"]), ("Hd", res["hd"]), ("Loci used", len(res["markers"]))]
        if q:
            rows += [("Qual. LR (fixed Pr(D))", fmt_lr(q["fixed"]["log10_lr"]))]
            if "mle" in q:
                rows += [("Qual. LR (MLE Pr(D))", fmt_lr(q["mle"]["log10_lr"]))]
            if "mle_contrib" in q:
                rows += [("Qual. LR (Pr(D) per contributor)", fmt_lr(q["mle_contrib"]["log10_lr"]))]
        if c:
            rows += [("Continuous LR (MLE)", fmt_lr(c["log10_lr"]))]
            rows += [("Mx under Hp", ", ".join("%.3f" % x for x in c["hp_fit"]["params"]["Mx"]))]
            rows += [("Mx under Hd", ", ".join("%.3f" % x for x in c["hd_fit"]["params"]["Mx"]))]
            if c.get("bayesian"):
                rows += [("Bayesian LR", fmt_lr(c["bayesian"]["log10_lr"]))]
        if res.get("log10_lr_upper_bound") is not None:
            rows += [("Upper bound 1/RMP", fmt_lr(res["log10_lr_upper_bound"]))]
        rows += [("Warnings", len(res["warnings"]))]
        fill(self.tv_sum, rows)
        # results tab
        lines = [f"Case {self.v['case_id'].get()}   {res['timestamp']}", f"Hp: {res['hp']}", f"Hd: {res['hd']}",
                 f"Loci: {len(res['markers'])}   theta = {res['theta']}   AT = {res['analytical_threshold']} RFU", ""]
        if q:
            lines.append(f"Qualitative, {q['fixed']['method']}:  log10 LR = {q['fixed']['log10_lr']:.3f}   LR = {fmt_lr(q['fixed']['log10_lr'])}")
            if "mle" in q:
                lines.append(f"Qualitative, MLE Pr(D) (Hp {q['mle']['d_hp']:.3f}, Hd {q['mle']['d_hd']:.3f}):  log10 LR = {q['mle']['log10_lr']:.3f}")
            if "mle_contrib" in q:
                lines.append(f"Qualitative, Pr(D) per contributor (MLE, reported):  log10 LR = {q['mle_contrib']['log10_lr']:.3f}")
                lines += ["   " + n for n in q["mle_contrib"].get("notes", [])]
        if c:
            lines.append(f"Continuous (MLE):  log10 LR = {c['log10_lr']:.3f}   LR = {fmt_lr(c['log10_lr'])}")
            for lab in ("hp_fit", "hd_fit"):
                p = c[lab]["params"]
                lines.append(f"   {lab[:2].upper()}: Mx = {', '.join('%.3f' % x for x in p['Mx'])}; mu = {p['mu']:.0f}; "
                             f"omega = {p['omega']:.3f}; beta = {p['beta']:.3f}; xi = {p['xi']:.3f} "
                             f"({c[lab]['converged_same']}/{c[lab]['n_starts']} starts agree)")
            if c.get("bayesian"):
                bz = c["bayesian"]
                lines.append(f"Bayesian LR: log10 = {bz['log10_lr']:.3f} +/- {bz['log10_lr_se']:.3f}")
        lines += ["", res["verbal"]] + ["WARNING: " + w for w in res["warnings"]]
        self.txt_res.delete("1.0", "end"); self.txt_res.insert("end", "\n".join(lines))
        rows = []
        for m in res["markers"]:
            rows.append((m, "%.3f" % q["fixed"]["per_locus_log10"][m] if q else "",
                         "%.3f" % q["mle"]["per_locus_log10"][m] if q and "mle" in q else "",
                         "%.3f" % c["per_locus_log10"][m] if c else ""))
        fill(self.tv_loc, rows)
        ax = self.plot_res.new()
        import numpy as np
        xs = np.arange(len(res["markers"]))
        series = []
        if q:
            series.append(("Qualitative", [q["fixed"]["per_locus_log10"][m] for m in res["markers"]], ACCENTS["sky"]))
        if c:
            series.append(("Continuous", [c["per_locus_log10"][m] for m in res["markers"]], ACCENTS["green"]))
        wdt = 0.8 / max(1, len(series))
        for i, (lab, vals, col) in enumerate(series):
            ax.bar(xs + i * wdt - 0.4 + wdt / 2, vals, wdt, label=lab, color=col)
        ax.axhline(0, color="#555", lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels(res["markers"], rotation=70, fontsize=7)
        ax.set_ylabel("log10 LR"); ax.legend(fontsize=7); ax.set_title("Per-locus log10 LR", fontsize=9)
        self.plot_res.draw()
        self._show_dec(res)
        self._update_report()
        self._refresh_samples()
        self.status.set(f"Done: LR = {fmt_lr(main)} ({res['reported_model']} model)" + (f" - {len(res['warnings'])} warning(s)" if res["warnings"] else ""))
        self.nb.select(self.tab_res)

        hook, self._after_lr = getattr(self, "_after_lr", None), None
        if hook:
            self.after(50, hook)

    def _show_dec(self, res):
        c = res.get("continuous")
        if not c:
            return
        rows = []
        for hyp, rr in (c.get("deconvolution") or {}).items():
            for r in rr:
                for u, marg in enumerate(r["marginal"]):
                    for g in marg[:2]:
                        rows.append((hyp, r["marker"], f"U{u+1}", g["genotype"], "%.4f" % g["prob"]))
        fill(self.tv_dec, rows)
        fit = c.get("fitted_heights_hp") or []
        fill(self.tv_fit, [(r["marker"], r["allele"], "%.0f" % r["observed"], "%.0f" % r["expected"],
                            "%.2f" % (r["observed"] / r["expected"]) if r["expected"] > 0 else "-") for r in fit])
        v = c.get("validation")
        if v:
            axes = self.plot_dec.new(2, 1)
            for lab, vv in v.items():
                u = sorted(vv["u"]); n = len(u)
                if n:
                    axes[0].scatter([(k + 1) / (n + 1) for k in range(n)], u, s=10, label=f"{lab} (KS p={vv['ks_pvalue']:.2f})")
            axes[0].plot([0, 1], [0, 1], color="#888", lw=0.8)
            axes[0].set_title("Model validation PP-plot", fontsize=9); axes[0].legend(fontsize=7)
            if fit:
                o = [r["observed"] for r in fit]; e = [r["expected"] for r in fit]
                axes[1].scatter(e, o, s=10, color=ACCENTS["teal"])
                mx = max(o + e)
                axes[1].plot([0, mx], [0, mx], color="#888", lw=0.8)
                axes[1].set_xlabel("fitted RFU", fontsize=8); axes[1].set_ylabel("observed RFU", fontsize=8)
                axes[1].set_title("Observed vs fitted peak heights (Hp)", fontsize=9)
            self.plot_dec.draw()

    def run_match(self):
        if self._refs_need_resolving(then=self.run_match):
            return
        ev = self.samples.get(self.v["evidence"].get())
        refs = {n: s.profile for n, s in self.samples.items() if s.role == "reference"}
        if not ev or not refs:
            messagebox.showinfo("Match statistics", "Choose an evidence sample and import at least one reference."); return
        try:
            freq = self._freq()
            n = int(self.v["ms_n"].get())
            cond = [k for k, v in self.ms_cond.items() if v.get()]
            if n < len(cond) + 1:
                raise ValueError(f"{n} contributor(s) cannot include the {len(cond)} conditioning profile(s) plus the "
                                 "tested reference: increase 'Number of contributors' or untick conditioning profiles.")
            theta, at = float(self.v["theta"].get()), float(self.v["at"].get())
            d, pc = float(self.v["dropout"].get()), float(self.v["dropin"].get())
        except Exception as e:
            messagebox.showerror("Match statistics", str(e)); return
        cont = "continuous" in self.v["ms_model"].get() and ev.profile.has_heights()
        from . import match as M
        from . import continuous as C
        cs = C.ContinuousSettings(pC=pc, lambda_dropin=float(self.v["lambda"].get()), stutter=self.b["stutter"].get(), n_starts=3)

        def work(log):
            return M.match_statistics(ev.profile, refs, freq, cond, n, theta, at, d, pc, cont, cs, progress=log)
        self._bg("Match statistics", work, self._show_match)

    def _show_match(self, r):
        self.match_result = r
        rows = []
        for x in r["rows"]:
            main = x.get("log10_lr_cont", x.get("log10_lr_qual"))
            tag = "good" if main is not None and main > 0 else "bad"
            rows.append(((x["reference"], x.get("loci", ""), f"{x.get('alleles_seen', '-')}/{x.get('alleles_total', '-')}",
                          ", ".join(x.get("loci_with_missing", [])[:6]) + ("..." if len(x.get("loci_with_missing", [])) > 6 else ""),
                          "%.2f" % x["log10_lr_qual"] if "log10_lr_qual" in x else "-",
                          "%.2f" % x["log10_lr_cont"] if "log10_lr_cont" in x else "-",
                          "%.2f" % x["log10_rmp"] if "log10_rmp" in x else "-", x.get("verbal", x.get("note", ""))), tag))
        fill(self.tv_match, rows)
        cp = r["cpi"]
        self.lbl_cpi.configure(text=f"Evidence CPI = {cp['cpi']:.3g}  (CPE = {cp['cpe']:.8f}, {cp['loci']} loci; CPI is valid only when "
                                    f"no drop-out is possible).   {r['n_contributors']} contributors; conditioned on: "
                                    f"{', '.join(r['conditioned']) or 'none'}")
        ax = self.plot_match.new()
        names = [x["reference"] for x in r["rows"] if "log10_lr_qual" in x]
        vals = [x.get("log10_lr_cont", x["log10_lr_qual"]) for x in r["rows"] if "log10_lr_qual" in x]
        ax.barh(names[::-1], vals[::-1], color=[ACCENTS["green"] if v > 0 else ACCENTS["rose"] for v in vals[::-1]])
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_xlabel("log10 LR (reference as contributor)", fontsize=8)
        ax.tick_params(labelsize=7)
        self.plot_match.draw()
        self._update_report()
        self._refresh_samples()
        self.status.set(f"Match statistics done for {len(r['rows'])} reference(s).")
        self.nb.select(self.tab_match)

    def run_bayes(self):
        try:
            case, cfg = self._make_case()
        except Exception as e:
            messagebox.showerror("Bayesian MCMC", str(e)); return
        if not case.evidence.has_heights():
            messagebox.showinfo("Bayesian MCMC", "The evidence has no peak heights: the Bayesian continuous model needs them."); return
        from . import bayes as Bm
        from . import continuous as C
        cc = cfg["continuous"]
        cs = C.ContinuousSettings(pC=cc["dropin"], lambda_dropin=cc["lambda"], stutter=cc["stutter"],
                                  degradation=bool(cc["degradation"]) and cfg.get("_kit") is not None,
                                  n_starts=int(cc["n_starts"]), size_lookup=cfg.get("_kit"))
        bs = Bm.BayesSettings(n_iter=int(self.v["mcmc_iter"].get()), n_chains=int(self.v["mcmc_chains"].get()),
                              is_draws=int(self.v["is_draws"].get()))

        def work(log):
            log("MLE fit before sampling...")
            mle = C.lr_mle(case, cs)
            return Bm.bayesian_lr(case, cs, bs, mle=mle, progress=log), mle
        self._bg("Bayesian MCMC", work, lambda r: self._show_bayes(r[0], r[1]))

    def _show_bayes(self, br, mle=None):
        self.bayes_result = br
        txt = f"Bayesian LR = {fmt_lr(br.log10_lr_bayes)}   (log10 {br.log10_lr_bayes:.3f} +/- {br.log10_lr_bayes_se:.3f})"
        if mle is not None:
            txt += f"\nMLE LR = {fmt_lr(mle.log10_lr)}"
        if br.lr_q05 is not None:
            txt += f"\nLR(theta) over posterior: 5% quantile 10^{br.lr_q05:.2f}, median 10^{br.lr_q50:.2f}"
        txt += "\nConvergence: " + ("OK (R-hat < 1.1, ESS > 100)" if br.converged else "NOT reached - increase iterations")
        for n in br.notes:
            txt += "\n- " + n
        self.lbl_bayes.configure(text=txt, fg=ACCENTS["green"] if br.converged else ACCENTS["rose"])
        rows = []
        for lab, hp in (("Hp", br.hp), ("Hd", br.hd)):
            for n, v in hp.summary.items():
                rows.append((lab, n, "%.4g" % v["mean"], "[%.4g, %.4g]" % (v["q025"], v["q975"]),
                             "-" if v["rhat"] != v["rhat"] else "%.3f" % v["rhat"], "%.0f" % v["ess"]))
        fill(self.tv_bayes, rows)
        import numpy as np
        axes = self.plot_bayes.new(2, 2)
        cols = ["#0f766e", "#7c3aed", "#ea580c", "#0284c7"]
        for j, (lab, hp) in enumerate((("Hp", br.hp), ("Hd", br.hd))):
            pname = "Mx1" if "Mx2" in hp.param_names else "mu"
            k = hp.param_names.index(pname)
            for ci in range(hp.natural.shape[0]):
                axes[0][j].plot(hp.natural[ci, :, k], lw=0.6, color=cols[ci % 4])
            axes[0][j].set_title(f"Trace under {lab}: {pname} (R-hat {hp.rhat[k]:.3f})", fontsize=8)
            axes[0][j].tick_params(labelsize=7)
        if br.lr_distribution_log10:
            axes[1][0].hist(br.lr_distribution_log10, bins=30, color=ACCENTS["violet"])
            axes[1][0].axvline(br.log10_lr_bayes, color=ACCENTS["rose"], label="Bayesian LR")
            axes[1][0].set_title("log10 LR(theta) over posterior draws", fontsize=8); axes[1][0].legend(fontsize=6)
        mxs = [p.get("Mx1") for p in br.hp.params]
        if mxs and "Mx2" in br.hp.param_names:
            axes[1][1].hist(mxs, bins=30, color=ACCENTS["teal"])
            axes[1][1].set_title("Posterior of Mx1 under Hp", fontsize=8)
        else:
            axes[1][1].hist([p["mu"] for p in br.hp.params], bins=30, color=ACCENTS["teal"])
            axes[1][1].set_title("Posterior of mu under Hp", fontsize=8)
        for a in axes[1]:
            a.tick_params(labelsize=7)
        self.plot_bayes.draw()
        if self.result is not None and self.result.get("continuous") is not None:
            self.result["continuous"]["bayesian"] = analysis.bayes_summary(br)
        self._update_report()
        self._refresh_samples()
        self.status.set(f"Bayesian MCMC done: LR = {fmt_lr(br.log10_lr_bayes)}")
        self.nb.select(self.tab_bayes)

    def run_nc(self):
        try:
            case, cfg = self._make_case()
        except Exception as e:
            messagebox.showerror("Non-contributor test", str(e)); return
        if not case.poi:
            messagebox.showerror("Non-contributor test", "Needs a person of interest: a reference in Hp but not in Hd."); return
        from . import validation as V
        from . import continuous as C
        from . import qualitative as Q
        model = self.v["nc_model"].get()
        if model == "continuous" and not case.evidence.has_heights():
            model = "qualitative"
        n = int(self.v["nc_n"].get())
        d, pc = float(self.v["dropout"].get()), float(self.v["dropin"].get())
        cs = C.ContinuousSettings(pC=pc, lambda_dropin=float(self.v["lambda"].get()), stutter=self.b["stutter"].get(), n_starts=3)

        def work(log):
            obs = C.lr_mle(case, cs).log10_lr if model == "continuous" else Q.lr_fixed(case, d, pc).log10_lr
            return V.non_contributor_test(case, model, n=n, d=d, pC=pc, cont_settings=cs, observed_log10=obs,
                                          progress=lambda i, N: log(f"Non-contributor test {i}/{N}"))
        self._bg("Non-contributor test", work, self._show_nc)

    def _show_nc(self, nc):
        self.nc_result = nc
        if self.result is not None:
            self.result["non_contributor_test"] = nc
        import numpy as np
        ax = self.plot_val.new()
        x = np.sort(nc["log10_lr"])
        ax.step(x, 1 - np.arange(len(x)) / len(x), color=ACCENTS["rose"], label=f"{nc['n']} random non-contributors")
        ax.axvline(nc["observed_log10"], color=ACCENTS["green"], lw=2, label=f"observed log10 LR = {nc['observed_log10']:.2f}")
        ax.axvline(0, color="#999", ls="--", lw=0.8)
        ax.set_xlabel("log10 LR"); ax.set_ylabel("proportion with LR > x")
        ax.set_title(f"Tippett plot - non-contributor test ({nc['model']} model)", fontsize=9)
        ax.legend(fontsize=7)
        self.plot_val.draw()
        self.lbl_val.configure(text=f"Max non-contributor log10 LR = {nc['max']:.2f}; median {nc['q50']:.2f}; proportion with LR > 1 = "
                                    f"{nc['prop_lr_gt_1']:.3f}; {nc['n_exceeding_observed']} of {nc['n']} reach the observed LR "
                                    f"(empirical p = {nc['empirical_p']:.4f}; bound 1/LR = {nc['theoretical_p_bound']:.2e}).")
        self._update_report()
        self.status.set("Non-contributor test done.")
        self.nb.select(self.tab_val)

    def run_sensitivity(self):
        try:
            case, cfg = self._make_case()
        except Exception as e:
            messagebox.showerror("Sensitivity", str(e)); return
        from . import qualitative as Q
        pc = float(self.v["dropin"].get())
        d = float(self.v["dropout"].get())

        def work(log):
            s1 = Q.sensitivity_dropout(case, pc)
            s2 = {}
            for t in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1):
                c2 = copy.copy(case); c2.theta = t
                s2[t] = Q.lr_fixed(c2, d, pc).log10_lr
                log(f"theta {t}")
            return s1, s2
        self._bg("Sensitivity analysis", work, self._show_sens)

    def _show_sens(self, r):
        s1, s2 = r
        axes = self.plot_val.new(1, 2)
        xs = sorted(s1)
        axes[0].plot(xs, [s1[x] for x in xs], color=ACCENTS["sky"])
        axes[0].axhline(0, color="#999", ls="--", lw=0.8)
        axes[0].set_xlabel("Pr(D)"); axes[0].set_ylabel("log10 LR"); axes[0].set_title("Qualitative LR vs drop-out", fontsize=9)
        ts = sorted(s2)
        axes[1].plot(ts, [s2[t] for t in ts], marker="o", color=ACCENTS["amber"])
        axes[1].set_xlabel("theta (Fst)"); axes[1].set_title(f"Qualitative LR vs theta (Pr(D) = {self.v['dropout'].get()})", fontsize=9)
        self.plot_val.draw()
        self.lbl_val.configure(text=f"log10 LR ranges from {min(s1.values()):.2f} to {max(s1.values()):.2f} over Pr(D) 0.01-0.99, "
                                    f"and from {min(s2.values()):.2f} to {max(s2.values()):.2f} over theta 0-0.1.")
        self.status.set("Sensitivity analysis done.")
        self.nb.select(self.tab_val)

    # ------------------------------------------------------------ database
    def _db_paths(self):
        p = self.v["db_file"].get()
        return p, os.path.splitext(p)[0] + "_register.csv"

    def db_refresh(self):
        import csv
        prof_path, reg = self._db_paths()
        rows = []
        profs = read_profiles_csv(prof_path) if os.path.exists(prof_path) else {}
        meta = {}
        if os.path.exists(reg):
            with open(reg, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    meta[r["Name"]] = r
        for i, (n, p) in enumerate(profs.items(), start=1):
            m = meta.get(n, {})
            rows.append((m.get("ID", f"DB-{i:05d}"), n, m.get("Category", ""), m.get("Case", ""), len(p.loci), m.get("Added", "")))
        fill(self.tv_db, rows)
        self.status.set(f"Database: {len(profs)} profile(s) in {os.path.basename(prof_path)}")
        return profs, meta

    def db_add(self):
        import csv
        s = self._selected_sample() or self.samples.get(self.cmb_alle.get())
        if not s:
            messagebox.showinfo("Database", "Select a sample in the case explorer."); return
        prof_path, reg = self._db_paths()
        profs = read_profiles_csv(prof_path) if os.path.exists(prof_path) else {}
        if s.name in profs:
            messagebox.showerror("Database", f"'{s.name}' is already in the database (rename the sample first)."); return
        p = copy.deepcopy(s.profile)
        for l in p.loci.values():
            l.heights = None
        profs[s.name] = p
        write_profiles_csv(prof_path, list(profs.values()))
        new = not os.path.exists(reg)
        with open(reg, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["ID", "Name", "Category", "Case", "Added"])
            w.writerow([f"DB-{len(profs):05d}", s.name, self.v["db_category"].get(), self.v["case_id"].get(),
                        datetime.date.today().isoformat()])
        self.db_refresh()

    def db_remove(self):
        import csv
        sel = self.tv_db.selection()
        if not sel:
            return
        name = str(self.tv_db.item(sel[0])["values"][1])
        if not messagebox.askyesno("Database", f"Remove '{name}' from the database?"):
            return
        prof_path, reg = self._db_paths()
        profs = read_profiles_csv(prof_path)
        profs.pop(name, None)
        write_profiles_csv(prof_path, list(profs.values()))
        if os.path.exists(reg):
            with open(reg, newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.reader(fh)]
            with open(reg, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows([r for r in rows if len(r) < 2 or r[1] != name])
        self.db_refresh()

    def db_search(self):
        ev = self.samples.get(self.v["evidence"].get())
        if not ev:
            messagebox.showinfo("Database", "Choose the evidence in 'Analysis setup'."); return
        prof_path, _ = self._db_paths()
        if not os.path.exists(prof_path):
            messagebox.showinfo("Database", "Database file not found."); return
        db = read_profiles_csv(prof_path)
        model = self.v["db_model"].get()
        if model.startswith("allele"):
            rows = []
            for n, p in db.items():
                shared = [m for m in p.loci if m in ev.profile.loci and ev.profile.loci[m].alleles]
                match = sum(1 for m in shared if sorted(set(p.genotype(m) or [])) == sorted(set(ev.profile.loci[m].alleles)))
                rows.append((n, len(shared), match))
            rows.sort(key=lambda r: (-r[2], -r[1]))
            fill(self.tv_dbres, [(i + 1, n, k, f"{mt}/{k} loci identical") for i, (n, k, mt) in enumerate(rows)])
            return
        try:
            case, cfg = self._make_case()
        except Exception as e:
            messagebox.showerror("Database search", str(e)); return
        if not case.poi:
            messagebox.showerror("Database search", "Define a person of interest (in Hp, not in Hd); each database profile replaces it."); return
        from .validation import database_search
        from . import continuous as C
        cc, qc = cfg["continuous"], cfg["qualitative"]
        m = "continuous" if model == "continuous" and case.evidence.has_heights() else "qualitative"

        def work(log):
            log(f"Searching {len(db)} profiles ({m})...")
            return database_search(case, db, m, d=qc["dropout"], pC=qc["dropin"],
                                   cont_settings=C.ContinuousSettings(pC=cc["dropin"], lambda_dropin=cc["lambda"], n_starts=3))

        def done(out):
            fill(self.tv_dbres, [((i + 1, r["name"], r["loci"], "-" if r["log10_lr"] is None else "%.2f" % r["log10_lr"]),
                                  "good" if (r["log10_lr"] or -1) > 0 else "bad") for i, r in enumerate(out)])
            self.status.set(f"Database search finished ({len(out)} profiles).")
        self._bg("Database search", work, done)

    # ------------------------------------------------------------ report / casework
    def _update_report(self):
        r = self.result
        lines = [f"{self.settings.get('lab', '')}", f"Case: {self.v['case_id'].get()}   {self.v['description'].get()}",
                 f"Reporting officer: {self.settings.get('examiner', '')} {self.settings.get('designation', '')}", "=" * 90]
        if r:
            lines += [f"Hp: {r['hp']}", f"Hd: {r['hd']}", f"Reported LR ({r['reported_model']}): {fmt_lr(r['reported_log10_lr'])}",
                      r["verbal"], ""]
            if r.get("qualitative"):
                lines.append(f"Qualitative LR: {fmt_lr(r['qualitative']['fixed']['log10_lr'])}")
            if r.get("continuous"):
                lines.append(f"Continuous LR:  {fmt_lr(r['continuous']['log10_lr'])}")
                if r["continuous"].get("bayesian"):
                    lines.append(f"Bayesian LR:    {fmt_lr(r['continuous']['bayesian']['log10_lr'])}")
            lines += ["WARNING: " + w for w in r["warnings"]]
        if self.match_result:
            lines += ["", "Match statistics:"]
            for x in self.match_result["rows"]:
                lines.append(f"  {x['reference']:<20} log10 LR qual {x.get('log10_lr_qual', float('nan')):8.2f}   "
                             f"cont {x.get('log10_lr_cont', float('nan')):8.2f}   alleles {x.get('alleles_seen', '-')}/{x.get('alleles_total', '-')}")
        if self.nc_result:
            lines += ["", f"Non-contributor test: N={self.nc_result['n']}, max log10 LR {self.nc_result['max']:.2f}"]
        self.txt_rep.delete("1.0", "end")
        self.txt_rep.insert("end", "\n".join(lines))

    def export_pdf(self):
        if not self.result:
            messagebox.showinfo("Report", "Calculate an LR first."); return
        res = dict(self.result)
        res["case_id"] = self.v["case_id"].get()
        if self.match_result:
            res["match_statistics"] = self.match_result
        if self.nc_result:
            res["non_contributor_test"] = self.nc_result
        if self.noc_result:
            res["noc"] = self.noc_result
        if self.y_result:
            res["y_str"] = self.y_result
        if self.x_result:
            res["x_str"] = self.x_result
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in res["case_id"])
        p = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile=f"GenoLR_{safe}.pdf", filetypes=[("PDF", "*.pdf")])
        if not p:
            return
        if self._write_report(p):
            self._open_path(p)

    def _write_report(self, p) -> bool:
        res = dict(self.result)
        res["case_id"] = self.v["case_id"].get()
        for key, val in (("match_statistics", self.match_result), ("non_contributor_test", self.nc_result),
                         ("noc", self.noc_result), ("y_str", self.y_result), ("x_str", self.x_result)):
            if val:
                res[key] = val
        from .report import write_pdf
        try:
            write_pdf(res, p, {"name": self.settings.get("lab", ""), "examiner": self.settings.get("examiner", ""),
                               "designation": self.settings.get("designation", "")},
                      {"description": self.v["description"].get(), "case_id": self.v["case_id"].get()})
        except Exception as e:
            messagebox.showerror("Report", str(e)); return False
        self.status.set("Report written: " + p)
        return True

    def export_json(self):
        if not self.result:
            return
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            res = dict(self.result)
            if self.match_result:
                res["match_statistics"] = self.match_result
            analysis.save_json(res, p)

    def save_casework(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", initialfile=f"{self.v['case_id'].get()}.genolr.json",
                                         filetypes=[("GenoLR casework", "*.json")])
        if not p:
            return
        doc = {"format": "GenoLR casework", "version": __version__, "saved": datetime.datetime.now().isoformat(timespec="seconds"),
               "state": {k: v.get() for k, v in self.v.items()}, "flags": {k: v.get() for k, v in self.b.items()},
               "references": {n: {"hp": f["hp"].get(), "hd": f["hd"].get()} for n, f in self.ref_flags.items()},
               "frequencies": {"path": self.freq_path, "table": self.freq_embedded},
               "samples": [{"name": s.name, "role": s.role, "source": s.source, "profile": s.profile.to_dict(),
                            "ce_metadata": s.ce.metadata if s.ce is not None else None} for s in self.samples.values()],
               "results": {k: v for k, v in (self.result or {}).items() if not k.startswith("_")},
               "match_statistics": self.match_result}
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, default=float)
        self.status.set("Casework saved: " + p)

    def open_casework(self):
        p = filedialog.askopenfilename(filetypes=[("GenoLR casework", "*.json"), ("All", "*.*")])
        if not p:
            return
        try:
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
            if doc.get("format") != "GenoLR casework":
                raise ValueError("Not an GenoLR casework file")
        except Exception as e:
            messagebox.showerror("Open casework", str(e)); return
        self.new_case(ask=False)
        for k, v in doc.get("state", {}).items():
            if k in self.v:
                self.v[k].set(v)
        for k, v in doc.get("flags", {}).items():
            if k in self.b:
                self.b[k].set(v)
        fq = doc.get("frequencies") or {}
        if fq.get("table"):
            self.freq_embedded = fq["table"]
            self.freq_path = fq.get("path", "")
            self.lbl_freq_side.configure(text=f"Frequencies: {os.path.basename(self.freq_path)} (embedded)", fg=ACCENTS["green"])
        for s in doc.get("samples", []):
            self._add_sample(Sample(s["name"], Profile.from_dict(s["profile"]), s["role"], s.get("source", "")))
        self._refresh_samples()
        for n, f in doc.get("references", {}).items():
            if n in self.ref_flags:
                self.ref_flags[n]["hp"].set(f["hp"]); self.ref_flags[n]["hd"].set(f["hd"])
        self._hyp_text()
        self.status.set("Casework opened: " + p + "  (press 'Calculate LR' to recompute)")

    def new_case(self, ask=True):
        if ask and self.samples and not messagebox.askyesno("New case", "Clear all samples and results?"):
            return
        self.samples.clear()
        self.result = self.match_result = self.bayes_result = self.nc_result = None
        self.ref_flags = {}
        self._refresh_samples()
        for w in (self.txt_res, self.txt_rep):
            w.delete("1.0", "end")
        self.v["case_id"].set("CASE-" + datetime.date.today().strftime("%Y%m%d"))

    # ------------------------------------------------------------ exports
    def export_match(self):
        if not self.match_result:
            messagebox.showinfo("Export", "Run match statistics first."); return
        from .exports import export_match_statistics
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile=f"{self.v['case_id'].get()}_match_statistics.xlsx",
                                         filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")])
        if p:
            export_match_statistics(self.match_result, p)
            self.status.set("Match statistics exported: " + p)

    def _dec_hyp(self):
        dec = ((self.result or {}).get("continuous") or {}).get("deconvolution") or {}
        if not dec:
            raise ValueError("No deconvolution available: run the continuous model with unknown contributor(s).")
        return "Hd" if "Hd" in dec else next(iter(dec))

    def export_deconvolution(self, kind):
        from .exports import export_deconvolution
        try:
            hyp = self._dec_hyp()
        except ValueError as e:
            messagebox.showinfo("Deconvolution", str(e)); return
        res = dict(self.result); res["case_id"] = self.v["case_id"].get()
        p = filedialog.asksaveasfilename(defaultextension="." + kind, initialfile=f"{res['case_id']}_deconvolution_{hyp}.{kind}",
                                         filetypes=[("Excel", "*.xlsx")] if kind == "xlsx" else [("CSV", "*.csv")])
        if p:
            export_deconvolution(res, p, hyp, float(self.v["dec_threshold"].get()))
            self.status.set("Deconvolution exported: " + p)

    def add_deconvoluted(self):
        from .exports import deconvoluted_profiles
        try:
            hyp = self._dec_hyp()
        except ValueError as e:
            messagebox.showinfo("Deconvolution", str(e)); return
        res = dict(self.result); res["case_id"] = self.v["case_id"].get()
        profs = deconvoluted_profiles(res, hyp, float(self.v["dec_threshold"].get()))
        for p in profs:
            self._add_sample(Sample(p.name, p, "reference", f"deconvoluted ({hyp}, p >= {self.v['dec_threshold'].get()})"))
        self._refresh_samples()
        self.status.set(f"{len(profs)} deconvoluted profile(s) added as reference(s) - usable for database search.")

    # ------------------------------------------------------------ Y / X-STR
    def _tab_lineage(self):
        f = self.tab_lin
        o, b = card(f, "Y-STR haplotype (single source): counting method against a haplotype database", ACCENTS["sky"])
        o.pack(fill="x", padx=8, pady=6)
        tk.Label(b, text="Haplotype database (profiles CSV, one row per marker)", bg=C_PANEL).grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v["y_db"], width=60).grid(row=0, column=1, padx=4)
        cbutton(b, "Browse", ACCENTS["slate"], lambda: self._pick(self.v["y_db"])).grid(row=0, column=2)
        tk.Label(b, text="Theta (Y)", bg=C_PANEL).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(b, textvariable=self.v["y_theta"], width=7).grid(row=1, column=1, sticky="w", padx=4)
        cbutton(b, "Evaluate Y-STR of evidence", ACCENTS["sky"], self.run_y).grid(row=1, column=2, padx=4)
        self.lbl_y = tk.Label(b, text="", bg=C_PANEL, fg=C_TEXT, font=FONT, justify="left", anchor="w", wraplength=1000)
        self.lbl_y.grid(row=2, column=0, columnspan=3, sticky="w")
        o, b = card(f, "X-STR (single source): random-match probability", ACCENTS["pink"])
        o.pack(fill="x", padx=8, pady=6)
        tk.Label(b, text="X-STR frequency table", bg=C_PANEL).grid(row=0, column=0, sticky="w")
        self.cmb_xfreq = ttk.Combobox(b, textvariable=self.v["x_freq"], values=list(getattr(self, "freq_lib", {})), width=40)
        self.cmb_xfreq.grid(row=0, column=1, sticky="w", padx=4)
        cbutton(b, "File...", ACCENTS["slate"], lambda: self._pick(self.v["x_freq"])).grid(row=0, column=2)
        tk.Label(b, text="Sex of donor", bg=C_PANEL).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(b, textvariable=self.v["x_sex"], values=["auto", "male", "female"], width=8, state="readonly").grid(row=1, column=1, sticky="w", padx=4)
        tk.Label(b, text="Compare with reference", bg=C_PANEL).grid(row=2, column=0, sticky="w")
        self.cmb_xref = ttk.Combobox(b, textvariable=self.v["x_ref"], width=30, state="readonly")
        self.cmb_xref.grid(row=2, column=1, sticky="w", padx=4)
        cbutton(b, "Evaluate X-STR of evidence", ACCENTS["pink"], self.run_x).grid(row=2, column=2, padx=4)
        fr, self.tv_x = tree(f, ("m", "e", "r", "p"), [120, 120, 120, 120], height=8,
                             headings=("Marker", "Evidence", "Reference", "Genotype probability"))
        fr.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.lbl_x = tk.Label(f, text="", bg=C_BG, fg=C_TEXT, font=FONT, anchor="w", justify="left")
        self.lbl_x.pack(fill="x", padx=8, pady=(0, 6))

    def run_y(self):
        from . import haplo
        ev = self.samples.get(self.v["evidence"].get())
        if not ev or not self.v["y_db"].get():
            messagebox.showinfo("Y-STR", "Choose the evidence (Analysis setup) and a haplotype database file."); return
        try:
            db = read_profiles_csv(self.v["y_db"].get())
            r = haplo.y_statistics(ev.profile, db, float(self.v["y_theta"].get()))
        except Exception as e:
            messagebox.showerror("Y-STR", str(e)); return
        self.y_result = r
        self.lbl_y.configure(text=f"{r['n_markers']} Y-STR markers ({', '.join(r['markers'])}).  Database: {r['database_size']} haplotypes, "
                                  f"{r['matches']} match(es){(': ' + ', '.join(r['matching_profiles'][:8])) if r['matches'] else ''}.\n"
                                  f"Counting estimate {r['p_count']:.4g}; augmented (x+1)/(N+1) {r['p_augmented']:.4g}; upper 95% "
                                  f"bound {r['p_upper']:.4g}; reported p = {r['p_reported']:.4g}  ->  LR = {fmt_lr(r['log10_lr'])}.\n"
                                  "Y-STR haplotypes are shared by paternal relatives: the result concerns the paternal lineage.")

    def run_x(self):
        from . import haplo
        ev = self.samples.get(self.v["evidence"].get())
        if not ev:
            messagebox.showinfo("X-STR", "Choose the evidence in 'Analysis setup'."); return
        try:
            src = self.v["x_freq"].get()
            meta = getattr(self, "freq_lib", {}).get(src)
            ft = FrequencyTable.from_csv(meta["path"] if meta else src, min_freq=float(self.v["min_freq"].get()))
            ref = self.samples.get(self.v["x_ref"].get())
            sex = None if self.v["x_sex"].get() == "auto" else self.v["x_sex"].get()
            r = haplo.x_statistics(ev.profile, ref.profile if ref else None, ft, float(self.v["theta"].get()), sex)
        except Exception as e:
            messagebox.showerror("X-STR", str(e)); return
        if not r["rows"]:
            messagebox.showinfo("X-STR", "No X-STR markers of the evidence are in the chosen frequency table."); return
        self.x_result = r
        fill(self.tv_x, [((x["marker"], x["evidence"], x["reference"], "%.4g" % x["p"] if x["p"] else "-"),
                          "good" if x["match"] else "bad") for x in r["rows"]])
        if r["excluded_at"]:
            txt = f"Reference differs from the evidence at: {', '.join(r['excluded_at'])} (exclusion at these X-STRs)."
        else:
            txt = (f"Donor sex: {r['sex']}.  Random-match probability 10^{r['log10_rmp']:.2f}"
                   + (f"  ->  LR = {fmt_lr(r['log10_lr'])}" if ref else "") + f".  {r['note']}")
        self.lbl_x.configure(text=txt)

    def quick_guide(self):
        messagebox.showinfo("Quick guide",
                            "Inputs\n- Frequencies: CSV with 'Allele' column + one column per marker.\n"
                            "- Profiles: GeneMapper ID-X style tables (Sample Name, Marker, Allele 1.., Height 1..).\n"
                            "- One click: toolbar 'CE run -> CSV -> case'. Select all .fsa/.hid files of the run INCLUDING the\n"
                            "  allelic ladder: kit, sizing, bins and allele calls are automatic, the CSV files are written and the\n"
                            "  profiles are loaded into the case (review the calls in the EPG tab).\n"
                            "- .fsa / .hid (3500 HID) files: sized automatically; bins from the ladder of the run, or load a bins\n"
                            "  file (GeneMapper Bins/Panels export or CSV) to call alleles.\n"
                            "- Tools > Bins & panels library: install the GeneMapper Bins/Panels files of all kits once;\n"
                            "  they are then used automatically for the detected kit.\n\n"
                            "Analysis\n- Mark samples as Evidence / Reference in the case explorer.\n"
                            "- Analysis setup: choose evidence, tick references under Hp / Hd, set unknowns, calculate.\n"
                            "- Match statistics tests every reference as a contributor in turn.\n"
                            "- Bayesian MCMC integrates the continuous-model parameters (Bayesian LR).")


def _app_icon(self):
    """Window / task-bar icon (same picture as the desktop shortcut)."""
    from pathlib import Path
    a = Path(__file__).resolve().parent / "assets"
    try:
        if os.name == "nt" and (a / "genolr.ico").exists():
            # the .ico holds 16-256 px images: Windows picks the right size for the title bar, Alt-Tab and task bar
            self.iconbitmap(default=str(a / "genolr.ico"))
            self.iconbitmap(str(a / "genolr.ico"))
        else:
            self._icon_img = tk.PhotoImage(file=str(a / "genolr_256.png"))
            self._icon_small = tk.PhotoImage(file=str(a / "genolr_256.png")).subsample(8, 8)
            self.iconphoto(True, self._icon_img, self._icon_small)
    except Exception:
        pass


def _make_shortcut(self):
    from . import shortcut
    try:
        made = shortcut.create_shortcuts()
        messagebox.showinfo("Desktop shortcut", "GenoLR shortcut created:\n\n" + "\n".join(str(p) for p in made))
    except Exception as e:
        messagebox.showerror("Desktop shortcut", f"Could not create the shortcut:\n{e}")


def _offer_shortcut(self):
    """First start without the installer (e.g. 'pip install'): offer the desktop shortcut once."""
    from . import shortcut
    try:
        if shortcut.offered() or any(p.exists() for p in shortcut.shortcut_paths(True, False)):
            return
        shortcut.mark_offered()
        if messagebox.askyesno("Desktop shortcut", "Create a GenoLR shortcut on the Desktop and in the "
                               "Start menu / applications list?\n\n(You can do this later from Help.)"):
            self.make_shortcut()
    except Exception:
        pass


def _shortcuts_help(self):
    rows = [("Electropherogram (EPG / CE files tab)", ""),
            ("Mouse wheel", "zoom in / out around the pointer"),
            ("Drag across the plot", "zoom to that size range"),
            ("Ctrl + wheel", "stretch / shrink peak heights of one panel"),
            ("Shift + wheel, arrow keys, \u25c0 \u25b6", "move left / right"),
            ("Double-click a panel", "show that dye alone (again: all dyes)"),
            ("Zoom to marker (list)", "show one marker in its own dye"),
            ("Esc", "full view"),
            ("Click a peak", "select it  (Ctrl/Shift-click: add more)"),
            ("Shift-drag", "select every labelled peak in a range"),
            ("Delete / Backspace", "delete the selected labels"),
            ("Delete all below RFU", "delete every label under a height at once (whole profile or view only)"),
            ("Double-click a peak", "edit its label"),
            ("Right-click", "menu: delete, edit, zoom to marker, panel alone, delete below RFU, undo"),
            ("Ctrl + Z", "undo the last label change"),
            ("Case explorer", ""),
            ("Ctrl/Shift-click", "select several profiles"),
            ("Delete", "remove the selected profiles from the case"),
            ("F2", "rename"),
            ("Right-click", "move Evidence \u2194 Reference, set role, show alleles / EPG"),
            ("Double-click", "open the profile's alleles")]
    win = tk.Toplevel(self); win.title("Keyboard and mouse shortcuts"); win.configure(bg=C_PANEL, padx=14, pady=10)
    r = 0
    for k, v in rows:
        if not v:
            tk.Label(win, text=k, bg=C_PANEL, fg=C_HEAD, font=FONT_B).grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 2))
        else:
            tk.Label(win, text=k, bg=C_PANEL, font=FONT_B, anchor="w").grid(row=r, column=0, sticky="w", padx=(8, 16))
            tk.Label(win, text=v, bg=C_PANEL, anchor="w").grid(row=r, column=1, sticky="w")
        r += 1
    cbutton(win, "Close", ACCENTS["slate"], win.destroy).grid(row=r, column=1, sticky="e", pady=(10, 0))


App.shortcuts_help = _shortcuts_help
App._set_icon = _app_icon
App._offer_shortcut = _offer_shortcut
App.make_shortcut = _make_shortcut


def main():
    _set_windows_app_id()
    App().mainloop()


if __name__ == "__main__":
    main()
