"""
Command line interface.

    genolr run case.json [--pdf report.pdf] [--json results.json]
    genolr template > case.json
    genolr dbsearch case.json database.csv [--model qualitative|continuous]
    genolr convert run/*.fsa run/Ladder.fsa --out csv_folder      (CE run -> allele / continuous CSV)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from . import analysis
from .validation import fmt_lr


def _print_summary(res: dict):
    print(f"\n{res['software']}  case {res.get('case_id', '')}")
    print(f"Hp: {res['hp']}\nHd: {res['hd']}\nLoci: {len(res['markers'])}  theta={res['theta']}  AT={res['analytical_threshold']}")
    q = res.get("qualitative")
    if q:
        print(f"\nSemi-continuous {q['fixed']['method']}:  log10 LR = {q['fixed']['log10_lr']:.3f}  LR = {fmt_lr(q['fixed']['log10_lr'])}")
        if "mle" in q:
            print(f"Qualitative, MLE drop-out (Hp {q['mle']['d_hp']:.3f}, Hd {q['mle']['d_hd']:.3f}):  log10 LR = {q['mle']['log10_lr']:.3f}")
    c = res.get("continuous")
    if c:
        print(f"Continuous (MLE):  log10 LR = {c['log10_lr']:.3f}  LR = {fmt_lr(c['log10_lr'])}")
        for lab in ("hp_fit", "hd_fit"):
            p = c[lab]["params"]
            print(f"   {lab[:2].upper()}  Mx={[round(x, 3) for x in p['Mx']]}  mu={p['mu']:.0f}  omega={p['omega']:.3f}  "
                  f"beta={p['beta']:.3f}  xi={p['xi']:.3f}  ({c[lab]['converged_same']}/{c[lab]['n_starts']} starts agree)")
    if res.get("log10_lr_upper_bound") is not None:
        print(f"Upper bound (1/RMP of POI): log10 = {res['log10_lr_upper_bound']:.3f}")
    nc = res.get("non_contributor_test")
    if nc:
        print(f"Non-contributor test N={nc['n']}: max log10 LR {nc['max']:.2f}; empirical p = {nc.get('empirical_p', float('nan')):.4f}")
    print("\n" + res.get("verbal", ""))
    for w in res.get("warnings", []):
        print("WARNING:", w)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="genolr", description=f"GenoLR {__version__} probabilistic genotyping")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate a case file")
    r.add_argument("case")
    r.add_argument("--pdf")
    r.add_argument("--json")
    r.add_argument("--quiet", action="store_true")
    sub.add_parser("template", help="print a case-file template")
    d = sub.add_parser("dbsearch", help="search a reference database against the evidence")
    d.add_argument("case")
    d.add_argument("database", help="CSV with one or more reference samples")
    d.add_argument("--model", default="qualitative", choices=["qualitative", "continuous"])
    d.add_argument("--top", type=int, default=20)
    mt = sub.add_parser("match", help="match statistics: every reference tested as a contributor")
    mt.add_argument("--evidence", required=True)
    mt.add_argument("--sample", help="evidence sample name if the file holds several")
    mt.add_argument("--refs", required=True, nargs="+", help="reference file(s); every sample in them is tested")
    mt.add_argument("--freq", required=True)
    mt.add_argument("--condition", nargs="*", default=[], help="reference names assumed present under Hp and Hd")
    mt.add_argument("--contributors", type=int, default=2)
    mt.add_argument("--theta", type=float, default=0.01)
    mt.add_argument("--at", type=float, default=50.0)
    mt.add_argument("--dropout", type=float, default=0.1)
    mt.add_argument("--dropin", type=float, default=0.05)
    mt.add_argument("--continuous", action="store_true")
    cp = sub.add_parser("ce", help="read .fsa/.hid files: metadata, sizing and (with --bins) allele calls")
    cp.add_argument("files", nargs="+")
    cp.add_argument("--bins")
    cp.add_argument("--panels")
    cp.add_argument("--ladder")
    cp.add_argument("--min-height", type=float, default=50.0)
    cp.add_argument("--out", help="write called profiles to this CSV")
    cv = sub.add_parser("convert", help="convert a CE run (.fsa/.hid + allelic ladder, or GeneMapper tables) to "
                                        "allele and continuous CSV files (laboratory layout)")
    cv.add_argument("files", nargs="+", help="all files of the run; the ladder is recognised by its name")
    cv.add_argument("--out", required=True, help="output folder")
    cv.add_argument("--kit", help="kit name (default: detected from the dye names)")
    cv.add_argument("--size-standard", help="size standard key (default: stored sizing, else automatic)")
    cv.add_argument("--at", type=float, default=50.0, help="analytical threshold (RFU)")
    cv.add_argument("--back-stutter", type=float, default=15.0, help="back-stutter filter, %% of parent")
    cv.add_argument("--forward-stutter", type=float, default=5.0)
    cv.add_argument("--pullup", type=float, default=5.0)
    cv.add_argument("--bins"); cv.add_argument("--panels")
    cv.add_argument("--role", action="append", default=[], help="FILE_OR_SAMPLE=evidence|victim|accused|reference|ladder|ignore")
    cv.add_argument("--keep-th01", action="store_true", help="write TH01 instead of THO1")
    bl = sub.add_parser("bins", help="bins & panels library (GeneMapper ID-X exports), used automatically per kit")
    bl.add_argument("action", choices=["list", "add", "import", "remove"])
    bl.add_argument("path", nargs="?", help="add: Bins file; import: folder with Bins/Panels files")
    bl.add_argument("--panels", help="add: matching Panels file")
    bl.add_argument("--kit", help="kit name (default: recognised from the panel name)")
    bl.add_argument("--panel", help="panel name inside a multi-panel Bins file")
    sc = sub.add_parser("shortcut", help="create (or --remove) the GenoLR desktop and start-menu shortcut")
    sc.add_argument("--remove", action="store_true", help="delete the shortcuts")
    sc.add_argument("--no-desktop", action="store_true", help="do not put a shortcut on the Desktop")
    sc.add_argument("--no-menu", action="store_true", help="do not add GenoLR to the Start menu / applications")
    a = ap.parse_args(argv)

    if a.cmd == "shortcut":
        from . import shortcut
        return shortcut.run(a)

    if a.cmd == "bins":
        from . import binlib
        if a.action == "add":
            for r in binlib.install(a.path, a.panels, a.kit, a.panel):
                print(f"Installed {r['kit']}: panel {r['panel']}, {r['n_markers']} markers, {r['n_bins']} bins")
        elif a.action == "import":
            _, msgs = binlib.import_folder(a.path)
            print("\n".join(msgs))
        elif a.action == "remove":
            print("removed" if binlib.remove(a.kit or a.path) else "not installed")
        inst = binlib.installed()
        print(f"\nBins library ({binlib.home()}):")
        for k, m in inst.items():
            print(f"  {k:<36} panel {m['panel']:<28} {m['n_markers']:>3} markers  panels file: {'yes' if m['has_panels'] else 'no'}")
        if not inst:
            print("  (empty)")
        return 0

    if a.cmd == "convert":
        from .converter import ConvSettings, convert_run
        st = ConvSettings(kit=a.kit, size_standard=a.size_standard, threshold=a.at, back_stutter=a.back_stutter / 100,
                          forward_stutter=a.forward_stutter / 100, pullup=a.pullup / 100, bins_path=a.bins,
                          panels_path=a.panels, th01_as_tho1=not a.keep_th01)
        roles = dict(r.split("=", 1) for r in a.role)
        res = convert_run(a.files, st, roles=roles, out_dir=a.out)
        for line in res.report:
            print(line)
        for it in res.items:
            print(f"{os.path.basename(it.path)} | {it.sample_name} | {it.role} | {it.label or '-'} | {it.status}")
        print(f"\n{len(res.files)} CSV file(s) written to {a.out}")
        return 0 if res.files else 1

    if a.cmd == "match":
        from .data import FrequencyTable, read_profiles_csv, read_single_profile
        from .match import match_statistics
        ev = read_single_profile(a.evidence, a.sample)
        refs = {}
        for f in a.refs:
            refs.update(read_profiles_csv(f))
        r = match_statistics(ev, refs, FrequencyTable.from_csv(a.freq), a.condition, a.contributors, a.theta, a.at,
                             a.dropout, a.dropin, a.continuous)
        print(f"{'Reference':<24}{'loci':>5}{'alleles':>10}{'log10LR qual':>14}{'log10LR cont':>14}{'log10 RMP':>11}")
        for x in r["rows"]:
            print(f"{x['reference']:<24}{x.get('loci', 0):>5}{str(x.get('alleles_seen', '-')) + '/' + str(x.get('alleles_total', '-')):>10}"
                  f"{x.get('log10_lr_qual', float('nan')):>14.2f}{x.get('log10_lr_cont', float('nan')):>14.2f}{x.get('log10_rmp', float('nan')):>11.2f}")
        print(f"Evidence CPI = {r['cpi']['cpi']:.3g} (valid only without drop-out)")
        return 0

    if a.cmd == "ce":
        from . import ce as CE
        from .data import write_profiles_csv
        bins = CE.load_bins(a.bins, a.panels) if a.bins else None
        if bins and a.ladder:
            lad = CE.load_ce(a.ladder); CE.size_sample(lad); CE.ladder_offsets(lad, bins)
        profs = []
        for f in a.files:
            c = CE.load_ce(f)
            print(f"\n{f}")
            for k, v in c.metadata.items():
                print(f"   {k:<22} {v}")
            if c.protected:
                print("   PROTECTED trace data:", c.protected_reason)
                continue
            sz = CE.size_sample(c, min_height=a.min_height)
            print(f"   sizing: {sz.standard}, {len(sz.scans)} peaks, max leave-one-out error {sz.max_residual_bp:.2f} bp")
            if bins:
                p, calls = CE.call_alleles(c, bins, a.min_height)
                profs.append(p)
                for l in p.loci.values():
                    print(f"   {l.marker:<10} {', '.join(f'{x}({h:g})' for x, h in zip(l.alleles, l.heights or []))}")
        if a.out and profs:
            write_profiles_csv(a.out, profs)
            print("profiles written to", a.out)
        return 0

    if a.cmd == "template":
        tpl = {
            "case_id": "CASE-001",
            "lab": {"name": "Laboratory name", "examiner": "", "designation": ""},
            "evidence": {"file": "Demo_Mixture_2P.csv", "sample": None},
            "references": {"Victim": "Demo_Victim.csv", "Accused": "Demo_Accused.csv"},
            "frequencies": {"file": "legacy_v16/Legacy_Frequency_Table.csv", "min_freq": 0.001, "normalize": False},
            "hp": {"contributors": ["Victim", "Accused"], "unknowns": 0},
            "hd": {"contributors": ["Victim"], "unknowns": 1, "relative_of": None, "relationship": "unrelated"},
            "replicates": [],
            **{k: v for k, v in analysis.DEFAULTS.items() if k not in ("case_id", "lab")},
        }
        json.dump(tpl, sys.stdout, indent=2)
        print()
        return 0

    with open(a.case, encoding="utf-8") as fh:
        cfg = json.load(fh)
    base = os.path.dirname(os.path.abspath(a.case))
    case, cfg = analysis.load_case(cfg, base)

    if a.cmd == "run":
        res = analysis.run(case, cfg, progress=None if a.quiet else (lambda m: print("..", m, file=sys.stderr)))
        _print_summary(res)
        if a.json:
            analysis.save_json(res, a.json)
            print("results written to", a.json)
        if a.pdf:
            from .report import write_pdf
            write_pdf(res, a.pdf, cfg.get("lab"))
            print("report written to", a.pdf)
        return 0

    if a.cmd == "dbsearch":
        from .data import read_profiles_csv
        from .validation import database_search
        from . import continuous as C
        db = read_profiles_csv(a.database)
        cc = cfg["continuous"]; qc = cfg["qualitative"]
        out = database_search(case, db, a.model, d=qc["dropout"], pC=qc["dropin"],
                              cont_settings=C.ContinuousSettings(pC=cc["dropin"], lambda_dropin=cc["lambda"], n_starts=3))
        print(f"{'Profile':<30} {'loci':>4} {'log10 LR':>10}")
        for r in out[:a.top]:
            v = "-" if r["log10_lr"] is None else f"{r['log10_lr']:.2f}"
            print(f"{r['name']:<30} {r['loci']:>4} {v:>10}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
