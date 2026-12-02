"""
Court-oriented PDF report of an GenoLR evaluation (reportlab + matplotlib).

Structure
  1  Case and examination details
  2  Summary of the evaluation (plain language)
  3  Propositions considered
  4  Material, data and settings
  5  Method (how the likelihood ratio was calculated)
  6  Results (models, per-locus values, parameters, Bayesian, match statistics,
     number of contributors, Y-/X-STR)
  7  Reliability checks (model fit, sensitivity, non-contributor test)
  8  Interpretation, assumptions and limitations
  9  Glossary, references, data integrity, signatures
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import math
from typing import Optional

from .validation import fmt_lr

SCALE = [(1, "no support for either proposition"), (10, "weak support"), (100, "moderate support"),
         (1000, "moderately strong support"), (10000, "strong support"), (1000000, "very strong support"),
         (float("inf"), "extremely strong support")]

GLOSSARY = [
    ("Likelihood ratio (LR)", "The probability of the DNA findings if the first proposition (Hp) is true divided by "
                              "their probability if the alternative proposition (Hd) is true."),
    ("Proposition", "A statement about who contributed DNA to the sample. Two mutually exclusive propositions are compared."),
    ("Allele", "One of the alternative forms of a DNA marker; a person has two alleles at each autosomal marker "
               "(one from each parent), which may be identical (homozygote)."),
    ("Locus / marker", "A position in the genome analysed by the kit (e.g. D3S1358)."),
    ("Mixture", "A sample containing DNA from more than one person."),
    ("Drop-out", "Failure of an allele of a contributor to be detected, typically when little DNA is present."),
    ("Drop-in", "Detection of a sporadic allele that does not come from any contributor (e.g. contamination of a few molecules)."),
    ("Stutter", "A small artefact peak, usually one repeat unit shorter than a true allele, produced during amplification."),
    ("Peak height (RFU)", "Signal strength of a detected allele in relative fluorescence units; related to the amount of DNA."),
    ("Analytical threshold", "Peak height below which signals are not considered reliable alleles."),
    ("Theta (Fst)", "A correction for the fact that people in the same population share ancestry, which makes "
                    "matching profiles slightly more common; it makes the LR more conservative."),
    ("Mixture proportion (Mx)", "Estimated fraction of the DNA contributed by each person."),
    ("Semi-continuous model", "Uses which alleles are present, together with probabilities of drop-out and drop-in."),
    ("Continuous model", "Additionally uses the peak heights, modelled with a gamma distribution."),
    ("Random match probability (RMP)", "Probability that a randomly chosen unrelated person has the same DNA profile."),
    ("Non-contributor test", "Repetition of the calculation with many simulated unrelated persons in place of the "
                             "person of interest, to check that the method does not give high LRs to non-contributors."),
]

REFERENCES = [
    "Gill P, Haned H (2013). A new methodological framework to interpret complex DNA profiles using likelihood ratios. Forensic Sci Int Genet 7:251-263.",
    "Haned H, Slooten K, Gill P (2012). Exploratory data analysis for the interpretation of low template DNA mixtures. Forensic Sci Int Genet 6:762-774.",
    "Bleka O, Storvik G, Gill P (2016). Forensic Sci Int Genet 21:35-44 (continuous gamma model for STR mixtures with drop-in, stutter and degradation).",
    "Cowell RG, Graversen T, Lauritzen SL, Mortera J (2015). Analysis of forensic DNA mixtures with artefacts. J R Stat Soc C 64:1-48.",
    "Balding DJ, Nichols RA (1994). DNA profile match probability calculation: how to allow for population stratification, relatedness, database selection and single bands. Forensic Sci Int 64:125-140.",
    "National Research Council (1996). The Evaluation of Forensic DNA Evidence (NRC II). National Academy Press.",
    "Gill P, Gusmao L, Haned H et al. (2012). DNA commission of the ISFG: recommendations on the evaluation of STR typing results that may include drop-out and/or drop-in using probabilistic methods. Forensic Sci Int Genet 6:679-688.",
    "Coble MD, Buckleton J, Butler JM et al. (2016). DNA commission of the ISFG: recommendations on the validation of software programs performing biostatistical calculations for forensic genetics applications. Forensic Sci Int Genet 25:191-197.",
    "ENFSI (2015). ENFSI Guideline for Evaluative Reporting in Forensic Science.",
    "SWGDAM (2017). Interpretation Guidelines for Autosomal STR Typing by Forensic DNA Testing Laboratories; SWGDAM (2014) Interpretation Guidelines for Y-Chromosome STR Typing.",
]


def _words(n: int) -> str:
    return ["no", "one", "two", "three", "four", "five"][n] if 0 <= n <= 5 else str(n)


def proposition_text(contributors, n_unknown, poi=None, hd=False) -> str:
    who = list(contributors)
    parts = []
    if who:
        parts.append(" and ".join([", ".join(who[:-1]), who[-1]] if len(who) > 1 else who))
    if n_unknown:
        unk = f"{_words(n_unknown)} unknown person{'s' if n_unknown > 1 else ''}"
        if hd and poi:
            unk += f" unrelated to {poi}"
        else:
            unk += " unrelated to the persons named"
        parts.append(unk)
    if not parts:
        return "no contributor"
    n_tot = len(who) + n_unknown
    lead = "The DNA originated from " if n_tot == 1 else f"The DNA mixture originated from {_words(n_tot)} persons: "
    return lead + " and ".join(parts) + "."


def verbal_phrase(log10_lr: float) -> str:
    lr = 10 ** abs(log10_lr)
    for upper, words in SCALE[1:]:
        if lr < upper:
            return words
    return "extremely strong support"


def lr_words(log10_lr: float) -> str:
    if log10_lr >= 0:
        lr = 10 ** log10_lr
        if lr >= 1e6:
            return f"more than {fmt_lr(math.floor(log10_lr)).replace(' x ', ' × ')}"
        return f"approximately {lr:,.0f}"
    lr = 10 ** (-log10_lr)
    return f"approximately {lr:,.0f}" if lr < 1e6 else f"more than {fmt_lr(math.floor(-log10_lr)).replace(' x ', ' × ')}"


def _plots(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = {}

    def save(fig, key):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=150); plt.close(fig); b.seek(0); imgs[key] = b

    q = res.get("qualitative", {})
    c = res.get("continuous") or {}
    markers = res.get("markers", [])
    if markers and (q or c):
        import numpy as np
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        xs = np.arange(len(markers)); series = []
        if q:
            series.append(("semi-continuous", [q["fixed"]["per_locus_log10"].get(m, 0) for m in markers], "#0284c7"))
        if c:
            series.append(("continuous", [c["per_locus_log10"].get(m, 0) for m in markers], "#16a34a"))
        w = 0.8 / len(series)
        for i, (lab, v, col) in enumerate(series):
            ax.bar(xs + i * w - 0.4 + w / 2, v, w, label=lab, color=col)
        ax.axhline(0, color="#444", lw=.7); ax.set_xticks(xs); ax.set_xticklabels(markers, rotation=70, fontsize=6.5)
        ax.set_ylabel("log10 LR", fontsize=8); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
        fig.tight_layout(); save(fig, "loci")
    if q.get("sensitivity"):
        xs = sorted(q["sensitivity"]); ys = [q["sensitivity"][x] for x in xs]
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.plot(xs, ys, color="#0f766e"); ax.axhline(0, color="grey", lw=.8, ls="--")
        ax.set_xlabel("Pr(D) (drop-out probability)", fontsize=8); ax.set_ylabel("log10 LR", fontsize=8)
        ax.grid(alpha=.3); ax.tick_params(labelsize=7); fig.tight_layout(); save(fig, "sens")
    v = c.get("validation", {})
    if v:
        from scipy.stats import beta as bd
        fig, axes = plt.subplots(1, len(v), figsize=(3.0 * len(v), 2.9))
        axes = axes if len(v) > 1 else [axes]
        for ax, (lab, vv) in zip(axes, v.items()):
            u = sorted(vv["u"]); n = len(u)
            if not n:
                continue
            exp = [(k + 1) / (n + 1) for k in range(n)]; a = 0.05 / n
            ax.fill_between(exp, [bd.ppf(a / 2, k + 1, n - k) for k in range(n)], [bd.ppf(1 - a / 2, k + 1, n - k) for k in range(n)], color="#cfe2f3")
            ax.plot([0, 1], [0, 1], color="grey", lw=.8); ax.scatter(exp, u, s=8, color="#1f4e79")
            ax.set_title(f"Model fit under {lab} (KS p={vv['ks_pvalue']:.2f})", fontsize=8); ax.tick_params(labelsize=7)
        fig.tight_layout(); save(fig, "pp")
    nc = res.get("non_contributor_test")
    if nc:
        import numpy as np
        fig, ax = plt.subplots(figsize=(6, 2.6))
        x = np.sort(nc["log10_lr"])
        ax.step(x, 1 - np.arange(len(x)) / len(x), color="#be123c", label="random non-contributors")
        if nc.get("observed_log10") is not None:
            ax.axvline(nc["observed_log10"], color="#16a34a", lw=2, label="observed LR")
        ax.set_xlabel("log10 LR", fontsize=8); ax.set_ylabel("proportion > x", fontsize=8); ax.legend(fontsize=7)
        ax.tick_params(labelsize=7); fig.tight_layout(); save(fig, "nc")
    return imgs


def write_pdf(res: dict, path: str, lab: Optional[dict] = None, case_info: Optional[dict] = None) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether)

    lab = lab or {}
    case_info = case_info or {}
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=9.5, leading=12.5, spaceAfter=4, alignment=4)
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, leading=10)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, spaceAfter=4, textColor=colors.HexColor("#0b4f4a"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#0b4f4a"))
    box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#ecfdf5"), borderColor=colors.HexColor("#0f766e"),
                         borderWidth=0.8, borderPadding=6, spaceBefore=4, spaceAfter=8)
    teal = colors.HexColor("#0f766e")

    def tbl(rows, widths=None, head=True, fs=8):
        t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
        st = [("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if head:
            st += [("BACKGROUND", (0, 0), (-1, 0), teal), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        else:
            st += [("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f7f6"))]
        t.setStyle(TableStyle(st))
        return t

    report_id = hashlib.sha256(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, sort_keys=True,
                                          default=str).encode()).hexdigest()[:12].upper()
    case_id = res.get("case_id") or case_info.get("case_id", "")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.grey)
        canvas.drawString(16 * mm, 9 * mm, f"Case {case_id}  |  report ID {report_id}  |  {res.get('software', '')}")
        canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {doc.page}")
        if lab.get("name"):
            canvas.drawString(16 * mm, A4[1] - 9 * mm, lab["name"])
        canvas.restoreState()

    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                            title=f"DNA statistical evaluation {case_id}")
    S = []
    W = A4[0] - 32 * mm
    hp_txt = proposition_text(res.get("hp_contributors", []), res.get("hp_unknowns", 0))
    hd_txt = proposition_text(res.get("hd_contributors", []), res.get("hd_unknowns", 0), res.get("poi"), hd=True)
    main = res.get("reported_log10_lr")
    model_name = {"continuous": "continuous (peak-height)", "qualitative": "semi-continuous"}.get(res.get("reported_model"), "")

    if lab.get("name"):
        S.append(Paragraph(f"<b>{lab['name']}</b>", ParagraphStyle("lab", parent=body, fontSize=11, alignment=1)))
    S.append(Paragraph("Statistical evaluation of DNA findings (likelihood ratio)", h1))
    meta = [["Case / reference number", case_id], ["Description", case_info.get("description", "") or "-"],
            ["Evidence sample (questioned)", res.get("evidence_name", "")],
            ["Reference samples", ", ".join(res.get("references_typed", {}).keys()) or "-"],
            ["Person of interest (POI)", res.get("poi") or "-"],
            ["Reporting officer", (lab.get("examiner", "") + (", " + lab["designation"] if lab.get("designation") else "")) or "-"],
            ["Date of evaluation", res.get("timestamp", "")[:10]], ["Software", f"{res.get('software', '')} (open source)"],
            ["Report ID", report_id]]
    S.append(tbl(meta, [52 * mm, W - 52 * mm], head=False, fs=8.5))

    # ---------------------------------------------------------------- 2 summary
    S.append(Paragraph("1. Summary of the evaluation", h2))
    if main is not None:
        favour = "Hp" if main >= 0 else "Hd"
        txt = (f"The DNA profile of the evidence sample <b>{res.get('evidence_name', '')}</b> was evaluated against the "
               f"reference profile(s) using a {model_name} probabilistic genotyping model. ")
        if main >= 0:
            txt += (f"The findings are <b>{lr_words(main)} times more probable</b> if the DNA originated as described in "
                    f"proposition Hp than if it originated as described in proposition Hd "
                    f"(likelihood ratio LR = {fmt_lr(main).replace(' x ', ' &times; ')}). ")
        else:
            txt += (f"The findings are <b>{lr_words(main)} times more probable</b> if Hd is true than if Hp is true "
                    f"(LR = {fmt_lr(main).replace(' x ', ' &times; ')}, i.e. less than 1). ")
        txt += (f"In the verbal scale recommended by ENFSI (2015) this provides <b>{verbal_phrase(main)}</b> for "
                f"{favour} rather than the alternative.")
        S.append(Paragraph(txt, box))
        S.append(Paragraph(f"<b>Hp:</b> {hp_txt}<br/><b>Hd:</b> {hd_txt}", body))
        S.append(Paragraph("The likelihood ratio expresses the strength of the DNA findings only. It is <b>not</b> the "
                           "probability that a person contributed to the sample or committed an offence; that assessment "
                           "requires consideration of all other evidence in the case and is a matter for the Court.", body))

    # ---------------------------------------------------------------- 3 propositions
    S.append(Paragraph("2. Propositions", h2))
    S.append(Paragraph("The evaluation compares two alternative explanations of the DNA findings, formulated at the "
                       "<i>sub-source</i> level (who is the source of the DNA, not how or when it was deposited):", body))
    S.append(tbl([["", "Proposition"], ["Hp", Paragraph(hp_txt, small)], ["Hd", Paragraph(hd_txt, small)]], [14 * mm, W - 14 * mm]))
    S.append(Paragraph("The number of contributors assumed is the same under both propositions unless stated otherwise. "
                       "Unknown persons are assumed to be unrelated to the named persons and to be drawn from the "
                       "population represented by the allele-frequency database.", body))

    # ---------------------------------------------------------------- 4 material
    S.append(Paragraph("3. Material, data and settings", h2))
    es = res.get("evidence_summary", {})
    ft = res.get("frequency_table", {})
    st = res.get("settings", {})
    rows = [["Item", "Value"],
            ["Autosomal STR loci used", f"{len(res.get('markers', []))}: {', '.join(res.get('markers', []))}"],
            ["Maximum alleles at a locus", f"{es.get('max_alleles', '-')} (indicates at least {math.ceil((es.get('max_alleles') or 0) / 2)} contributor(s))"],
            ["Peak heights used", "yes" if es.get("peak_heights") else "no"],
            ["Allele-frequency database", f"{ft.get('name', '-')}" + (f"; population: {ft['population']}" if ft.get("population") else "")
             + (f"; N = {ft['n']}" if ft.get("n") else "")],
            ["Frequency of alleles not in database", f"{st.get('min_freq', '-')}"],
            ["Theta (Fst) correction", f"{res.get('theta')}; conditioned on " + {"poi": "the contributors and the POI (LRmix convention)",
             "none": "the contributors only"}.get(res.get("theta_conditioning", "all"), "all typed persons")],
            ["Analytical threshold", f"{res.get('analytical_threshold')} RFU"],
            ["Amplifications of the evidence", f"{res.get('replicates', 1)}" + (" (replicates analysed jointly: same genotypes, "
             "independent drop-out and drop-in in each PCR)" if res.get("replicates", 1) > 1 else "")],
            ["Drop-in probability Pr(C)", f"{st.get('dropin', '-')}"],
            ["Drop-out probability Pr(D) (semi-continuous model)", f"{st.get('dropout', '-')} and estimated from the data (MLE)"]]
    if res.get("skipped_markers"):
        rows.append(["Loci not used", "; ".join(f"{m} ({w})" for m, w in res["skipped_markers"].items())])
    if res.get("added_alleles"):
        rows.append(["Alleles absent from database", "; ".join(f"{m}: {', '.join(a)}" for m, a in res["added_alleles"].items())])
    S.append(tbl([[Paragraph(str(a), small), Paragraph(str(b), small)] for a, b in rows], [58 * mm, W - 58 * mm]))

    # ---------------------------------------------------------------- 5 method
    S.append(Paragraph("4. Method", h2))
    S.append(Paragraph(
        "A likelihood ratio compares the probability of the observed DNA results under Hp with their probability under "
        "Hd. For every possible combination of DNA types (genotypes) of the unknown contributors, the software computes "
        "how probable that combination is in the population and how well it explains the observed profile; these are "
        "summed over all combinations. The calculation is repeated for each locus and the locus results are multiplied, "
        "as the loci are inherited independently.", body))
    S.append(Paragraph(
        "<b>Semi-continuous model.</b> Uses the alleles detected. A contributor's allele may fail to be detected "
        "(drop-out, probability Pr(D); for a homozygote Pr(D)<super>2</super>) and an unexplained allele may appear "
        "(drop-in, probability Pr(C) times the allele frequency). Pr(D) was both fixed at the stated value and estimated "
        "by maximum likelihood separately under each proposition.", body))
    if res.get("continuous"):
        S.append(Paragraph(
            "<b>Continuous model.</b> In addition uses the peak heights. Each peak height is described by a gamma "
            "distribution whose expected value depends on the mixture proportion of each contributor and the number of "
            "copies of the allele they carry; peaks expected below the analytical threshold represent drop-out. Optional "
            "terms describe stutter and degradation. The unknown parameters (mixture proportions, peak-height level and "
            "variability) are estimated separately under Hp and Hd by maximum likelihood, using several independent "
            "starting points to ensure the best fit was found. This is the reported model when peak heights are available.", body))
    S.append(Paragraph(
        "<b>Population genetics.</b> Genotype probabilities of unknown persons use the Balding-Nichols formula with the "
        "theta correction (NRC II recommendation 4.2), conditioned on the typed persons stated in the settings table. This accounts for "
        "shared ancestry in a population and is conservative. Alleles not observed in the database receive a minimum frequency.", body))

    # ---------------------------------------------------------------- 6 results
    S.append(Paragraph("5. Results", h2))
    rows = [["Model", "Settings", "log10 LR", "LR"]]
    q = res.get("qualitative")
    if q:
        rows.append(["Semi-continuous", q["fixed"]["method"] + f", Pr(C)={q['fixed']['dropin']:g}", f"{q['fixed']['log10_lr']:.2f}", fmt_lr(q['fixed']['log10_lr'])])
        if "mle" in q:
            rows.append(["Semi-continuous", f"Pr(D) estimated: Hp {q['mle']['d_hp']:.3f}, Hd {q['mle']['d_hd']:.3f}",
                         f"{q['mle']['log10_lr']:.2f}", fmt_lr(q['mle']['log10_lr'])])
        if "mle_contrib" in q:
            mc = q["mle_contrib"]
            dpc = mc.get("d_per_contributor", {})
            sett = "Pr(D) per contributor (MLE) - Hp: " + ", ".join(f"{k} {v:.2f}" for k, v in dpc.get("hp", {}).items()) + \
                   "; Hd: " + ", ".join(f"{k} {v:.2f}" for k, v in dpc.get("hd", {}).items())
            rows.append(["Semi-continuous (reported)", sett,
                         f"{mc['log10_lr']:.2f}", fmt_lr(mc['log10_lr'])])
        ds = q.get("dropout_simulation")
        if ds and ds.get("conservative_log10_lr") is not None:
            rows.append(["Semi-continuous", "Pr(D) from simulation (lowest LR at 5/95 % quantiles)",
                         f"{ds['conservative_log10_lr']:.2f}", fmt_lr(ds['conservative_log10_lr'])])
    c = res.get("continuous")
    if c:
        s_ = c["settings"]
        rows.append(["Continuous (reported)", f"Pr(C)={s_['dropin']:g}, lambda={s_['lambda']:g}, stutter: {'back' + (' + forward' if s_.get('forward_stutter') else '') if s_['stutter'] else ('forward' if s_.get('forward_stutter') else 'no')}, "
                     f"degradation: {'yes' if s_['degradation'] else 'no'}", f"{c['log10_lr']:.2f}", fmt_lr(c['log10_lr'])])
        if c.get("bayesian"):
            b = c["bayesian"]
            rows.append(["Continuous, Bayesian", "parameters integrated over prior (MCMC)", f"{b['log10_lr']:.2f}", fmt_lr(b['log10_lr'])])
    if res.get("log10_lr_upper_bound") is not None:
        rows.append(["Upper bound", "1 / random-match probability of the POI", f"{res['log10_lr_upper_bound']:.2f}", fmt_lr(res['log10_lr_upper_bound'])])
    S.append(tbl([[Paragraph(str(x), small) for x in r] for r in rows], [36 * mm, 88 * mm, 18 * mm, W - 142 * mm]))
    S.append(Paragraph("The models give consistent conclusions when their LRs fall in the same verbal category. The "
                       "upper bound is the largest LR possible for this person of interest; no model can exceed it.", small))
    imgs = _plots(res)
    if "loci" in imgs:
        S.append(Paragraph("<b>Contribution of each locus</b> (log10 LR; positive values support Hp):", body))
        S.append(Image(imgs["loci"], width=W, height=W * 2.6 / 7.2))
    hdr = ["Locus"]; cols = []
    if q:
        hdr.append("semi-cont."); cols.append(q["fixed"]["per_locus_log10"])
    if c:
        hdr.append("continuous"); cols.append(c["per_locus_log10"])
    trows = [hdr] + [[m] + [f"{col.get(m, float('nan')):.2f}" for col in cols] for m in res.get("markers", [])]
    trows.append(["Total"] + [f"{sum(col.values()):.2f}" for col in cols])
    half = (len(trows) + 1) // 2
    left, right = trows[:half], [hdr] + trows[half:]
    pair = Table([[tbl(left, fs=7), tbl(right, fs=7)]], colWidths=[W / 2, W / 2])
    S.append(pair)
    if c:
        S.append(Paragraph("<b>Estimated parameters (continuous model)</b>", body))
        prow = [["", "Mixture proportions", "mu (RFU)", "omega", "degr.", "stutter (b/f)", "log-lik.", "optimiser"]]
        for lab_h, f in (("Hp", c["hp_fit"]), ("Hd", c["hd_fit"])):
            p = f["params"]
            prow.append([Paragraph(lab_h + ": " + f["hypothesis"], small), ", ".join(f"{x:.3f}" for x in p["Mx"]), f"{p['mu']:.0f}",
                         f"{p['omega']:.3f}", f"{p['beta']:.3f}", f"{p['xi']:.3f}" + (f" / {p['xf']:.3f}" if p.get("xf") else ""), f"{f['loglik']:.1f}", f"{f['converged_same']}/{f['n_starts']} agree"])
        S.append(tbl(prow, [40 * mm, 34 * mm, 15 * mm, 13 * mm, 13 * mm, 14 * mm, 17 * mm, W - 146 * mm], fs=7.2))
        S.append(Paragraph("Mixture proportions are listed in the order of the proposition (named persons first, then unknowns).", small))
        if c.get("bayesian"):
            b = c["bayesian"]
            S.append(Paragraph(
                f"<b>Bayesian evaluation.</b> The parameters were also integrated over their prior distribution by Markov chain "
                f"Monte Carlo (MCMC), giving a Bayesian LR of {fmt_lr(b['log10_lr'])} (log10 {b['log10_lr']:.2f} &plusmn; "
                f"{b['log10_lr_se']:.2f}). Over the posterior distribution of the parameters, the 5 % quantile of the LR was "
                f"{('10^%.2f' % b['lr_q05']) if b.get('lr_q05') is not None else '-'}. Convergence criteria "
                f"(R-hat &lt; 1.1, effective sample size &gt; 100): {'met' if b['converged'] else 'NOT met'}.", body))
    ms = res.get("match_statistics")
    if ms:
        S.append(Paragraph("<b>Match statistics for the reference samples</b>", body))
        S.append(Paragraph(f"Each reference was tested in turn as a possible contributor ({ms['n_contributors']} contributors; "
                           f"assumed present under both propositions: {', '.join(ms['conditioned']) or 'none'}). "
                           f"Combined probability of inclusion of the evidence: {ms['cpi']['cpi']:.3g} "
                           f"(meaningful only when no drop-out is possible).", small))
        mrows = [["Reference", "Alleles seen", "log10 LR semi-cont.", "log10 LR cont.", "log10 RMP", "Conclusion"]]
        for r in ms["rows"]:
            mrows.append([r["reference"], f"{r.get('alleles_seen', '-')}/{r.get('alleles_total', '-')}",
                          f"{r['log10_lr_qual']:.2f}" if "log10_lr_qual" in r else "-",
                          f"{r['log10_lr_cont']:.2f}" if "log10_lr_cont" in r else "-",
                          f"{r['log10_rmp']:.2f}" if "log10_rmp" in r else "-", Paragraph(r.get("verbal", r.get("note", "")), small)])
        S.append(tbl(mrows, [30 * mm, 18 * mm, 22 * mm, 20 * mm, 17 * mm, W - 107 * mm], fs=7.2))
    nocr = res.get("noc")
    if nocr:
        S.append(Paragraph("<b>Number of contributors</b>", body))
        S.append(Paragraph(f"Maximum allele count: {nocr['allele_counts']['max_alleles']} (at least {nocr['allele_counts']['min_contributors']} "
                           f"contributor(s)). Model comparison ({nocr['model']} model, BIC) suggests "
                           f"<b>{nocr['suggested']}</b> contributor(s). The number used in the propositions is the analyst's decision.", small))
    yr = res.get("y_str")
    if yr:
        S.append(Paragraph("<b>Y-STR haplotype</b>", body))
        S.append(Paragraph(f"{yr['n_markers']} Y-STR markers; database of {yr['database_size']} haplotypes, {yr['matches']} match(es). "
                           f"Counting estimate {yr['p_count']:.4g}; upper {int(yr['confidence'] * 100)} % bound {yr['p_upper']:.4g}"
                           f"{'; theta ' + str(yr['theta']) if yr['theta'] else ''}. LR = {fmt_lr(yr['log10_lr'])}. "
                           "Y-STR haplotypes are shared by paternal relatives: the result applies to the paternal lineage.", small))
    xr = res.get("x_str")
    if xr:
        S.append(Paragraph("<b>X-STR markers</b>", body))
        S.append(Paragraph(f"Sex: {xr['sex']}; random-match probability 10^{xr['log10_rmp']:.2f}. {xr['note']}", small))

    # ---------------------------------------------------------------- 7 reliability
    S.append(Paragraph("6. Reliability checks", h2))
    if "pp" in imgs:
        S.append(Paragraph("<b>Model fit.</b> Each observed peak height was compared with its predicted distribution. If the "
                           "model describes the data well, the points lie close to the diagonal and within the shaded 95 % band.", body))
        S.append(Image(imgs["pp"], width=W * 0.8, height=W * 0.8 * 2.9 / 6.0))
    if "sens" in imgs:
        S.append(Paragraph("<b>Sensitivity.</b> The semi-continuous LR is shown over the whole range of drop-out "
                           "probabilities, to show how far the conclusion depends on this parameter.", body))
        S.append(Image(imgs["sens"], width=W * 0.75, height=W * 0.75 * 2.6 / 6))
    nc = res.get("non_contributor_test")
    if nc:
        S.append(Paragraph(f"<b>Non-contributor test.</b> The POI was replaced by {nc['n']} simulated unrelated persons. The "
                           f"largest LR obtained was 10^{nc['max']:.2f}; {nc.get('n_exceeding_observed', 0)} of them reached "
                           f"the LR obtained for the POI (empirical p-value {nc.get('empirical_p', float('nan')):.4f}). "
                           "This shows how unlikely it is for an unrelated non-contributor to give an LR as large as observed.", body))
        S.append(Image(imgs["nc"], width=W * 0.75, height=W * 0.75 * 2.6 / 6))

    # ---------------------------------------------------------------- 8 interpretation
    S.append(Paragraph("7. Interpretation, assumptions and limitations", h2))
    items = [
        "The LR depends on the propositions, the assumed number of contributors and the population database. A different "
        "set of propositions (for example involving a relative of the POI) would require a new evaluation.",
        "Close relatives of the POI (brothers, parents, children) are more likely than unrelated persons to share his/her DNA "
        "profile; this evaluation assumes unknown contributors are unrelated to the POI.",
        "The result concerns the source of the DNA. It does not indicate when or how the DNA was transferred (activity level) "
        "or whether an offence was committed.",
        "The LR is not to be read as the probability that Hp is true (the so-called 'prosecutor's fallacy'). Nor does a "
        "large LR mean that only one person in the world could have contributed.",
        "Mixtures with low amounts of DNA are subject to drop-out, drop-in and stutter, which the models take into account; "
        "results from such samples should be considered together with the quality indicators in section 6.",
        "The software is open source and its calculations can be reproduced from the input files listed below. It must be "
        "validated by the laboratory for the kits, instruments and sample types used before reporting.",
    ]
    for it in items:
        S.append(Paragraph("&bull; " + it, body))
    if res.get("warnings"):
        S.append(Paragraph("<b>Warnings raised during the calculation:</b>", body))
        for w in res["warnings"]:
            S.append(Paragraph("&bull; " + w, small))

    # ---------------------------------------------------------------- 9 glossary etc.
    S.append(Paragraph("8. Glossary", h2))
    S.append(tbl([[Paragraph(f"<b>{a}</b>", small), Paragraph(b, small)] for a, b in GLOSSARY], [45 * mm, W - 45 * mm], head=False))
    S.append(Paragraph("9. Scientific basis", h2))
    for r in REFERENCES:
        S.append(Paragraph(r, small))
    if res.get("files"):
        S.append(Paragraph("10. Data integrity", h2))
        S.append(Paragraph("SHA-256 fingerprints of the input files (any change to a file changes its fingerprint):", small))
        frows = [["Input", "SHA-256"]] + [[k + ": " + v["path"].replace("\\", "/").split("/")[-1], v["sha256"]] for k, v in res["files"].items()]
        S.append(tbl(frows, [62 * mm, W - 62 * mm], fs=6.5))
    sig = [["Reporting officer", "Technical review"],
           [Paragraph(f"<br/><br/>____________________________<br/>{lab.get('examiner', '')}<br/>{lab.get('designation', '')}<br/>Date:", small),
            Paragraph("<br/><br/>____________________________<br/>Name:<br/>Designation:<br/>Date:", small)]]
    S.append(Spacer(1, 10))
    S.append(KeepTogether([Paragraph("11. Signatures", h2), tbl(sig, [W / 2, W / 2])]))
    doc.build(S, onFirstPage=footer, onLaterPages=footer)
