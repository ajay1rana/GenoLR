# Changelog

## GenoLR 1.0.0 update (2026-12-02) - relatedness, replicates, forward stutter
* **Relatedness under Hd:** the first unknown contributor can be a relative of a typed person (POI or other):
  full/half sibling, parent/child, grandparent/grandchild, uncle-aunt/nephew-niece, first cousin, or custom IBD
  probabilities (k0, k1, k2). Alleles not identical by descent are drawn with the Balding-Nichols sampling formula
  (theta). Both models; non-contributor tests use the same proposition. Checked against the Ayres (2000) sibling and
  parent/child formulae for theta 0-0.03.
* **Replicate amplifications:** further PCRs of the same extract (`"replicates"`; GUI *Choose replicates...*) are
  analysed jointly: one set of genotypes and model parameters, drop-out, drop-in and peak heights per replicate.
* **Forward stutter** in the continuous model (`"forward_stutter"`; GUI *Models*): proportion xf (0-0.15) of the
  parent signal one repeat longer, estimated with the other parameters; reported with backward stutter (b/f).
* Report: number of amplifications, stutter type, relationship in the Hd proposition.

### Speed and mixture size
* **Continuous model, per-allele pattern tables:** the gamma terms are computed once per distinct copy pattern of an allele
  (with stutter: of the allele and its stutter parents) and looked up for the genotype combinations, which are evaluated in
  parallel blocks (threads). Drop-in is folded into the tables.
* **Analytic gradient** from the same pass (posterior-weighted derivative of the pattern table) for L-BFGS-B; Nelder-Mead
  only when a mixture proportion approaches 0.
* **Enumeration:** Balding-Nichols prior tabulated per allele and copy number; copy patterns built directly; allele counts of
  large enumerations kept lazily; loci built in parallel. The per-marker limit follows the computer's memory (~60 million
  combinations with 8 GB; `GENOLR_MAX_COMBINATIONS` overrides).
* **Semi-continuous pooling:** allele-count vectors generated with NumPy; up to about eight contributors.
* Casework CW16 (four persons): continuous LR 12.6 min -> 40 s on a 2-core VM, all 17 casework LRs unchanged
  (largest difference 1.5e-10 log10). Simulated mixtures: semi-continuous 8 persons ~1 min; continuous 5 persons
  (1 typed) ~1 min, 6 persons (2 typed) ~2 min; deconvolution of 4 unknowns ~2 s.

## GenoLR 1.0.0 update (2026-12-01) - from validation runs on real PowerPlex Fusion 6C casework files
* **Lane-standard channel:** a large primer / dye peak before the first fragment (> 15,000 RFU in WEN runs) no
  longer hides the WEN ILS 500 channel; before, the standard could be read as FGA / DYS alleles in the TOM channel.
* **Ladder sizing check:** when the instrument's size map is inconsistent (an artefact taken as the 60 bp fragment,
  which compresses all sizes below ~130 bp), GenoLR re-sizes the run from the lane-standard peaks itself and says so.
* **Sample sizing shift:** a sample sized ~1 bp apart from its ladder (other run or capillary) is detected from the
  clear peaks of all dyes; the bins are moved by a per-dye curve and a warning is shown (instead of '.x' calls).
* **Four-person mixtures:**
  * semi-continuous model: the unknown contributors (one shared Pr(D)) are pooled exactly - the sampling formula is
    exchangeable, so only the allele totals of the unknowns matter (CW16 Hd: 12,870 count vectors instead of 4.1 M
    genotype combinations per marker; ~1 s instead of minutes). Identical results to full enumeration.
  * continuous model: up to 6 million genotype combinations per marker (4 unknowns over 9 alleles), stored compactly
    and evaluated per allele column from the 3^K pattern table (about 7x faster, ~1.5 GB for a four-person Hd).
  * Verified: all earlier validation LRs (CW01-CW11) reproduced to machine precision.
* **Complex mixture vs overload:** 7-8 alleles without saturated peaks are reported as a complex mixture (at least 4
  contributors), not as an overloaded profile.
* Ladder range warnings are shown only for markers that disagree with the kit library.
* **Theta conditioning setting** (`"theta_conditioning"`: `all` default / `poi` / `none`; GUI: "Theta conditioned on").
  `poi` follows LRmix (forensim): the Balding-Nichols sampling is conditioned on the contributors and the person of
  interest only, so a typed victim who is not a contributor under Hd is left out. Name the POI (`"poi"`) when more
  than one reference is only in Hp. Casework comparison CW01-CW16: with `poi`, all 17 semi-continuous LRs agree with
  LRmix within 0.035 log10 (with `all` they differ by up to 1.4 log10 where the victim is not in Hd).

## GenoLR 1.0.0 update (2026-11-30) - from a validation run on real VeriFiler Plus casework files
* **Ladder check:** a marker whose ladder bins are more than 1 bp off the run's common shift (e.g. a ladder
  allele assigned one repeat off) is replaced by the library bins, with a warning naming the marker.
* **Overload warning:** evidence with peaks at the detector limit (≥ 29,000 RFU) in several dyes, ≥ 8 alleles at a
  marker or many microvariant calls is flagged as overloaded; references get a milder note.
* **Run-date warning** when the allelic ladder comes from a different run date than the samples.
* **Reference rule with two limits:** second peak kept if ≥ 40 % of the highest, or ≥ 30 % when it is not in the
  back-stutter position (both editable).
* Size-standard channel found reliably in overloaded samples; kit detection no longer uses the J6 dye-set name.

## GenoLR 1.0.0 (2026-11-28) - first release under the name GenoLR
* **Electropherogram review (GeneMapper-style):** wheel and drag zoom, zoom to marker, one panel alone
  (double-click), Ctrl+wheel height scale, size-standard panel always at the bottom; click / Ctrl-click /
  Shift-drag / table selection of peaks, **Delete** removes their labels (kept in the trace as "removed
  (analyst)"), Ctrl+Z undo, *Restore all labels*, right-click menu. Edits update the case profile and CSV files at
  once and survive a change of Min RFU. Labels removed by the automatic filters are hidden unless *Show filtered
  peaks* is ticked; size-standard fragment sizes are shown when zoomed in. *Delete all labels below ___ RFU*
  removes every label under a chosen height at once (whole profile or view only; one-step undo).
* **Task-bar icon (Windows):** GenoLR registers its own application ID before the window opens and uses the
  multi-size GenoLR icon, so the task bar shows the GenoLR icon instead of the Python icon; the desktop and
  Start-menu shortcuts carry the same ID, so a pinned GenoLR and the running window share one task-bar button.
  (Linux: window class "GenoLR" matches the menu entry.) Re-create the shortcut once after updating.
* **Built-in bins:** PowerPlex Fusion 6C (from an allelic ladder run on a 3500, POP-4, WEN ILS 500) and VeriFiler
  Plus starter bins are added to the bins library for kits that have none; existing bins are never replaced.
  The library window shows for every kit whether bins are installed, built in, built from each run's ladder or
  still needed, and has *Restore built-in*. Loading a ladder saves its bins for the kit automatically.
* **Kit and ladder recognition:** the kit is read from the assay / dye-set / size-standard names in the run
  (Promega J6 runs with placeholder dye names were taken for VeriFiler Plus); a ladder is recognised from the
  sample type "Allelic Ladder" as well as its name, and is no longer added to the evidence by *Import CE files*.
* **Lane standard:** the size-standard channel is chosen by comparing all channels with the instrument size map
  (in overloaded samples the standard was missed and the purple channel, with FGA, taken for it).
* **Case explorer:** action buttons now sit above the list and are always visible; *⇄ Evidence ↔ Reference*,
  *Clear all*, multi-select, right-click menu, Delete and F2 keys; counts in the group headings; renaming keeps
  the evidence choice and Hp/Hd ticks.
* **Desktop shortcut:** the installers now create a *GenoLR* shortcut with the GenoLR icon on the Desktop and in
  the Start menu (Windows `.lnk`, opens without a console window), the applications menu (Linux `.desktop`) or
  ~/Applications (macOS `GenoLR.app`). New `install_mac.command` for a double-click install on macOS. After a
  plain `pip install`, the window offers the shortcut once at first start; *Help > Create desktop shortcut* and
  `genolr shortcut [--remove] [--no-desktop] [--no-menu]` create or remove it at any time. The window and task
  bar now show the GenoLR icon.
* **Renamed: ARLRmix is now GenoLR** (package `genolr`, command `genolr`, settings folder `~/.genolr`). The bins
  library of the former name is copied over automatically.
* **Quick import:** choose *Import as* (Evidence / Victim / Accused / Other reference / Auto) in the sidebar, then
  one click imports the .hid/.fsa file(s), converts them to CSV and sets them up for the analysis:
  * the evidence is selected, the victim is placed in Hp and Hd and the accused in Hp;
  * the number of unknowns is updated after every import.

  The allelic ladder (or bins) of the first import is remembered for later imports of the same run.
  Results appear in a small notice instead of a blocking window.
* **Min RFU and 'Use profile in case':**
  * pressing Enter in Min RFU, or leaving the field, re-calls the shown run at the new threshold; labels edited
    by hand are kept;
  * *Use profile in case* also re-calls the run when Min RFU has changed since the alleles were called;
  * you then choose the role (Evidence / Victim / Accused / Other reference), and the profile is set up at
    once: evidence selected, Hp / Hd, unknowns and CSV files updated, earlier LR result cleared.
* *Call alleles* uses the same stutter / -A / pull-up filters as the quick import.
* Fix: *Calibrate bins* no longer reports 'no verified dye order' for VeriFiler Plus, Investigator 24plex QS,
  PowerPlex Fusion 6C and GlobalFiler. The dye order comes from the built-in ladder definitions, quality-sensor
  peaks are excluded, and a new option calibrates directly from the allelic ladder.
* The sizing line of the EPG no longer shows '0/0 standard peaks' for runs sized with the instrument size map.
* **Quick import box:**
  * new *Load allelic ladder (once per run)* button: it builds the kit's allele bins and can save them in the
    Bins & panels library;
  * imported files are always placed by the role chosen (Evidence / Victim / Accused), also when no bins are
    available yet.
* **Bins & panels library:**
  * *Build from allelic ladder run*;
  * bins built by GenoLR are stored as CSV with the marker ranges, and can be read back.
* Fixes found with real 3500 VeriFiler Plus casework runs:
  * Amelogenin and Yindel get fixed bins at the ladder positions. A peak 0.1 bp past the last ladder allele
    (AMEL Y) was falling outside the marker range before this fix.
  * Back-stutter n-2 filter. Stutter and pull-up limits are doubled under off-scale (saturated) peaks,
    which are also split or broadened. D22S1045 gets a 10 % forward-stutter limit.
  * When automatic lane-standard matching disagrees with the instrument's size map by more than 1 bp, or
    the chosen standard is the one the instrument used, the size map is used. Runs are no longer left
    'NOT SIZED'.
  * Result: with the run's ladder and Min RFU 250, the calls for a victim and an accused reference run of
    a laboratory case were identical to the GeneMapper ID-X calls.
* **Reference genotype chooser:**
  * when a victim / accused / other reference profile has more than two alleles at a locus, or a second peak
    below the heterozygote balance (default 30 % of the highest), a window lists those loci with every allele
    and its peak height (RFU);
  * the highest 1-2 peaks are pre-ticked; buttons: *Suggest*, *Highest 2 everywhere*, *Highest 1 everywhere*,
    *Apply*;
  * the window opens after a quick import and before *Calculate LR* / *Match statistics*, instead of the error
    'a reference must have 1 or 2';
  * the choice is kept when alleles are re-called and is written to the reference CSV;
  * the Quick import option *References: keep highest 1-2 peaks automatically* applies the suggestion without
    asking; it is also available under *Tools*.
  * On the casework runs the suggestion gave the GeneMapper ID-X genotypes at every Min RFU from 50 to 250.
* **Case explorer buttons (selected profile):** Evidence, Victim (Hp and Hd), Accused (Hp), Other ref., Rename and
  **Remove**. Remove takes the evidence, victim, accused or any reference out of the case (after confirmation)
  and updates the propositions. References are labelled *Victim* / *Accused* in the tree.
* **Evidence RFU preset** (Quick import box; any value, default 50 RFU): evidence runs are called at this
  height. It becomes the analytical threshold of the LR, and changing it re-calls the evidence at once.
* **One click LR + report** (Analysis setup and toolbar):
  * checks the case and resolves reference genotypes;
  * uses the semi-continuous model, plus the continuous model when peak heights exist;
  * sets the number of unknowns from the evidence and calculates the LR;
  * writes the PDF report next to the case files, opens it, and shows a notice with the LR and its verbal
    equivalent.
* **Readiness checklist** under the propositions: shows the evidence, person of interest, conditioning
  profiles, frequencies and AT, and what is still missing. Too many peaks at a marker (noise) is reported
  instead of raising the number of contributors.
* **Faster continuous model**, with the same results (3-person GlobalFiler test set: 16.7 s -> 7.6 s):
  * the gamma terms are computed once per allele-copy pattern instead of once per genotype combination;
  * the optimiser stops further starts once three polished starts agree.
* **Fix (important):** the first version of the per-pattern likelihood, briefly distributed on 22 Nov 2026,
  did not count drop-in for observed alleles of a contributor whose Mx was exactly 0. Optimisations could
  then end on wrong maxima, e.g. test set 09: log10 LR -51.3 instead of 12.8. The likelihood now equals the
  per-combination likelihood, including the Mx = 0 boundaries; this is covered by a regression test. All 20
  test sets reproduce the answer-key LRs within 0.005.
* **Semi-continuous: Pr(D) per contributor (new reported semi-continuous LR):**
  * drop-out is estimated by maximum likelihood separately for each typed contributor, with one shared value
    for the unknowns, under each hypothesis (drop-out is set per contributor in the LRmix approach);
  * a major contributor keeps a low Pr(D) while a minor or degraded one gets a high Pr(D);
  * on the 20 test sets: correct direction in 20/20; median distance to the continuous LR 1.4 log10 units
    (common MLE Pr(D) 2.8, fixed Pr(D) 0.1 5.3);
  * the fixed and common-MLE results are still shown.
* The analytical threshold now also removes evidence peaks below it in the semi-continuous model (before,
  only the continuous model applied it).
* Split tops of off-scale peaks are merged into one peak.
* Faster loading of .fsa files (the lane-standard check stops at the first clean match).
* **One-click CE run -> CSV -> case** (toolbar, File menu, EPG tab; CLI `genolr convert`). This is a Python
  port of the STR Profile Converter workflow:
  * kit detection from the dye names;
  * allele bins built from the allelic ladder of the same run, using the built-in ladder definitions for
    GlobalFiler, VeriFiler Plus, PowerPlex Fusion 6C and Investigator 24plex QS;
  * virtual bins for microvariants;
  * back / forward stutter, -A, pull-up and off-ladder filters; quality-sensor peaks ignored;
  * CSV files in the laboratory layout (`<Label>_Autosomal.csv`, `Continuous_<Label>_Evidence.csv`);
  * profiles loaded into the case with Hp / Hd and the number of unknowns pre-set.
* **3500 HID files are now read:** the dye channels and the size map (SMap2) are recovered from the plain
  copies of the ABIF directory. Before this release these files were reported as protected.
* The lane-standard channel is chosen with the instrument size map when present. A channel labelled as a
  lane-standard dye is kept when it matches a size standard. This prevents allelic ladders being mistaken
  for the size standard.
* Calibrated bins follow the observed ladder positions; they are no longer a linear fit only.
* New size standards: WEN ILS 500, QIAGEN BTO 550.
* The browser STR Profile Converter is bundled (*Tools* menu).
* **Bins & panels library:**
  * GeneMapper ID-X Bins / Panels files are installed once per kit, one at a time or a whole folder at once.
  * Multi-panel files are split per kit, and the kit is recognised from the panel name.
  * The installed bins are used automatically for the detected kit, with ladder offsets when a ladder is
    present.
  * GUI: *Tools > Bins & panels library*. CLI: `genolr bins`.
* Fix: bin dye colours are mapped to the run's sample channels in order, skipping the lane standard.
  Purple (SID) markers in 3500 6-dye files were looked up in the LIZ channel before this fix.
* Package data (frequency tables, kit definitions, tools) are now included in pip installs.

## ARLRmix 1.0.0 patch (2026-11-21)
* Fix: the continuous model rejected evidence with a marker that has no peaks above the analytical
  threshold. Such a locus (complete drop-out) is now evaluated as evidence. A regression test was added.

## ARLRmix 1.0.0 (2026-11-20)
Versions 2.0/2.1 were development builds and have been renumbered as 1.0.0.
* Wording: models are called "semi-continuous" and "continuous" throughout.
* CE files: the lane-standard channel is detected from the signal (corrects the swapped dye labels in
  RapidHIT files); colour correction with the stored matrix; sizing from the stored table, automatic DP
  alignment, or custom sizes; unsized runs can be displayed and labelled; peak table with area;
  click-to-edit labels; peak-table and profile CSV export.
* Kit library (autosomal / Y / X kits, any number of markers) and bin calibration from a ladder or
  known-genotype run.
* Y-STR haplotype statistics and X-STR random-match probability.
* Frequency-table library with drop-down, import (wide / long / counts) and building from a database.
* Exports: match statistics (Excel/CSV) and deconvolution (Excel, profile CSV, add to case).
* Number-of-contributors assessment (maximum allele count + BIC).
* Court-oriented report with explanations, glossary, references, signatures and report ID.

## ARLRmix 2.1.0 (2026-11-20, development build)
* Fixed: `OverflowError: math range error` in the continuous model when the optimiser explored extreme
  values (seen with two unknowns and stutter). The parameter transform is now bounded and uses a numerically stable sigmoid.
* New desktop application: colour tool-bar, case explorer, 11 tabs; sized to fit the screen.
* Bayesian MCMC module (`genolr.bayes`): priors, adaptive Metropolis, R-hat/ESS, importance-sampling
  marginal likelihoods, Bayesian LR and LR(theta) distribution. Checked against numerical integration.
* Match statistics for several references (`genolr.match`, GUI tab, `genolr match`).
* CE files (`genolr.ce`, `genolr ce`): ABIF reader, sizing, allele calling from bins, ladder adjustment, EPG viewer.
  Detects protected 3500 v4 HID files and reads their metadata.
* Allele table tools: AT filter, n-1 stutter filter, locus editing, evidence-vs-reference comparison grid.
* Database: register with category/case/date, LR or allele-match search.
* Report: Bayesian and match-statistics sections.

## ARLRmix 2.0.0 (2026-11-20, development build)
Complete rewrite of the calculation engine; see docs/REVIEW_OF_v16.md.

* New `genolr` Python package with a GUI, a command-line interface and JSON case files that both share.
* Qualitative semi-continuous model with exact enumeration of unknown genotypes, the theta sampling formula, MLE drop-out, a sensitivity curve and drop-out estimation by simulation.
* Continuous continuous gamma peak-height model with multi-start MLE, drop-in, optional backward stutter and degradation (kit sizes).
* Real deconvolution, model validation (PP-plot, KS, Bonferroni envelope), fitted peak heights, MCMC with R-hat, non-contributor test, LR upper bound and database search.
* PDF report with the ENFSI verbal scale, per-locus LRs, diagnostics, warnings and input-file SHA-256 hashes.
* Test-suite against closed-form results and an independent brute-force implementation.
* Removed: the simulated `.fsa/.hid` "parser" and all hard-coded MCMC, deconvolution, validation, Tippett and HPD outputs.

## ARLRmix 1.6.1 (legacy)
Heuristic formulas; not a likelihood model. Do not use for reporting.
