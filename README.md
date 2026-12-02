# GenoLR 1.0.0: open-source probabilistic genotyping for forensic STR profiles

*(formerly ARLRmix)*

GenoLR evaluates DNA profiles (single source, partial or mixed, with drop-out and
drop-in) with likelihood ratios. It is written in Python and has a desktop
application, a command line and court-oriented PDF reports.

**Straight from the instrument files.** GenoLR reads raw capillary-electrophoresis files
(**.hid** from the 3500 series, **.fsa**) directly: it sizes the run, builds the allele bins from the
run's allelic ladder, calls alleles, and shows the electropherogram so that artefact peaks can be
deleted one by one or all below an RFU value before analysis. The profiles can be evaluated in
GenoLR or exported as **CSV** files for other programs (LRmix, EuroForMix).

**Casework comparison (16 closed cases, VeriFiler Plus and PowerPlex Fusion 6C):** on 11 evaluable
mixtures of two to four contributors (17 pairs of propositions), GenoLR's semi-continuous LRs agreed with
LRmix (forensim 4.0) within 0.035 log10 units (theta conditioned as in LRmix) and its continuous LRs with
EuroForMix 4.2.6 within 0.15 log10 units.

> **Status:** research software. Validate it in your laboratory before casework
> (see `docs/VALIDATION_GUIDE.md`).

## Install

```bash
pip install -e .          # Python >= 3.9; needs numpy, scipy, matplotlib, reportlab, openpyxl
```
* **Windows:** double-click `install_and_run.bat`.
* **macOS:** double-click `install_mac.command` (or run `./install_and_run.sh`).
* **Linux:** run `./install_and_run.sh`.

The installers create a **GenoLR desktop shortcut** (with the GenoLR icon) and add GenoLR to the Start menu
(Windows), the applications menu (Linux) or ~/Applications (macOS). After that, start GenoLR from the shortcut;
no console window is needed. After a plain `pip install`, GenoLR offers the shortcut the first time its window
opens. The shortcut can also be made at any time with *Help > Create desktop shortcut*, or from a terminal:

```bash
genolr shortcut              # Desktop + menu
genolr shortcut --no-menu    # Desktop only
genolr shortcut --remove     # delete the shortcuts
```
The shortcut points to the Python in GenoLR's `.venv` folder. If you move the GenoLR folder, run the installer
again to renew it.
In the application, *File > Load demo case* loads a ready-to-run example.

## What it does

| Area | Features |
|---|---|
| **Models** | **Semi-continuous** (alleles, drop-out / drop-in) and **continuous** (peak heights, gamma model; optional backward and forward stutter and degradation). Both use exact enumeration of the unknown contributors' genotypes and the theta (Fst) correction. Fast: per-allele copy-pattern tables, analytic gradients and multi-threading (four-person continuous LR in ~40 s; semi-continuous up to ~8 contributors, continuous up to 4 unknowns, i.e. 5-6 contributors with typed persons). |
| **Propositions** | Any number of known contributors plus unknowns under Hp and Hd; single source or mixture. **Relatedness:** under Hd the first unknown can be a relative of the POI or another typed person (full or half sibling, parent/child, grandparent, uncle/aunt, first cousin, or custom IBD probabilities k0, k1, k2), with the theta correction |
| **Replicates** | Two or more amplifications of the same extract analysed jointly (same genotypes, separate drop-out, drop-in and peak heights in each PCR), in both models |
| **Number of contributors** | Maximum allele count, plus model-based comparison (log-likelihood, AIC, BIC) for N = 1..4 |
| **Bayesian** | MCMC with priors, R-hat, ESS and trace plots; marginal likelihoods, giving the Bayesian LR; posterior LR distribution |
| **Match statistics** | Every reference sample tested as a contributor: LR (both models), alleles seen, loci with missing alleles, RMP, CPI/CPE. **Export to Excel/CSV.** |
| **Deconvolution** | Genotype probabilities of each unknown contributor; the deconvoluted profile (genotypes at or above a probability threshold) can be **exported** (Excel, or profile CSV) and added to the case or database |
| **Reliability checks** | Model-fit PP-plot with Bonferroni band, fitted vs observed heights, sensitivity to Pr(D) and theta, non-contributor (Tippett) test, LR upper bound |
| **Kits** | Library of STR kits (GlobalFiler / GlobalFiler Express, VeriFiler Plus, Identifiler Plus, NGM SElect, Yfiler Plus, PowerPlex Fusion / Fusion 6C / 21 / Y23, VersaPlex 27PY, Investigator 24plex, Investigator Argus X-12). Any number of markers. Autosomal, Y-STR and X-STR markers are recognised automatically. User kits go in `~/.genolr/kits.json`. |
| **CE files (.fsa/.hid)** | Electropherogram viewer for any number of dyes. Lane-standard channel found from the signal; colour correction with the stored matrix; sizing (stored table, automatic detection, or custom sizes); peak table; allele calling with the laboratory's bins/panels, or with bins calibrated from a ladder / known-genotype run; click-to-edit labels; export of peak table and profile CSV |
| **Y-STR / X-STR** | Y haplotype counting with confidence bound and theta (paternal lineage); X-STR random-match probability for male / female donors |
| **Allele frequencies** | Drop-down library; import of wide or long (Marker, Allele, Frequency/Count) tables with metadata; building a table from the laboratory database by allele counting |
| **Database** | Register with category / case / date; LR or allele-match search; deconvoluted profiles can be searched |
| **Report** | Court-oriented PDF: plain-language summary, propositions in words, data and settings, method, results, reliability checks, interpretation and limitations (incl. prosecutor's fallacy), glossary, scientific references, SHA-256 of inputs, signature block, page footer with report ID |

## CE files: what is possible

### Quick import: .hid / .fsa -> CSV -> ready for analysis
The **Quick import** box is at the top of the sidebar.
0. **Load allelic ladder** (once per run): bins for the kit are built from the run's ladder and can be saved to the
   Bins & panels library, so later runs can be imported even without a ladder.
1. Set **Evidence: ignore peaks below … RFU** (any value; default 50). It is also used as the analytical threshold of the LR.
   **Import as:** choose *Evidence*, *Victim*, *Accused*, *Other ref.* or *Auto* (roles from file names).
2. Press **Import -> CSV -> ready** and select the file(s). The first time, also select the **allelic ladder**
   of the run. It is recognised by its name and remembered for the rest of the session. If the kit's
   GeneMapper bins are installed in the *Bins & panels library*, the ladder is optional.

GenoLR detects the kit from the dye names and sizes the run. It builds the allele bins from the ladder, the
session bins or the library, calls the alleles and filters stutter, -A, pull-up and off-ladder peaks.
It then writes the CSV files to `GenoLR_CSV_<date_time>` next to the run files:
* `Mixture_Autosomal.csv`
* `Continuous_Mixture_Evidence.csv`
* `Victim_Autosomal.csv`
* `Accused_Autosomal.csv`
* a peak table for each sample and a conversion report

Each profile is set up for its role:
* the evidence is selected;
* the victim is placed in Hp and Hd, and the accused in Hp;
* the number of unknowns is set from the evidence.

For references (victim / accused / other), loci with more than two alleles, or a very unbalanced second
peak, are listed with their peak heights (RFU) in a chooser. The highest one or two peaks are pre-ticked;
tick the genotype and press *Apply*. The automatic rule keeps the second peak when it is at least 40 % of the
highest, or at least 30 % when it is not one repeat below the highest (back-stutter position); both limits
can be changed in Settings. Tick *References: keep highest 1-2 peaks automatically* in the Quick
import box to skip the window. A notice shows what was imported and what to do next, and warns about
problems found in real casework files: an **overloaded evidence profile** (peaks at the detector limit in several
dyes, too many alleles or microvariant calls), a **ladder bin set one repeat off** (library bins are then used for
that marker) and a **ladder from a different run date** than the samples, an **instrument size map with a mis-assigned standard
fragment** (the run is then re-sized by GenoLR), and a **sample sized apart from its ladder** (bins moved per dye).
The theta correction is conditioned on every typed person by default; choose "POI only (LRmix convention)" under
Parameters to reproduce LRmix / forensim exactly when a typed victim is not a contributor under Hd.
Mixtures of up to four unknown contributors can be evaluated (up to 6 million genotype combinations per marker;
a four-person Hd needs ~1.5 GB of memory and some minutes). Import the evidence, the victim and the accused one
after the other, then press **⚡ LR + REPORT** (one click: checks the case, calculates the LR with both models and writes the PDF report next to the case files) or *Calculate LR*. The same conversion is available on the command line
(`genolr convert`). The browser *STR Profile Converter* is under *Tools*.

### Reviewing and editing the electropherogram (EPG / CE files tab)
Works like the GeneMapper ID-X plot window:
* **Zoom:** mouse wheel (around the pointer), drag across a size range, *Zoom to marker* (shows that marker's dye
  alone), *Zoom in / out*, ◀ ▶ or the arrow keys to move, **Esc** = full view. Ctrl + wheel changes the peak-height
  scale of one panel; the height axis follows the peaks in view.
* **One panel:** double-click a dye panel (or choose it under *Panel*) to show it alone; double-click again for all.
  The size-standard panel is always the bottom one.
* **Delete labels:** click a peak to select it (Ctrl/Shift-click adds more, Shift-drag selects every labelled peak
  in a range, or select rows in the peak table), then press **Delete** (or right-click > *Delete label*). The peak
  stays in the trace with a grey ✕ label and is left out of the profile. **Ctrl+Z** undoes, *Restore all labels*
  calls the run again from scratch. Double-click a peak to edit its label.
* **Delete all labels below an RFU value at once:** enter the value under the peak table (*Delete all labels below
  ___ RFU*) and press *Delete* - for the whole profile, or tick *in view only* for the panels and size range on
  screen. Size-standard peaks are never touched; one Ctrl+Z restores all of them.
* Every change updates the profile in the case and its CSV files at once: the next LR uses the edited profile.
  Deleted labels are kept when the Min RFU is changed. Peaks removed by the automatic stutter/pull-up filters are
  hidden; tick *Show filtered peaks* to see them.

### Case explorer (left panel)
The buttons above the list act on the selected profile(s); Ctrl- or Shift-click selects several.
* **⇄ Evidence ↔ Reference** moves profiles between the two groups (a reference moved to the evidence and back
  keeps its victim/accused role).
* **Victim / Accused / Other ref.** set the reference role (victim: in Hp and Hd; accused: in Hp only).
* **Rename** (F2), **✕ Remove** (Delete key) and **Clear all** remove profiles from the case only; CSV and CE
  files on disk are kept.
* Right-click a profile for the same actions and to open its alleles or electropherogram.

### Bins & panels library (all kits)
*Tools > Bins & panels library*, or the *Bins library* button in the EPG tab. Install the GeneMapper ID-X Bins
and Panels files once per kit:
* **Import folder (all kits)**: choose a folder holding the Bins and Panels exports. GenoLR finds every Bins
  file, pairs it with its Panels file, recognises the kit from the panel name and installs it. A file with
  several panels is split per kit.
* **Add bins + panels for selected kit**: install the files of one kit.
* **Build from allelic ladder run / Load allelic ladder**: GenoLR builds the bins from the ladder and saves them for
  the kit (at once if the kit has no bins yet; your own installed bins are replaced only if you agree).

Status of each kit in the library window:

| Status | Meaning |
|---|---|
| ✓ installed | Your bins (GeneMapper files or a ladder you loaded) |
| ✓ built-in | Starter bins shipped with GenoLR, built from a ladder run: **PowerPlex Fusion 6C** (3500, POP-4, WEN ILS 500) and **VeriFiler Plus** (3500, POP-4, GS600 LIZ v2). Added automatically only for kits without bins; *Restore built-in* brings them back |
| from each run's ladder | GlobalFiler and Investigator 24plex QS: bins are built automatically from the ladder imported with the run |
| add files / ladder | Other kits: install the manufacturer's GeneMapper Bins/Panels files |

GenoLR recognises the kit from the assay, dye-set and size-standard names stored in the run (for example
`PromegaJ6_Fusion6C_2022`), so Promega runs whose dye channels carry placeholder names are not mistaken for
an Applied Biosystems kit, and it recognises a ladder from the sample type recorded by the instrument
("Allelic Ladder") or from its name. A ladder is never added to the case as a profile.

From then on the bins of the detected kit are used automatically, by the one-click conversion and by
*Call alleles*. When the allelic ladder of the run is included, the bins are corrected for run-specific
offsets. Without a ladder they are used as they are; review calls near bin edges. The library is stored
in `~/.genolr/binlib` (or under `$GENOLR_HOME`). The files belong to the kit manufacturers and are not
distributed with GenoLR. Use the files supplied with GeneMapper ID-X or downloaded from Thermo Fisher,
Promega or QIAGEN, or export them in GeneMapper ID-X with *Panel Manager > Export Panels / Export Bin Set*.
Command line: `genolr bins import FOLDER`, `genolr bins add Bins.txt --panels Panels.txt`, `genolr bins list`.

### Instruments and files
* **.hid files from the 3500 / 3500xL (Data Collection v4 HID):** the dye channels and the instrument's size
  map are recovered from the plain copies of the ABIF directory stored inside the file. They are sized with
  the size map, which agreed with independent lane-standard sizing within 0.1 bp on the test files. A file
  with no readable copy is reported as protected; export its genotypes from GeneMapper ID-X instead.
* **.fsa files** from 310/3100/3130/3500/3730, SeqStudio and RapidHIT ID can be read, displayed and labelled.
  Built-in size standards: GS600 LIZ v2, GS500 LIZ/ROX, GS350, GS400HD, ILS600, ILS500 / WEN ILS 500 and
  QIAGEN BTO 550. Any other standard can be entered as a list of fragment sizes (*Size standard > Custom*).
* **RapidHIT ID files:** the dye labels of the lane-standard and SID channels are swapped in the file.
  GenoLR detects this from the signal and shows the channels correctly. The RapidHIT lane standard is not in
  the built-in list. Enter its fragment sizes once (Custom), or label the peaks manually in scan units.
* **Allele calling** needs bins, from one of: the allelic ladder of the same run (built-in kits), the kit's
  GeneMapper ID-X Bins/Panels export or a bins CSV (`Marker, Dye, Allele, Size, Left, Right`), or a sample
  of known genotype. Automatic calls must be reviewed before reporting.

## Command line

```bash
genolr run case.json --pdf report.pdf --json results.json
genolr match --evidence E.csv --refs refs.csv --freq freqs.csv --condition Victim --contributors 2
genolr ce run.fsa --bins bins.csv --out profile.csv
genolr convert run_folder/*.hid --out csv_folder     # whole run incl. allelic ladder -> CSV files
genolr template > case.json
```

Relatedness, replicates and forward stutter in a case file:

```json
"hd": {"contributors": ["Victim"], "unknowns": 1, "relative_of": "Accused", "relationship": "full_sibling"},
"replicates": [{"file": "Mixture_PCR2.csv"}],
"continuous": {"stutter": true, "forward_stutter": true}
```

`relationship`: `full_sibling`, `parent_child`, `half_sibling`, `grandparent_grandchild`, `uncle_aunt_nephew_niece`,
`first_cousin`, or give `"ibd": [k0, k1, k2]`. In the GUI: *Propositions > Under Hd, U1 is ... of ...*;
*Analysis setup > Choose replicates...*; *Models > Forward stutter*.

## Allele frequencies

GenoLR ships only an example table for demonstrations. Import published population data (for example
NIST 1036, STRidER exports, or Indian / Asian / African population studies) through
*Analysis setup > Import table*. They are stored, with population, source and N, in
`~/.genolr/frequencies` and appear in the drop-down. Check the licence of each data source before
redistributing it.

## Verification

`pytest tests/` (111 tests) checks the engine against closed-form LRs and against an independent
brute-force implementation, including the sibling and parent/child match probabilities with theta (Ayres 2000),
replicate likelihoods by explicit enumeration and the forward-stutter expectation. It also checks the Bayesian marginal likelihood against numerical
integration, sizing against a stored GeneScan table, and bin calibration and allele calling on synthetic
runs, plus the exports, the frequency library and the Y/X statistics.

## Citing GenoLR

Please cite the software (see `CITATION.cff`; the Zenodo DOI is shown on the GitHub page) and the
article describing it (Rana AK, International Journal of Legal Medicine, submitted).

## Licence

MIT (see `LICENSE`).
