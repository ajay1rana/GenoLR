# Validation guide

Before casework use, validate GenoLR for the kits, instruments and sample types of your laboratory
(see the ISFG recommendations on software validation, Coble et al. 2016).

## 1. Software verification (provided)
Run `pytest tests/`. The tests compare the engine with closed-form likelihood ratios (single source,
NRC II 4.10 with theta, classic two-person mixtures, drop-out/drop-in) and with an independent
brute-force implementation (semi-continuous and continuous likelihoods). The Bayesian marginal
likelihood is checked against numerical integration.

## 2. Comparison with other probabilistic genotyping software
Load the same files into GenoLR and the other software, and make every setting identical:

| Quantity | GenoLR |
|---|---|
| Allele frequencies; rare-allele frequency; normalisation | frequency table, `min_freq`, `normalize` |
| Theta (Fst) | `theta` |
| Analytical / detection threshold | `analytical_threshold` |
| Drop-in probability and drop-in peak-height rate | `dropin`, `lambda` |
| Drop-out probability (semi-continuous) | `dropout` |
| Stutter, degradation | `stutter`, `degradation` (+ kit size file) |
| Number of contributors | Hp / Hd contributors + unknowns |

Compare the LRs locus by locus. Semi-continuous results without drop-in should agree to numerical
precision. Continuous results are maximum-likelihood estimates: expect differences below about 0.05
log10 units, and check the number of optimiser starts that reached the best value.

## 3. Laboratory validation
* Ground-truth mixtures (1-4 contributors, various proportions and DNA amounts): LR for true
  contributors and for non-contributors (Tippett plots).
* Sensitivity to drop-out, theta and the number of contributors.
* For CE import: compare GenoLR sizing and calls with your CE analysis software on the same runs,
  for every kit and instrument used.
