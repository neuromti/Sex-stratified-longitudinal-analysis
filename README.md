# Sex differences in motor and non-motor progression in Parkinson's disease

Analysis code for:

> **Propensity-matched 12-year sex differences in motor and non-motor progression
> across dopaminergic states in Parkinson's disease**

Female and male participants with Parkinson's disease from the Parkinson's
Progression Markers Initiative (PPMI) are propensity-matched on baseline
clinical characteristics (366 pairs) and compared over up to 12 years.

## Contents

| File | Purpose |
|---|---|
| `01_match.py` | 1:1 propensity score matching, covariate balance |
| `02_analyse.py` | Mixed models for clinical scores (Table 2) and MDS-UPDRS Part III subscores (Table 3); false discovery rate control; projected differences |
| `03_supplementary.py` | Dopaminergic dose (Table 4), acute levodopa response (Table 5), adjustment for comorbidities and genetic status (Supplementary Tables 4 and 6), study withdrawal |

Python 3.12.7 with pandas 2.2.2, NumPy 1.26.4, SciPy 1.13.1, statsmodels 0.14.2,
psmpy 0.3.16, scikit-learn 1.7.0, lifelines 0.30.0.

## Data

The scripts document the analysis and cannot be executed without the source
data, which are not redistributable. PPMI data are available to qualified
researchers at [ppmi-info.org](https://www.ppmi-info.org/access-data-specimens/download-data), subject to PPMI data-use agreements.

Cohort assembly from the raw PPMI files is performed upstream and is not
included here. The functions take participant-level and visit-level tables as
arguments; their expected columns are given in each docstring.

## Method

**Matching.** Logistic propensity model for sex on six baseline covariates (age,
disease duration, MDS-UPDRS Parts I and II, untreated MDS-UPDRS Part III, MoCA);
1:1 nearest-neighbour matching on the logit propensity score without
replacement, caliper 0.2 SD. Balance criterion |standardised mean difference|
< 0.1. Nearest-neighbour matching without replacement is greedy, so the
selected pairs depend on the row order of the input and on floating-point
differences in it: the same covariates read back from a CSV file (differences
of about 1e-15) select a cohort that differs in 10 of 732 participants.

**Outcome models.** Linear mixed-effects models,
`value ~ sex + months + sex:months + (1 + months | participant)`, fitted by
REML on annual visits, sex coded 0 = female, 1 = male. The sex × time term is
the inferential term; the sex term is the modelled difference at baseline. A
visit enters a model only where both sexes contribute at least 20
observations, and observations from the start of device-aided therapy (deep
brain stimulation, pump or infusion) onward are censored. Clinical scores
(Table 2) are fitted with L-BFGS and fall back to random intercepts where the
slope model does not converge. All other models are fitted with both L-BFGS
and Powell, keeping the fit with the higher finite log-likelihood.

**Multiplicity.** Benjamini–Hochberg within pre-defined families: a motor family
(MDS-UPDRS Parts II, III OFF, III ON, IV), a non-motor family (MDS-UPDRS Part I,
MoCA, GDS-15, ESS), the four subscores within each medication state, and the
five acute levodopa-response scores.

**Further analyses.** Mixed model of levodopa-equivalent daily dose; clinical
models adjusted for concurrent dose; pooled model of the same-visit OFF − ON
response; clinical models adjusted for 11 comorbidities or for LRRK2, GBA1, PRKN
and SNCA variants, each a centred indicator with its interaction with time;
Fisher's exact tests, Welch t-tests and a Cox model for study withdrawal.
