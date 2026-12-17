"""
Propensity score matching of female and male participants.

Female and male participants with Parkinson's disease are matched 1:1 on six
baseline covariates; balance is assessed by standardised mean difference.

Input: one row per participant with `sex` (0 = female, 1 = male) and the
baseline covariates below. Baseline definitions:

  AGE_AT_VISIT      age at the baseline visit
  disease_duration  years from first symptom to the baseline visit
  NP1RTOT           MDS-UPDRS Part I total
  NP2PTOT           MDS-UPDRS Part II total
  UPDRS3_nat        MDS-UPDRS Part III total in the untreated state
                    (no medication-state flag and not on treatment)
  MCATOT            MoCA total, screening visit preferred, baseline otherwise
"""

import numpy as np
import pandas as pd
from psmpy import PsmPy

MATCH_COVARIATES = ["AGE_AT_VISIT", "disease_duration", "NP1RTOT", "NP2PTOT",
                    "UPDRS3_nat", "MCATOT"]

CALIPER = 0.2          # in SD of the logit propensity score
BALANCE_LIMIT = 0.1    # |SMD| below this counts as balanced


# ─────────────────────────────────────────────────────────────────────────────
# Matching
# ─────────────────────────────────────────────────────────────────────────────

def match(baseline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Logistic propensity model for sex on the six covariates (complete cases),
    then 1:1 nearest-neighbour matching on the logit propensity score, without
    replacement, within a caliper of 0.2 SD. Unmatched participants are dropped.

    Returns (eligible complete cases, matched pairs, matched participants).
    """
    eligible = baseline[["PATNO", "sex"] + MATCH_COVARIATES].dropna().reset_index(drop=True)
    eligible["PATNO"] = eligible["PATNO"].astype(int)

    psm = PsmPy(eligible, treatment="sex", indx="PATNO", exclude=[])
    psm.logistic_ps(balance=False)
    psm.kdtree_matched(matcher="propensity_logit", replacement=False,
                       caliper=CALIPER, drop_unmatched=True)

    pairs = psm.matched_ids.dropna().astype(int)
    matched_ids = set(pairs.iloc[:, 0]) | set(pairs.iloc[:, 1])
    matched = eligible[eligible["PATNO"].isin(matched_ids)].copy()
    return eligible, pairs, matched


# ─────────────────────────────────────────────────────────────────────────────
# Balance
# ─────────────────────────────────────────────────────────────────────────────

def smd(x0: pd.Series, x1: pd.Series) -> float:
    """Standardised mean difference, male minus female, over the pooled SD."""
    pooled = np.sqrt((x0.std(ddof=1) ** 2 + x1.std(ddof=1) ** 2) / 2)
    return 0.0 if pooled == 0 else (x1.mean() - x0.mean()) / pooled


def balance(eligible: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    """SMD for every covariate before and after matching."""
    rows = []
    for cov in MATCH_COVARIATES:
        row = {"covariate": cov}
        for when, d in [("before", eligible), ("after", matched)]:
            x0 = d.loc[d["sex"] == 0, cov].dropna()
            x1 = d.loc[d["sex"] == 1, cov].dropna()
            row[f"mean_female_{when}"] = x0.mean()
            row[f"mean_male_{when}"] = x1.mean()
            row[f"smd_{when}"] = smd(x0, x1)
        row["balanced"] = abs(row["smd_after"]) < BALANCE_LIMIT
        rows.append(row)
    return pd.DataFrame(rows)


def run(baseline: pd.DataFrame):
    eligible, pairs, matched = match(baseline)
    return pairs, matched, balance(eligible, matched)
