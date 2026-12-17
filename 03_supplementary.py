"""
Further analyses in the matched cohort: dopaminergic dose (Table 4), acute
levodopa response (Table 5), adjustment for comorbidities and genetic status
(Supplementary Tables 4 and 6), and study withdrawal. Shared rules (visits,
censoring, model fitting) come from 02_analyse.
"""

from importlib import import_module

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats

A = import_module("02_analyse")

# Matching covariates, z-scored in the Cox models.
COX_COVARIATES = ["AGE_AT_VISIT", "disease_duration", "NP1RTOT", "NP2PTOT",
                  "UPDRS3_nat", "MCATOT"]
WITHDRAWAL = {"Withdrew", "Baseline Withdraw", "Lost to follow-up"}
DEATH = {"Withdraw Deceased"}

MIN_CASES_PER_SEX = 5           # conditions rarer than this in either sex are not adjusted for
GENES = ["LRRK2", "GBA1", "PRKN", "SNCA"]


# ─────────────────────────────────────────────────────────────────────────────
# Dopaminergic dose (Table 4)
# ─────────────────────────────────────────────────────────────────────────────
#
# Levodopa-equivalent daily dose (LEDD) per visit = sum over all medications
# active in the calendar month of the visit, using PPMI's conversion factors.
# COMT inhibitors and istradefylline are computed from the concurrent levodopa
# dose (PPMI records them as an unresolved "LD x factor"); safinamide,
# zonisamide, trihexyphenidyl and benztropine take the protocol's fixed values
# (150, 100, 100, 0 mg). A visit that cannot be fully resolved is missing.
# ledd: PATNO, EVENT_ID, sex, value for every annual visit of the matched
# participants.

def dose_trajectory(ledd: pd.DataFrame, escalation_month: dict) -> dict:
    """LEDD ~ sex * months + (1 + months | PATNO)."""
    d = A.prepare(ledd, escalation_month)
    r, re = A.fit_best(d)
    return A.summarise(r, d, re)


def dose_adjusted(outcomes: dict[str, pd.DataFrame], ledd: pd.DataFrame,
                  escalation_month: dict) -> pd.DataFrame:
    """
    Clinical models before and after adding concurrent LEDD, centred at its
    grand mean over all visits, as a covariate:

        value ~ sex * months              + (1 + months | PATNO)
        value ~ sex * months + LEDD_c     + (1 + months | PATNO)

    The adjusted model uses visits with a recorded dose.
    """
    dose = ledd[["PATNO", "EVENT_ID", "value"]].rename(columns={"value": "LEDD"})
    grand_mean = dose["LEDD"].mean()
    rows = []
    for name, long in outcomes.items():
        d = A.prepare(long, escalation_month)
        r0, _ = A.fit_best(d)
        dl = d.merge(dose, on=["PATNO", "EVENT_ID"], how="left").dropna(subset=["LEDD"])
        dl["LEDD_c"] = dl["LEDD"] - grand_mean
        r1, _ = A.fit_best(dl, "value ~ sex * months + LEDD_c")
        b0, b1 = r0.params["sex:months"], r1.params["sex:months"]
        rows.append({"outcome": name, "n_obs_unadjusted": len(d), "n_obs_adjusted": len(dl),
                     "unadjusted_per_year": 12 * b0, "p_unadjusted": r0.pvalues["sex:months"],
                     "adjusted_per_year": 12 * b1, "p_adjusted": r1.pvalues["sex:months"],
                     "change_pct": 100 * (b1 - b0) / abs(b0),
                     "ledd_per_100mg": 100 * r1.params["LEDD_c"], "p_ledd": r1.pvalues["LEDD_c"]})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Acute levodopa response (Table 5)
# ─────────────────────────────────────────────────────────────────────────────

def levodopa_response(off: pd.DataFrame, on: pd.DataFrame, escalation_month: dict) -> pd.DataFrame:
    """
    Same-visit response = OFF score - ON score, for the Part III total and the
    four subscores, pooled over visits without a time term:

        response ~ sex + (1 | PATNO)

    off, on: one row per participant and visit (examinations in the same state
    averaged), columns PATNO, EVENT_ID, sex and the five scores. q = BH across
    the five scores.
    """
    scores = ["NP3TOT"] + list(A.SUBSCORE_ITEMS)
    paired = off.merge(on, on=["PATNO", "EVENT_ID", "sex"], suffixes=("_off", "_on"))
    rows = []
    for s in scores:
        long = paired[["PATNO", "EVENT_ID", "sex"]].assign(value=paired[f"{s}_off"] - paired[f"{s}_on"])
        d = A.prepare(long, escalation_month)
        r, _ = A.fit_best(d, "value ~ sex", slope=False)
        lo, hi = r.conf_int().loc["sex"]
        rows.append({"score": s, "n_patients": d["PATNO"].nunique(), "n_obs": len(d),
                     "diff": r.params["sex"], "diff_ci": (lo, hi), "p": r.pvalues["sex"]})
    res = pd.DataFrame(rows)
    res["q"] = A.bh(res["p"])
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Comorbidities and genetic status (Supplementary Tables 4 and 6)
# ─────────────────────────────────────────────────────────────────────────────
#
# Comorbidities: 14 conditions from the PPMI medical conditions log, assigned
# by the search and exclusion terms of Supplementary Table 3, present at
# baseline when diagnosed before it (and, except for cardiovascular events and
# cancer, not resolved before it). Only participants with a log are analysed.
# Genetic status: LRRK2, GBA1, PRKN or SNCA variant from PPMI genetic testing,
# or enrolment into the corresponding genetic cohort where testing is missing.

def compare_prevalence(flags: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Prevalence by sex: SMD (male minus female) and two-sided Fisher's exact test."""
    rows = []
    for c in columns:
        f, m = flags.loc[flags["sex"] == 0, c].astype(bool), flags.loc[flags["sex"] == 1, c].astype(bool)
        pf, pm = f.mean(), m.mean()
        sd = np.sqrt((pf * (1 - pf) + pm * (1 - pm)) / 2)
        p = stats.fisher_exact([[f.sum(), len(f) - f.sum()], [m.sum(), len(m) - m.sum()]])[1]
        rows.append({"condition": c, "female": f"{f.sum()}/{len(f)}", "male": f"{m.sum()}/{len(m)}",
                     "smd": 0.0 if sd == 0 else (pm - pf) / sd, "p": p})
    return pd.DataFrame(rows)


def eligible_conditions(flags: pd.DataFrame, conditions: list[str]) -> list[str]:
    """Conditions with >= MIN_CASES_PER_SEX cases in each sex."""
    return [c for c in conditions
            if flags.loc[flags["sex"] == 0, c].sum() >= MIN_CASES_PER_SEX
            and flags.loc[flags["sex"] == 1, c].sum() >= MIN_CASES_PER_SEX]


def adjusted(outcomes: dict[str, pd.DataFrame], flags: pd.DataFrame, factors: list[str],
             escalation_month: dict) -> pd.DataFrame:
    """
    Unadjusted and adjusted models in the same participants (those in `flags`):

        value ~ sex * months                                  + (1 + months | PATNO)
        value ~ sex * months + sum_k (factor_k_c * months)    + (1 + months | PATNO)

    Each factor is a 0/1 indicator centred at its mean over the participants.
    Visits are selected after restricting to these participants.
    Change = 100 * (|beta adjusted| - |beta unadjusted|) / |beta unadjusted|.
    """
    f = flags[["PATNO"] + factors].copy()
    names = {c: "f%d_c" % i for i, c in enumerate(factors)}
    for c, n in names.items():
        f[n] = f[c].astype(float) - f[c].astype(float).mean()
    terms = " + ".join(f"{n} * months" for n in names.values())
    rows = []
    for name, long in outcomes.items():
        d = A.prepare(long[long["PATNO"].isin(f["PATNO"])], escalation_month)
        d = d.merge(f[["PATNO", *names.values()]], on="PATNO")
        r0, _ = A.fit_best(d)
        r1, _ = A.fit_best(d, f"value ~ sex * months + {terms}")
        b0, b1 = r0.params["sex:months"], r1.params["sex:months"]
        row = {"outcome": name, "n_patients": d["PATNO"].nunique(), "n_obs": len(d),
               "unadjusted_per_year": 12 * b0, "p_unadjusted": r0.pvalues["sex:months"],
               "adjusted_per_year": 12 * b1, "p_adjusted": r1.pvalues["sex:months"],
               "change_pct": 100 * (abs(b1) - abs(b0)) / abs(b0)}
        for c, n in names.items():
            row[f"{c} x time p"] = r1.pvalues[f"{n}:months"]
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Study withdrawal
# ─────────────────────────────────────────────────────────────────────────────
#
# status: PATNO, ENROLL_STATUS, months_in_study (enrolment to the last status
# date). Withdrawal = withdrawal or loss to follow-up; death is kept separate.

def withdrawal_proportions(matched: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Cumulative withdrawal and death by sex, Fisher's exact test."""
    d = matched.merge(status, on="PATNO")
    rows = []
    for label, events in [("withdrawal", WITHDRAWAL), ("death", DEATH)]:
        e = d["ENROLL_STATUS"].isin(events)
        t = [[e[d["sex"] == s].sum(), (~e[d["sex"] == s]).sum()] for s in (0, 1)]
        odds, p = stats.fisher_exact(t)
        rows.append({"event": label, "female": f"{t[0][0]}/{sum(t[0])}",
                     "male": f"{t[1][0]}/{sum(t[1])}", "odds_ratio": odds, "p": p})
    return pd.DataFrame(rows)


def withdrawn_vs_retained(matched: pd.DataFrame, status: pd.DataFrame,
                          characteristics: list[str]) -> pd.DataFrame:
    """Within each sex, baseline characteristics of participants who withdrew
    versus those retained (deaths excluded); Welch t-tests, uncorrected.
    The characteristics are the six matching covariates plus baseline ESS and GDS."""
    d = matched.merge(status, on="PATNO")
    d = d[~d["ENROLL_STATUS"].isin(DEATH)]
    w = d["ENROLL_STATUS"].isin(WITHDRAWAL)
    rows = []
    for s in (0, 1):
        for c in characteristics:
            a = d.loc[(d["sex"] == s) & w, c].dropna()
            b = d.loc[(d["sex"] == s) & ~w, c].dropna()
            rows.append({"sex": s, "characteristic": c, "withdrawn": a.mean(), "retained": b.mean(),
                         "p": stats.ttest_ind(a, b, equal_var=False).pvalue})
    return pd.DataFrame(rows)


def withdrawal_cox(matched: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """
    Cox proportional-hazards model of time to withdrawal on sex, adjusted for
    the six z-scored matching covariates. Two event definitions: voluntary
    withdrawal (death censored), and withdrawal or death.
    """
    d = matched.merge(status, on="PATNO").dropna(subset=COX_COVARIATES + ["months_in_study"])
    d = d[d["months_in_study"] > 0].copy()
    for c in COX_COVARIATES:
        d[c] = (d[c] - d[c].mean()) / d[c].std(ddof=1)

    rows = []
    for label, events in [("withdrawal", WITHDRAWAL), ("withdrawal or death", WITHDRAWAL | DEATH)]:
        d["event"] = d["ENROLL_STATUS"].isin(events).astype(int)
        cph = CoxPHFitter().fit(d[["sex", "months_in_study", "event"] + COX_COVARIATES],
                                duration_col="months_in_study", event_col="event")
        s = cph.summary.loc["sex"]
        rows.append({"event": label, "hr": s["exp(coef)"],
                     "hr_ci": (s["exp(coef) lower 95%"], s["exp(coef) upper 95%"]),
                     "p": s["p"], "n": len(d), "events": int(d["event"].sum())})
    return pd.DataFrame(rows)
