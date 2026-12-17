"""
Longitudinal outcome models in the matched cohort: clinical scores (Table 2)
and MDS-UPDRS Part III subscores (Table 3).

Input: one long table per outcome with columns PATNO, EVENT_ID, sex, value,
restricted to matched participants, and each participant's escalation month
(first device-aided therapy, see `censor`).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# Annual visits only; interim visits have about half the sample.
VISIT_MONTHS = {"BL": 0, "V04": 12, "V06": 24, "V08": 36, "V10": 48, "V12": 60,
                "V13": 72, "V14": 84, "V15": 96, "V16": 108, "V17": 120,
                "V18": 132, "V19": 144}

# A visit enters a model only if both sexes have at least this many values.
MIN_N = 20

# Benjamini-Hochberg families for the sex x time term.
FAMILIES = {
    "motor":     ["UPDRS II", "UPDRS III OFF", "UPDRS III ON", "UPDRS IV"],
    "non-motor": ["UPDRS I", "MoCA", "GDS", "ESS"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Outcome definitions
# ─────────────────────────────────────────────────────────────────────────────
#
# UPDRS III OFF: examinations with no medication-state flag in untreated
# participants, plus practically defined OFF examinations (>= 6 h after the
# last dose); averaged per visit.
# UPDRS III ON: examinations flagged ON. In Table 2 every ON examination is a
# row; the subscore, dose, response, comorbidity and genetic models average
# ON examinations per visit.
# MoCA: the screening value serves as the baseline value.
# GDS-15 total requires >= 14 of 15 items; ESS total requires >= 7 of 8.

SUBSCORE_ITEMS = {
    "Bradykinesia": ["NP3FTAPR", "NP3FTAPL", "NP3HMOVR", "NP3HMOVL",
                     "NP3PRSPR", "NP3PRSPL", "NP3TTAPR", "NP3TTAPL"],
    "Rigidity":     ["NP3RIGN", "NP3RIGRU", "NP3RIGLU", "NP3RIGRL", "NP3RIGLL"],
    "Tremor":       ["NP3PTRMR", "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU",
                     "NP3RTALU", "NP3RTARL", "NP3RTALL", "NP3RTALJ", "NP3RTCON"],
    "Axial":        ["NP3SPCH", "NP3FACXP", "NP3RISNG", "NP3POSTR", "NP3FRZGT",
                     "NP3GAIT", "NP3PSTBL"],
}


def subscores(u3: pd.DataFrame) -> pd.DataFrame:
    """Item sums per examination. Item values outside 0-4 (PPMI's 101 'unable to
    rate') are set missing, and a subscore with any missing item is missing.
    Examinations are then selected by medication state and averaged per visit."""
    u3 = u3.copy()
    for items in SUBSCORE_ITEMS.values():
        for c in items:
            u3[c] = pd.to_numeric(u3[c], errors="coerce").where(lambda s: s.between(0, 4))
    for name, items in SUBSCORE_ITEMS.items():
        u3[name] = u3[items].sum(axis=1, skipna=False)
    return u3


# ─────────────────────────────────────────────────────────────────────────────
# Shared rules
# ─────────────────────────────────────────────────────────────────────────────

def censor(df: pd.DataFrame, escalation_month: dict) -> pd.DataFrame:
    """Drop observations from the first device-aided therapy onward: deep brain
    stimulation (first annual visit flagged DBS) or pump/infusion therapy
    (start date moved forward to the next annual visit)."""
    cens = df["PATNO"].map(escalation_month)
    return df[cens.isna() | (df["months"] < cens)].copy()


def restrict_visits(df: pd.DataFrame) -> pd.DataFrame:
    """Keep visits where both sexes have >= MIN_N observations."""
    counts = df.groupby(["months", "sex"]).size().unstack(fill_value=0)
    ok = counts[(counts.get(0, 0) >= MIN_N) & (counts.get(1, 0) >= MIN_N)].index
    return df[df["months"].isin(ok)]


def prepare(long: pd.DataFrame, escalation_month: dict) -> pd.DataFrame:
    d = long.copy()
    d["months"] = d["EVENT_ID"].map(VISIT_MONTHS)
    d = d.dropna(subset=["value", "months"])
    return restrict_visits(censor(d, escalation_month))


def bh(p) -> np.ndarray:
    return multipletests(np.asarray(p, dtype=float), method="fdr_bh")[1]


# ─────────────────────────────────────────────────────────────────────────────
# Mixed models
# ─────────────────────────────────────────────────────────────────────────────
#
#   value ~ sex + months + sex:months + (1 + months | PATNO), REML
#
# sex:months is the inferential term (difference in rate of change, male minus
# female, per month); sex is the modelled difference at baseline.

def fit(d: pd.DataFrame, formula: str = "value ~ sex * months"):
    """Clinical scores (Table 2): random intercept and slope (L-BFGS); random
    intercept only if the slope model fails or does not converge."""
    try:
        r = smf.mixedlm(formula, d, groups=d["PATNO"], re_formula="~months").fit(
            reml=True, method="lbfgs", warn_convergence=False)
        if not r.converged:
            raise RuntimeError
        return r, "intercept + slope"
    except Exception:
        r = smf.mixedlm(formula, d, groups=d["PATNO"]).fit(reml=True, warn_convergence=False)
        return r, "intercept only"


def fit_best(d: pd.DataFrame, formula: str = "value ~ sex * months", slope: bool = True):
    """All other models: L-BFGS and Powell both fitted and the solution with the
    higher REML log-likelihood kept, among those with finite likelihood and
    standard errors (the variance surface is flat, so a 'converged' flag alone
    is not trusted). Falls back to random intercept only."""
    for re_formula in (["~months"] if slope else []) + [None]:
        fits = []
        for method, maxiter in [("lbfgs", 500), ("powell", 2000)]:
            try:
                r = smf.mixedlm(formula, d, groups=d["PATNO"], re_formula=re_formula).fit(
                    reml=True, method=method, maxiter=maxiter, warn_convergence=False)
            except Exception:
                continue
            if np.isfinite(r.llf) and np.all(np.isfinite(r.bse)):
                fits.append(r)
        if fits:
            return max(fits, key=lambda r: r.llf), ("intercept + slope" if re_formula else "intercept only")
    raise RuntimeError("no model could be fitted")


def summarise(r, d: pd.DataFrame, re: str) -> dict:
    ci = r.conf_int()
    return {"n_patients": d["PATNO"].nunique(), "n_obs": len(d), "random_effects": re,
            "female_per_year": 12 * r.params["months"],
            "male_per_year": 12 * (r.params["months"] + r.params["sex:months"]),
            "baseline_diff": r.params["sex"],
            "baseline_diff_ci": tuple(ci.loc["sex"]),
            "baseline_diff_p": r.pvalues["sex"],
            "beta_per_month": r.params["sex:months"],
            "beta_per_month_ci": tuple(ci.loc["sex:months"]),
            "diff_per_year": 12 * r.params["sex:months"],
            "p": r.pvalues["sex:months"]}


# ─────────────────────────────────────────────────────────────────────────────
# Analyses
# ─────────────────────────────────────────────────────────────────────────────

def clinical(outcomes: dict[str, pd.DataFrame], escalation_month: dict) -> pd.DataFrame:
    """Table 2: every clinical score; q = BH within the motor and within the
    non-motor family."""
    rows, fits = [], {}
    for name, long in outcomes.items():
        d = prepare(long, escalation_month)
        r, re = fit(d)
        fits[name] = r
        rows.append({"outcome": name, **summarise(r, d, re)})
    res = pd.DataFrame(rows).set_index("outcome")
    res["q"] = np.nan
    for members in FAMILIES.values():
        res.loc[members, "q"] = bh(res.loc[members, "p"])
    res.attrs["fits"] = fits
    return res


def updrs3_subscores(by_state: dict[str, dict[str, pd.DataFrame]],
                     escalation_month: dict) -> pd.DataFrame:
    """Table 3: four subscores per medication state (OFF, ON); q = BH across
    the four subscores within each state."""
    out = []
    for state, tables in by_state.items():
        rows = []
        for name, long in tables.items():
            d = prepare(long, escalation_month)
            r, re = fit_best(d)
            rows.append({"state": state, "subscore": name, **summarise(r, d, re)})
        block = pd.DataFrame(rows)
        block["q"] = bh(block["p"])
        out.append(block)
    return pd.concat(out, ignore_index=True)


def projection(r, years: float, with_baseline: bool = False) -> tuple[float, float, float]:
    """
    Accumulated difference after `years`: delta = t * beta_sex:months, with t in
    months and the CI limits of beta scaled by t. With `with_baseline` (ESS,
    which kept a baseline difference) the sex main effect is added and the
    interval uses its covariance with the interaction:
    var = var(sex) + t^2 var(sex:months) + 2 t cov(sex, sex:months).
    """
    t = 12 * years
    b = r.params
    if not with_baseline:
        lo, hi = r.conf_int().loc["sex:months"]
        return t * b["sex:months"], t * lo, t * hi
    v = r.cov_params()
    est = b["sex"] + t * b["sex:months"]
    se = np.sqrt(v.loc["sex", "sex"] + t ** 2 * v.loc["sex:months", "sex:months"]
                 + 2 * t * v.loc["sex", "sex:months"])
    return est, est - 1.959964 * se, est + 1.959964 * se
