#!/usr/bin/env python3
"""LMM / ANCOVA / Kruskal–Wallis helpers for the human–AI collaboration study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

PAIRS = (("G2", "G1"), ("G3", "G1"), ("G3", "G2"))


def contrast_test(result, names: list[str], weights: dict[str, float]) -> dict:
    vector = np.zeros((1, len(names)))
    for name, weight in weights.items():
        vector[0, names.index(name)] = weight
    test = result.t_test(vector)
    estimate = float(np.asarray(test.effect).reshape(-1)[0])
    se = float(np.asarray(test.sd).reshape(-1)[0])
    z = float(np.asarray(test.tvalue).reshape(-1)[0])
    p = float(np.asarray(test.pvalue).reshape(-1)[0])
    ci = np.asarray(test.conf_int()).reshape(-1)
    return {
        "estimate": estimate,
        "se": se,
        "z": z,
        "p": p,
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
    }


def fit_lmm(long: pd.DataFrame) -> dict:
    formula = "score ~ C(condition, Treatment(reference='G1')) + baseline"
    reduced = smf.mixedlm(
        "score ~ baseline",
        long,
        groups=long["subject"],
        re_formula="1",
        vc_formula={"scenario": "0 + C(scenario)"},
    ).fit(method="lbfgs", reml=False, disp=False)
    full = smf.mixedlm(
        formula,
        long,
        groups=long["subject"],
        re_formula="1",
        vc_formula={"scenario": "0 + C(scenario)"},
    ).fit(method="lbfgs", reml=False, disp=False)
    stat = 2 * (full.llf - reduced.llf)
    p = float(stats.chi2.sf(stat, 2))
    names = list(full.fe_params.index)
    g2 = [name for name in names if "T.G2" in name][0]
    g3 = [name for name in names if "T.G3" in name][0]
    comparisons = {
        "G2 − G1": contrast_test(full, names, {g2: 1}),
        "G3 − G1": contrast_test(full, names, {g3: 1}),
        "G3 − G2": contrast_test(full, names, {g3: 1, g2: -1}),
    }
    fe = []
    conf = full.conf_int()
    for name in names:
        fe.append(
            {
                "term": name,
                "estimate": float(full.fe_params[name]),
                "se": float(full.bse_fe[name]),
                "z": float(full.tvalues[name]),
                "p": float(full.pvalues[name]),
                "ci_low": float(conf.loc[name, 0]),
                "ci_high": float(conf.loc[name, 1]),
            }
        )
    subject_var = float(np.asarray(full.cov_re).reshape(-1)[0])
    scenario_var = float(np.asarray(full.vcomp).reshape(-1)[0])
    return {
        "chi2": float(stat),
        "df": 2,
        "p": p,
        "converged": bool(full.converged),
        "subject_sd": float(np.sqrt(max(subject_var, 0))),
        "scenario_sd": float(np.sqrt(max(scenario_var, 0))),
        "residual_sd": float(np.sqrt(full.scale)),
        "fixed": fe,
        "comparisons": comparisons,
        "n_obs": int(full.nobs),
        "n_subjects": int(long["subject"].nunique()),
    }


def fit_ancova(person: pd.DataFrame) -> dict:
    table = pg.ancova(data=person, dv="post", between="condition", covar="baseline")
    additive = smf.ols("post ~ C(condition, Treatment(reference='G1')) + baseline", person).fit()
    interaction = smf.ols("post ~ C(condition, Treatment(reference='G1')) * baseline", person).fit()
    slope = anova_lm(additive, interaction)
    centered = person.copy()
    centered["baseline_c"] = centered["baseline"] - centered["baseline"].mean()
    adjusted = smf.ols("post ~ C(condition, Treatment(reference='G1')) + baseline_c", centered).fit()
    names = list(adjusted.params.index)
    g2 = [name for name in names if "T.G2" in name][0]
    g3 = [name for name in names if "T.G3" in name][0]
    means = {
        "G1": float(adjusted.params["Intercept"]),
        "G2": float(adjusted.params["Intercept"] + adjusted.params[g2]),
        "G3": float(adjusted.params["Intercept"] + adjusted.params[g3]),
    }
    residuals = additive.resid
    groups = [residuals[person["condition"] == group] for group in ("G1", "G2", "G3")]
    levene = stats.levene(*groups, center="median")
    rows = table.to_dict(orient="records")
    return {
        "table": rows,
        "slope_f": float(slope.loc[1, "F"]),
        "slope_df1": float(slope.loc[1, "df_diff"]),
        "slope_df2": float(slope.loc[1, "df_resid"]),
        "slope_p": float(slope.loc[1, "Pr(>F)"]),
        "adjusted_means": means,
        "baseline_mean": float(person["baseline"].mean()),
        "levene_w": float(levene.statistic),
        "levene_p": float(levene.pvalue),
        "coefficients": {
            name: {
                "estimate": float(adjusted.params[name]),
                "se": float(adjusted.bse[name]),
                "p": float(adjusted.pvalues[name]),
                "ci": [float(adjusted.conf_int().loc[name, 0]), float(adjusted.conf_int().loc[name, 1])],
            }
            for name in names
        },
    }


def kruskal_wallis_dunn(person: pd.DataFrame) -> dict:
    """Kruskal–Wallis on Δ with unadjusted Dunn pairwise contrasts."""
    values = person["delta"].to_numpy(float)
    groups = person["condition"].astype(str).to_numpy()
    h, p = stats.kruskal(*[values[groups == group] for group in ("G1", "G2", "G3")])
    ranks = stats.rankdata(values, method="average")
    n_total = len(values)
    counts = np.unique(values, return_counts=True)[1]
    tie_sum = float(np.sum(counts.astype(float) ** 3 - counts))
    variance = n_total * (n_total + 1) / 12 - tie_sum / (12 * (n_total - 1))
    descriptives = []
    mean_rank = {}
    size = {}
    for group in ("G1", "G2", "G3"):
        mask = groups == group
        sample = values[mask]
        mean_rank[group] = float(ranks[mask].mean())
        size[group] = int(mask.sum())
        descriptives.append(
            {
                "group": group,
                "n": int(mask.sum()),
                "mean": float(sample.mean()),
                "sd": float(sample.std(ddof=1)),
                "median": float(np.median(sample)),
            }
        )
    comparisons = []
    for left, right in PAIRS:
        se = np.sqrt(variance * (1 / size[left] + 1 / size[right]))
        z = (mean_rank[right] - mean_rank[left]) / se
        raw = float(2 * stats.norm.sf(abs(z)))
        comparisons.append(
            {
                "contrast": f"{right} − {left}",
                "z": float(z),
                "p": raw,
            }
        )
    return {
        "h": float(h),
        "p": float(p),
        "descriptives": descriptives,
        "comparisons": comparisons,
    }
