#!/usr/bin/env python3
"""Recompute the audited primary human–AI study results used in the paper."""

from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_poc_baseline_models as models
import load_analysis_data

OUT_DIR = HERE.parent / "outputs"
OUT_JSON = OUT_DIR / "human_ai_primary_results.json"


def round2(value: float) -> float:
    return float(Decimal(f"{value:.10f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fmt2(value: float) -> str:
    return f"{round2(value):.2f}"


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    sorted_p = np.asarray(pvalues, float)[order]
    adjusted = np.minimum(1.0, sorted_p * (m - np.arange(m)))
    for i in range(1, m):
        adjusted[i] = max(adjusted[i], adjusted[i - 1])
    out = np.empty(m, float)
    out[order] = adjusted
    return out.tolist()


def group_desc(person: pd.DataFrame) -> dict:
    rows = {}
    for group in ("G1", "G2", "G3"):
        sub = person.loc[person["condition"] == group]
        rows[group] = {
            "n": int(len(sub)),
            "baseline_mean": float(sub["baseline"].mean()),
            "baseline_sd": float(sub["baseline"].std(ddof=1)),
            "post_mean": float(sub["post"].mean()),
            "post_sd": float(sub["post"].std(ddof=1)),
            "delta_mean": float(sub["delta"].mean()),
            "delta_sd": float(sub["delta"].std(ddof=1)),
        }
    return rows


def main() -> None:
    person, long = load_analysis_data.load()
    if len(person) != 49 or len(long) != 392:
        raise SystemExit(f"Unexpected sizes: person={len(person)} long={len(long)}")

    lmm = models.fit_lmm(long)
    ancova = models.fit_ancova(person)
    kw = models.kruskal_wallis_dunn(person)
    additive = smf.ols("post ~ C(condition, Treatment(reference='G1')) + baseline", person).fit()
    residual_sd = float(np.sqrt(additive.scale))

    labels = ["G2 − G1", "G3 − G1", "G3 − G2"]
    raw_ps = [lmm["comparisons"][k]["p"] for k in labels]
    holm = holm_adjust(raw_ps)
    comparisons = {}
    for key, p_holm in zip(labels, holm):
        item = dict(lmm["comparisons"][key])
        item["p_holm"] = float(p_holm)
        item["d_common_residual"] = float(item["estimate"] / residual_sd)
        left, right = key.split(" − ")
        a = person.loc[person["condition"] == left, "post"].to_numpy(float)
        b = person.loc[person["condition"] == right, "post"].to_numpy(float)
        pooled = float(
            np.sqrt(
                ((len(a) - 1) * a.std(ddof=1) ** 2 + (len(b) - 1) * b.std(ddof=1) ** 2)
                / (len(a) + len(b) - 2)
            )
        )
        item["d_legacy_pairwise_post_sd"] = float(item["estimate"] / pooled)
        item["pairwise_post_pooled_sd"] = pooled
        comparisons[key] = item

    desc = group_desc(person)
    payload = {
        "primary_model": "LMM: item score ~ condition + baseline, random intercepts for subject and scenario",
        "descriptives": desc,
        "raw_pairwise_delta_differences": {
            "G2 − G1": desc["G2"]["delta_mean"] - desc["G1"]["delta_mean"],
            "G3 − G1": desc["G3"]["delta_mean"] - desc["G1"]["delta_mean"],
            "G3 − G2": desc["G3"]["delta_mean"] - desc["G2"]["delta_mean"],
        },
        "lmm": {
            "chi2": lmm["chi2"],
            "df": lmm["df"],
            "p": lmm["p"],
            "subject_sd": lmm["subject_sd"],
            "scenario_sd": lmm["scenario_sd"],
            "residual_sd": lmm["residual_sd"],
            "baseline_slope": [x["estimate"] for x in lmm["fixed"] if x["term"] == "baseline"][0],
            "comparisons": comparisons,
        },
        "ancova": {
            "adjusted_means": ancova["adjusted_means"],
            "residual_sd_person_level": residual_sd,
            "condition_partial_eta2": [r["np2"] for r in ancova["table"] if r["Source"] == "condition"][0],
            "slope_homogeneity_p": ancova["slope_p"],
        },
        "kruskal_wallis_delta": kw,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "out": str(OUT_JSON),
                "descriptives": {
                    g: {
                        "n": desc[g]["n"],
                        "baseline": fmt2(desc[g]["baseline_mean"]),
                        "post": fmt2(desc[g]["post_mean"]),
                        "delta": fmt2(desc[g]["delta_mean"]),
                    }
                    for g in ("G1", "G2", "G3")
                },
                "lmm_contrasts": {
                    k: {
                        "estimate": round2(v["estimate"]),
                        "p_holm": v["p_holm"],
                        "d": round2(v["d_common_residual"]),
                    }
                    for k, v in comparisons.items()
                },
                "ancova_adjusted_means": {k: round2(v) for k, v in ancova["adjusted_means"].items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
