#!/usr/bin/env python3
"""Load the analysis-ready person- and item-level tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    person = pd.read_csv(DATA / "person_level.csv")
    long = pd.read_csv(DATA / "item_level.csv")
    person["condition"] = pd.Categorical(person["condition"], ["G1", "G2", "G3"])
    long["condition"] = pd.Categorical(long["condition"], ["G1", "G2", "G3"])
    return person, long
