from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
from .engine import Query


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _safe_range(lo: float, hi: float) -> float:
    return max(1e-9, float(hi) - float(lo))


def categorical_match(q: Optional[str], x: str) -> float:
    """Binary match for categorical attributes."""
    if q is None:
        return 1.0
    return 1.0 if str(q).strip().lower() == str(x).strip().lower() else 0.0


def multivalue_contains(q: Optional[str], x: str) -> float:
    """Containment match for fields like fuel_types."""
    if q is None:
        return 1.0
    return 1.0 if str(q).strip().lower() in str(x).lower() else 0.0


def min_constraint_similarity(q_min: Optional[float], x: float, lo: float, hi: float) -> float:
    """Similarity for constraints of form x >= q_min."""
    if q_min is None:
        return 1.0
    if x >= q_min:
        return 1.0
    rng = _safe_range(lo, hi)
    return max(0.0, 1.0 - (q_min - x) / rng)


def max_constraint_similarity(q_max: Optional[float], x: float, lo: float, hi: float) -> float:
    """Similarity for constraints of form x <= q_max."""
    if q_max is None:
        return 1.0
    if x <= q_max:
        return 1.0
    rng = _safe_range(lo, hi)
    return max(0.0, 1.0 - (x - q_max) / rng)


@dataclass
class WeightedSimilarity:
    """
    Weighted sum over local similarities.
    Keep fixed across experiments (McGinty best practice).
    """
    df_ref: pd.DataFrame
    weights: Dict[str, float] = None

    def __post_init__(self):
        if self.weights is None:
            # default weights: must sum ~1
            self.weights = {
                "price": 0.30,
                "hp": 0.20,
                "speed": 0.20,
                "seats": 0.10,
                "brand": 0.10,
                "fuel": 0.10,
            }

        # numeric ranges from reference dataframe
        self.r_price = (float(_to_num(self.df_ref["cars_prices"]).min()),
                        float(_to_num(self.df_ref["cars_prices"]).max()))
        self.r_hp = (float(_to_num(self.df_ref["horsepower"]).min()),
                     float(_to_num(self.df_ref["horsepower"]).max()))
        self.r_speed = (float(_to_num(self.df_ref["total_speed"]).min()),
                        float(_to_num(self.df_ref["total_speed"]).max()))
        self.r_seats = (float(_to_num(self.df_ref["seats"]).min()),
                        float(_to_num(self.df_ref["seats"]).max()))

        # normalize weights if they ar slightly off
        s = sum(self.weights.values())
        if s <= 0:
            raise ValueError("weights must sum to > 0")
        self.weights = {k: v / s for k, v in self.weights.items()}

    def score(self, Q: Query, candidates: pd.DataFrame) -> pd.Series:
        df = candidates.copy()

        # numeric types
        df["cars_prices"] = _to_num(df["cars_prices"])
        df["horsepower"] = _to_num(df["horsepower"])
        df["total_speed"] = _to_num(df["total_speed"])
        df["seats"] = _to_num(df["seats"])

        df = df.dropna(subset=["cars_prices", "horsepower", "total_speed", "seats"])
        if df.empty:
            return pd.Series(dtype=float, index=candidates.index)

        p_lo, p_hi = self.r_price
        h_lo, h_hi = self.r_hp
        s_lo, s_hi = self.r_speed
        st_lo, st_hi = self.r_seats

        def row_score(r) -> float:
            score = 0.0

            # price: allow min and max constraints
            w_price = self.weights["price"]
            score += (w_price / 2) * min_constraint_similarity(Q.min_price, float(r["cars_prices"]), p_lo, p_hi)
            score += (w_price / 2) * max_constraint_similarity(Q.max_price, float(r["cars_prices"]), p_lo, p_hi)
            
            w_hp = self.weights["hp"]
            score += (w_hp / 2) * min_constraint_similarity(Q.min_hp, float(r["horsepower"]), h_lo, h_hi)
            score += (w_hp / 2) * max_constraint_similarity(Q.max_hp, float(r["horsepower"]), h_lo, h_hi)
            
            w_speed = self.weights["speed"]
            score += (w_speed / 2) * min_constraint_similarity(Q.min_speed, float(r["total_speed"]), s_lo, s_hi)
            score += (w_speed / 2) * max_constraint_similarity(Q.max_speed, float(r["total_speed"]), s_lo, s_hi)
            
            w_seats = self.weights["seats"]
            score += (w_seats / 2) * min_constraint_similarity(Q.min_seats, float(r["seats"]), st_lo, st_hi)
            score += (w_seats / 2) * max_constraint_similarity(Q.max_seats, float(r["seats"]), st_lo, st_hi)

            # categorical
            score += self.weights["brand"] * categorical_match(Q.brand, str(r.get("company_names", "")))
            score += self.weights["fuel"] * multivalue_contains(Q.fuel, str(r.get("fuel_types", "")))

            return float(score)

        sims = df.apply(row_score, axis=1)
        return sims
