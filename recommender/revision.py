from __future__ import annotations
from typing import Optional, Dict
import pandas as pd
import numpy as np
from .engine import Query, RecommendationSet

def extract_primary_fuel(fuel_types: str) -> Optional[str]:
    ft = str(fuel_types).lower()
    for token in ["petrol", "diesel", "hybrid", "electric", "plug-in hybrid"]:
        if token in ft:
            return token
    return None

def _set_point(Q: Query, field_min: str, field_max: str, v: float):
    setattr(Q, field_min, float(v))
    setattr(Q, field_max, float(v))

def _discriminative_numeric(cp_val: float, rejected: pd.Series, tol_frac: float = 0.02) -> bool:
    """True if cp differs enough from rejected distribution."""
    r = pd.to_numeric(rejected, errors="coerce").dropna()
    if r.empty:
        return False
    mu = float(r.mean())
    denom = max(abs(mu), 1e-9)
    return abs(float(cp_val) - mu) / denom >= tol_frac

def _discriminative_categorical(cp_val: str, rejected: pd.Series) -> bool:
    r = rejected.astype(str).str.strip().str.lower()
    return not (r == str(cp_val).strip().lower()).any()

class MLTStrategy:
    """
    McGinty MLT: copy cp into the query.
    (In your Query representation: min=max=cp for numerics, set brand/fuel.)
    """
    def revise(self, Q: Query, cp: pd.Series, R: RecommendationSet) -> Query:
        Q = Q.copy()

        # categorical
        cp_brand = str(cp.get("company_names", "")).strip()
        if cp_brand:
            Q.brand = cp_brand

        cp_fuel = extract_primary_fuel(cp.get("fuel_types", ""))
        if cp_fuel:
            Q.fuel = cp_fuel

        # numerics -> point constraints
        if pd.notna(cp.get("cars_prices")):
            _set_point(Q, "min_price", "max_price", float(cp["cars_prices"]))
        if pd.notna(cp.get("horsepower")):
            _set_point(Q, "min_hp", "max_hp", float(cp["horsepower"]))
        if pd.notna(cp.get("total_speed")):
            _set_point(Q, "min_speed", "max_speed", float(cp["total_speed"]))
        if pd.notna(cp.get("seats")):
            _set_point(Q, "min_seats", "max_seats", float(cp["seats"]))

        return Q

class pMLTStrategy:
    """
    McGinty pMLT: copy only features that distinguish cp from rejected cases.
    """
    def __init__(self, tol_frac: float = 0.02):
        self.tol_frac = float(tol_frac)

    def revise(self, Q: Query, cp: pd.Series, R: RecommendationSet) -> Query:
        Q = Q.copy()
        df = R.items
        cp_name = cp.get("cars_names", None)
        rejected = df[df["cars_names"] != cp_name] if cp_name is not None else df
        if rejected.empty:
            return Q

        # categorical if discriminative
        cp_brand = str(cp.get("company_names", "")).strip()
        if cp_brand and _discriminative_categorical(cp_brand, rejected["company_names"]):
            Q.brand = cp_brand

        cp_fuel = extract_primary_fuel(cp.get("fuel_types", ""))
        if cp_fuel:
            shared = rejected["fuel_types"].astype(str).str.lower().str.contains(cp_fuel, na=False)
            if not shared.any():
                Q.fuel = cp_fuel

        # numeric if discriminative
        if pd.notna(cp.get("cars_prices")) and _discriminative_numeric(float(cp["cars_prices"]), rejected["cars_prices"], self.tol_frac):
            _set_point(Q, "min_price", "max_price", float(cp["cars_prices"]))

        if pd.notna(cp.get("horsepower")) and _discriminative_numeric(float(cp["horsepower"]), rejected["horsepower"], self.tol_frac):
            _set_point(Q, "min_hp", "max_hp", float(cp["horsepower"]))

        if pd.notna(cp.get("total_speed")) and _discriminative_numeric(float(cp["total_speed"]), rejected["total_speed"], self.tol_frac):
            _set_point(Q, "min_speed", "max_speed", float(cp["total_speed"]))

        if pd.notna(cp.get("seats")) and _discriminative_numeric(float(cp["seats"]), rejected["seats"], self.tol_frac):
            _set_point(Q, "min_seats", "max_seats", float(cp["seats"]))

        return Q

class wMLTStrategy:
    """
    McGinty wMLT: like pMLT but requires enough support (rejected mostly disagree).
    """
    def __init__(self, support_threshold: float = 0.7, tol_frac: float = 0.02):
        self.support_threshold = float(support_threshold)
        self.tol_frac = float(tol_frac)

    def revise(self, Q: Query, cp: pd.Series, R: RecommendationSet) -> Query:
        Q = Q.copy()
        df = R.items
        cp_name = cp.get("cars_names", None)
        rejected = df[df["cars_names"] != cp_name] if cp_name is not None else df
        if rejected.empty:
            return Q

        # support = fraction of rejected that differ from cp
        def support_cat(series: pd.Series, cpv: str) -> float:
            s = series.astype(str).str.strip().str.lower()
            return float((s != str(cpv).strip().lower()).mean())

        def support_num(series: pd.Series, cpv: float) -> float:
            s = pd.to_numeric(series, errors="coerce").dropna()
            if s.empty:
                return 0.0
            mu = float(s.mean())
            denom = max(abs(mu), 1e-9)
            # use discriminativeness test + disagreement rate
            disagree = (np.abs(s - float(cpv)) / denom >= self.tol_frac)
            return float(disagree.mean())

        cp_brand = str(cp.get("company_names", "")).strip()
        if cp_brand and support_cat(rejected["company_names"], cp_brand) >= self.support_threshold:
            Q.brand = cp_brand

        cp_fuel = extract_primary_fuel(cp.get("fuel_types", ""))
        if cp_fuel:
            shared = rejected["fuel_types"].astype(str).str.lower().str.contains(cp_fuel, na=False)
            if float((~shared).mean()) >= self.support_threshold:
                Q.fuel = cp_fuel

        if pd.notna(cp.get("cars_prices")) and support_num(rejected["cars_prices"], float(cp["cars_prices"])) >= self.support_threshold:
            _set_point(Q, "min_price", "max_price", float(cp["cars_prices"]))
        if pd.notna(cp.get("horsepower")) and support_num(rejected["horsepower"], float(cp["horsepower"])) >= self.support_threshold:
            _set_point(Q, "min_hp", "max_hp", float(cp["horsepower"]))
        if pd.notna(cp.get("total_speed")) and support_num(rejected["total_speed"], float(cp["total_speed"])) >= self.support_threshold:
            _set_point(Q, "min_speed", "max_speed", float(cp["total_speed"]))
        if pd.notna(cp.get("seats")) and support_num(rejected["seats"], float(cp["seats"])) >= self.support_threshold:
            _set_point(Q, "min_seats", "max_seats", float(cp["seats"]))

        return Q

class LLTStrategy:
    """
    McGinty LLT: use negative feedback.
    If rejected are uniform on a feature and cp differs, then push Q toward cp.
    """
    def revise(self, Q: Query, cp: pd.Series, R: RecommendationSet) -> Query:
        Q = Q.copy()
        rejected = R.items
        if rejected is None or rejected.empty:
            return Q

        def uniform(series: pd.Series):
            s = series.dropna()
            if s.empty:
                return False, None
            vals = s.unique()
            return (len(vals) == 1), (vals[0] if len(vals) == 1 else None)

        # brand
        same, v = uniform(rejected["company_names"].astype(str))
        cp_brand = str(cp.get("company_names", "")).strip()
        if same and v is not None and cp_brand and str(v).strip().lower() != cp_brand.lower():
            Q.brand = cp_brand

        # fuel
        rej_fuel = rejected["fuel_types"].astype(str).apply(extract_primary_fuel)
        same, v = uniform(rej_fuel)
        cp_fuel = extract_primary_fuel(cp.get("fuel_types", ""))
        if same and v is not None and cp_fuel and str(v) != cp_fuel:
            Q.fuel = cp_fuel

        # numeric (if rejected uniform)
        for col, mn, mx in [
            ("cars_prices", "min_price", "max_price"),
            ("horsepower", "min_hp", "max_hp"),
            ("total_speed", "min_speed", "max_speed"),
            ("seats", "min_seats", "max_seats"),
        ]:
            same, v = uniform(pd.to_numeric(rejected[col], errors="coerce"))
            if same and v is not None and pd.notna(cp.get(col)):
                cpv = float(cp[col])
                if abs(cpv - float(v)) > 1e-9:
                    _set_point(Q, mn, mx, cpv)

        return Q