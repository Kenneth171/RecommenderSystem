from dataclasses import dataclass
from typing import Dict, Optional
import pandas as pd
import numpy as np
from .engine import Query

@dataclass
class WeightedSimilarity_McGinty:
    """
    McGinty-friendly similarity:
    - numeric sim = 1 - |x - t| / range
    - log1p(price) to prevent huge price range flattening
    - missing features contribute 0 and we normalize by active weights
    """
    df_ref: pd.DataFrame
    weights: Dict[str, float] = None
    eps: float = 1e-9

    def __post_init__(self):
        if self.weights is None:
            self.weights = {
                "price": 0.30, "hp": 0.20, "speed": 0.20,
                "seats": 0.10, "brand": 0.10, "fuel": 0.10,
            }
        s = sum(self.weights.values())
        self.weights = {k: v / s for k, v in self.weights.items()}

        d = self.df_ref.copy()
        d["cars_prices"] = pd.to_numeric(d["cars_prices"], errors="coerce")
        d["horsepower"]  = pd.to_numeric(d["horsepower"], errors="coerce")
        d["total_speed"] = pd.to_numeric(d["total_speed"], errors="coerce")
        d["seats"]       = pd.to_numeric(d["seats"], errors="coerce")

        # log-price range
        lp = np.log1p(d["cars_prices"].dropna().to_numpy(dtype=float))
        self.range_price = float(np.nanmax(lp) - np.nanmin(lp)) if len(lp) else 1.0

        # normal ranges
        self.range_hp    = float(d["horsepower"].max()  - d["horsepower"].min())
        self.range_speed = float(d["total_speed"].max() - d["total_speed"].min())
        self.range_seats = float(d["seats"].max()       - d["seats"].min())

        # floors
        self.range_price = max(self.range_price, 1e-6)
        self.range_hp    = max(self.range_hp, 1e-6)
        self.range_speed = max(self.range_speed, 1e-6)
        self.range_seats = max(self.range_seats, 1e-6)

    def _target(self, q_min: Optional[float], q_max: Optional[float]) -> Optional[float]:
        if q_min is None and q_max is None:
            return None
        if q_min is not None and q_max is not None:
            return 0.5 * (float(q_min) + float(q_max))
        return float(q_min if q_min is not None else q_max)

    def score(self, Q: Query, candidates: pd.DataFrame) -> pd.Series:
        df = candidates.copy()

        df["cars_prices"] = pd.to_numeric(df["cars_prices"], errors="coerce")
        df["horsepower"]  = pd.to_numeric(df["horsepower"], errors="coerce")
        df["total_speed"] = pd.to_numeric(df["total_speed"], errors="coerce")
        df["seats"]       = pd.to_numeric(df["seats"], errors="coerce")

        df = df.dropna(subset=["cars_prices", "horsepower", "total_speed", "seats"])
        if df.empty:
            return pd.Series(dtype=float, index=candidates.index)

        # query targets
        vT_price = self._target(Q.min_price, Q.max_price)
        vT_hp    = self._target(Q.min_hp, Q.max_hp)
        vT_speed = self._target(Q.min_speed, Q.max_speed)
        vT_seats = self._target(Q.min_seats, Q.max_seats)

        # log scale price on both sides
        price = np.log1p(df["cars_prices"].to_numpy(dtype=float))
        if vT_price is not None:
            vT_price = float(np.log1p(vT_price))

        hp    = df["horsepower"].to_numpy(dtype=float)
        speed = df["total_speed"].to_numpy(dtype=float)
        seats = df["seats"].to_numpy(dtype=float)

        w = self.weights
        n = len(df)
        eps = float(self.eps)

        def range_sim(vT, vC_arr, denom):
            if vT is None:
                return np.zeros(n, dtype=float)
            denom = max(float(denom), eps)
            sim = 1.0 - (np.abs(vC_arr - float(vT)) / denom)
            return np.clip(sim, 0.0, 1.0)

        s_price = range_sim(vT_price, price, self.range_price)
        s_hp    = range_sim(vT_hp, hp, self.range_hp)
        s_speed = range_sim(vT_speed, speed, self.range_speed)
        s_seats = range_sim(vT_seats, seats, self.range_seats)

        # categorical
        if Q.brand is None:
            s_brand = np.zeros(n, dtype=float)
        else:
            s_brand = df["company_names"].astype(str).str.strip().str.lower() \
                .eq(str(Q.brand).strip().lower()).to_numpy(dtype=float)

        if Q.fuel is None:
            s_fuel = np.zeros(n, dtype=float)
        else:
            s_fuel = df["fuel_types"].astype(str).str.lower() \
                .str.contains(str(Q.fuel).strip().lower(), na=False).to_numpy(dtype=float)

        score = (
            w["price"] * s_price +
            w["hp"]    * s_hp +
            w["speed"] * s_speed +
            w["seats"] * s_seats +
            w["brand"] * s_brand +
            w["fuel"]  * s_fuel
        )

        # normalize by active weights (McGinty-style)
        active_w = 0.0
        active_w += w["price"] if vT_price is not None else 0.0
        active_w += w["hp"]    if vT_hp    is not None else 0.0
        active_w += w["speed"] if vT_speed is not None else 0.0
        active_w += w["seats"] if vT_seats is not None else 0.0
        active_w += w["brand"] if Q.brand  is not None else 0.0
        active_w += w["fuel"]  if Q.fuel   is not None else 0.0

        if active_w <= eps:
            return pd.Series(np.zeros(n, dtype=float), index=df.index)

        return pd.Series(score / active_w, index=df.index)