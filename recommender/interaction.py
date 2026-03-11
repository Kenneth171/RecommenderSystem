from __future__ import annotations

from typing import List, Optional, Tuple  # Added Tuple
import pandas as pd
from .engine import RecommendationSet, CaseBase, Query


class RemoveAllRPolicy:
    """Same as McGinty: CB <- CB - R"""
    def update_case_base(self, CB: CaseBase, R: RecommendationSet, cp: pd.Series) -> None:
        ids = list(R.items[CB.id_col].astype(str))
        CB.remove_ids(ids)


class KeepCpRemoveRejectedPolicy:
    """Variant: CB <- CB - (R - {cp})"""
    def update_case_base(self, CB: CaseBase, R: RecommendationSet, cp: pd.Series) -> None:
        cp_id = str(cp.get(CB.id_col))
        rejected = R.items[R.items[CB.id_col].astype(str) != cp_id]
        ids = list(rejected[CB.id_col].astype(str))
        CB.remove_ids(ids)


class InteractiveUser:
    """
    Manual user: selects cp with a number, and decides accept y/n.
    """
    def __init__(self, display_cols=None):
        self.display_cols = display_cols or [
            "cars_names","company_names","cars_prices","horsepower","total_speed","seats","fuel_types"
        ]

    def choose_cp(self, R: RecommendationSet) -> pd.Series:
        df = R.items.reset_index(drop=True)
        print("\nRecommended set R:")
        print(df[self.display_cols])

        while True:
            choice = input(f"\nPick preferred option (1..{len(df)}): ").strip()
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(df):
                    return df.iloc[idx]
            print("Invalid choice. Try again.")

    def accepts(self, cp: pd.Series, R: RecommendationSet, Q: Query, turn_index: int) -> bool:
        ans = input("Accept this car? (y/n): ").strip().lower()
        return ans.startswith("y")


class SimulatedOracleUser:
    """
    McGinty-style simulated user:
    - Has an ideal query Q* (from hidden target case)
    - Chooses cp as item in R most similar to Q*
    - Accepts when cp equals the precomputed target
    """
    def __init__(self, Q_star: Query, sim_model, target_id: str, id_col: str = "cars_names"):
        """
        Args:
            Q_star: Ideal full query (from hidden target case)
            sim_model: Similarity model to use for choosing
            target_id: ID of the target case (nearest neighbor to ideal)
            id_col: ID column name
        """
        self.Q_star = Q_star
        self.sim_model = sim_model
        self.target_id = str(target_id)
        self.id_col = id_col

    def choose_cp(self, R: RecommendationSet) -> pd.Series:
        """Pick item in R most similar to ideal query Q*"""
        df = R.items
        sims = self.sim_model.score(self.Q_star, df)
        best_idx = sims.idxmax()
        return df.loc[best_idx]

    def accepts(self, cp: pd.Series, R: RecommendationSet, Q: Query, turn_index: int) -> bool:
        """Accept when chosen cp matches target"""
        return str(cp[self.id_col]) == self.target_id


class SimulatedContrastiveOracleUser:
    """
    McGinty-style contrastive user:
    - Has ideal query Q* (from hidden target case)
    - Picks best = most similar to Q*
    - Picks worst = least similar to Q* (or you could use rejected set)
    - Accepts when best matches target
    """
    def __init__(self, Q_star: Query, sim_model, target_id: str, id_col: str = "cars_names"):
        self.Q_star = Q_star
        self.sim_model = sim_model
        self.target_id = str(target_id)
        self.id_col = id_col

    def choose_best_worst(self, R: RecommendationSet) -> Tuple[pd.Series, pd.Series]:
        """
        Pick best (most similar to Q*) and worst (least similar to Q*)
        """
        df = R.items
        sims = self.sim_model.score(self.Q_star, df)
        
        best_idx = sims.idxmax()
        worst_idx = sims.idxmin()
        
        best = df.loc[best_idx]
        worst = df.loc[worst_idx]
        
        return best, worst

    def accepts(self, cp_best: pd.Series, R: RecommendationSet, Q_pos: Query, turn_index: int) -> bool:
        """Accept when best matches target"""
        return str(cp_best[self.id_col]) == self.target_id