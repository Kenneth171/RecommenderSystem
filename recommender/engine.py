from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, List, Dict, Any
import pandas as pd

def _extract_primary_fuel(fuel_types: Any) -> Optional[str]:
    if fuel_types is None:
        return None
    ft = str(fuel_types).lower()
    for token in ["petrol", "diesel", "hybrid", "electric", "plug-in hybrid"]:
        if token in ft:
            return token
    return None

@dataclass
class Query:
    fuel: Optional[str] = None
    brand: Optional[str] = None

    min_price: Optional[float] = None
    max_price: Optional[float] = None

    min_hp: Optional[float] = None
    max_hp: Optional[float] = None

    min_speed: Optional[float] = None
    max_speed: Optional[float] = None

    min_seats: Optional[float] = None
    max_seats: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fuel": self.fuel,
            "brand": self.brand,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "min_hp": self.min_hp,
            "max_hp": self.max_hp,
            "min_speed": self.min_speed,
            "max_speed": self.max_speed,
            "min_seats": self.min_seats,
            "max_seats": self.max_seats,
        }

    def copy(self) -> "Query":
        return Query(**self.to_dict())

    def count_constraints(self) -> int:
        vals = [
            self.fuel, self.brand,
            self.min_price, self.max_price,
            self.min_hp, self.max_hp,
            self.min_speed, self.max_speed,
            self.min_seats, self.max_seats,
        ]
        return sum(v is not None for v in vals)

    @classmethod
    def from_item(cls, row: pd.Series) -> "Query":
        return cls(
            fuel=_extract_primary_fuel(row.get("fuel_types")),
            brand=row.get("company_names"),
            min_price=float(row["cars_prices"]) if pd.notna(row.get("cars_prices")) else None,
            max_price=float(row["cars_prices"]) if pd.notna(row.get("cars_prices")) else None,
            min_hp=float(row["horsepower"]) if pd.notna(row.get("horsepower")) else None,
            max_hp=float(row["horsepower"]) if pd.notna(row.get("horsepower")) else None,
            min_speed=float(row["total_speed"]) if pd.notna(row.get("total_speed")) else None,
            max_speed=float(row["total_speed"]) if pd.notna(row.get("total_speed")) else None,
            min_seats=float(row["seats"]) if pd.notna(row.get("seats")) else None,
            max_seats=float(row["seats"]) if pd.notna(row.get("seats")) else None,
        )


@dataclass
class RecommendationSet:
    """
    McGinty R: top-k items shown in a round.
    """
    items: pd.DataFrame


# Case base (CB)

class CaseBase:
    """
    McGinty version CB: case base that can shrink over time.
    """
    def __init__(self, df: pd.DataFrame, id_col: str = "cars_names"):
        if id_col not in df.columns:
            raise ValueError(f"id_col '{id_col}' not found in df columns")
        self.id_col = id_col
        self._df = df.copy()

    def remaining(self) -> pd.DataFrame:
        return self._df

    def is_empty(self) -> bool:
        return self._df.empty

    def size(self) -> int:
        return len(self._df)

    def remove_ids(self, ids: List[str]) -> None:
        if not ids:
            return
        self._df = self._df[~self._df[self.id_col].astype(str).isin([str(x) for x in ids])]
    def remove_items(self, items_df: pd.DataFrame) -> None:
        ids = items_df[self.id_col].tolist()
        self.remove_ids(ids)



# Interfacs

class SimilarityModel(Protocol):
    def score(self, Q: Query, candidates: pd.DataFrame) -> pd.Series:
        ...


class QueryRevisionStrategy(Protocol):
    def revise(self, Q: Query, cp: pd.Series, R: RecommendationSet) -> Query:
        ...


class UserModel(Protocol):
    def choose_cp(self, R: RecommendationSet) -> pd.Series:
        ...

    def accepts(self, cp: pd.Series, R: RecommendationSet, Q: Query, turn_index: int) -> bool:
        ...


class InteractionPolicy(Protocol):
    def update_case_base(self, CB: CaseBase, R: RecommendationSet, cp: pd.Series) -> None:
        ...



class ItemRecommender:
    """
    ItemRecommend(Q, CB, k): score candidates and return top-k.
    """
    def __init__(self, similarity: SimilarityModel):
        self.similarity = similarity

    def recommend(self, Q: Query, CB: CaseBase, k: int) -> RecommendationSet:
        candidates = CB.remaining()
        if candidates.empty:
            return RecommendationSet(items=candidates.head(0))

        scores = self.similarity.score(Q, candidates)
        if scores is None or scores.empty:
            return RecommendationSet(items=candidates.head(0))

        ranked = candidates.loc[scores.index].assign(_sim=scores).sort_values("_sim", ascending=False)
        topk = ranked.head(k).drop(columns=["_sim"])
        return RecommendationSet(items=topk)



class ComparisonBasedRecommender:
    """
    Implements McGinty loop:
      R  = ItemRecommend(Q, CB, k)
      cp = UserReview(R, CB)
      CB = CB - R         (policy)
      Q  = QueryRevise(Q, cp, R)
      repeat until accept
    """
    def __init__(
        self,
        item_recommender: ItemRecommender,
        revision: QueryRevisionStrategy,
        user: UserModel,
        policy: InteractionPolicy,
    ):
        self.item_recommender = item_recommender
        self.revision = revision
        self.user = user
        self.policy = policy

    def run(
        self,
        Q: Query,
        CB: CaseBase,
        k: int = 5,
        max_cycles: int = 10,
        verbose: bool = True,
    ) -> Optional[pd.Series]:
        for t in range(max_cycles):
            if CB.is_empty():
                if verbose:
                    print("CB empty. Stopping.")
                return None

            R = self.item_recommender.recommend(Q, CB, k)
            if R.items.empty:
                if verbose:
                    print("No recommendations found. Stopping.")
                return None

            cp = self.user.choose_cp(R)

            if self.user.accepts(cp, R, Q, t):
                if verbose:
                    print("You Accepted:", cp.get("cars_names", "<unknown>"))
                return cp

            # update CB based on interaction policy
            self.policy.update_case_base(CB, R, cp)

            # revise query 
            Q = self.revision.revise(Q, cp, R)

            if verbose:
                print(f"\n[Turn {t+1}] Updated Q:", Q.to_dict())
                print("CB size:", CB.size())

        if verbose:
            print("Max cycles reached.")
        return None

@dataclass
class ContrastiveItemRecommender:
    """
    Rank candidates by: sim(Q_pos, x) - alpha * sim(Q_neg, x)
    Uses your existing sim_model.score().
    """
    sim_model: any
    alpha: float = 0.7   # penalty strength for negative similarity

    def recommend(self, Q_pos: Query, Q_neg: Query, CB: CaseBase, k: int) -> RecommendationSet:
        candidates = CB.remaining()
        if candidates.empty:
            return RecommendationSet(items=candidates.head(0))

        s_pos = self.sim_model.score(Q_pos, candidates)
        if s_pos is None or s_pos.empty:
            return RecommendationSet(items=candidates.head(0))

        s_neg = self.sim_model.score(Q_neg, candidates) if Q_neg is not None else None
        if s_neg is None or s_neg.empty:
            s_neg = pd.Series(0.0, index=s_pos.index)

        
        s_neg = s_neg.reindex(s_pos.index).fillna(0.0)

        score = s_pos - self.alpha * s_neg

        ranked = candidates.loc[score.index].assign(_score=score).sort_values("_score", ascending=False)
        topk = ranked.head(k).drop(columns=["_score"])
        return RecommendationSet(items=topk)

from typing import Protocol

class ContrastiveUserModel(Protocol):
    def choose_best_worst(self, R: RecommendationSet) -> tuple[pd.Series, pd.Series]:
        ...
    def accepts(self, cp_best: pd.Series, R: RecommendationSet, Q_pos: Query, turn_index: int) -> bool:
        ...

class ContrastiveRecommender:
    def __init__(self, item_rec, revise_pos, revise_neg, user, policy):
        self.item_rec = item_rec
        self.revise_pos = revise_pos
        self.revise_neg = revise_neg
        self.user = user
        self.policy = policy

    def run(self, Q_pos: Query, Q_neg: Query, CB: CaseBase, k: int = 5, max_cycles: int = 10, verbose: bool = True):
        for t in range(max_cycles):
            if CB.is_empty():
                if verbose: print("CB empty. Stopping.")
                return None

            R = self.item_rec.recommend(Q_pos, Q_neg, CB, k)
            if R.items.empty:
                if verbose: print("No recommendations found. Stopping.")
                return None

            cp_best, cp_worst = self.user.choose_best_worst(R)

            if self.user.accepts(cp_best, R, Q_pos, t):
                if verbose:
                    print("Accepted:", cp_best.get("cars_names", "<unknown>"))
                return cp_best

            # Update CB 
            self.policy.update_case_base(CB, R, cp_best)

            # Revise BOTH queries
            Q_pos = self.revise_pos.revise(Q_pos, cp_best, R)
            Q_neg = self.revise_neg.revise(Q_neg, cp_worst, R)

            if verbose:
                print(f"\n[Turn {t+1}]")
                print("Q_pos:", Q_pos.to_dict())
                print("Q_neg:", Q_neg.to_dict())
                print("CB size:", CB.size())

        if verbose: print("Max cycles reached.")
        return None
