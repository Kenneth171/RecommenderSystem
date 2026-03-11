# __init__.py

from .similarity import (
    SimilarityMetric,
    WeightedSimilarity,
    UserTargetSimilarity
)

from .interaction import SimulatedUser, InteractiveUser, CaseBaseManager

from .revision import (
    MLTStrategy,
    PMLTStrategy,
    WMLTStrategy,
    LLTStrategy,
    MLT_LLTStrategy
)

from .engine import ComparisonRecommender, Query


__all__ = [
    "SimilarityMetric",
    "WeightedSimilarity",
    "UserTargetSimilarity",
    "MLTStrategy",
    "PMLTStrategy",
    "WMLTStrategy",
    "LLTStrategy",
    "MLT_LLTStrategy",
    "ComparisonRecommender",
    "Query",
    "SimulatedUser",
    "InteractiveUser",
    "CaseBaseManager",
]