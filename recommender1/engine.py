# engine.py 

import pandas as pd
import numpy as np


class Query:
    def __init__(self):
        self.positive = {}   # {feature: (value, weight)}
        self.negative = {}   # {feature: value}

    def add_positive(self, feature, value, weight=1.0):
        self.positive[feature] = (value, weight)

    def add_negative(self, feature, value):
        self.negative[feature] = value

    def clone(self):
        q = Query()
        q.positive = dict(self.positive)
        q.negative = dict(self.negative)
        return q


class ComparisonRecommender:
    def __init__(self, case_base: pd.DataFrame, similarity_metric, revision_strategy):
        self.case_base = case_base
        self.similarity_metric = similarity_metric
        self.revision_strategy = revision_strategy

        # Cache everything we need as plain Python/numpy — never touch pandas in the loop
        self._row_dicts  = case_base.to_dict("records")      # list[dict]  — built once
        self._index_arr  = case_base.index.to_numpy()         # label array — built once
        # Reverse map: label - positional index (O(1) feedback lookup)
        self._label_to_pos = {lbl: i for i, lbl in enumerate(self._index_arr)}

    # ------------------------------------------------------------------
    def recommend(self, query, k=3, available_pos=None, return_pos=False):
        n_total = len(self.case_base)
        if n_total == 0:
            empty = self.case_base.iloc[0:0]
            return (empty, np.array([], dtype=int)) if return_pos else empty

        if available_pos is None:
            available_pos = np.arange(n_total, dtype=int)
        else:
            available_pos = np.asarray(available_pos, dtype=int)

        if available_pos.size == 0:
            empty = self.case_base.iloc[0:0]
            return (empty, available_pos) if return_pos else empty

        k = min(int(k), available_pos.size)

        if hasattr(self.similarity_metric, "compute_similarities"):
            scores = self.similarity_metric.compute_similarities(query, row_idx=available_pos)
            scores = np.asarray(scores, dtype=np.float32)

            if k == scores.size:
                top_local = np.argsort(scores)[::-1]
            else:
                top_local = np.argpartition(scores, -k)[-k:]
                top_local = top_local[np.argsort(scores[top_local])[::-1]]

            top_pos = available_pos[top_local]
            # .iloc is position-based — much faster than .loc for label lookup
            recs_df = self.case_base.iloc[top_pos]
            return (recs_df, top_pos) if return_pos else recs_df

        
        sims = [self.similarity_metric.compute_similarity(query, self._row_dicts[p])
                for p in available_pos]
        sims = np.asarray(sims, dtype=np.float32)
        top_local = np.argsort(sims)[-k:][::-1]
        top_pos = available_pos[top_local]
        recs_df = self.case_base.iloc[top_pos]
        return (recs_df, top_pos) if return_pos else recs_df

    # ------------------------------------------------------------------
    def receive_feedback(self, current_query, recommended_df, preferred_index):
        
        preferred_case = None
        rejected_cases = []

        for lbl in recommended_df.index:
            pos = self._label_to_pos[lbl]
            row_dict = self._row_dicts[pos]
            if lbl == preferred_index:
                preferred_case = row_dict
            else:
                rejected_cases.append(row_dict)

        return self.revision_strategy.revise(current_query, preferred_case, rejected_cases)