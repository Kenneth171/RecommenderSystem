# experiment_runner.py 

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(self, total=None, desc=""):
            self._n = 0
            self._total = total
            self._desc = desc
            print(f"{desc}: 0/{total}")
        def update(self, n=1):
            self._n += n
            if self._total and self._n % max(1, self._total // 20) == 0:
                print(f"  {self._desc}: {self._n}/{self._total} ({100*self._n//self._total}%)")
        def __enter__(self):
            return self
        def __exit__(self, *_):
            print(f"  {self._desc}: done")

import pandas as pd
import numpy as np
import random

from .engine import ComparisonRecommender, Query


def run_experiment(
    df, id_col,
    feature_cols_numeric, feature_cols_categorical,
    sim_model, user_sim_model, strategies,
    n_queries_per_item, k_values, q_values, max_cases,
    seed=7
):
    np.random.seed(seed)
    random.seed(seed)

    feature_cols   = feature_cols_numeric + feature_cols_categorical
    N              = len(df)
    target_dicts   = df.to_dict(orient="records")

    recommenders = {
        (sname, k): ComparisonRecommender(df, sim_model, strat)
        for sname, strat in strategies.items()
        for k in k_values
    }

    strategy_names = list(strategies.keys())
    total_iters    = len(strategies) * len(k_values) * len(q_values) * N * n_queries_per_item
    results_list   = []

    # Pre-cache leave-one-out position arrays
    loo_pos = {
        t: np.array([i for i in range(N) if i != t], dtype=int)
        for t in range(N)
    }

    
    print("Pre-computing best available cases (McGinty leave-one-out)...")
    best_case_pos = {}
    ideal_queries = {}  # cache ideal queries — reused in the experiment loop
    for t in range(N):
        other_pos   = loo_pos[t]
        target_dict = target_dicts[t]

        # Full ideal query — all available features, exact values, weight=1.0
        ideal_query = Query()
        for f in feature_cols:
            val = target_dict.get(f)
            if pd.notna(val):
                ideal_query.add_positive(f, val, weight=1.0)

        ideal_queries[t] = ideal_query  # cache for use in feedback loop

        scores     = sim_model.compute_similarities(ideal_query, row_idx=other_pos)
        best_local = int(np.argmax(scores))
        best_case_pos[t] = other_pos[best_local]
    print("Done.\n")

    with tqdm(total=total_iters, desc="Running Experiment") as pbar:
        for k in k_values:
            for q_size in q_values:
                for held_out_pos in range(N):
                    held_out_dict  = target_dicts[held_out_pos]
                    base_available = loo_pos[held_out_pos]
                    target_pos     = best_case_pos[held_out_pos]

                    # Ideal query cached from pre-computation above
                    # Used for user feedback — fully consistent with goal selection
                    ideal_query = ideal_queries[held_out_pos]

                    available_features = [
                        f for f in feature_cols
                        if pd.notna(held_out_dict.get(f))
                    ]
                    actual_q = min(q_size, len(available_features))

                    for _run in range(n_queries_per_item):

                        # ── Noisy query: random q-subset, +- x amount of noise on numerics ──
                        # Categoricals use exact values — user knows type/brand precisely
                        # Numeric noise simulates realistic user uncertainty
                        start_features = np.random.choice(
                            available_features, actual_q, replace=False
                        )
                        initial_query = _build_noisy_query(
                            start_features, held_out_dict, feature_cols_numeric
                        )

                        #SIM baseline: single-shot rank, flat w.r.t. k 
                        # Rank of goal case in similarity-ordered list from initial query
                        # Excludes held-out case (leave-one-out)
                        all_scores   = sim_model.compute_similarities(initial_query)
                        other_scores = all_scores[base_available]
                        target_score = all_scores[target_pos]

                        num_higher   = int(np.sum(other_scores > target_score + 1e-6))
                        num_tied     = int(np.sum(np.abs(other_scores - target_score) <= 1e-6))
                        sim_rank     = num_higher + (num_tied + 1) / 2.0
                        sim_cases    = float(min(sim_rank, max_cases))
                        sim_success  = sim_rank <= max_cases

                        # Strategies
                        for strategy_name in strategy_names:
                            recommender    = recommenders[(strategy_name, k)]
                            index_arr      = recommender._index_arr
                            current_query  = initial_query.clone()
                            available_pos  = base_available.copy()
                            cases_so_far   = 0
                            success        = False
                            cases_examined = float(max_cases)

                            while cases_so_far < max_cases:
                                recs_df, top_pos = recommender.recommend(
                                    current_query, k=k,
                                    available_pos=available_pos,
                                    return_pos=True
                                )
                                if top_pos.size == 0:
                                    break

                                # Success — goal case appears in recommendations
                                if target_pos in top_pos:
                                    success        = True
                                    pos_in_cycle   = int(np.where(top_pos == target_pos)[0][0]) + 1
                                    cases_examined = float(cases_so_far + pos_in_cycle)
                                    break

                                #Simulated user feedback
                                # User scores shown cases using sim_model + ideal_query
                                # Fully consistent with how goal case was selected
                                # (both use sim_model, both use held-out case's ideal values)
                                shown_scores    = sim_model.compute_similarities(
                                    ideal_query, row_idx=top_pos
                                )
                                best_local      = int(np.argmax(shown_scores))
                                preferred_label = index_arr[top_pos[best_local]]

                                current_query = recommender.receive_feedback(
                                    current_query, recs_df, preferred_label
                                )

                                available_pos = available_pos[
                                    ~np.isin(available_pos, top_pos)
                                ]
                                cases_so_far += top_pos.size

                            results_list.append({
                                "Strategy":       strategy_name,
                                "k":              k,
                                "q":              q_size,
                                "Target_ID":      held_out_dict[id_col] if id_col else held_out_pos,
                                "Run":            _run + 1,
                                "Cases_Examined": cases_examined,
                                "Sim_Cases":      sim_cases,
                                "Is_Win":         cases_examined < sim_cases,
                                "Success":        success,
                                "Sim_Success":    sim_success,
                            })
                            pbar.update(1)

    return pd.DataFrame(results_list)


def _build_noisy_query(start_features, target_dict, numeric_features):
    """
    Random q-subset with symmetric + or - x% noise on numerics, exact values on categoricals.
    Noise simulates realistic user uncertainty — user knows fuel type/brand exactly
    but estimates price and performance approximately.
    McGinty uses exact values; this is an explicit extension documented in the write-up.
    """
    q = Query()
    for f in start_features:
        val = target_dict[f]
        if f in numeric_features:
            try:
                noisy = float(val) * (1 + random.uniform(-0.15, 0.15))
                q.add_positive(f, noisy, weight=1.0)
            except Exception:
                q.add_positive(f, val, weight=1.0)
        else:
            q.add_positive(f, val, weight=1.0)  # categoricals exact
    return q