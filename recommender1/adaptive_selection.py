# adaptive_selection.py
# Implements McGinty & Smyth (2003) Adaptive Selection — Section 3.3
#
# Three methods:
#
#   SIM: pure similarity retrieval, fixed initial query, NO revision
#        strategy-agnostic baseline — identical result regardless of
#        which revision strategy is passed
#
#   DIV: bounded greedy diversity every cycle + query revision
#        uniform diversity enhancement
#
#   AS:  adaptive selection — ReFine or ReFocus based on CP signal
#        + query revision
#
# CP carry logic (AS):
#   Cycle 1: no CP — pure top-k similar
#            user picks X → X = CP
#   Cycle 2+: always [CP] + (k-1) new items
#             user picks new Y → progress → Y = new CP, ReFine
#             user picks CP   → no progress → ReFocus next cycle
#   ReFocus: [CP] + (k-1) SimDissim items
#            SimDissim(c,cp,C') = Sim(c,cp) + avg(1-Sim(c,rejected))
#
# Speed: pairwise matrix precomputed once O(N^2)

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(self, total=None, desc=""):
            self._n = 0; self._total = total; self._desc = desc
            print(f"{desc}: 0/{total}")
        def update(self, n=1):
            self._n += n
            if self._total and self._n % max(1, self._total//20) == 0:
                print(f"  {self._desc}: {self._n}/{self._total} "
                      f"({100*self._n//self._total}%)")
        def __enter__(self): return self
        def __exit__(self, *_): print(f"  {self._desc}: done")

import numpy as np
import pandas as pd
import random

from .engine import Query, ComparisonRecommender


def _build_ideal_query(case_dict, feature_cols):
    q = Query()
    for f in feature_cols:
        val = case_dict.get(f)
        if pd.notna(val):
            q.add_positive(f, val, weight=1.0)
    return q


def _top_k_similar(q_sims, available_pos, k):
    """Return top-k positions by query similarity."""
    top_local = np.argsort(q_sims)[::-1][:min(k, len(available_pos))]
    return available_pos[top_local]


def _refine_with_cp(q_sims, available_pos, pos_to_local,
                    carried_pref_pos, k):
    """
    ReFine: [CP at pos 0] + (k-1) most similar new items.
    CP excluded from the k-1 candidate selection.
    """
    cp_local  = pos_to_local[carried_pref_pos]
    cand_mask = np.array([i for i in range(len(available_pos))
                           if i != cp_local])
    if len(cand_mask) == 0:
        return available_pos[[cp_local]]
    top_local = cand_mask[np.argsort(q_sims[cand_mask])[::-1][:k - 1]]
    return np.concatenate([[carried_pref_pos], available_pos[top_local]])


def _refocus_with_cp(q_sims, pairwise_local, available_pos,
                     pos_to_local, carried_pref_pos,
                     rejected_local_idx, k):
    """
    ReFocus: [CP at pos 0] + (k-1) items by SimDissim.
    McGinty Equation 2:
        SimDissim(c, cp, C') = Sim(c,cp) + avg(1 - Sim(c,rejected_i))
    """
    cp_local  = pos_to_local[carried_pref_pos]
    cand_mask = np.array([i for i in range(len(available_pos))
                           if i != cp_local])
    if len(cand_mask) == 0:
        return available_pos[[cp_local]]

    sim_to_cp = pairwise_local[cand_mask, cp_local]

    if len(rejected_local_idx) > 0:
        dissim_sum = np.zeros(len(cand_mask), dtype=np.float32)
        for r in rejected_local_idx:
            dissim_sum += (1.0 - pairwise_local[cand_mask, r])
        avg_dissim = dissim_sum / len(rejected_local_idx)
    else:
        avg_dissim = np.zeros(len(cand_mask), dtype=np.float32)

    sd_scores = sim_to_cp + avg_dissim
    top_local = cand_mask[np.argsort(sd_scores)[::-1][:k - 1]]
    return np.concatenate([[carried_pref_pos], available_pos[top_local]])


def _bounded_greedy(q_sims, available_pos, pairwise_local, k):
    """
    Bounded greedy diversity — Smyth & McClave (2001).
    Maximises: Sim(c, query) * RelDiv(c, already_selected)
    """
    n         = len(available_pos)
    selected  = []
    remaining = list(range(n))

    for _ in range(min(k, n)):
        if not remaining:
            break
        if not selected:
            best = remaining[int(np.argmax(q_sims[remaining]))]
        else:
            sel_arr = np.array(selected)
            reldiv  = 1.0 - pairwise_local[
                np.ix_(remaining, sel_arr)].mean(axis=1)
            scores  = q_sims[remaining] * reldiv
            best    = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining = [r for r in remaining if r != best]

    return available_pos[selected]


def _run_sim(sim_model, initial_query, available_pos,
             target_pos, k, max_cases):
    """
    SIM — strategy-agnostic baseline.
    Pure similarity retrieval, FIXED initial query (no revision).
    Identical result regardless of which revision strategy is used.
    """
    avail        = available_pos.copy()
    cases_so_far = 0

    while cases_so_far < max_cases:
        if len(avail) == 0:
            break

        # Always score against the ORIGINAL initial query — never revised
        q_sims    = sim_model.compute_similarities(initial_query,
                                                    row_idx=avail)
        top_local = np.argsort(q_sims)[::-1][:k]
        top_pos   = avail[top_local]

        if target_pos in top_pos:
            pos_in_cycle = int(
                np.where(top_pos == target_pos)[0][0]) + 1
            return float(cases_so_far + pos_in_cycle), True

        # No revision — remove shown cases, continue with same query
        avail        = avail[~np.isin(avail, top_pos)]
        cases_so_far += len(top_pos)

    return float(max_cases), False


def _run_interactive(method, sim_model, ideal_q, initial_query,
                     available_pos, target_pos, k, max_cases,
                     index_arr, df, rec, pairwise_matrix):
    """
    AS or DIV — interactive loop with query revision.
    """
    current_query = initial_query.clone()
    avail         = available_pos.copy()
    cases_so_far  = 0
    success       = False

    # AS state
    carried_pref_pos  = None
    use_refocus       = False
    prev_rejected_pos = []

    while cases_so_far < max_cases:
        n_avail = len(avail)
        if n_avail == 0:
            break

        pos_to_local   = {p: i for i, p in enumerate(avail)}
        q_sims         = sim_model.compute_similarities(
            current_query, row_idx=avail)
        pairwise_local = pairwise_matrix[np.ix_(avail, avail)]

        #  Select k cases 
        if method == 'DIV':
            top_pos = _bounded_greedy(q_sims, avail, pairwise_local, k)

        else:  # AS
            if carried_pref_pos is None:
                top_pos = _top_k_similar(q_sims, avail, k)

            elif use_refocus:
                rej_local = [pos_to_local[p]
                             for p in prev_rejected_pos
                             if p in pos_to_local]
                top_pos    = _refocus_with_cp(
                    q_sims, pairwise_local, avail,
                    pos_to_local, carried_pref_pos, rej_local, k)
                use_refocus = False

            else:
                top_pos = _refine_with_cp(
                    q_sims, avail, pos_to_local,
                    carried_pref_pos, k)

        if len(top_pos) == 0:
            break

        #  Check success 
        if target_pos in top_pos:
            pos_in_cycle = int(
                np.where(top_pos == target_pos)[0][0]) + 1
            return float(cases_so_far + pos_in_cycle), True

        #  User picks case most similar to goal 
        recs_df         = df.iloc[top_pos].copy()
        shown_ideal     = sim_model.compute_similarities(
            ideal_q, row_idx=top_pos)
        best_local      = int(np.argmax(shown_ideal))
        preferred_pos   = top_pos[best_local]
        preferred_label = index_arr[preferred_pos]

        #  AS progress detection 
        if method == 'AS':
            picked_cp = (carried_pref_pos is not None
                         and preferred_pos == carried_pref_pos)
            if picked_cp:
                use_refocus       = True
                prev_rejected_pos = [p for p in top_pos
                                     if p != preferred_pos]
            else:
                use_refocus       = False
                prev_rejected_pos = [p for p in top_pos
                                     if p != preferred_pos]
                carried_pref_pos  = preferred_pos

        #  Revise query 
        current_query = rec.receive_feedback(
            current_query, recs_df, preferred_label)

        #  Remove shown cases — keep CP in pool for AS 
        if method == 'AS' and carried_pref_pos is not None:
            non_cp = np.array([p for p in top_pos
                                if p != carried_pref_pos], dtype=int)
            avail = avail[~np.isin(avail, non_cp)]
        else:
            avail = avail[~np.isin(avail, top_pos)]

        cases_so_far += len(top_pos)

    return float(max_cases), False


def run_adaptive_selection_experiment(
    df, id_col,
    feature_cols_numeric, feature_cols_categorical,
    sim_model, strategies,
    n_queries_per_item, k_values, q_values, max_cases,
    seed=7
):
    """
    Compare SIM, DIV and AS.

    SIM: strategy-agnostic — fixed initial query, pure similarity,
         no revision. Identical across all revision strategies.

    DIV: uniform bounded greedy diversity + revision.

    AS:  adaptive selection (ReFine/ReFocus + CP carry) + revision.

    Returns DataFrame with columns:
        Method, k, q, Target_ID, Run,
        Cases_Examined, Sim_Cases, Is_Win, Success
    """
    np.random.seed(seed)
    random.seed(seed)

    feature_cols = feature_cols_numeric + feature_cols_categorical
    N            = len(df)
    target_dicts = df.to_dict(orient='records')

    first_strategy = list(strategies.values())[0]
    recommenders   = {
        k: ComparisonRecommender(df, sim_model, first_strategy)
        for k in k_values
    }

    loo_pos = {
        t: np.array([i for i in range(N) if i != t], dtype=int)
        for t in range(N)
    }

    print("Pre-computing best available cases...")
    best_case_pos = {}
    ideal_queries = {}
    for t in range(N):
        other_pos        = loo_pos[t]
        ideal_q          = _build_ideal_query(target_dicts[t], feature_cols)
        ideal_queries[t] = ideal_q
        scores           = sim_model.compute_similarities(
            ideal_q, row_idx=other_pos)
        best_case_pos[t] = other_pos[int(np.argmax(scores))]
    print("Done.")

    print("Precomputing pairwise similarity matrix...")
    pairwise_matrix = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        pairwise_matrix[i] = sim_model.compute_similarities(ideal_queries[i])
    print("Done.\n")

    results_list = []
    total        = 3 * len(k_values) * len(q_values) * N * n_queries_per_item

    with tqdm(total=total, desc="Adaptive Selection Experiment") as pbar:
        for k in k_values:
            for q_size in q_values:
                for held_out_pos in range(N):
                    held_out_dict  = target_dicts[held_out_pos]
                    base_available = loo_pos[held_out_pos]
                    target_pos     = best_case_pos[held_out_pos]
                    ideal_q        = ideal_queries[held_out_pos]

                    avail_feats = [f for f in feature_cols
                                   if pd.notna(held_out_dict.get(f))]
                    actual_q    = min(q_size, len(avail_feats))

                    for _run in range(n_queries_per_item):

                        # Build noisy initial query
                        feats = np.random.choice(
                            avail_feats, actual_q, replace=False)
                        initial_query = Query()
                        for f in feats:
                            val = held_out_dict[f]
                            if f in feature_cols_numeric:
                                noisy = float(val) * (
                                    1 + random.uniform(-0.20, 0.20))
                                initial_query.add_positive(
                                    f, noisy, weight=1.0)
                            else:
                                initial_query.add_positive(
                                    f, val, weight=1.0)

                        rec       = recommenders[k]
                        index_arr = rec._index_arr

                        #  SIM: strategy-agnostic, run once 
                        # Fixed initial query, no revision
                        # Same result regardless of revision strategy
                        sim_cases, sim_success = _run_sim(
                            sim_model, initial_query,
                            base_available, target_pos,
                            k, max_cases)

                        results_list.append({
                            "Method":         'SIM',
                            "k":              k,
                            "q":              q_size,
                            "Target_ID":      held_out_dict.get(
                                id_col, held_out_pos),
                            "Run":            _run + 1,
                            "Cases_Examined": sim_cases,
                            "Sim_Cases":      sim_cases,
                            "Is_Win":         False,
                            "Success":        sim_success,
                        })
                        pbar.update(1)

                        # AS and DIV: with revision
                        for method in ['AS', 'DIV']:
                            cases_examined, success = _run_interactive(
                                method, sim_model, ideal_q,
                                initial_query, base_available,
                                target_pos, k, max_cases,
                                index_arr, df, rec, pairwise_matrix)

                            results_list.append({
                                "Method":         method,
                                "k":              k,
                                "q":              q_size,
                                "Target_ID":      held_out_dict.get(
                                    id_col, held_out_pos),
                                "Run":            _run + 1,
                                "Cases_Examined": cases_examined,
                                "Sim_Cases":      sim_cases,
                                "Is_Win":         cases_examined < sim_cases,
                                "Success":        success,
                            })
                            pbar.update(1)

    return pd.DataFrame(results_list)