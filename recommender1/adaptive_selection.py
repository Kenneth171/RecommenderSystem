
# recommendation with preference-based feedback.
#
# Three methods compared:
#   SIM  — pure similarity baseline (single-shot rank, no cycling)
#   DIV  — uniform bounded greedy diversity every cycle
#   AS   — adaptive selection (ReFine/ReFocus based on carried preference)
#
# Extension: carried preference (CP) limited to one carry per session.

# Speed optimisation: pairwise similarity matrix precomputed once upfront,
# making _bounded_greedy O(1) per call instead of O(N*k).

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(self, total=None, desc=""):
            self._n     = 0
            self._total = total
            self._desc  = desc
            print(f"{desc}: 0/{total}")
        def update(self, n=1):
            self._n += n
            if self._total and self._n % max(1, self._total // 20) == 0:
                pct = 100 * self._n // self._total
                print(f"  {self._desc}: {self._n}/{self._total} ({pct}%)")
        def __enter__(self):  return self
        def __exit__(self, *_): print(f"  {self._desc}: done")

import numpy as np
import pandas as pd
import random

from .engine import Query, ComparisonRecommender


def _build_ideal_query(case_dict, feature_cols, num_idx, cat_idx):
    """Build a full exact query from a case dictionary."""
    q = Query()
    for f in feature_cols:
        val = case_dict.get(f)
        if pd.notna(val):
            q.add_positive(f, val, weight=1.0)
    return q


def _bounded_greedy_fast(query_sims, available_local_idx,
                         pairwise_local, k):
    n         = len(available_local_idx)
    selected  = []
    remaining = list(range(n))

    for _ in range(min(k, n)):
        if not remaining:
            break
        if not selected:
            scores = query_sims[remaining]
        else:
            sel_arr = np.array(selected)
            # RelDiv(c, selected) = mean(1 - sim(c, s) for s in selected)
            reldiv  = 1.0 - pairwise_local[np.ix_(remaining, sel_arr)].mean(
                axis=1)
            scores  = query_sims[remaining] * reldiv

        best    = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining = [r for r in remaining if r != best]

    return selected


def _simdissim_scores_fast(pref_local_idx, rejected_local_idx,
                           candidate_local_idx, pairwise_local, k):
    """
    Equation 2 from McGinty & Smyth (2003) using precomputed pairwise matrix.

    SimDissim(c, cp, C') = (Sim(c,cp) + sum(1-Sim(c,ci) for ci in C')) / k
    """
    n_cand      = len(candidate_local_idx)
    sim_to_pref = pairwise_local[candidate_local_idx, pref_local_idx]

    dissim_sum  = np.zeros(n_cand, dtype=np.float32)
    for rej_idx in rejected_local_idx:
        dissim_sum += (1.0 - pairwise_local[candidate_local_idx, rej_idx])

    return (sim_to_pref + dissim_sum) / float(k)


def run_adaptive_selection_experiment(
    df, id_col,
    feature_cols_numeric, feature_cols_categorical,
    sim_model, strategies,
    n_queries_per_item, k_values, q_values, max_cases,
    seed=7
):
    """
    Run Adaptive Selection experiment comparing SIM, DIV and AS.

    Returns a DataFrame with columns:
        Method, k, q, Target_ID, Run,
        Cases_Examined, Sim_Cases, Is_Win, Success
    """
    np.random.seed(seed)
    random.seed(seed)

    feature_cols = feature_cols_numeric + feature_cols_categorical
    N            = len(df)
    target_dicts = df.to_dict(orient='records')

    # One recommender per k 
    first_strategy = list(strategies.values())[0]
    recommenders   = {
        k: ComparisonRecommender(df, sim_model, first_strategy)
        for k in k_values
    }

    # Pre cache leave-one-out positions
    loo_pos = {
        t: np.array([i for i in range(N) if i != t], dtype=int)
        for t in range(N)
    }

    # Pre compute ideal queries and best available cases
    print("Pre-computing best available cases...")
    best_case_pos = {}
    ideal_queries = {}
    for t in range(N):
        other_pos   = loo_pos[t]
        target_dict = target_dicts[t]
        ideal_q     = _build_ideal_query(target_dict, feature_cols,
                                         sim_model.num_idx, sim_model.cat_idx)
        ideal_queries[t]  = ideal_q
        scores            = sim_model.compute_similarities(ideal_q,
                                                           row_idx=other_pos)
        best_case_pos[t]  = other_pos[int(np.argmax(scores))]
    print("Done.")
)
    print("Precomputing pairwise similarity matrix (this takes ~30s)...")
    pairwise_matrix = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        pairwise_matrix[i] = sim_model.compute_similarities(ideal_queries[i])
    print("Done.\n")

    results_list = []
    total        = 2 * len(k_values) * len(q_values) * N * n_queries_per_item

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
                        feats = np.random.choice(avail_feats, actual_q,
                                                  replace=False)
                        initial_query = Query()
                        for f in feats:
                            val = held_out_dict[f]
                            if f in feature_cols_numeric:
                                noisy = float(val) * (
                                    1 + random.uniform(-0.20, 0.20))
                                initial_query.add_positive(f, noisy,
                                                           weight=1.0)
                            else:
                                initial_query.add_positive(f, val,
                                                           weight=1.0)

                        # SIM baseline: single-shot rank of goal case
                        all_scores   = sim_model.compute_similarities(
                            initial_query)
                        other_scores = all_scores[base_available]
                        target_score = all_scores[target_pos]
                        num_higher   = int(np.sum(
                            other_scores > target_score + 1e-6))
                        num_tied     = int(np.sum(
                            np.abs(other_scores - target_score) <= 1e-6))
                        sim_rank     = num_higher + (num_tied + 1) / 2.0
                        sim_cases    = float(min(sim_rank, max_cases))

                        # Run AS and DIV
                        for method in ['AS', 'DIV']:
                            rec           = recommenders[k]
                            index_arr     = rec._index_arr
                            current_query = initial_query.clone()
                            available_pos = base_available.copy()
                            cases_so_far  = 0
                            success       = False
                            cases_examined = float(max_cases)

                            # AS-specific state
                            carried_pref_pos  = None
                            cp_carry_count    = 0
                            use_diversity     = False
                            prev_rejected_pos = []

                            while cases_so_far < max_cases:
                                n_avail = len(available_pos)
                                if n_avail == 0:
                                    break

                                # Local index mapping: available_pos → 0..n_avail
                                pos_to_local = {
                                    p: i for i, p in enumerate(available_pos)
                                }

                                # Query similarities for available cases
                                q_sims = sim_model.compute_similarities(
                                    current_query, row_idx=available_pos)

                                # Pairwise submatrix for available cases
                                pairwise_local = pairwise_matrix[
                                    np.ix_(available_pos, available_pos)]

                                if method == 'AS' and use_diversity \
                                        and carried_pref_pos is not None \
                                        and len(prev_rejected_pos) > 0 \
                                        and carried_pref_pos in pos_to_local:

                                    # ReFocus: SimDissim on k-1 candidates
                                    cp_local  = pos_to_local[carried_pref_pos]
                                    rej_local = [pos_to_local[p]
                                                 for p in prev_rejected_pos
                                                 if p in pos_to_local]
                                    cand_mask = np.array([
                                        i for i, p in enumerate(available_pos)
                                        if p != carried_pref_pos
                                    ])
                                    if len(cand_mask) == 0:
                                        break

                                    sd_scores  = _simdissim_scores_fast(
                                        cp_local, rej_local,
                                        cand_mask, pairwise_local, k)
                                    top_local  = cand_mask[
                                        np.argsort(sd_scores)[::-1][:k - 1]]
                                    top_pos    = np.concatenate(
                                        [[carried_pref_pos],
                                         available_pos[top_local]])

                                else:
                                    if method == 'DIV':
                                        # Uniform bounded greedy
                                        sel_local = _bounded_greedy_fast(
                                            q_sims,
                                            np.arange(n_avail),
                                            pairwise_local, k)
                                        top_pos   = available_pos[sel_local]

                                    else:
                                        # ReFine: pure similarity
                                        top_local = np.argsort(q_sims)[::-1][:k]
                                        top_pos   = available_pos[top_local]

                                    # AS: inject CP if exists and not yet
                                    # carried more than once
                                    if method == 'AS' \
                                            and carried_pref_pos is not None \
                                            and cp_carry_count < 1 \
                                            and carried_pref_pos \
                                            not in top_pos \
                                            and carried_pref_pos \
                                            in available_pos:
                                        top_pos = np.concatenate(
                                            [top_pos[:-1],
                                             [carried_pref_pos]])

                                if len(top_pos) == 0:
                                    break

                                # Build recs_df for receive_feedback
                                recs_df = df.iloc[top_pos].copy()

                                # Check success
                                if target_pos in top_pos:
                                    success       = True
                                    pos_in_cycle  = int(
                                        np.where(top_pos == target_pos)[0][0]
                                    ) + 1
                                    cases_examined = float(
                                        cases_so_far + pos_in_cycle)
                                    break

                                # User picks case most similar to goal
                                shown_ideal = sim_model.compute_similarities(
                                    ideal_q, row_idx=top_pos)
                                best_local      = int(np.argmax(shown_ideal))
                                preferred_pos   = top_pos[best_local]
                                preferred_label = index_arr[preferred_pos]

                                if method == 'AS':
                                    picked_cp = (
                                        carried_pref_pos is not None
                                        and preferred_pos == carried_pref_pos
                                    )
                                    if picked_cp:
                                        # No progress → ReFocus next cycle
                                        use_diversity     = True
                                        cp_carry_count   += 1
                                        prev_rejected_pos = [
                                            p for p in top_pos
                                            if p != preferred_pos
                                        ]
                                    else:
                                        # Progress → ReFine next cycle
                                        use_diversity     = False
                                        cp_carry_count    = 0
                                        prev_rejected_pos = [
                                            p for p in top_pos
                                            if p != preferred_pos
                                        ]
                                        carried_pref_pos  = preferred_pos

                                # Revise query
                                current_query = rec.receive_feedback(
                                    current_query, recs_df, preferred_label)
                                available_pos = available_pos[
                                    ~np.isin(available_pos, top_pos)]
                                cases_so_far += len(top_pos)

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