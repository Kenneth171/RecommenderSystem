import numpy as np
import pandas as pd


class SimilarityMetric:
    def compute_similarity(self, query, case):
        raise NotImplementedError("Must be implemented by a subclass.")


class WeightedSimilarity(SimilarityMetric):
    """
    Vectorised similarity:
      - numeric:      1 - |query_val - case_val| / dataset_range   (range-normalised)
      - categorical:  exact match (case-insensitive)
      - binary 0/1:   exact match (fast path)

    score = weighted_avg(positive_sims) - mean(negative_sims)

    Range normalisation is stable across revision cycles because the denominator
    (dataset range) never changes regardless of query value — essential for
    multi-cycle comparison-based recommendation.
    """

    def __init__(self, df: pd.DataFrame, numerical_cols, categorical_cols, eps: float = 1e-9):
        self.df      = df
        self.num_cols = list(numerical_cols)
        self.cat_cols = list(categorical_cols)
        self.eps      = eps

        # ── numeric cache ─────────────────────────────────────────────────────
        self.num_idx = {c: i for i, c in enumerate(self.num_cols)}
        if self.num_cols:
            num_df       = df[self.num_cols].apply(pd.to_numeric, errors="coerce")
            self.X_num   = num_df.to_numpy(dtype=np.float32, copy=True)
            mn           = np.nanmin(self.X_num, axis=0)
            mx           = np.nanmax(self.X_num, axis=0)
            rng          = mx - mn
            rng          = np.where(rng == 0, 1.0, rng)
            self.num_rng = rng.astype(np.float32)
        else:
            self.X_num   = None
            self.num_rng = None

        # ── categorical cache (string-coded) ──────────────────────────────────
        self.cat_idx  = {c: i for i, c in enumerate(self.cat_cols)}
        self.cat_maps = {}
        if self.cat_cols:
            cat_arrays = []
            for c in self.cat_cols:
                s       = df[c].astype("string").fillna("").str.strip().str.lower()
                uniques = pd.Index(s.unique())
                mapper  = {v: i for i, v in enumerate(uniques)}
                self.cat_maps[c] = mapper
                codes   = s.map(mapper).fillna(-1).astype("int32").to_numpy()
                cat_arrays.append(codes)
            self.X_cat = np.stack(cat_arrays, axis=1)
        else:
            self.X_cat = None

        # ── binary categorical fast path (0/1 columns like amenities) ─────────
        self.bin_cat_cols = []
        for c in self.cat_cols:
            if not pd.api.types.is_numeric_dtype(df[c]):
                continue
            vals = pd.to_numeric(df[c], errors="coerce")
            u    = pd.unique(vals.dropna())
            if len(u) > 0 and np.all(np.isin(u, [0, 1])):
                self.bin_cat_cols.append(c)

        if self.bin_cat_cols:
            B          = df[self.bin_cat_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32, copy=True)
            self.X_bin = (B > 0.5).astype(np.float32)
            self.bin_idx = {c: i for i, c in enumerate(self.bin_cat_cols)}
        else:
            self.X_bin   = None
            self.bin_idx = {}

    # ── scalar API (kept for compatibility) ───────────────────────────────────
    def compute_similarity(self, query, case):
        sim_pos      = 0.0
        total_weight = 0.0

        for feature, (target_val, weight) in query.positive.items():
            case_val = case.get(feature)
            if case_val is None or pd.isna(case_val):
                continue
            sim           = self._feature_sim(feature, target_val, case_val)
            total_weight += weight
            sim_pos      += weight * sim

        if total_weight > 0:
            sim_pos /= total_weight

        if getattr(query, "negative", None):
            sim_neg   = 0.0
            neg_count = 0
            for feature, target_val in query.negative.items():
                case_val = case.get(feature)
                if case_val is None or pd.isna(case_val):
                    continue
                sim_neg   += self._feature_sim(feature, target_val, case_val)
                neg_count += 1
            if neg_count > 0:
                sim_neg /= neg_count
            return sim_pos - sim_neg

        return sim_pos

    def _feature_sim(self, feature, val1, val2):
        # categorical
        if feature in self.cat_idx:
            return 1.0 if str(val1).strip().lower() == str(val2).strip().lower() else 0.0

        # numeric — range normalised (stable across revision cycles)
        if feature in self.num_idx:
            try:
                x = float(val1)
                y = float(val2)
            except (ValueError, TypeError):
                return 0.0
            j   = self.num_idx[feature]
            sim = 1.0 - abs(x - y) / float(self.num_rng[j] + self.eps)
            return float(max(0.0, sim))

        return 0.0

    # ── vectorised API ────────────────────────────────────────────────────────
    def compute_similarities(self, query, row_idx=None) -> np.ndarray:
        if row_idx is None:
            Xn = self.X_num
            Xc = self.X_cat
            Xb = self.X_bin
        else:
            row_idx = np.asarray(row_idx)
            Xn = None if self.X_num   is None else self.X_num[row_idx]
            Xc = None if self.X_cat   is None else self.X_cat[row_idx]
            Xb = None if self.X_bin   is None else self.X_bin[row_idx]

        if   Xn is not None: n_rows = Xn.shape[0]
        elif Xc is not None: n_rows = Xc.shape[0]
        elif Xb is not None: n_rows = Xb.shape[0]
        else:                return np.zeros(0, dtype=np.float32)

        score_pos = np.zeros(n_rows, dtype=np.float32)
        w_sum     = 0.0

        # ----- positives -----
        for feature, (target_val, weight) in query.positive.items():
            if weight is None:
                continue
            w = float(weight)

            # numeric — range normalised
            if feature in self.num_idx and Xn is not None:
                j = self.num_idx[feature]
                try:
                    t = float(target_val)
                except (ValueError, TypeError):
                    continue
                col   = Xn[:, j]
                valid = ~np.isnan(col)
                sim   = np.zeros(n_rows, dtype=np.float32)
                sim[valid] = 1.0 - (np.abs(col[valid] - t) / (self.num_rng[j] + self.eps))
                np.clip(sim, 0.0, 1.0, out=sim)
                score_pos += w * sim
                w_sum     += w
                continue

            # binary categorical fast path
            if feature in self.bin_idx and Xb is not None:
                j = self.bin_idx[feature]
                try:
                    t = 1.0 if float(target_val) > 0.5 else 0.0
                except Exception:
                    continue
                col        = Xb[:, j]
                sim        = (col == t).astype(np.float32)
                score_pos += w * sim
                w_sum     += w
                continue

            # string-coded categorical
            if feature in self.cat_idx and Xc is not None:
                j    = self.cat_idx[feature]
                t    = str(target_val).strip().lower()
                code = self.cat_maps[feature].get(t, -999999)
                col  = Xc[:, j]
                valid = col != -1
                sim   = np.zeros(n_rows, dtype=np.float32)
                sim[valid] = (col[valid] == code).astype(np.float32)
                score_pos += w * sim
                w_sum     += w
                continue

        if w_sum > 0:
            score_pos /= np.float32(w_sum)
        else:
            score_pos[:] = 0.0

        # ----- negatives -----
        if getattr(query, "negative", None):
            score_neg = np.zeros(n_rows, dtype=np.float32)
            neg_count = 0

            for feature, target_val in query.negative.items():

                # numeric — range normalised
                if feature in self.num_idx and Xn is not None:
                    j = self.num_idx[feature]
                    try:
                        t = float(target_val)
                    except (ValueError, TypeError):
                        continue
                    col   = Xn[:, j]
                    valid = ~np.isnan(col)
                    sim   = np.zeros(n_rows, dtype=np.float32)
                    sim[valid] = 1.0 - (np.abs(col[valid] - t) / (self.num_rng[j] + self.eps))
                    np.clip(sim, 0.0, 1.0, out=sim)
                    score_neg += sim
                    neg_count += 1
                    continue

                # binary categorical fast path
                if feature in self.bin_idx and Xb is not None:
                    j = self.bin_idx[feature]
                    try:
                        t = 1.0 if float(target_val) > 0.5 else 0.0
                    except Exception:
                        continue
                    col        = Xb[:, j]
                    sim        = (col == t).astype(np.float32)
                    score_neg += sim
                    neg_count += 1
                    continue

                # string-coded categorical
                if feature in self.cat_idx and Xc is not None:
                    j    = self.cat_idx[feature]
                    t    = str(target_val).strip().lower()
                    code = self.cat_maps[feature].get(t, -999999)
                    col  = Xc[:, j]
                    valid = col != -1
                    sim   = np.zeros(n_rows, dtype=np.float32)
                    sim[valid] = (col[valid] == code).astype(np.float32)
                    score_neg += sim
                    neg_count += 1
                    continue

            if neg_count > 0:
                score_neg /= np.float32(neg_count)
                return score_pos - score_neg

        return score_pos


class UserTargetSimilarity:
    """
    Scores many df rows against one hidden target across ALL features.
    Used for simulated user preference — unweighted, covers all features,
    range-normalised for consistency with WeightedSimilarity.
    """

    def __init__(self, df: pd.DataFrame, numerical_cols, categorical_cols, eps=1e-9):
        self.num_cols = list(numerical_cols)
        self.cat_cols = list(categorical_cols)
        self.eps      = eps

        self.num_idx = {c: i for i, c in enumerate(self.num_cols)}
        self.cat_idx = {c: i for i, c in enumerate(self.cat_cols)}

        # numeric cache
        if self.num_cols:
            num_df       = df[self.num_cols].apply(pd.to_numeric, errors="coerce")
            self.X_num   = num_df.to_numpy(dtype=np.float32, copy=True)
            mn           = np.nanmin(self.X_num, axis=0)
            mx           = np.nanmax(self.X_num, axis=0)
            rng          = mx - mn
            rng          = np.where(rng == 0, 1.0, rng)
            self.num_rng = rng.astype(np.float32)
        else:
            self.X_num   = None
            self.num_rng = None

        # categorical cache
        self.cat_maps = {}
        if self.cat_cols:
            cat_arrays = []
            for c in self.cat_cols:
                s       = df[c].astype("string").fillna("").str.strip().str.lower()
                uniques = pd.Index(s.unique())
                mapper  = {v: i for i, v in enumerate(uniques)}
                self.cat_maps[c] = mapper
                codes   = s.map(mapper).fillna(-1).astype("int32").to_numpy()
                cat_arrays.append(codes)
            self.X_cat = np.stack(cat_arrays, axis=1)
        else:
            self.X_cat = None

    def sim_case_to_target(self, case: dict, target: dict) -> float:
        total = 0.0
        count = 0
        for f in self.num_cols:
            x = target.get(f)
            y = case.get(f)
            if x is None or y is None or pd.isna(x) or pd.isna(y):
                continue
            try:
                x = float(x)
                y = float(y)
            except Exception:
                continue
            j = self.num_idx[f]
            s = 1.0 - abs(x - y) / (float(self.num_rng[j]) + self.eps)
            total += max(0.0, s)
            count += 1
        for f in self.cat_cols:
            x = target.get(f)
            y = case.get(f)
            if x is None or y is None or pd.isna(x) or pd.isna(y):
                continue
            total += 1.0 if str(x).strip().lower() == str(y).strip().lower() else 0.0
            count += 1
        return total / count if count > 0 else 0.0

    def sim_rows_to_target(self, target: dict, row_idx=None) -> np.ndarray:
        if row_idx is None:
            Xn = self.X_num
            Xc = self.X_cat
        else:
            row_idx = np.asarray(row_idx)
            Xn = None if self.X_num is None else self.X_num[row_idx]
            Xc = None if self.X_cat is None else self.X_cat[row_idx]

        if   Xn is not None: n_rows = Xn.shape[0]
        elif Xc is not None: n_rows = Xc.shape[0]
        else:                return np.zeros(0, dtype=np.float32)

        total = np.zeros(n_rows, dtype=np.float32)
        count = np.zeros(n_rows, dtype=np.float32)

        if Xn is not None:
            for f, j in self.num_idx.items():
                tv = target.get(f)
                if tv is None or pd.isna(tv):
                    continue
                try:
                    t = float(tv)
                except Exception:
                    continue
                col   = Xn[:, j]
                valid = ~np.isnan(col)
                sim   = np.zeros(n_rows, dtype=np.float32)
                sim[valid] = 1.0 - (np.abs(col[valid] - t) / (self.num_rng[j] + self.eps))
                np.clip(sim, 0.0, 1.0, out=sim)
                total += sim
                count += valid.astype(np.float32)

        if Xc is not None:
            for f, j in self.cat_idx.items():
                tv = target.get(f)
                if tv is None or pd.isna(tv):
                    continue
                code  = self.cat_maps[f].get(str(tv).strip().lower(), -999999)
                col   = Xc[:, j]
                valid = col != -1
                sim   = np.zeros(n_rows, dtype=np.float32)
                sim[valid] = (col[valid] == code).astype(np.float32)
                total += sim
                count += valid.astype(np.float32)

        out       = np.zeros(n_rows, dtype=np.float32)
        mask      = count > 0
        out[mask] = total[mask] / count[mask]
        return out