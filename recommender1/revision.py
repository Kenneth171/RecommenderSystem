
import math
class QueryRevisionStrategy:
    def revise(self, current_query, preferred_case, rejected_cases):
        raise NotImplementedError


def _cat_norm(x):
    return str(x).strip().lower()


def _num_bucket(v, bin_width):
    """
    Discretise numeric values into buckets.
    Example: bin_width=500 -> 0..499, 500..999, etc.
    """
    try:
        x = float(v)
    except Exception:
        return None

            
    if not math.isfinite(x):
        return None
        
    if bin_width <= 0:
        return x
    return int(round(x / bin_width))


def _value_equal(feature, a, b, numeric_features, categorical_features, num_bin_widths):
    """
    Equality for revision logic:
    - categorical: exact string match (case-insensitive)
    - numeric: bucket match (discretised)
    """
    if a is None or b is None:
        return False

    if feature in categorical_features:
        return _cat_norm(a) == _cat_norm(b)

    if feature in numeric_features:
        bw = num_bin_widths.get(feature, 0)  # 0 => no bucketing
        ba = _num_bucket(a, bw)
        bb = _num_bucket(b, bw)
        if ba is None or bb is None:
            return False
        return ba == bb

    return a == b


class MLTStrategy(QueryRevisionStrategy):
    def __init__(self, allowed_features, numeric_features=(), categorical_features=(), num_bin_widths=None):
        self.allowed = set(allowed_features)

    def revise(self, current_query, preferred_case, rejected_cases):
        new_query = current_query.clone()
        for feature, value in preferred_case.items():
            if feature not in self.allowed:
                continue
            new_query.positive[feature] = (value, 1.0)  # always 1.0, no history
        return new_query

class PMLTStrategy(QueryRevisionStrategy):
    """
    Partial More-Like-This:
    Add preferred features that are NOT shared with any rejected case.
    Uses discretised numeric equality (bins).
    """
    def __init__(self, allowed_features, numeric_features=(), categorical_features=(), num_bin_widths=None):
        self.allowed = set(allowed_features)
        self.num = set(numeric_features)
        self.cat = set(categorical_features)
        self.num_bin_widths = dict(num_bin_widths or {})

    def revise(self, current_query, preferred_case, rejected_cases):
        new_query = current_query.clone()
        R = rejected_cases or []

        for feature, pref_value in preferred_case.items():
            if feature not in self.allowed:
                continue

            appears_in_rejected = any(
                _value_equal(feature, rej.get(feature), pref_value, self.num, self.cat, self.num_bin_widths)
                for rej in R
            )

            if not appears_in_rejected:
                new_query.positive[feature] = (pref_value, 1.0)  # strong constraint
        return new_query

class WMLTStrategy(QueryRevisionStrategy):
    def __init__(self, allowed_features, numeric_features=(), categorical_features=(), num_bin_widths=None):
        self.allowed       = set(allowed_features)
        self.num           = set(numeric_features)
        self.cat           = set(categorical_features)
        self.num_bin_widths = dict(num_bin_widths or {})

    def revise(self, current_query, preferred_case, rejected_cases):
        new_query = current_query.clone()
        R = rejected_cases or []
        n = len(R)

        for feature, pref_value in preferred_case.items():
            if feature not in self.allowed:
                continue

            if n == 0:
                weight = 1.0
            else:
                different = sum(
                    1 for rej in R
                    if feature in rej and not _value_equal(
                        feature, rej[feature], pref_value,
                        self.num, self.cat, self.num_bin_widths
                    )
                )
                weight = different / n

            if weight > 0:  # skip zero-weight only
                new_query.positive[feature] = (pref_value, weight)

        return new_query


class LLTStrategy(QueryRevisionStrategy):
    def __init__(self, allowed_features, numeric_features=(), categorical_features=(), num_bin_widths=None):
        self.allowed        = set(allowed_features)
        self.num            = set(numeric_features)
        self.cat            = set(categorical_features)
        self.num_bin_widths = dict(num_bin_widths or {})

    def revise(self, current_query, preferred_case, rejected_cases):
        new_query = current_query.clone()
        R = rejected_cases or []

        if len(R) == 0:
            return new_query

        for feature, pref_value in preferred_case.items():
            if feature not in self.allowed:
                continue
            rej_vals = [rej[feature] for rej in R if feature in rej]
            if len(rej_vals) == 0:
                continue
            if all(_value_equal(feature, rv, rej_vals[0],
                                self.num, self.cat, self.num_bin_widths)
                   for rv in rej_vals):
                if not _value_equal(feature, rej_vals[0], pref_value,
                                    self.num, self.cat, self.num_bin_widths):
                    new_query.add_negative(feature, rej_vals[0])

        return new_query


class MLT_LLTStrategy(QueryRevisionStrategy):
    def __init__(self, allowed_features, numeric_features=(), categorical_features=(), num_bin_widths=None):
        self.pmlt = PMLTStrategy(allowed_features, numeric_features,  # ← PMLT not MLT
                                 categorical_features, num_bin_widths)
        self.llt  = LLTStrategy(allowed_features, numeric_features,
                                categorical_features, num_bin_widths)

    def revise(self, current_query, preferred_case, rejected_cases):
        q = self.pmlt.revise(current_query, preferred_case, rejected_cases)
        q = self.llt.revise(q, preferred_case, rejected_cases)
        return q

