import numpy as np
import pandas as pd

from .data import CATEGORICAL, INTEGER_FEATURES, NUMERIC

ANY = -1


class Description:
    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi


class IntervalPatternStructure:
    def __init__(self, X_train, n_quantile_bins=5, max_exact=12):
        self.features = NUMERIC + CATEGORICAL
        self.n_num = len(NUMERIC)
        self.thresholds = {}
        for f in NUMERIC:
            col = X_train[f]
            if col.nunique() <= max_exact or (f in INTEGER_FEATURES and col.quantile(0.9) <= 3):
                t = np.arange(1, max(int(col.quantile(0.99)), 1) + 1)
            else:
                qs = np.linspace(0, 1, n_quantile_bins + 1)[1:-1]
                t = np.unique(np.round(col.quantile(qs).to_numpy()))
            self.thresholds[f] = t.astype(float)
        self.categories = {f: sorted(X_train[f].astype(str).unique()) for f in CATEGORICAL}
        self.n_bins = np.array([len(self.thresholds[f]) + 1 for f in NUMERIC]
                               + [len(self.categories[f]) for f in CATEGORICAL])

    def bin_of(self, f, values):
        return np.searchsorted(self.thresholds[f], np.asarray(values, dtype=float), side="right")

    def delta(self, Z):
        cols = [self.bin_of(f, Z[f]) for f in NUMERIC]
        for f in CATEGORICAL:
            mapping = {v: i for i, v in enumerate(self.categories[f])}
            cols.append(Z[f].astype(str).map(mapping).fillna(ANY).astype(int).to_numpy())
        return np.stack(cols, axis=1)

    def meet(self, codes):
        lo, hi = codes.min(0).copy(), codes.max(0).copy()
        k = self.n_num
        differ = lo[k:] != hi[k:]
        lo[k:][differ] = ANY
        hi[k:][differ] = ANY
        return Description(lo, hi)

    def top(self):
        lo = np.zeros(len(self.features), dtype=int)
        hi = self.n_bins - 1
        lo[self.n_num:] = ANY
        hi[self.n_num:] = ANY
        return Description(lo, hi)

    def extent(self, d, codes):
        k = self.n_num
        ok_num = ((codes[:, :k] >= d.lo[:k]) & (codes[:, :k] <= d.hi[:k])).all(1)
        ok_cat = ((d.lo[k:] == ANY) | (codes[:, k:] == d.lo[k:])).all(1)
        return ok_num & ok_cat

    def is_constrained(self, d):
        k = self.n_num
        num = (d.lo[:k] > 0) | (d.hi[:k] < self.n_bins[:k] - 1)
        return np.concatenate([num, d.lo[k:] != ANY])

    def size(self, d):
        return int(self.is_constrained(d).sum())

    def render_condition(self, j, lo, hi):
        f = self.features[j]
        if j >= self.n_num:
            return None if lo == ANY else f"{f} = {self.categories[f][lo]}"
        t = self.thresholds[f]
        if lo == 0 and hi == len(t):
            return None
        if f in INTEGER_FEATURES:
            a = int(t[lo - 1]) if lo > 0 else None
            b = int(t[hi]) - 1 if hi < len(t) else None
            if a is None:
                return f"{f} ≤ {b}"
            if b is None:
                return f"{f} ≥ {a}"
            return f"{f} = {a}" if a == b else f"{f} ∈ [{a}, {b}]"
        a = f"{t[lo - 1]:g}" if lo > 0 else None
        b = f"{t[hi]:g}" if hi < len(t) else None
        if a is None:
            return f"{f} < {b}"
        if b is None:
            return f"{f} ≥ {a}"
        return f"{a} ≤ {f} < {b}"

    def render(self, d):
        conds = [self.render_condition(j, int(d.lo[j]), int(d.hi[j])) for j in range(len(self.features))]
        return [s for s in conds if s]

    def bin_ranges(self):
        rows = [{"feature": f, "bin": b, "range": self.render_condition(j, b, b)}
                for j, f in enumerate(NUMERIC) for b in range(self.n_bins[j])]
        return pd.DataFrame(rows)

    def representative_value(self, X_train, f, b):
        vals = X_train[f].to_numpy()[self.bin_of(f, X_train[f]) == b]
        if len(vals) == 0:
            return None
        v = float(np.median(vals))
        return int(round(v)) if f in INTEGER_FEATURES else round(v, 2)
