import numpy as np
import pandas as pd

from .data import CATEGORICAL, INTEGER_FEATURES, NUMERIC

STRATEGIES = ("gaussian", "knn", "interpolation")


class FeatureSpace:
    def __init__(self, X_train):
        self.X_train = X_train.reset_index(drop=True)
        num = X_train[NUMERIC]
        self.std = num.std().replace(0, 1.0)
        self.lo = num.min()
        self.hi = num.quantile(0.995)
        self.q90 = num.quantile(0.9)
        self.freq = {f: X_train[f].value_counts(normalize=True)
                     for f in CATEGORICAL + INTEGER_FEATURES}
        self.kernel_width = 0.75 * np.sqrt(len(NUMERIC) + len(CATEGORICAL))
        self.train_num = (num / self.std).to_numpy()
        self.train_cat = X_train[CATEGORICAL].to_numpy()

    def distance(self, x, Z):
        dn = ((Z[NUMERIC] - x[NUMERIC]) / self.std).to_numpy(dtype=float)
        dc = Z[CATEGORICAL].to_numpy() != x[CATEGORICAL].to_numpy()
        return np.sqrt((dn ** 2).sum(1) + dc.sum(1))

    def weights(self, x, Z):
        d = self.distance(x, Z)
        return np.exp(-(d ** 2) / self.kernel_width ** 2)

    def nearest_train(self, x, k):
        xn = (x[NUMERIC] / self.std).to_numpy(dtype=float)
        dn = ((self.train_num - xn) ** 2).sum(1)
        dc = (self.train_cat != x[CATEGORICAL].to_numpy()).sum(1)
        idx = np.argsort(dn + dc, kind="stable")[:k]
        return self.X_train.iloc[idx]

    def make_valid(self, Z, x):
        Z = Z.copy()
        for f in NUMERIC:
            Z[f] = Z[f].clip(min(self.lo[f], x[f]), max(self.hi[f], x[f]))
            Z[f] = Z[f].round().astype(int) if f in INTEGER_FEATURES else Z[f].round(2)
        return Z

    def resample(self, Z, f, rng, p):
        change = rng.random(len(Z)) < p
        freq = self.freq[f]
        Z.loc[change, f] = rng.choice(freq.index.to_numpy(), size=change.sum(), p=freq.to_numpy())


def gaussian(x, space, m, rng, scale, p_cat):
    Z = pd.DataFrame([x] * m).reset_index(drop=True)
    sd = scale * space.std
    discrete = [f for f in INTEGER_FEATURES if sd[f] < 0.5 or space.q90[f] <= 1]
    cont = [f for f in NUMERIC if f not in discrete]
    Z[cont] = Z[cont].astype(float) + rng.normal(0.0, 1.0, size=(m, len(cont))) * sd[cont].to_numpy()
    for f in discrete:
        Z[f] = Z[f].astype(float)
        space.resample(Z, f, rng, p_cat)
    for f in CATEGORICAL:
        space.resample(Z, f, rng, p_cat)
    return space.make_valid(Z, x)


def knn(x, space, m, rng):
    pool = space.nearest_train(x, 2 * m)
    return pool.sample(n=m, replace=False, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def interpolation(x, space, m, rng):
    pool = space.nearest_train(x, 2 * m).reset_index(drop=True)
    nb = pool.iloc[rng.integers(0, len(pool), size=m)].reset_index(drop=True)
    t = rng.random(m)
    Z = nb.copy()
    Z[NUMERIC] = (x[NUMERIC].to_numpy(dtype=float) * (1 - t[:, None])
                  + nb[NUMERIC].to_numpy(dtype=float) * t[:, None])
    for f in CATEGORICAL:
        keep_x = rng.random(m) > t
        Z.loc[keep_x, f] = x[f]
    return space.make_valid(Z, x)


def generate_neighborhood(x, space, strategy="gaussian", n=1500, seed=0,
                          include_x=True, scale=0.5, p_cat=0.25):
    rng = np.random.default_rng(seed)
    m = n - 1 if include_x else n

    if strategy == "gaussian":
        Z = gaussian(x, space, m, rng, scale, p_cat)
    elif strategy == "knn":
        Z = knn(x, space, m, rng)
    elif strategy == "interpolation":
        Z = interpolation(x, space, m, rng)
    else:
        raise ValueError(f"unknown strategy {strategy}; use one of {STRATEGIES}")

    if include_x:
        Z = pd.concat([pd.DataFrame([x]), Z], ignore_index=True)
    Z[INTEGER_FEATURES] = Z[INTEGER_FEATURES].astype(int)
    Z["adr"] = Z["adr"].astype(float)
    return Z.reset_index(drop=True)