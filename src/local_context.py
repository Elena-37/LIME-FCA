import pandas as pd

from .perturbation import generate_neighborhood

class LocalContext:

    def __init__(self, x, Z, codes, proba, w, strategy, seed):
        self.x = x
        self.Z = Z
        self.codes = codes
        self.proba = proba
        self.y = (proba >= 0.5).astype(int) 
        self.w = w
        self.c = int(self.y[0]) 
        self.strategy = strategy
        self.seed = seed
        self.n = len(Z)
        self.x_codes = codes[0]

    def class_share(self):
        return float((self.y == self.c).mean())


def build_local_context(x, blackbox, space, ps, strategy="gaussian", n=1500, seed=0, **kw):
    Z = generate_neighborhood(x, space, strategy=strategy, n=n, seed=seed, **kw)
    return LocalContext(x, Z, ps.delta(Z), blackbox.proba(Z), space.weights(x, Z), strategy, seed)


def to_formal_context(ctx, ps):
    cols = {}
    for j, f in enumerate(ps.features):
        cj = ctx.codes[:, j]
        if j < ps.n_num:
            m = ps.n_bins[j] - 1
            for k in range(m):
                cols[ps.render_condition(j, 0, k)] = cj <= k
            for k in range(1, m + 1):
                cols[ps.render_condition(j, k, m)] = cj >= k
        else:
            for v, name in enumerate(ps.categories[f]):
                cols[f"{f} = {name}"] = cj == v
    K = pd.DataFrame(cols).astype(int)
    K.index = ["x"] + [f"z{i}" for i in range(1, len(K))]
    return K
