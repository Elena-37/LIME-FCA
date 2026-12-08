import numpy as np
import pandas as pd

from .pattern_structure import ANY

SCORES = ("support", "purity", "weighted_fidelity", "stability", "combo")


def concept_table(lat):
    ctx = lat.ctx
    E = lat.E.astype(float)                    
    is_c = (ctx.y == ctx.c).astype(float)
    w = ctx.w
    size, pos = E.sum(1), E @ is_c
    wpos = E @ (w * is_c)
    w_neg_outside = (w * (1 - is_c)).sum() - E @ (w * (1 - is_c))  
    return pd.DataFrame({
        "concept": np.arange(len(lat)),
        "n": size.astype(int),
        "support": size / ctx.n,
        "purity": pos / size,
        "weighted_purity": wpos / (E @ w),
        "lift": (pos / size) / max(is_c.mean(), 1e-9),
        "weighted_fidelity": (wpos + w_neg_outside) / w.sum(),
        "intent_size": [lat.ps.size(c.intent) for c in lat.concepts],
        "generator_len": [len(c.generator) for c in lat.concepts],
    })


def stability_mc(C, lat, n_samples=40, seed=0):
    A = lat.ctx.codes[C.extent]
    if len(A) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    k = lat.ps.n_num
    sub = rng.random((n_samples, len(A))) < 0.5 
    big = np.iinfo(np.int64).max // 2
    lo = np.where(sub[:, :, None], A[None], big).min(1)
    hi = np.where(sub[:, :, None], A[None], -big).max(1)
    cat = np.where(lo[:, k:] == hi[:, k:], lo[:, k:], ANY)
    same = ((lo[:, :k] == C.intent.lo[:k]).all(1) & (hi[:, :k] == C.intent.hi[:k]).all(1)
            & (cat == C.intent.lo[k:]).all(1) & (sub.sum(1) > 0))
    return float(same.mean())


def add_stability(table, lat, rows, n_samples=40, seed=0):
    table = table.copy()
    if "stability" not in table:
        table["stability"] = np.nan
    for i in rows:
        table.loc[i, "stability"] = stability_mc(lat.concepts[i], lat, n_samples, seed)
    table["combo"] = table["weighted_fidelity"] * table["stability"]
    return table
