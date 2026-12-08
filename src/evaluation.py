import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, FEATURES
from .local_context import build_local_context

EVAL_SEED_OFFSET = 10_000


def fidelity(pred, y, w=None):
    agree = (np.asarray(pred) == np.asarray(y)).astype(float)
    return float(agree.mean() if w is None else (agree * w).sum() / w.sum())


def eval_context(explainer, x, seed, strategy=None):
    return build_local_context(x, explainer.bb, explainer.space, explainer.ps,
                               strategy=strategy or explainer.cfg.strategy,
                               n=explainer.cfg.n_samples, seed=seed + EVAL_SEED_OFFSET)


def evaluate_explanation(explainer, expl, ev):
    pred = explainer.predict(expl, ev.Z)
    is_c = ev.y == expl.c
    covered = pred == expl.c
    lat, T = expl.lattice, expl.model.table
    feats = {lat.ps.features[j] for C in expl.concepts() for j in np.where(lat.ps.is_constrained(C.intent))[0]}
    avg = lambda col: 0.0 if expl.failed else float(np.mean([T.loc[i, col] for i in expl.selected]))
    return {
        "fidelity": fidelity(pred, ev.y),
        "weighted_fidelity": fidelity(pred, ev.y, ev.w),
        "coverage": float(covered[is_c].mean()) if is_c.any() else np.nan, 
        "precision": float(is_c[covered].mean()) if covered.any() else np.nan, 
        "baseline_const": float(is_c.mean()),                                
        "n_concepts": 0 if expl.failed else len(expl.selected),
        "avg_intent_size": avg("intent_size"),
        "avg_rule_len": avg("generator_len"),
        "n_features_used": len(feats),
        "lattice_size": len(lat),
        "failed": expl.failed,
    }


class LimeStyle:

    def __init__(self, ctx, ps, K=5):
        self.ps, self.c, self.x_codes = ps, ctx.c, ctx.x_codes
        Xr = self.represent(ctx.Z)
        target = ctx.proba if ctx.c == 1 else 1 - ctx.proba
        full = Ridge(alpha=1.0).fit(Xr, target, sample_weight=ctx.w)
        self.top = np.argsort(-np.abs(full.coef_))[:K]
        self.model = Ridge(alpha=1.0).fit(Xr[:, self.top], target, sample_weight=ctx.w)

    def represent(self, Z):
        return (self.ps.delta(Z) == self.x_codes[None, :]).astype(float)

    def predict(self, Z):
        p_c = self.model.predict(self.represent(Z)[:, self.top])
        return np.where(p_c >= 0.5, self.c, 1 - self.c)

    def weights_table(self, x):
        rows = []
        for j, wgt in zip(self.top, self.model.coef_):
            f = self.ps.features[j]
            name = f"{f} = {x[f]} (same bin)" if j < self.ps.n_num else f"{f} = {x[f]}"
            rows.append({"feature": name, "weight": round(float(wgt), 3)})
        return pd.DataFrame(rows).sort_values("weight", key=np.abs, ascending=False)


class LocalTree:

    def __init__(self, ctx, max_depth=3, seed=0):
        Xd = self.encode(ctx.Z)
        self.columns = Xd.columns
        self.tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        self.tree.fit(Xd, ctx.y, sample_weight=ctx.w)
        self.n_leaves = int(self.tree.get_n_leaves())
        used = {self.columns[i] for i in self.tree.tree_.feature if i >= 0}
        self.n_features_used = len({f for f in FEATURES for col in used
                                    if col == f or col.startswith(f + "_")})

    def encode(self, Z):
        return pd.get_dummies(Z[FEATURES], columns=CATEGORICAL)

    def predict(self, Z):
        return self.tree.predict(self.encode(Z).reindex(columns=self.columns, fill_value=0))


def compare_methods(explainer, expl, ev, K=5):
    ctx = expl.model.ctx
    m = evaluate_explanation(explainer, expl, ev)
    lime, tree = LimeStyle(ctx, explainer.ps, K=K), LocalTree(ctx)
    x_row = ctx.Z.iloc[[0]]
    methods = [
        ("PS-LIME", lambda Z: explainer.predict(expl, Z),
         f"{m['n_concepts']} concept(s), ~{m['avg_rule_len']:.0f} conditions", m["n_features_used"]),
        (f"LIME (K={K})", lime.predict, f"{K} weights", K),
        ("Local tree (depth 3)", tree.predict, f"{tree.n_leaves} leaves", tree.n_features_used),
        ("Constant f(x)", lambda Z: np.full(len(Z), expl.c), "0", 0),
    ]
    rows = []
    for name, predict, size, n_feats in methods:
        pred = predict(ev.Z)
        rows.append({"method": name, "fidelity": fidelity(pred, ev.y),
                     "weighted_fidelity": fidelity(pred, ev.y, ev.w), "size": size,
                     "features_used": n_feats, "correct on x": int(predict(x_row)[0]) == expl.c})
    return pd.DataFrame(rows)


def official_lime(bb, X_train, x, num_features=5, seed=0):
    from lime.lime_tabular import LimeTabularExplainer
    cats = {f: sorted(X_train[f].unique()) for f in CATEGORICAL}

    def encode(D):
        A = D[FEATURES].copy()
        for f in CATEGORICAL:
            A[f] = A[f].map({v: i for i, v in enumerate(cats[f])})
        return A.to_numpy(dtype=float)

    def predict_fn(A):
        D = pd.DataFrame(A, columns=FEATURES)
        for f in CATEGORICAL:
            D[f] = D[f].round().astype(int).clip(0, len(cats[f]) - 1).map(dict(enumerate(cats[f])))
        p = bb.proba(D)
        return np.column_stack([1 - p, p])

    cat_idx = [FEATURES.index(f) for f in CATEGORICAL]
    exp = LimeTabularExplainer(encode(X_train.sample(5000, random_state=seed)), feature_names=FEATURES,
                               categorical_features=cat_idx,
                               categorical_names={i: cats[f] for i, f in zip(cat_idx, CATEGORICAL)},
                               class_names=["no cancel", "cancel"], discretize_continuous=True,
                               random_state=seed)
    e = exp.explain_instance(encode(pd.DataFrame([x]))[0], predict_fn, num_features=num_features, labels=(1,))
    return pd.DataFrame(e.as_list(label=1), columns=["condition (LIME)", "effect on P(cancel)"]), e.score


def key_features(expl):
    if expl.failed:
        return set()
    return {expl.lattice.ps.features[j] for C in expl.concepts() for j, _, _ in C.generator}


def mean_jaccard(sets):
    pairs = list(itertools.combinations(sets, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in pairs]))


def stability_over_seeds(explainer, x, seeds=(0, 1, 2, 3, 4), **select_kw):
    rows, ok_sets = [], []
    for s in seeds:
        lm = explainer.build(x, seed=s)
        expl = explainer.select(lm, **select_kw)
        m = evaluate_explanation(explainer, expl, eval_context(explainer, x, s))
        kf = key_features(expl)
        if not expl.failed:                
            ok_sets.append(kf)
        rows.append({"seed": s, "key_features": ", ".join(sorted(kf)) or "—",
                     "rules": " | ".join(lm.lattice.generator_text(C) for C in expl.concepts()),
                     "fidelity": m["fidelity"], "failed": expl.failed,
                     "class": expl.c, "lattice_size": m["lattice_size"]})
    df = pd.DataFrame(rows)
    summary = {
        "mean_jaccard_key_features": mean_jaccard(ok_sets),
        "core_features": ", ".join(sorted(set.intersection(*ok_sets))) if ok_sets else "—",  # есть во ВСЕХ
        "fidelity_mean": float(df["fidelity"].mean()), "fidelity_std": float(df["fidelity"].std()),
        "class_stable": bool(df["class"].nunique() == 1),
        "failed_runs": int(df["failed"].sum()),
        "lattice_size_mean": float(df["lattice_size"].mean()),
        "lattice_size_cv": float(df["lattice_size"].std() / df["lattice_size"].mean()),
    }
    return df, summary


def single_changes(x, ps, X_train):
    xc = ps.delta(pd.DataFrame([x]))[0]
    out = []
    for j, f in enumerate(ps.features):
        if j < ps.n_num:
            for b in range(ps.n_bins[j]):
                v = ps.representative_value(X_train, f, b) if b != xc[j] else None
                if v is not None:
                    out.append((f, v, abs(int(b) - int(xc[j]))))
        else:
            out += [(f, v, 1) for v in ps.categories[f] if v != x[f]]
    return out


def proba_after_changes(bb, x, changes_list):
    Z = pd.DataFrame([x] * len(changes_list)).reset_index(drop=True)
    for k, changes in enumerate(changes_list):
        for f, v in changes:
            Z.at[k, f] = v
    return bb.proba(Z) if len(Z) else np.array([])


def counterfactuals(bb, x, ps, X_train, max_pairs=15):
    c = int(bb.predict(pd.DataFrame([x]))[0])
    singles = single_changes(x, ps, X_train)
    p = proba_after_changes(bb, x, [[(f, v)] for f, v, _ in singles])
    rows = [{"change": f"{f}: {x[f]} → {v}", "n_changes": 1, "bin_shift": d,
             "P(cancel)": round(float(pk), 3)}
            for (f, v, d), pk in zip(singles, p) if int(pk >= 0.5) != c]
    if not rows:
        pairs = [(a, b) for a, b in itertools.combinations(singles, 2) if a[0] != b[0]]
        p = proba_after_changes(bb, x, [[a[:2], b[:2]] for a, b in pairs])
        rows = [{"change": f"{a[0]}: {x[a[0]]} → {a[1]};  {b[0]}: {x[b[0]]} → {b[1]}",
                 "n_changes": 2, "bin_shift": a[2] + b[2], "P(cancel)": round(float(pk), 3)}
                for (a, b), pk in zip(pairs, p) if int(pk >= 0.5) != c]
    df = pd.DataFrame(rows)
    if len(df):
        df["_margin"] = (df["P(cancel)"] - 0.5).abs()
        df = (df.sort_values(["n_changes", "bin_shift", "_margin"], ascending=[True, True, False])
                .drop(columns="_margin").head(max_pairs))
    return df


def alterfactuals(bb, x, ps, X_train):
    c = int(bb.predict(pd.DataFrame([x]))[0])
    singles = single_changes(x, ps, X_train)
    df = pd.DataFrame({"feature": [f for f, _, _ in singles],
                       "P": proba_after_changes(bb, x, [[(f, v)] for f, v, _ in singles])})
    df["same"] = (df["P"] >= 0.5).astype(int) == c
    out = df.groupby("feature", sort=False).agg(**{
        "n_values": ("P", "size"), "n_same_prediction": ("same", "sum"),
        "P(cancel) min": ("P", "min"), "P(cancel) max": ("P", "max")}).reset_index()
    out[["P(cancel) min", "P(cancel) max"]] = out[["P(cancel) min", "P(cancel) max"]].round(3)
    out["free"] = out["n_values"] == out["n_same_prediction"]
    return out.sort_values(["free", "P(cancel) max"], ascending=[False, True])


def rule_mask(ps, ctx, conditions):
    d = ps.top()
    for j, lo, hi in conditions:
        d.lo[j], d.hi[j] = lo, hi
    return ps.extent(d, ctx.codes)


def lattice_alterfactuals(expl, alpha=None):
    alpha = expl.alpha if alpha is None else alpha
    lat, ctx = expl.lattice, expl.model.ctx
    rows = []
    for i in expl.selected:
        gen = lat.concepts[i].generator
        for k, (j, lo, hi) in enumerate(gen):
            mask = rule_mask(lat.ps, ctx, gen[:k] + gen[k + 1:])
            pur = float((ctx.y[mask] == ctx.c).mean())
            rows.append({"concept": i, "removed condition": lat.ps.render_condition(j, lo, hi),
                         "n after": int(mask.sum()), "purity after": round(pur, 3),
                         "not needed": pur >= alpha})
    return pd.DataFrame(rows)


def lattice_counterfactuals(expl, min_n=15):
    lat, ctx, ps = expl.lattice, expl.model.ctx, expl.lattice.ps
    rows = []
    for i in expl.selected:
        gen = lat.concepts[i].generator
        for k, (j, lo, hi) in enumerate(gen):
            if j < ps.n_num:
                m = ps.n_bins[j] - 1
                alts = ([(0, lo - 1)] if lo > 0 else []) + ([(hi + 1, m)] if hi < m else [])
            else:
                alts = [(v, v) for v in range(ps.n_bins[j]) if v != lo]
            for lo2, hi2 in alts:
                mask = rule_mask(ps, ctx, gen[:k] + [(j, lo2, hi2)] + gen[k + 1:])
                if mask.sum() < min_n:
                    continue
                rows.append({"concept": i, "from": ps.render_condition(j, lo, hi),
                             "to": ps.render_condition(j, lo2, hi2), "n": int(mask.sum()),
                             "purity of other class": round(float((ctx.y[mask] != ctx.c).mean()), 3)})
    df = pd.DataFrame(rows)
    return df.sort_values("purity of other class", ascending=False) if len(df) else df


def select_instances(bb, X_test, seed=42):
    rng = np.random.default_rng(seed)
    p = bb.proba(X_test)
    nonref = (X_test["deposit_type"] == "Non Refund").to_numpy()
    groups = [
        ("A: confident cancel, Non Refund", (p > 0.9) & nonref, 1),
        ("B: confident cancel, no deposit", (p > 0.9) & ~nonref, 1),
        ("C: cancel, medium confidence", (p > 0.6) & (p < 0.9), 2),
        ("D: near the boundary", (p > 0.45) & (p < 0.55), 2),
        ("E: no cancel", (p > 0.1) & (p < 0.4), 2),
    ]
    rows = [{"group": name, "test_pos": int(i), "proba_cancel": float(p[i])}
            for name, mask, k in groups
            for i in rng.choice(np.where(mask)[0], size=k, replace=False)]
    out = pd.DataFrame(rows)
    out.index = [f"obj{k}" for k in range(1, len(out) + 1)]
    return out
