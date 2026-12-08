import json

import numpy as np
import pandas as pd

from .concept_scoring import add_stability, concept_table
from .lattice import draw_fragment, enumerate_concepts
from .local_context import build_local_context

CLASS_NAME = {1: "cancel", 0: "no cancel"}


class PSLimeConfig:

    def __init__(self, strategy="gaussian", n_samples=1500, max_conditions=3, min_support=0.02,
                 alpha=0.9, score="combo", max_concepts=3, min_gain=0.005,
                 n_stability_candidates=150, stability_samples=40):
        self.strategy = strategy
        self.n_samples = n_samples
        self.max_conditions = max_conditions
        self.min_support = min_support
        self.alpha = alpha
        self.score = score
        self.max_concepts = max_concepts
        self.min_gain = min_gain
        self.n_stability_candidates = n_stability_candidates
        self.stability_samples = stability_samples

    def updated(self, **changes):
        return PSLimeConfig(**{**vars(self), **changes})

    def __repr__(self):
        return "PSLimeConfig(" + ", ".join(f"{k}={v!r}" for k, v in vars(self).items()) + ")"


class LocalModel:

    def __init__(self, ctx, lattice, table):
        self.ctx = ctx
        self.lattice = lattice
        self.table = table


class Explanation:

    def __init__(self, model, alpha, score, selected, failed, fit_weighted_fidelity, notes=None):
        self.model = model
        self.alpha = alpha
        self.score = score
        self.selected = selected          # номера выбранных концептов
        self.failed = failed
        self.fit_weighted_fidelity = fit_weighted_fidelity
        self.notes = notes or []
        self.c = model.ctx.c
        self.lattice = model.lattice

    def concepts(self):
        return [self.lattice.concepts[i] for i in self.selected]


class PSLime:

    def __init__(self, blackbox, space, ps, config=None):
        self.bb = blackbox
        self.space = space
        self.ps = ps
        self.cfg = config or PSLimeConfig()

    def build(self, x, seed=0, **overrides):
        cfg = self.cfg.updated(**overrides)
        ctx = build_local_context(x, self.bb, self.space, self.ps, strategy=cfg.strategy,
                                  n=cfg.n_samples, seed=seed)
        lat = enumerate_concepts(ctx, self.ps, cfg.max_conditions, cfg.min_support)
        table = concept_table(lat)
        cand = table[table["purity"] >= 0.75].nlargest(cfg.n_stability_candidates, "weighted_fidelity")
        table = add_stability(table, lat, cand.index, cfg.stability_samples, seed)
        return LocalModel(ctx, lat, table)

    def select(self, lm, alpha=None, score=None, max_concepts=None):
        alpha = self.cfg.alpha if alpha is None else alpha
        score = score or self.cfg.score
        max_concepts = max_concepts or self.cfg.max_concepts
        ctx, T = lm.ctx, lm.table
        is_c = ctx.y == ctx.c

        def wfid(inside): 
            return float((ctx.w * (inside == is_c)).sum() / ctx.w.sum())

        eligible = T[(T["purity"] >= alpha - 1e-12) & (T["concept"] != 0) & T["stability"].notna()]
        if eligible.empty:
            note = (f"no concept with purity ≥ {alpha}; x is probably near the decision boundary "
                    f"(share of f(x) among neighbors = {ctx.class_share():.2f})")
            return Explanation(lm, alpha, score, [0], True, wfid(np.ones(ctx.n, bool)), [note])

        selected, union = [], np.zeros(ctx.n, bool)
        current = wfid(union)
        for i in eligible.sort_values([score, "weighted_fidelity"], ascending=False)["concept"]:
            if len(selected) >= max_concepts:
                break
            new_union = union | lm.lattice.concepts[i].extent
            if not selected or wfid(new_union) - current > self.cfg.min_gain:
                selected.append(int(i))
                union, current = new_union, wfid(new_union)
        return Explanation(lm, alpha, score, selected, False, current)

    def explain(self, x, seed=0, alpha=None, score=None, **overrides):
        return self.select(self.build(x, seed, **overrides), alpha=alpha, score=score)

    def predict(self, expl, Z):
        if expl.failed:
            return np.full(len(Z), expl.c)
        codes = self.ps.delta(Z)
        inside = np.zeros(len(Z), bool)
        for C in expl.concepts():
            inside |= self.ps.extent(C.intent, codes)
        return np.where(inside, expl.c, 1 - expl.c)


def neighbors_info(expl, i, kind="upper"):
    lat, T = expl.lattice, expl.model.table
    idx = lat.upper_covers(i) if kind == "upper" else lat.lower_covers(i)
    base = set(lat.intent_text(lat.concepts[i]))
    diff_col = "removed" if kind == "upper" else "added"
    rows = []
    for j in idx:
        cur = set(lat.intent_text(lat.concepts[j]))
        diff = base - cur if kind == "upper" else cur - base
        rows.append({"concept": j, "n": int(T.loc[j, "n"]), "purity": round(T.loc[j, "purity"], 3),
                     "rule": lat.generator_text(lat.concepts[j]),
                     diff_col: "; ".join(sorted(diff))})
    df = pd.DataFrame(rows)
    return df.sort_values("n", ascending=(kind == "upper")).head(6) if len(df) else df


def explanation_to_dict(expl, bb_proba, metrics=None):
    lat, T, ctx = expl.lattice, expl.model.table, expl.model.ctx
    out = {
        "prediction": int(expl.c), "prediction_name": CLASS_NAME[expl.c],
        "proba_cancel": round(float(bb_proba), 4),
        "strategy": ctx.strategy, "seed": ctx.seed, "n_neighbors": ctx.n,
        "share_same_class_in_neighborhood": round(ctx.class_share(), 3),
        "alpha": expl.alpha, "score": expl.score, "failed": expl.failed, "notes": expl.notes,
        "lattice_fragment_size": len(lat), "fit_weighted_fidelity": round(expl.fit_weighted_fidelity, 4),
        "concepts": [],
    }
    for i in expl.selected:
        C, r = lat.concepts[i], T.loc[i]
        out["concepts"].append({
            "id": i, "rule": lat.generator_text(C), "intent": lat.intent_text(C),
            "extent_size": int(r["n"]), "extent_sample_ids": np.where(C.extent)[0][:20].tolist(),
            "support": round(float(r["support"]), 4), "purity": round(float(r["purity"]), 4),
            "weighted_purity": round(float(r["weighted_purity"]), 4),
            "weighted_fidelity": round(float(r["weighted_fidelity"]), 4),
            "stability": None if pd.isna(r["stability"]) else round(float(r["stability"]), 3),
            "more_general": neighbors_info(expl, i, "upper").to_dict("records"),
            "more_specific": neighbors_info(expl, i, "lower").to_dict("records"),
        })
    if metrics:
        out["metrics"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
    return out


def explanation_text(expl, bb_proba, metrics=None):
    d = explanation_to_dict(expl, bb_proba, metrics)
    lines = [
        f"Black box: {d['prediction_name']} (P(cancel) = {d['proba_cancel']:.2f})",
        f"Neighborhood: {d['n_neighbors']} points ({d['strategy']}), "
        f"share of '{d['prediction_name']}' = {d['share_same_class_in_neighborhood']:.2f}; "
        f"concepts in the lattice fragment: {d['lattice_fragment_size']}",
    ]
    if d["failed"]:
        lines.append("FAILED: " + "; ".join(d["notes"]))
    for k, c in enumerate(d["concepts"], 1):
        lines += [
            f"\nConcept {k} (#{c['id']}): IF {c['rule']}  →  {d['prediction_name']}",
            f"   extent = {c['extent_size']} neighbors (support {c['support']:.2f}), "
            f"purity = {c['purity']:.2f}, weighted purity = {c['weighted_purity']:.2f}, "
            f"stability = {c['stability']}",
            f"   full intent: {'; '.join(c['intent']) or '—'}",
        ]
    if metrics:
        lines.append("\nQuality on an independent neighborhood: " + ", ".join(
            f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in metrics.items()))
    return "\n".join(lines)


def save_explanation(expl, bb_proba, path, metrics=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(explanation_to_dict(expl, bb_proba, metrics), f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))


def fragment_nodes(expl, max_lower=3):
    lat, T = expl.lattice, expl.model.table
    nodes = {0}
    for i in expl.selected:
        nodes.add(i)
        cur = i
        while cur != 0:         
            ups = lat.upper_covers(cur)
            if not ups:
                break
            cur = max(ups, key=lambda j: (T.loc[j, "purity"], -T.loc[j, "n"]))
            nodes.add(cur)
        nodes.update(lat.upper_covers(i)[:4])
        nodes.update(sorted(lat.lower_covers(i), key=lambda j: -T.loc[j, "n"])[:max_lower])
    return sorted(nodes)


def draw_explanation(expl, title="", path=None):
    T = expl.model.table
    return draw_fragment(expl.lattice, fragment_nodes(expl), highlight=expl.selected, title=title,
                         path=path, purity_fn=lambda C: float(T.loc[C.idx, "purity"]))
