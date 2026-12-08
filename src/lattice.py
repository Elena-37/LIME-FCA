import matplotlib.pyplot as plt
import numpy as np

from .pattern_structure import ANY


class Concept:

    def __init__(self, extent, intent, generator):
        self.extent = extent 
        self.intent = intent  
        self.generator = generator 
        self.size = int(extent.sum())
        self.idx = None


class LocalLattice:

    def __init__(self, ctx, ps, concepts, n_candidates):
        self.ctx = ctx
        self.ps = ps
        self.concepts = concepts
        self.n_candidates = n_candidates
        self.E = np.stack([c.extent for c in concepts]).astype(np.float32)
        self.sizes = self.E.sum(1)

    def __len__(self):
        return len(self.concepts)

    def generator_text(self, C):
        if not C.generator:
            return "(whole neighborhood)"
        return " AND ".join(self.ps.render_condition(j, lo, hi) for j, lo, hi in C.generator)

    def intent_text(self, C):
        return self.ps.render(C.intent)

    def inclusion(self, idx):
        sub, s = self.E[idx], self.sizes[idx]
        return ((sub @ sub.T) == s[:, None]) & (s[:, None] < s[None, :])

    def supersets(self, i):
        inter = self.E @ self.E[i]
        return np.where((inter == self.sizes[i]) & (self.sizes > self.sizes[i]))[0]

    def subsets(self, i):
        inter = self.E @ self.E[i]
        return np.where((inter == self.sizes) & (self.sizes < self.sizes[i]))[0]

    def upper_covers(self, i):
        idx = self.supersets(i)
        if len(idx) == 0:
            return []
        inc = self.inclusion(idx)
        return [int(idx[b]) for b in range(len(idx)) if not inc[:, b].any()]

    def lower_covers(self, i):
        idx = self.subsets(i)
        if len(idx) == 0:
            return []
        inc = self.inclusion(idx)
        return [int(idx[a]) for a in range(len(idx)) if not inc[a, :].any()]

    def hasse_edges(self, nodes):
        idx = np.array(nodes)
        inc = self.inclusion(idx)
        return [(int(idx[a]), int(idx[b]))
                for a in range(len(idx)) for b in range(len(idx))
                if inc[a, b] and not np.any(inc[a, :] & inc[:, b])]


def condition_options(ctx, ps, min_count):
    options = []
    for j in range(len(ps.features)):
        b, col = ctx.x_codes[j], ctx.codes[:, j]
        if j < ps.n_num:
            m = ps.n_bins[j] - 1
            intervals = [(lo, hi) for lo in range(b + 1) for hi in range(b, m + 1)
                         if not (lo == 0 and hi == m)]
        else:
            intervals = [] if b == ANY else [(int(b), int(b))]
        opts = []
        for lo, hi in intervals:
            mask = (col >= lo) & (col <= hi)
            if mask.sum() >= min_count:
                opts.append((j, lo, hi, mask))
        if opts:
            options.append(opts)
    return options


def search_extents(ctx, ps, max_conditions, min_support):
    min_count = max(1, int(np.ceil(min_support * ctx.n)))
    options = condition_options(ctx, ps, min_count)
    full = np.ones(ctx.n, dtype=bool)
    seen = {np.packbits(full).tobytes(): []}
    n_checked = 0

    def dfs(start, mask, gen):
        nonlocal n_checked
        for pos in range(start, len(options)):
            for j, lo, hi, m in options[pos]:
                n_checked += 1
                new = mask & m
                if new.sum() < min_count:
                    continue
                g = gen + [(j, lo, hi)]
                key = np.packbits(new).tobytes()
                if key not in seen or len(seen[key]) > len(g):
                    seen[key] = g
                if len(g) < max_conditions:
                    dfs(pos + 1, new, g)

    dfs(0, full, [])
    return seen, n_checked


def count_concepts(ctx, ps, max_conditions=3, min_support=0.02):
    return len(search_extents(ctx, ps, max_conditions, min_support)[0])


def enumerate_concepts(ctx, ps, max_conditions=3, min_support=0.02):
    seen, n_checked = search_extents(ctx, ps, max_conditions, min_support)
    concepts = []
    for key, gen in seen.items():
        ext = np.unpackbits(np.frombuffer(key, dtype=np.uint8))[:ctx.n].astype(bool)
        concepts.append(Concept(ext, ps.meet(ctx.codes[ext]), gen))
    concepts.sort(key=lambda c: -c.size)
    for i, c in enumerate(concepts):
        c.idx = i
    return LocalLattice(ctx, ps, concepts, n_checked)


def layout(lat, nodes, edges):
    level = {nodes[0]: 0}
    for i in nodes[1:]:
        parents = [p for ch, p in edges if ch == i]
        level[i] = 1 + max((level.get(p, 0) for p in parents), default=0)
    by_level = {}
    for i in nodes:
        by_level.setdefault(level[i], []).append(i)
    pos = {i: ((k + 1) / (len(items) + 1), -L)
           for L, items in by_level.items() for k, i in enumerate(items)}
    return pos, max(by_level) + 1


def draw_fragment(lat, nodes, highlight=None, title="", path=None, purity_fn=None):
    highlight = set(highlight or [])
    nodes = sorted(set(nodes), key=lambda i: -lat.concepts[i].size)
    edges = lat.hasse_edges(nodes)
    pos, n_levels = layout(lat, nodes, edges)

    fig, ax = plt.subplots(figsize=(14, 2.1 * n_levels + 1))
    for ch, p in edges:
        (x1, y1), (x2, y2) = pos[ch], pos[p]
        ax.plot([x1, x2], [y1, y2], color="0.6", lw=1, zorder=1)
        new = sorted(set(lat.intent_text(lat.concepts[ch])) - set(lat.intent_text(lat.concepts[p])))
        if new:
            text = "+ " + "\n+ ".join(new[:3]) + ("\n…" if len(new) > 3 else "")
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, text, fontsize=6.5, color="0.35", ha="center",
                    va="center", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    cmap = plt.get_cmap("coolwarm_r")
    for i in nodes:
        C = lat.concepts[i]
        pur = purity_fn(C) if purity_fn else 0.5
        conds = [lat.ps.render_condition(j, lo, hi) for j, lo, hi in C.generator] or ["(whole neighborhood)"]
        label = f"#{i}  n={C.size}  purity={pur:.2f}\n" + "\n".join(conds)
        bold = i in highlight
        ax.text(*pos[i], label, ha="center", va="center", fontsize=7.5, zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", fc=cmap(pur), ec="black" if bold else "0.4",
                          lw=3 if bold else 1, alpha=0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(-n_levels + 0.5, 0.6)
    ax.axis("off")
    ax.set_title(title + "\ncolor: blue = mostly class f(x), red = mostly the other class; bold = selected concepts", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig
