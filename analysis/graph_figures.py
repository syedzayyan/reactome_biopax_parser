"""
Overview figures of the graph types, for slides (16:9 PNGs).

    PYTHONPATH=. uv run --no-sync python analysis/graph_figures.py [--out paper_files/figures]

Needs data/cascades (python -m reactome_graphs.cascades data/biopax3 --out data/cascades),
data/hpa/rna_celline_subset.tsv (HPA rna_celline.tsv, a few lines) and data/biopax3/R-HSA-1643685.xml (disease).

    01_three_views         one TCR hand-off as a flattened protein graph,
                           the reaction graph (AND / OR explicit) and a hypergraph
    02_reaction_graph      node and edge kinds of the reaction graph
    03_cascade             TCR signalling as a stepped cascade, links by flow kind
    04_snapshots           the same cascade as a temporal sequence
    05_knockouts           propagation of knockouts through the cascade
    06_context_disease     cell-line context and disease variants as overlays
    07_corpus              the 593 cascades: size, depth, flow kinds
    08_handoffs            what each A -> B link passes on / drops / brings in,
                           and how persistent snapshot nodes are
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon

from reactome_graphs.context import CellContext, hpa_table, required_parts
from reactome_graphs.propagate import ABSENT, BLOCKED, CUT, FIRES, scenario

# ── style (validated reference palette, light mode) ─────────────────────
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4, S5, S6, S7, S8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
GOOD, WARN, SERIOUS, CRIT = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
W, H = 13.33, 7.5

# node kinds: fixed categorical order
KIND = {
    "protein": (S1, "o", "protein"),
    "complex": (S2, "s", "complex (AND of components)"),
    "set": (S3, "D", "set (OR of members)"),
    "small_molecule": (S4, "o", "small molecule"),
    "reaction": (INK, "s", "reaction (AND of inputs + catalyst)"),
}
EDGE = {  # role -> (colour, style, label)
    "input": (INK2, "-", "input"), "output": (INK2, "-", "output"),
    "catalyst": (S7, "-", "catalyst"), "regulator": (S5, ":", "regulator"),
    "component": (S2, "--", "component (part of complex)"), "member": (S3, "--", "member (of set)"),
    "next_step": (S8, "-", "next step"),
}
FLOW_COL = {"direct": S1, "set_member": S2, "new_part": S3, "shared_part": S4}
STATUS = {FIRES: (GOOD, "o", "fires"), CUT: (WARN, "v", "cut (upstream lost)"),
          ABSENT: (CRIT, "X", "absent (part missing)"), BLOCKED: (SERIOUS, "s", "blocked (variant)")}
CHAIN = ["Translocation of PLC-gamma1 to PIP2", "PLC-gamma1 hydrolyses PIP2",
         "Translocation of PKC theta to plasma membrane"]

SHORT = {  # TCR reaction -> slide label
    "Interaction of Csk with PAG": "Csk:PAG", "Inactivation of Lck by Csk": "Csk inactivates Lck",
    "Activation of Lck": "Lck active", "Phosphorylation of ITAM motifs in CD3 complexes": "ITAMs phosphorylated",
    "Recruitment of ZAP-70 to phosphorylated ITAMs": "ZAP-70 recruited", "Activation of ZAP-70": "ZAP-70 active",
    "Phosphorylation of TBSMs in LAT": "LAT phosphorylated", "Phosphorylation of SLP-76": "SLP-76 phosphorylated",
    "Phosphorylation of PLC-gamma1": "PLC-γ1 phosphorylated", "PLC-gamma1 hydrolyses PIP2": "PIP2 → DAG + IP3",
    "Translocation of PKC theta to plasma membrane": "PKC-θ to membrane", "Oligomerization of CARMA1": "CARMA1 oligomer",
    "Interaction and oligomerization of MALT1 to Bcl10": "CBM complex", "Auto-ubiquitination of TRAF6": "TRAF6 ub",
    "Activation of IKK complex": "IKK active", "Released NF-kB complex is transported to the nucleus": "NF-κB → nucleus",
    "Recruitment of PI3K to plasma membrane": "PI3K recruited", "Translocation of PDK1 to Plasma membrane": "PDK1 to membrane",
    "Phosphorylation of CARMA1": "CARMA1 phosphorylated",
    "Translocation of PLC-gamma1 to PIP2": "PLC-γ1 to PIP2",
    "PI3K bound to TRAT1 phosphorylates PIP2 to PIP3": "PI3K:TRAT1 makes PIP3",
}
CASCADE_LABELS = {"Activation of Lck", "Activation of ZAP-70",
                  "Phosphorylation of TBSMs in LAT", "Phosphorylation of PLC-gamma1", "PLC-gamma1 hydrolyses PIP2",
                  "Interaction and oligomerization of MALT1 to Bcl10", "Activation of IKK complex",
                  "Released NF-kB complex is transported to the nucleus"}


def node_kind(d) -> str:
    if d["kind"] == "reaction":
        return "reaction"
    if d.get("logic") == "OR":
        return "set"
    t = d.get("entity_type")
    if t == "complex" or d.get("logic") == "AND":
        return "complex"
    return "small_molecule" if t == "small_molecule" else "protein"


def label(d, width=18) -> str:
    name = d.get("name", "")
    name = name.replace("[OR] ", "").split(" [")[0].split(" #")[0]
    return "\n".join(textwrap.wrap(name, width)[:3])


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def by_name(C, name):
    return next(n for n, d in C.nodes(data=True) if d.get("name", "") == name and not d.get("disease"))


def neighbourhood(C, reactions):
    """Reactions, their participants and the parts of those."""
    need = required_parts(C)
    nodes = set(reactions)
    stack = [u for r in reactions for u, _, k in C.in_edges(r, keys=True) if k != "next_step"]
    stack += [v for r in reactions for _, v, k in C.out_edges(r, keys=True) if k != "next_step"]
    while stack:
        n = stack.pop()
        if n not in nodes:
            nodes.add(n)
            stack += need.get(n, [])
    return C.subgraph(nodes)


def tree_layout(G, reactions, dx=4.2, gap=1.25, dy=1.5):
    """Reactions on a line; inputs and catalysts in the row above, outputs in
    the row below; parts of those fan out a row further out. Each row is
    spread so neighbours are at least ``gap`` apart."""
    pos = {r: (i * dx, 0.0) for i, r in enumerate(reactions)}
    rows: dict = collections.defaultdict(list)          # y -> [(wanted x, node)]
    placed = set(pos)
    for i, r in enumerate(reactions):
        x0 = i * dx
        ins = [u for u, _, k in G.in_edges(r, keys=True) if k == "input" and u not in placed]
        cats = [u for u, _, k in G.in_edges(r, keys=True) if k in ("catalyst", "regulator") and u not in placed]
        outs = [v for _, v, k in G.out_edges(r, keys=True) if k == "output" and v not in placed]
        for ns, x, y in [(ins, x0 - 0.9, dy), (cats, x0 + 1.2, dy), (outs, x0 + 0.6, -dy)]:
            for j, n in enumerate(sorted(ns, key=lambda n: G.nodes[n].get("name", ""))):
                rows[y].append((x + j * 0.01, n))
                placed.add(n)
    level = dict(rows)
    while level:
        nxt = collections.defaultdict(list)
        for y, items in sorted(level.items()):
            items.sort()
            xs = []
            for x, n in items:
                x = max(x, xs[-1] + gap) if xs else x
                xs.append(x)
            shift = (sum(w for w, _ in items) - sum(xs)) / len(xs)
            for x, (_, n) in zip(xs, items):
                pos[n] = (x + shift, y)
            for _, n in items:
                parts = [u for u, _, k in G.in_edges(n, keys=True) if k in ("component", "member") and u not in placed]
                for j, u in enumerate(parts):
                    nxt[y + (dy if y > 0 else -dy)].append((pos[n][0] + (j - (len(parts) - 1) / 2) * gap, u))
                    placed.add(u)
        level = dict(nxt)
    return pos


def draw_graph(ax, G, pos, labels=True, size=380, fontsize=8, edge_roles=EDGE):
    for u, v, k in G.edges(keys=True):
        if k not in edge_roles or u not in pos or v not in pos:
            continue
        col, ls, _ = edge_roles[k]
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=10, color=col,
                                     linestyle=ls, lw=1.6 if k == "next_step" else 1.1,
                                     shrinkA=9, shrinkB=9, connectionstyle="arc3,rad=0.08", zorder=1))
    for kind, (col, marker, _) in KIND.items():
        ns = [n for n in G if n in pos and node_kind(G.nodes[n]) == kind]
        if ns:
            ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], s=size * (1.3 if kind == "reaction" else 1),
                       c=col, marker=marker, edgecolors=SURFACE, linewidths=2, zorder=3)
    if labels:
        for n, (x, y) in pos.items():
            d = G.nodes[n]
            r = d["kind"] == "reaction"
            text = SHORT.get(d.get("name"), label(d, 22)) if r else label(d, 16)
            above = r or y > 0
            ax.annotate(text, (x, y), xytext=(0, 13 if above else -13), textcoords="offset points",
                        ha="center", va="bottom" if above else "top", fontsize=fontsize + (1.5 if r else 0),
                        bbox=dict(fc=SURFACE, ec="none", pad=0.6, alpha=0.85) if r else None,
                        color=INK if r else INK2, fontweight="bold" if r else "normal", zorder=4)
    ax.set_axis_off()


def kind_legend(ax, kinds=KIND, roles=EDGE, loc="lower left", ncol=1, **kw):
    h = [Line2D([], [], marker=m, ls="", color=c, markersize=9, label=l) for c, m, l in kinds.values()]
    h += [Line2D([], [], color=c, ls=s, lw=1.5, label=l) for c, s, l in roles.values()]
    ax.legend(handles=h, loc=loc, ncol=ncol, fontsize=9, **kw)


# ── 01 three views ───────────────────────────────────────────────────────


def fig_three_views(C, out):
    rs = [by_name(C, n) for n in CHAIN]
    N = neighbourhood(C, rs)
    need = required_parts(N)

    def leaves(n):
        if N.nodes[n]["kind"] == "entity" and need.get(n):
            return set().union(*(leaves(u) for u in need[n]))
        return {n}

    # what a pairwise GNN graph saw: every input leaf -> every output leaf
    F = nx.DiGraph()
    for r in rs:
        ins = set().union(*(leaves(u) for u, _, k in N.in_edges(r, keys=True) if k in ("input", "catalyst")))
        outs = set().union(*(leaves(v) for _, v, k in N.out_edges(r, keys=True) if k == "output"))
        F.add_edges_from((a, b) for a in ins for b in outs if a != b)
    for n in F:
        F.nodes[n].update(N.nodes[n])

    fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.8), gridspec_kw={"width_ratios": [1, 1.5, 1]})
    # (a) flattened
    ax = axes[0]
    names = collections.defaultdict(list)
    for n in F:
        names[label(F.nodes[n], 30).replace("\n", " ")].append(n)
    pos = nx.circular_layout(F)
    for u, v in F.edges:
        ax.annotate("", pos[v], pos[u], arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=0.9, shrinkA=7, shrinkB=7))
    for n, (x, y) in pos.items():
        k = node_kind(F.nodes[n])
        ax.scatter([x], [y], s=240, c=KIND[k][0], marker=KIND[k][1], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(label(F.nodes[n], 14), (x, y), xytext=(0, 12 if y >= 0 else -12), textcoords="offset points",
                    ha="center", va="bottom" if y >= 0 else "top", fontsize=8, color=INK2)
    ax.set_title("Flattened (pairwise)", loc="left")
    ax.text(0, -0.04, f"{F.number_of_nodes()} nodes, {F.number_of_edges()} edges.\nAND vs OR lost; which reaction\n"
            "an edge came from is lost.", transform=ax.transAxes, va="top", fontsize=10, color=INK2)
    ax.set_axis_off()
    ax.margins(0.2)

    # (b) reaction graph
    ax = axes[1]
    pos = tree_layout(N, rs)
    draw_graph(ax, N, pos, fontsize=7.5, size=300)
    ax.set_title("Reaction graph (unflattened)", loc="left")
    ax.text(0, -0.04, "Reactions, complexes (AND) and sets (OR) are nodes;\nnext_step carries the order: DAG made by the\n"
            "hydrolysis is what PKC-θ needs.", transform=ax.transAxes, va="top", fontsize=10, color=INK2)
    ax.margins(0.12)

    # (c) hypergraph as incidence: a column per hyperedge (reaction), a row per entity
    ax = axes[2]
    roles = {}
    for j, r in enumerate(rs):
        for u, _, k in N.in_edges(r, keys=True):
            if k in ("input", "catalyst"):
                roles[(u, j)] = k
        for _, v, k in N.out_edges(r, keys=True):
            if k == "output":
                roles[(v, j)] = k
    ents = sorted({n for n, _ in roles}, key=lambda n: (min(j for m, j in roles if m == n),
                                                        roles.get((n, min(j for m, j in roles if m == n))) == "output"))
    yy = {n: -i for i, n in enumerate(ents)}
    for j, r in enumerate(rs):
        ys = [yy[n] for n, jj in roles if jj == j]
        col = [S1, S2, S3][j]
        ax.add_patch(matplotlib.patches.FancyBboxPatch((j - 0.22, min(ys) - 0.3), 0.44, max(ys) - min(ys) + 0.6,
                     boxstyle="round,pad=0,rounding_size=0.2", fc=col, alpha=0.12, ec=col, lw=1.2))
        ax.text(j, 0.55, SHORT.get(N.nodes[r]["name"], N.nodes[r]["name"]), ha="left",
                va="bottom", fontsize=8.5, color=INK, fontweight="bold", rotation=35)
        for n, jj in roles:
            if jj == j:
                k = node_kind(N.nodes[n])
                filled = roles[(n, j)] != "output"
                ax.scatter(j, yy[n], s=110, marker=KIND[k][1], c=KIND[k][0] if filled else SURFACE,
                           edgecolors=KIND[k][0], linewidths=2, zorder=3)
    for n in ents:
        ax.text(-0.45, yy[n], label(N.nodes[n], 26).replace("\n", " "), ha="right", va="center", fontsize=8,
                color=INK2)
    ax.set_xlim(-2.6, len(rs) - 0.5)
    ax.set_ylim(-len(ents) + 0.3, 3.2)
    ax.set_title("Hypergraph", loc="left")
    ax.text(0, -0.04, "One hyperedge per reaction (column): filled = in\n(input, catalyst), hollow = out. Complexes and\n"
            "sets are hyperedges too (to_hypergraph).", transform=ax.transAxes, va="top", fontsize=10, color=INK2)
    ax.set_axis_off()
    fig.suptitle("Three views of the same hand-off in TCR signalling", x=0.01, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    kind_legend(fig, {k: v for k, v in KIND.items()}, {}, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out, "01_three_views")


# ── 02 reaction graph anatomy ────────────────────────────────────────────


def fig_reaction_graph(C, out):
    name = "PI3K bound to TRAT1 phosphorylates PIP2 to PIP3"
    rs = [by_name(C, "Recruitment of PI3K to plasma membrane"), by_name(C, name)]
    N = neighbourhood(C, rs)
    fig, ax = plt.subplots(figsize=(W, H))
    pos = tree_layout(N, rs, dx=6.5)
    draw_graph(ax, N, pos, fontsize=8.5, size=420)
    ax.set_title("The reaction graph: everything a reaction needs is explicit", loc="left", fontsize=16)
    ax.text(0, 1.0, "nx.MultiDiGraph from ReactomeBioPAX.parse_biopax_into_reaction_graph; "
            "requirements(G, node) walks AND / OR", transform=ax.transAxes, fontsize=10, color=INK2, va="top")
    kind_legend(ax, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.margins(0.08)
    fig.tight_layout()
    save(fig, out, "02_reaction_graph")


# ── 03 cascade ───────────────────────────────────────────────────────────


def cascade_layout(C):
    """x = step; within a step, order by mean y of predecessors (fewer crossings)."""
    S = nx.DiGraph()
    rs = [n for n, d in C.nodes(data=True) if d["kind"] == "reaction" and not d.get("disease")]
    S.add_nodes_from(rs)
    S.add_edges_from((u, v) for u, v, k in C.edges(keys=True) if k == "next_step" and u in S and v in S)
    layers = collections.defaultdict(list)
    for r in rs:
        layers[C.nodes[r]["step"]].append(r)
    pos = {}
    for s in sorted(layers):
        def key(r):
            ps = [pos[p][1] for p in S.predecessors(r) if p in pos]
            return sum(ps) / len(ps) if ps else 0
        layer = sorted(layers[s], key=key)
        for i, r in enumerate(layer):
            pos[r] = (s, (i - (len(layer) - 1) / 2) * 1.0)
    return S, pos


def draw_cascade(ax, C, S, pos, colour=None, marker=None, labels=True, flow_edges=True, size=70, fontsize=7.5):
    for u, v in S.edges:
        d = C.edges[u, v, "next_step"]
        col = FLOW_COL.get(d.get("flow"), AXIS) if flow_edges else AXIS
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=7, color=col, lw=1.2,
                                     linestyle="--" if d.get("inferred") else "-", shrinkA=4, shrinkB=4, zorder=1,
                                     connectionstyle="arc3,rad=0.0"))
    groups = collections.defaultdict(list)
    for r in S:
        groups[(colour(r) if colour else INK, marker(r) if marker else "o")].append(r)
    for (c, m), rs in groups.items():
        ax.scatter([pos[r][0] for r in rs], [pos[r][1] for r in rs], s=size, c=c, marker=m,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
    if labels:
        top = max(y for _, y in pos.values()) + 0.9
        for r in S:
            short = SHORT.get(C.nodes[r]["name"]) if C.nodes[r]["name"] in CASCADE_LABELS else None
            if short:
                x, y = pos[r]
                ax.annotate(short, (x, y), xytext=(x, top), textcoords="data", ha="left", va="bottom",
                            rotation=30, fontsize=fontsize, color=INK2, zorder=4,
                            arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.7, shrinkA=0, shrinkB=5))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def fig_cascade(C, out):
    S, pos = cascade_layout(C)
    fig, ax = plt.subplots(figsize=(W, H * 0.75))
    draw_cascade(ax, C, S, pos, size=90, fontsize=9)
    ax.set_xlabel("step (longest path of flow-checked next_step links)")
    ax.set_xlim(-1, max(x for x, _ in pos.values()) + 3)
    ys = [y for _, y in pos.values()]
    ax.set_ylim(min(ys) - 0.6, max(ys) + 3.2)
    g = C.graph
    ax.set_title(f"A cascade: {g['name']} — {g['reactions']} reactions, {g['steps']} steps, coherence {g['coherence']}",
                 loc="left", fontsize=15)
    h = [Line2D([], [], color=c, lw=2, label=k.replace("_", " ")) for k, c in FLOW_COL.items()]
    h += [Line2D([], [], color=INK2, lw=1.5, ls="--", label="inferred (repaired) link")]
    ax.legend(handles=h, title="link carries", loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5,
              fontsize=9.5, title_fontsize=9.5)
    fig.tight_layout()
    save(fig, out, "03_cascade")


# ── 04 snapshots ─────────────────────────────────────────────────────────


def fig_snapshots(C, out):
    S, pos = cascade_layout(C)
    last = max(C.nodes[r]["step"] for r in S)
    cuts = [4, 12, 22, last]
    fig, axes = plt.subplots(2, 2, figsize=(W, H), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, cuts):
        seen = {r for r in S if C.nodes[r]["step"] <= t}
        now = {r for r in S if C.nodes[r]["step"] == t}
        sub = C.subgraph(set(S))
        draw_cascade(ax, C, S, pos, flow_edges=False, labels=False, size=45,
                     colour=lambda r: S1 if r in now else (INK2 if r in seen else GRID))
        ents = {n for r in seen for n in nx.all_neighbors(C, r) if C.nodes[n]["kind"] == "entity"}
        ax.axvspan(t + 0.5, last + 1, color=GRID, alpha=0.35, lw=0)
        ax.set_title(f"step {t}: {len(seen)} reactions, {len(ents)} participants", loc="left", fontsize=11)
        for r in now:
            if C.nodes[r]["name"] in SHORT:
                ax.annotate(SHORT[C.nodes[r]["name"]], pos[r], xytext=(6, 6), textcoords="offset points",
                            fontsize=9, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("step")
    h = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=l)
         for c, l in [(S1, "this step"), (INK2, "earlier"), (GRID, "not yet")]]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("A cascade as a temporal graph: snapshots(C) gives one graph per step",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    save(fig, out, "04_snapshots")


# ── 05 knockouts ─────────────────────────────────────────────────────────


def status_panel(ax, C, S, pos, s, title):
    st = s["status"]
    draw_cascade(ax, C, S, pos, flow_edges=False, labels=False, size=55,
                 colour=lambda r: STATUS[st[r]][0], marker=lambda r: STATUS[st[r]][1])
    c = s["counts"]
    counts = f"{c[FIRES]} fire · {c[CUT]} cut · {c[ABSENT]} absent" + (f" · {c[BLOCKED]} blocked" if c[BLOCKED] else "")
    ax.set_title(title, loc="left", fontsize=11.5)
    ax.set_title(counts, loc="right", fontsize=9.5, color=INK2, fontweight="normal")


def status_legend(fig, **kw):
    h = [Line2D([], [], marker=m, ls="", color=c, markersize=9, label=l) for c, m, l in STATUS.values()]
    fig.legend(handles=h, loc="lower center", ncol=4, **kw)


def fig_knockouts(C, out):
    S, pos = cascade_layout(C)
    nfkb = by_name(C, "Released NF-kB complex is transported to the nucleus")
    dag = by_name(C, "PLC-gamma1 hydrolyses PIP2")
    cases = [([], "wild type"), (["ZAP70"], "ZAP70 knockout"), (["BCL10"], "BCL10 knockout"),
             (["CSK"], "CSK knockout (an inhibitor)")]
    fig, axes = plt.subplots(2, 2, figsize=(W, H), sharex=True, sharey=True)
    for ax, (genes, title) in zip(axes.flat, cases):
        s = scenario(C, genes=genes)
        status_panel(ax, C, S, pos, s, title)
        for r, nm in [(dag, "DAG"), (nfkb, "NF-κB")]:
            ax.annotate(f"{nm}: {s['status'][r]}", pos[r], xytext=(5, 8), textcoords="offset points", fontsize=9,
                        color=INK, fontweight="bold")
    for ax in axes[1]:
        ax.set_xlabel("step")
    status_legend(fig, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Propagation: knockouts run through the steps (TCR signalling)", x=0.01, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    save(fig, out, "05_knockouts")


# ── 06 context + disease ─────────────────────────────────────────────────


def fig_context_disease(cs, out, hpa: Path, disease: Path, reaction_info: Path):
    from reactome_graphs.context import MHC_PARTNER
    from reactome_graphs.parser import ReactomeBioPAX
    from reactome_graphs.parser.disease_reaction_graph import overlay_disease

    by = {c.graph["id"]: c for c in cs}
    expr = hpa_table(hpa, contexts=["A-431", "JURKAT"])
    egfr, tcr = by["R-HSA-177929"].copy(), by["R-HSA-202403"].copy()
    CellContext(expr).apply(egfr)
    CellContext(expr, supplied=MHC_PARTNER).apply(tcr)       # MHC II comes from the antigen-presenting cell
    bcat = by["R-HSA-195253:0"].copy()
    dp = ReactomeBioPAX(uniprot_accession_num=True)
    dp.parse_biopax3_file(str(disease))
    overlay_disease(bcat, dp, reaction_info=json.loads(reaction_info.read_text()), linked_only=True)

    fig, axes = plt.subplots(2, 3, figsize=(W, H))
    S, pos = cascade_layout(egfr)
    for ax, ctx, note in [(axes[0, 0], "A-431", "EGFR-amplified"), (axes[0, 1], "JURKAT", "T cell, no EGFR")]:
        status_panel(ax, egfr, S, pos, scenario(egfr, context=ctx), f"EGFR signalling in {ctx.title() if ctx == 'JURKAT' else ctx}\n({note})")
    S, pos = cascade_layout(tcr)
    s = scenario(tcr, context="JURKAT")
    status_panel(axes[0, 2], tcr, S, pos, s, "TCR signalling in Jurkat\n(MHC II supplied by the APC)")
    blk = by_name(tcr, "Phosphorylation of Bcl10")
    axes[0, 2].annotate("RIPK2 not expressed;\nReactome puts RIP2 in\nthe BCL10 complex", pos[blk], xytext=(10, -40),
                        textcoords="offset points", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    S, pos = cascade_layout(bcat)
    deg = by_name(bcat, "Degradation of ubiquitinated beta catenin by the proteasome")
    for ax, v, title in [(axes[1, 0], None, "β-catenin destruction\n(healthy)"),
                         (axes[1, 1], "APC", "β-catenin destruction\n(APC loss of function)"),
                         (axes[1, 2], "CTNNB1", "β-catenin destruction\n(CTNNB1 phosphosites)")]:
        status_panel(ax, bcat, S, pos, scenario(bcat, variants=v), title)
        ax.annotate("degraded" if v is None else "escapes", pos[deg], xytext=(0, 10),
                    textcoords="offset points", fontsize=9, color=INK, fontweight="bold", ha="right")
    for ax in axes.flat:
        ax.set_xlabel("step")
    status_legend(fig, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Overlays: cell-line expression (HPA) and disease variants (Reactome Disease)",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    save(fig, out, "06_context_disease")


# ── 08 hand-offs ─────────────────────────────────────────────────────────

FATE = {"as_is": (S1, "passed on as is"), "inside": (S2, "inside a complex / set"),
        "later": (S3, "kept for a later step"), "leaves": (MUTED, "leaves the cascade")}
ORIGIN = {"from_a": (S1, "from A as is"), "built_from_a": (S2, "built from A's output"),
          "made_earlier": (S3, "made at an earlier step"), "outside": (MUTED, "new to the cascade")}
EXAMPLES = [
    ("PLC-gamma1 hydrolyses PIP2", "Translocation of PKC theta to plasma membrane", "PIP2 → DAG + IP3", "PKC-θ to membrane"),
    ("Auto-ubiquitination of TRAF6", "Activation of TAK1-TAB2 complex", "TRAF6 auto-ubiquitination", "TAK1 activation"),
    ("beta-TRCP ubiquitinates IkB-alpha in p-S32,33-IkB-alpha:NF-kB complex",
     "26S proteasome processes K48PolyUb-K21,22-p-S32,36-IkBA:NF-kB complex to form NF-kB complex",
     "IκB-α ubiquitinated", "proteasome frees NF-κB"),
]
PRETTY = {"K48PolyUb-K21,22-p-S32,36-IkBA:NF-kB complex": "Ub-p-IκB-α:NF-κB", "Ub-TRAF6 trimer bound to CBM complex":
          "Ub-TRAF6:CBM complex", "UBE2D2,UBE2D1,(CDC34)": "E2s (UBE2D1/2, CDC34)", "SCF-beta-TRCP": "SCF-βTrCP ligase",
          "TRIKA1": "TRIKA1 (E2: Ubc13:Uev1A)", "PRKCQ": "PKC-θ", "TAB2/TAK1 complex": "TAB2:TAK1",
          "26S proteasome": "26S proteasome"}


def fig_handoff(cs, out):
    import numpy as np

    from reactome_graphs.cascades import NEED_ORIGINS, OUTPUT_FATES, handoffs, step_overlap

    tcr = next(c for c in cs if c.graph["id"] == "R-HSA-202403")
    rows = {(r["a"], r["b"]): r for r in handoffs(tcr, detail=True)}
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], height_ratios=[0.8, 1.1], wspace=0.18, hspace=0.95)

    # (a) worked examples: A's outputs (label left of chip) -> B's needs (label right of chip)
    ax = fig.add_subplot(gs[:, 0])
    xo, xn, y = 1.5, 2.3, 0.0
    for a_name, b_name, a_short, b_short in EXAMPLES:
        r = rows[(by_name(tcr, a_name), by_name(tcr, b_name))]
        outs = sorted(r["outputs"].items(), key=lambda kv: OUTPUT_FATES.index(kv[1]))
        needs = sorted(r["needs"].items(), key=lambda kv: NEED_ORIGINS.index(kv[1]))
        ax.text(xo, y, f"A: {a_short}", ha="right", va="bottom", fontsize=10, color=INK, fontweight="bold")
        ax.text(xn, y, f"B: {b_short}", ha="left", va="bottom", fontsize=10, color=INK, fontweight="bold")
        ax.annotate("", (xn - 0.02, y + 0.13), (xo + 0.02, y + 0.13), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
        oy = {n: y - 0.42 * (i + 1) for i, (n, _) in enumerate(outs)}
        ny = {n: y - 0.42 * (i + 1) for i, (n, _) in enumerate(needs)}
        name = lambda n: PRETTY.get(tcr.nodes[n]["name"].split(" [")[0], label(tcr.nodes[n], 60).replace("\n", " "))
        for n, fate in outs:
            ax.scatter([xo], [oy[n]], s=120, c=FATE[fate][0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
            ax.text(xo - 0.06, oy[n], name(n), ha="right", va="center", fontsize=9, color=INK2)
        for n, orig in needs:
            ax.scatter([xn], [ny[n]], s=120, c=ORIGIN[orig][0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
            ax.text(xn + 0.06, ny[n], name(n), ha="left", va="center", fontsize=9, color=INK2)
        for n, fate in outs:
            if fate == "as_is":
                ax.plot([xo, xn], [oy[n], ny[n]], color=S1, lw=2, zorder=2)
        y -= 0.42 * (max(len(outs), len(needs)) + 1) + 0.45
    ax.set_xlim(0.2, 3.6)
    ax.set_ylim(y + 0.3, 0.45)
    ax.set_axis_off()
    ax.set_title("Three hand-offs in TCR signalling", loc="left")

    # (b) all links: fates and origins
    allrows = [r for C in cs for r in handoffs(C)]
    ax = fig.add_subplot(gs[0, 1])
    for yy, cats, pal in [(1, OUTPUT_FATES, FATE), (0, NEED_ORIGINS, ORIGIN)]:
        tot = np.array([sum(r[k] for r in allrows) for k in cats], float)
        left = 0.0
        for k, f_ in zip(cats, tot / tot.sum()):
            ax.barh(yy, f_, left=left, color=pal[k][0], height=0.6, edgecolor=SURFACE, linewidth=2)
            if f_ > 0.05:
                ax.text(left + f_ / 2, yy, f"{f_:.0%}", ha="center", va="center", fontsize=9.5, color=SURFACE,
                        fontweight="bold")
            left += f_
    ax.set_yticks([1, 0], ["A's outputs", "B's needs"])
    ax.tick_params(axis="y", colors=INK2, length=0, labelsize=10)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"All {len(allrows):,} flow links in {len(cs)} cascades", loc="left", fontsize=11.5)
    h = [Line2D([], [], marker="o", ls="", color=FATE[k][0], markersize=9, label=f"{FATE[k][1]}  /  {ORIGIN[o][1]}")
         for k, o in zip(FATE, ORIGIN)]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2, fontsize=8.5,
              title="A's outputs  /  B's needs", title_fontsize=8.5, alignment="left", columnspacing=1.2)

    # (c) consecutive-step overlap
    ax = fig.add_subplot(gs[1, 1])
    ov = [o for C in cs for o in step_overlap(C)]
    spots = {"states": (0.3, 0.74, "left"), "proteins": (0.72, 0.42, "left")}
    for key, col, lab in [("states", S2, "keyed by entity state"), ("proteins", S1, "keyed by protein")]:
        v = np.sort([o[key] for o in ov if o[key] is not None])
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=2, drawstyle="steps-post")
        med = float(np.median(v))
        ax.scatter([med], [0.5], s=60, c=col, edgecolors=SURFACE, linewidths=2, zorder=3)
        x, yy, ha = spots[key]
        ax.text(x, yy, f"{lab}: median {med:.2f}", ha=ha, va="center", fontsize=9.5, color=INK2)
        ax.plot([x - 0.01, med], [yy, 0.5], color=col, lw=0.8, alpha=0.6)
    ax.set_xlabel("overlap of participants in consecutive steps (Jaccard)")
    ax.set_ylabel("share of step pairs")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"How persistent are snapshot nodes? ({len(ov):,} step pairs)", loc="left", fontsize=11.5)

    fig.suptitle("Hand-offs: what a reaction passes on, what drops out, what comes in",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.01, -0.01, "Currency molecules (ATP, H2O, ...) ignored. Protein-level: 75% of the proteins in A's outputs "
             "are in B's needs; 37% of B's proteins are new.", fontsize=9, color=INK2)
    save(fig, out, "08_handoffs")


# ── 07 corpus ────────────────────────────────────────────────────────────


def fig_corpus(cs, G, out, top_level: Path):
    tops = {p["stId"]: p["displayName"] for p in json.loads(top_level.read_text())}
    fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.75), gridspec_kw={"width_ratios": [1.2, 1, 1.2]})

    ax = axes[0]
    cnt = collections.Counter()
    rx = collections.Counter()
    for c in cs:
        src = next((s for s in c.graph["sources"] if s in tops), None)
        cnt[tops.get(src, "other")] += 1
        rx[tops.get(src, "other")] += c.graph["reactions"]
    order = [k for k, _ in rx.most_common(12)]
    other = sum(v for k, v in rx.items() if k not in order)
    names, vals = order + ["Other"], [rx[k] for k in order] + [other]
    ax.barh(range(len(names))[::-1], vals, color=S1, height=0.7)
    ax.set_yticks(range(len(names))[::-1], names, fontsize=9)
    for i, v in enumerate(vals):
        ax.text(v, len(names) - 1 - i, f" {v:,}", va="center", fontsize=8, color=INK2)
    ax.set_title("Reactions in cascades, by top-level pathway", loc="left", fontsize=11.5)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    for kind, col, lab in [("pathway", S1, "whole pathway"), ("piece", S2, "piece of a pathway")]:
        sub = [c.graph for c in cs if c.graph["kind"] == kind]
        ax.scatter([g["reactions"] for g in sub], [g["steps"] for g in sub], s=18, c=col, alpha=0.7,
                   edgecolors=SURFACE, linewidths=0.6, label=f"{lab} ({len(sub)})")
    ax.set_xscale("log")
    ax.set_xlabel("reactions")
    ax.set_ylabel("steps")
    ax.set_title(f"{len(cs)} cascades: size vs depth", loc="left", fontsize=11.5)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    ax = axes[2]
    fl = collections.Counter(d.get("flow") for _, _, k, d in G.edges(keys=True, data=True) if k == "next_step"
                             and not d.get("inferred"))
    kinds = ["direct", "set_member", "new_part", "shared_part", "in_complex", "same_protein", "none"]
    cols = [FLOW_COL.get(k, AXIS) for k in kinds]
    ax.bar(range(len(kinds)), [fl[k] for k in kinds], color=cols, width=0.7)
    ax.set_xticks(range(len(kinds)), [k.replace("_", "\n") for k in kinds], fontsize=8)
    for i, k in enumerate(kinds):
        ax.text(i, fl[k], f"{fl[k]:,}", ha="center", va="bottom", fontsize=8, color=INK2)
    inferred = sum(1 for *_, k, d in G.edges(keys=True, data=True) if k == "next_step" and d.get("inferred"))
    ax.set_title("Curated next_step links by what they carry", loc="left", fontsize=11.5)
    ax.text(0.98, 0.95, f"coloured: kept as flow\ngrey: dropped\n+{inferred:,} inferred links", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.suptitle("The corpus: Reactome (non-disease) cut into flow-checked cascades", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "07_corpus")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascades", default="data/cascades")
    ap.add_argument("--out", default="paper_files/figures")
    ap.add_argument("--hpa", default="data/hpa/rna_celline_subset.tsv")
    ap.add_argument("--disease", default="data/biopax3/R-HSA-1643685.xml")
    ap.add_argument("--reaction-info", default="data/reactome_reaction_info.json")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cs = pickle.loads((Path(a.cascades) / "cascades.pkl").read_bytes())
    tcr = next(c for c in cs if c.graph["id"] == "R-HSA-202403")
    run = set(a.only or ["01", "02", "03", "04", "05", "06", "07", "08"])
    if "01" in run:
        fig_three_views(tcr, out)
    if "02" in run:
        fig_reaction_graph(tcr, out)
    if "03" in run:
        fig_cascade(tcr, out)
    if "04" in run:
        fig_snapshots(tcr, out)
    if "05" in run:
        fig_knockouts(tcr, out)
    if "06" in run:
        fig_context_disease(cs, out, Path(a.hpa), Path(a.disease), Path(a.reaction_info))
    if "07" in run:
        G = pickle.loads((Path(a.cascades) / "reaction_graph.pkl").read_bytes())
        fig_corpus(cs, G, out, Path("data/top_level_pathways.json"))
    if "08" in run:
        fig_handoff(cs, out)


if __name__ == "__main__":
    main()
