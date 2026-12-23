"""
Cascades: clean, stepped reaction graphs cut out of Reactome.

Reactome's step order comes from ``nextStep`` links between PathwaySteps.
Most links hand something on (a product of one reaction is used by the
next), but some are narrative jumps, and the top-level files are bundles of
unrelated stories. This module keeps the links that carry flow and cuts the
result into connected cascades, each a reaction graph with a ``step`` on
every reaction:

    1. merge     reaction graphs of several files into one
                 (``merge_reaction_graphs``). Node labels are only unique
                 within a file ("TSC2 [cytosol]" is unmodified TSC2 in one
                 file, phospho-TSC2 in another), so entities are merged by
                 ``state_key`` and relabelled; reactions by stable ID.
    2. flow      label every ``next_step`` edge A -> B by what connects A's
                 products to what B needs (inputs, catalyst, regulators),
                 ignoring currency molecules (ATP, H2O, ...):

                     direct        an output of A is an input / catalyst /
                                   regulator of B
                     set_member    one is a member of the other, an entity
                                   set (transitively): A makes p-FOXO1, B
                                   takes any p-FOXO
                     new_part      B needs something containing a part A
                                   made (a leaf in A's outputs but not its
                                   inputs: the phosphorylated, cleaved or
                                   moved protein)
                     in_complex    one is inside the other through complexes
                     shared_part   both contain a common part
                     same_protein  only a protein in common, in other states
                     none          nothing in common

                 Against random reaction pairs from the same sub-pathway
                 (``flow_baseline``; each kind among the pairs not caught
                 by an earlier kind), curated links are direct ~5x,
                 set_member ~30x, new_part ~6x and shared_part ~2x as
                 often; in_complex, same_protein and none are not enriched
                 and don't count as flow.

    3. repair    curators write branching cascades as one sequence, so a
                 link can carry nothing while B's input was made a few
                 steps earlier; link that earlier producer (``inferred``)
                 (``repair_links``).
    4. cut       keep the ``next_step`` edges whose flow is in ``keep``
                 (default direct, set_member, new_part, shared_part);
                 score each Reactome pathway
                 by how much of it is one connected cascade and select the
                 largest pathways that are (``find_cascades``).
    5. step      ``step`` on each reaction = longest path from a start in
                 the kept ``next_step`` DAG; reactions on a cycle (feedback
                 loop) share a step and a ``loop`` id.

A pathway "makes sense" when its largest flow-connected piece holds most
of its reactions (``coherence``, default >= 0.8, with >= 5 reactions over
>= 3 steps). Catalogue pathways (receptors binding ligands one by one)
never do; bundles (Immune System) don't, but their sub-pathways may.

A cascade is a copy of the merged graph restricted to its reactions, their
participants and the parts of those (complexes / sets), with only the kept
``next_step`` edges. ``reaction_graph.to_hypergraph`` turns one into a
hypergraph; ``snapshots`` gives the temporal sequence.

    G, found = build_cascades("data/biopax3")
    table = cascade_table(found)                  # one row per cascade
    C = found[0]                                  # a pathway's cascade
    step_layers(C)                                # reactions per step
    H = to_hypergraph(C)

    python -m reactome_graphs.cascades data/biopax3 --out data/cascades
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import typing
from pathlib import Path

import networkx as nx

DISEASE = "R-HSA-1643685"
FLOW_KINDS = ("direct", "set_member", "new_part", "in_complex", "shared_part", "same_protein", "none")
FLOW = ("direct", "set_member", "new_part", "shared_part")
STRONG_FLOW = ("direct", "set_member")
NEEDS = ("input", "catalyst", "regulator")
STRUCTURE = ("component", "member")

# cofactors, energy carriers, water, ions: they connect almost everything
CURRENCY = frozenset({
    "ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "UTP", "UDP", "UMP", "CTP", "CDP", "CMP", "dATP", "dADP",
    "H2O", "H+", "O2", "CO2", "HCO3-", "Pi", "PPi", "NH4+", "NH3", "H2O2",
    "NAD", "NAD+", "NADH", "TPN", "TPNH", "NADP+", "NADPH", "FAD", "FADH2", "FMN", "FMNH2",
    "CoA-SH", "CoA", "SAM", "SAH", "AdoMet", "AdoHcy", "PAPS", "PAP",
    "Na+", "K+", "Cl-", "Mg2+", "Mn2+", "Zn2+", "Fe2+", "Fe3+", "Cu+", "Cu2+", "Co2+",
})

# per-file attributes that mean nothing after a merge (recomputed per cascade)
_FILE_LOCAL = ("entity_ids", "reaction_id", "time", "local_order", "step_id", "order_confidence")


# ── 1. merge ─────────────────────────────────────────────────────────────


def merge_reaction_graphs(graphs: typing.Mapping[str, nx.MultiDiGraph] | typing.Iterable[nx.MultiDiGraph]
                          ) -> nx.MultiDiGraph:
    """Union of reaction graphs (``parse_biopax_into_reaction_graph``).

    ``graphs`` may be {source name: graph}; reactions then get ``sources``
    (the files they occur in). Entities are merged by ``state_key`` and keyed
    by their label ("name [location]") when that label means one state across
    all graphs, else "label #stable ID". Reactions keep their stable ID.
    File-local attributes (BioPAX IDs, ranks) are dropped."""
    named = graphs.items() if isinstance(graphs, typing.Mapping) else ((None, g) for g in graphs)
    named = list(named)

    labels: dict = collections.defaultdict(collections.Counter)    # state_key -> base labels
    sids: dict = collections.defaultdict(set)
    for _, g in named:
        for n, d in g.nodes(data=True):
            if d["kind"] == "entity":
                labels[d["state_key"]][n.split(" #")[0]] += 1
                if d.get("stable_id"):
                    sids[d["state_key"]].add(d["stable_id"])
    label = {k: c.most_common(1)[0][0] for k, c in labels.items()}
    states_per_label = collections.Counter(label.values())
    key = {}
    for k, lab in label.items():
        if states_per_label[lab] == 1:
            key[k] = lab
        else:
            tag = min(sids[k]) if sids[k] else hashlib.sha1(k.encode()).hexdigest()[:8]
            key[k] = f"{lab} #{tag}"

    M = nx.MultiDiGraph()
    for src, g in named:
        node = {n: key[d["state_key"]] if d["kind"] == "entity" else n for n, d in g.nodes(data=True)}
        for n, d in g.nodes(data=True):
            m = node[n]
            if m not in M:
                M.add_node(m, **{a: v for a, v in d.items() if a not in _FILE_LOCAL and a != "stable_id"})
                if d["kind"] == "entity":
                    M.nodes[m]["stable_ids"] = sorted(sids[d["state_key"]])
                else:
                    M.nodes[m]["stable_id"] = d.get("stable_id")
            if src is not None and d["kind"] == "reaction":
                M.nodes[m].setdefault("sources", []).append(src)
        for u, v, k, d in g.edges(keys=True, data=True):
            a, b = node[u], node[v]
            if a != b:
                M.add_edge(a, b, key=k, **d)
    tree: dict = {}
    for _, g in named:
        for pid, rec in g.graph.get("pathways", {}).items():
            t = tree.setdefault(pid, {"name": rec["name"], "children": set(), "reactions": set()})
            t["children"] |= set(rec["children"])
            t["reactions"] |= set(rec["reactions"])
    M.graph["pathways"] = {pid: {"name": t["name"], "children": sorted(t["children"]),
                                 "reactions": sorted(t["reactions"])} for pid, t in tree.items()}
    return M


# ── 2. flow ──────────────────────────────────────────────────────────────


class _Flow:
    """Classifies reaction pairs A -> B by what A's outputs share with B's needs."""

    def __init__(self, G: nx.MultiDiGraph, currency: typing.Collection[str] = CURRENCY):
        self.G = G
        self.parts: dict = collections.defaultdict(set)
        self.members: dict = collections.defaultdict(set)
        for u, v, k in G.edges(keys=True):
            if k in STRUCTURE:
                self.parts[v].add(u)
            if k == "member":
                self.members[v].add(u)
        self.skip = {n for n, d in G.nodes(data=True)
                     if d["kind"] == "entity" and d.get("entity_type") == "small_molecule" and d.get("name") in currency}
        self.memo: dict = {}
        self.mmemo: dict = {}
        self.nmemo: dict = {}

    def closure(self, n) -> frozenset:
        """``n`` and everything it is built from or stands for, minus currency."""
        if n not in self.memo:
            self.memo[n] = frozenset()             # cycle guard
            out = set() if n in self.skip else {n}
            for c in self.parts[n]:
                out |= self.closure(c)
            self.memo[n] = frozenset(out)
        return self.memo[n]

    def set_closure(self, n) -> frozenset:
        """``n`` and its set members, transitively through sets only."""
        if n not in self.mmemo:
            self.mmemo[n] = frozenset({n})
            out = {n}
            for c in self.members[n]:
                out |= self.set_closure(c)
            self.mmemo[n] = frozenset(out)
        return self.mmemo[n]

    def supplies(self, out: set, n) -> str | None:
        """How outputs ``out`` provide needed entity ``n``: direct / set_member / None."""
        if n in out:
            return "direct"
        if any(o in self.set_closure(n) or n in self.set_closure(o) for o in out):
            return "set_member"
        return None

    def made(self, r) -> frozenset:
        """Leaves in ``r``'s outputs that are not in its inputs."""
        if r not in self.nmemo:
            ins = {u for u, _, k in self.G.in_edges(r, keys=True) if k == "input"}
            before = set().union(*(self.closure(x) for x in ins)) if ins else set()
            after = set().union(*(self.closure(x) for x in self.outputs(r))) if self.outputs(r) else set()
            self.nmemo[r] = frozenset(x for x in after - before if self.G.nodes[x].get("logic") is None)
        return self.nmemo[r]

    def proteins(self, nodes) -> set:
        return {self.G.nodes[e]["uniprot"] for n in nodes for e in self.closure(n) if self.G.nodes[e].get("uniprot")}

    def outputs(self, r) -> set:
        return {v for _, v, k in self.G.out_edges(r, keys=True) if k == "output"} - self.skip

    def needs(self, r) -> set:
        return {u for u, _, k in self.G.in_edges(r, keys=True) if k in NEEDS} - self.skip

    def __call__(self, a, b) -> str:
        out, need = self.outputs(a), self.needs(b)
        kinds = {self.supplies(out, n) for n in need}
        if "direct" in kinds:
            return "direct"
        if "set_member" in kinds:
            return "set_member"
        oc = {x: self.closure(x) for x in out}
        nc = {x: self.closure(x) for x in need}
        if nc and self.made(a) & set().union(*nc.values()):
            return "new_part"
        if any(o in c for o in out for c in nc.values()) or any(n in c for n in need for c in oc.values()):
            return "in_complex"
        if set().union(*oc.values()) & set().union(*nc.values()):
            return "shared_part"
        if self.proteins(out) & self.proteins(need):
            return "same_protein"
        return "none"


def label_flow(G: nx.MultiDiGraph, currency: typing.Collection[str] = CURRENCY) -> collections.Counter:
    """Set ``flow`` on every ``next_step`` edge of ``G``; returns the counts."""
    f = _Flow(G, currency)
    counts = collections.Counter()
    for u, v, k, d in G.edges(keys=True, data=True):
        if k == "next_step" and not d.get("inferred"):
            d["flow"] = f(u, v)
            counts[d["flow"]] += 1
    return counts


def repair_links(G: nx.MultiDiGraph, keep: typing.Collection[str] = FLOW, max_hops: int = 10,
                 currency: typing.Collection[str] = CURRENCY) -> int:
    """Add inferred ``next_step`` edges where the curated order hides the flow.

    Curators often write a branching cascade as one sequence, so a link
    P -> B can carry nothing while the flow skips over it. In TCR signalling
    "PDK1 translocation -> PKC theta translocation": PKC theta needs the DAG
    that PLC-gamma1 made earlier; "PKC theta phosphorylation -> CARMA1
    translocation": active PKC theta is used later, to phosphorylate CARMA1.
    For each curated link P -> B whose flow is not in ``keep``:

        back      walk back from P along curated ``next_step`` links and link
                  the nearest reaction supplying each thing B needs -> B
        forward   walk on from B and link P -> the nearest reaction using
                  each of P's products

    (non-currency, directly or as a set member, up to ``max_hops`` links).
    New edges get ``inferred=True``, their ``flow`` and ``hops``. Run
    ``label_flow`` first; returns the number added."""
    f = _Flow(G, currency)
    curated = nx.DiGraph((u, v) for u, v, k, d in G.edges(keys=True, data=True)
                         if k == "next_step" and not d.get("inferred"))
    broken = [(u, v) for u, v, k, d in G.edges(keys=True, data=True)
              if k == "next_step" and not d.get("inferred") and d.get("flow") not in keep]
    added = 0

    def link(a, b, kinds, hops):
        nonlocal added
        if a != b and not G.has_edge(a, b, "next_step"):
            G.add_edge(a, b, key="next_step", type="next_step", inferred=True, hops=hops,
                       flow="direct" if "direct" in kinds else "set_member")
            added += 1

    def walk(start, step, wanted, match):
        """Breadth-first from ``start`` along ``step``; ``match(x, wanted)``
        gives {item: kind} found at x; each item is taken at its nearest x."""
        frontier, seen, hops = [start], {start}, 0
        while wanted and frontier and hops < max_hops:
            nxt = []
            for x in frontier:
                for y in step(x):
                    if y not in seen:
                        seen.add(y)
                        nxt.append(y)
            hops += 1
            for y in nxt:
                hits = match(y, wanted)
                if hits:
                    yield y, hits, hops
                    wanted = wanted - set(hits)
            frontier = nxt

    for p, b in broken:
        needs = set(f.needs(b)) - {n for n in f.needs(b) if f.supplies(f.outputs(p), n)}
        back = lambda y, w: {n: k for n in w if (k := f.supplies(f.outputs(y), n))}
        if f.outputs(p) and needs and (k := back(p, needs)):
            needs -= set(k)
        for a, hits, hops in walk(p, curated.predecessors, needs, back):
            link(a, b, set(hits.values()), hops)
        made = set(f.outputs(p))
        fwd = lambda y, w: {o: k for o in w for n in f.needs(y) if (k := f.supplies({o}, n))}
        for c, hits, hops in walk(b, curated.successors, made, fwd):
            link(p, c, set(hits.values()), hops)
    return added


def flow_baseline(G: nx.MultiDiGraph, currency: typing.Collection[str] = CURRENCY, seed: int = 0) -> dict:
    """Flow shares of the curated ``next_step`` edges next to random reaction
    pairs from the same sub-pathway (one random partner per edge), so the
    flow labels can be read against chance. ``enrichment`` compares each
    kind among the pairs not already caught by an earlier kind (the kinds
    are tested in ``FLOW_KINDS`` order). Run ``label_flow`` first."""
    f = _Flow(G, currency)
    rng = random.Random(seed)
    by_pw = collections.defaultdict(list)
    for n, d in G.nodes(data=True):
        if d["kind"] == "reaction":
            by_pw[d.get("pathway")].append(n)
    curated = collections.Counter()
    rand = collections.Counter()
    for u, v, k, d in G.edges(keys=True, data=True):
        if k != "next_step" or d.get("inferred"):
            continue
        curated[d["flow"]] += 1
        pool = by_pw[G.nodes[u].get("pathway")]
        if len(pool) > 1:
            w = rng.choice(pool)
            while w == u:
                w = rng.choice(pool)
            rand[f(u, w)] += 1
    out, left_c, left_r = {}, sum(curated.values()), sum(rand.values())
    for k in FLOW_KINDS:      # kinds are tested in order: compare among pairs not caught earlier
        out[k] = {"next_step": curated[k] / max(sum(curated.values()), 1),
                  "random_same_subpathway": rand[k] / max(sum(rand.values()), 1),
                  "enrichment": (curated[k] / max(left_c, 1)) / max(rand[k] / max(left_r, 1), 1e-9)}
        left_c -= curated[k]
        left_r -= rand[k]
    return out


# ── 4. cut, 5. step ─────────────────────────────────────────────────────


def step_graph(G: nx.MultiDiGraph, keep: typing.Collection[str] = FLOW) -> nx.DiGraph:
    """Reactions of ``G`` with the ``next_step`` edges whose flow is in ``keep``."""
    S = nx.DiGraph()
    S.add_nodes_from(n for n, d in G.nodes(data=True) if d["kind"] == "reaction")
    S.add_edges_from((u, v) for u, v, k, d in G.edges(keys=True, data=True)
                     if k == "next_step" and d.get("flow") in keep)
    return S


def assign_steps(S: nx.DiGraph) -> tuple[dict, dict]:
    """{reaction: step}, {reaction: loop id} for a step graph: longest path
    from a start; a cycle is one step."""
    C = nx.condensation(S)
    step = {}
    for c in nx.topological_sort(C):
        step[c] = max((step[p] + 1 for p in C.predecessors(c)), default=0)
    mapping = C.graph["mapping"]
    loops = {c: i for i, c in enumerate(c for c in C if len(C.nodes[c]["members"]) > 1)}
    return ({r: step[mapping[r]] for r in S},
            {r: loops[mapping[r]] for r in S if mapping[r] in loops})


def cascade_subgraph(G: nx.MultiDiGraph, reactions: typing.Iterable[str],
                     keep: typing.Collection[str] = FLOW) -> nx.MultiDiGraph:
    """Copy of ``G`` with ``reactions``, their participants and the parts of
    those, keeping only ``next_step`` edges with flow in ``keep``."""
    reactions = set(reactions)
    nodes = set(reactions)
    stack = []
    for r in reactions:
        stack += [u for u, _, k in G.in_edges(r, keys=True) if k != "next_step"]
        stack += [v for _, v, k in G.out_edges(r, keys=True) if k != "next_step"]
    while stack:
        n = stack.pop()
        if n not in nodes:
            nodes.add(n)
            stack += [u for u, _, k in G.in_edges(n, keys=True) if k in STRUCTURE]
    C = G.subgraph(nodes).copy()
    C.graph = {}
    C.remove_edges_from([(u, v, k) for u, v, k, d in C.edges(keys=True, data=True)
                         if k == "next_step" and d.get("flow") not in keep])
    return C


def pathway_reactions_map(G: nx.MultiDiGraph) -> dict[str, frozenset]:
    """{pathway stable ID: all reactions under it} from ``G.graph["pathways"]``."""
    T = G.graph.get("pathways", {})
    memo: dict = {}

    def under(p):
        if p not in memo:
            memo[p] = frozenset()                  # cycle guard
            out = set(T[p]["reactions"])
            for c in T[p]["children"]:
                if c in T:
                    out |= under(c)
            memo[p] = frozenset(r for r in out if r in G)
        return memo[p]

    return {p: under(p) for p in T}


def score_pathways(G: nx.MultiDiGraph, keep: typing.Collection[str] = FLOW, S: nx.DiGraph | None = None) -> dict:
    """Per pathway: how much of it is one connected cascade.

    {pathway: {"name", "reactions", "largest" (reactions of its largest
    weakly connected piece of kept links), "coherence" (largest / reactions),
    "steps" (of the largest piece), "pieces" (pieces of >= 2 reactions),
    "unlinked" (reactions with no kept link inside the pathway)}}"""
    S = S if S is not None else step_graph(G, keep)
    T = G.graph.get("pathways", {})
    out = {}
    for p, R in pathway_reactions_map(G).items():
        if not R:
            continue
        sub = S.subgraph(R)
        pieces = sorted(nx.weakly_connected_components(sub), key=len, reverse=True)
        big = pieces[0]
        step, _ = assign_steps(sub.subgraph(big))
        out[p] = {"name": T[p]["name"], "reactions": len(R), "largest": frozenset(big),
                  "coherence": len(big) / len(R), "steps": max(step.values()) + 1,
                  "pieces": sum(len(c) > 1 for c in pieces), "unlinked": sum(sub.degree(r) == 0 for r in R)}
    return out


def _walk(G: nx.MultiDiGraph, ok) -> tuple[list[str], list[str]]:
    """Walk the hierarchy down from the top-level pathways, stopping at
    pathways where ``ok``. Returns (chosen, rejected): chosen minus any
    under another chosen one (the hierarchy is a DAG); rejected deepest
    first, without the top-level pathways."""
    T = G.graph.get("pathways", {})
    children = {c for t in T.values() for c in t["children"]}
    roots = sorted(p for p in T if p not in children)
    depth = {p: 0 for p in roots}
    chosen, rejected, seen = [], [], set()
    stack = list(reversed(roots))
    while stack:
        p = stack.pop()
        if p in seen or p not in T:
            continue
        seen.add(p)
        if ok(p):
            chosen.append(p)
            continue
        if depth[p] > 0:
            rejected.append(p)
        for c in reversed(T[p]["children"]):
            depth.setdefault(c, depth[p] + 1)
            stack.append(c)
    below: set = set()
    for p in chosen:
        stack = list(T[p]["children"])
        while stack:
            c = stack.pop()
            if c not in below and c in T:
                below.add(c)
                stack += T[c]["children"]
    return [p for p in chosen if p not in below], sorted(rejected, key=lambda p: -depth[p])


def select_pathways(G: nx.MultiDiGraph, scores: dict, min_coherence: float = 0.8, min_reactions: int = 5,
                    min_steps: int = 3) -> list[str]:
    """Largest pathways that make sense: walk the hierarchy down from the
    top-level pathways and take the first pathway on each branch whose
    largest piece holds >= ``min_coherence`` of its reactions, with >=
    ``min_reactions`` reactions over >= ``min_steps`` steps. A pathway
    under a selected one (the hierarchy is a DAG) is dropped."""
    return _walk(G, lambda p: _ok(scores.get(p), min_coherence, min_reactions, min_steps))[0]


def _ok(s, min_coherence, min_reactions, min_steps) -> bool:
    return (s is not None and s["coherence"] >= min_coherence
            and len(s["largest"]) >= min_reactions and s["steps"] >= min_steps)


def find_cascades(G: nx.MultiDiGraph, keep: typing.Collection[str] = FLOW, min_coherence: float = 0.8,
                  min_reactions: int = 5, min_steps: int = 3, pieces: bool = True,
                  scores: dict | None = None) -> list[nx.MultiDiGraph]:
    """Cascades, largest first. Run ``label_flow`` (and ``repair_links``) first.

    ``kind="pathway"``: one per selected pathway (``select_pathways``), its
    largest piece. ``kind="piece"`` (with ``pieces``): pathways that don't
    make sense as a whole can still hold sizeable connected pieces; going
    through the rejected pathways deepest first, every piece of their not
    yet covered reactions with >= ``min_reactions`` reactions over >=
    ``min_steps`` steps. Top-level pathways are never cut into pieces.

    Each is a ``cascade_subgraph`` with ``step`` (and ``loop``) on its
    reactions and a summary in ``.graph``."""
    S = step_graph(G, keep)
    scores = scores if scores is not None else score_pathways(G, keep, S)
    under = pathway_reactions_map(G)
    T = G.graph.get("pathways", {})
    chosen, rejected = _walk(G, lambda p: _ok(scores.get(p), min_coherence, min_reactions, min_steps))
    out = [_cascade(G, S, scores[p]["largest"], keep, p, scores[p], "pathway") for p in chosen]
    if pieces:
        covered = set().union(*(scores[p]["largest"] for p in chosen)) if chosen else set()
        for p in rejected:
            left = under[p] - covered
            sub = S.subgraph(left)
            for i, piece in enumerate(sorted(nx.weakly_connected_components(sub), key=len, reverse=True)):
                if len(piece) < min_reactions:
                    break
                step, _ = assign_steps(sub.subgraph(piece))
                if max(step.values()) + 1 < min_steps:
                    continue
                sc = {"name": T[p]["name"], "reactions": len(under[p]), "coherence": len(piece) / len(under[p])}
                out.append(_cascade(G, S, piece, keep, f"{p}:{i}", sc, "piece", pathway=p))
                covered |= piece
    return sorted(out, key=lambda C: -C.graph["reactions"])


def _cascade(G, S, reactions, keep, cid, sc, kind, pathway=None) -> nx.MultiDiGraph:
    sub = S.subgraph(reactions)
    step, loop = assign_steps(sub)
    C = cascade_subgraph(G, reactions, keep)
    for r in sub:
        C.nodes[r]["step"] = step[r]
        if r in loop:
            C.nodes[r]["loop"] = loop[r]
    C.graph.update(_summary(G, C, sub, step, loop, cid, sc))
    C.graph["kind"] = kind
    C.graph["pathway"] = pathway or cid
    return C


def _summary(G, C, sub, step, loop, pid, sc) -> dict:
    R = list(sub)
    sources = collections.Counter(s for r in R for s in G.nodes[r].get("sources", ()))
    entities = [n for n, d in C.nodes(data=True) if d["kind"] == "entity"]
    curated = [(u, v) for u, v, k, d in G.subgraph(R).edges(keys=True, data=True)
               if k == "next_step" and not d.get("inferred")]
    inferred = sum(1 for u, v in sub.edges if G.edges[u, v, "next_step"].get("inferred"))
    return {
        "id": pid,
        "name": sc["name"],
        "coherence": round(sc["coherence"], 3),
        "pathway_reactions": sc["reactions"],
        "reactions": len(R),
        "steps": max(step.values()) + 1,
        "starts": sum(1 for r in R if sub.in_degree(r) == 0),
        "ends": sum(1 for r in R if sub.out_degree(r) == 0),
        "loops": len(set(loop.values())),
        "entities": len(entities),
        "proteins": sum(C.nodes[n].get("entity_type") == "protein" and not C.nodes[n].get("logic") for n in entities),
        "links": sub.number_of_edges(),
        "links_direct": sum(1 for u, v in sub.edges if G.edges[u, v, "next_step"].get("flow") == "direct"),
        "links_inferred": inferred,
        "links_dropped": len(curated) - (sub.number_of_edges() - inferred),
        "sources": [s for s, _ in sources.most_common()],
    }


def step_layers(C: nx.MultiDiGraph) -> list[list[str]]:
    """Reactions of a cascade grouped by ``step``."""
    layers = collections.defaultdict(list)
    for n, d in C.nodes(data=True):
        if d["kind"] == "reaction":
            layers[d["step"]].append(n)
    return [sorted(layers[s]) for s in range(max(layers) + 1)] if layers else []


def snapshots(C: nx.MultiDiGraph, cumulative: bool = True) -> list[nx.MultiDiGraph]:
    """The cascade as a sequence of graphs, one per step: the reactions of
    that step (``cumulative``: of all steps so far) with their participants.
    Views of ``C``, not copies."""
    out, seen = [], set()
    for layer in step_layers(C):
        rs = seen | set(layer) if cumulative else set(layer)
        seen |= set(layer)
        nodes = set(rs)
        for r in rs:
            nodes.update(nx.all_neighbors(C, r))
        stack = [n for n in nodes if C.nodes[n]["kind"] == "entity"]
        while stack:
            n = stack.pop()
            for u, _, k in C.in_edges(n, keys=True):
                if k in STRUCTURE and u not in nodes:
                    nodes.add(u)
                    stack.append(u)
        out.append(C.subgraph(nodes))
    return out


# ── persistence: what survives a hand-off ────────────────────────────────

OUTPUT_FATES = ("as_is", "inside", "later", "leaves")
NEED_ORIGINS = ("from_a", "built_from_a", "made_earlier", "outside")


def handoffs(C: nx.MultiDiGraph, currency: typing.Collection[str] = CURRENCY, detail: bool = False) -> list[dict]:
    """One row per ``next_step`` link A -> B of a cascade: what happens to
    A's outputs and where B's needs (inputs, catalyst, regulators) come
    from, currency molecules ignored.

        A's outputs   as_is     B needs it, same entity state
                      inside    B needs a complex / set it is part or member of,
                                or that holds the part A newly made (moved,
                                modified protein)
                      later     not B, but a reaction downstream of A needs it
                      leaves    nothing downstream needs it
        B's needs     from_a        an output of A, same state
                      built_from_a  a complex / set containing an output of A
                      made_earlier  made by another reaction upstream of B
                      outside       made nowhere upstream (starting material)

    Plus protein-level counts (UniProt of every part): ``proteins_out``,
    ``proteins_kept`` (also in B's needs), ``proteins_need``,
    ``proteins_new`` (in B's needs, not in A's outputs). ``detail``: also
    ``outputs`` {entity: fate} and ``needs`` {entity: origin}."""
    f = _Flow(C, currency)
    S = nx.DiGraph((u, v) for u, v, k in C.edges(keys=True) if k == "next_step")
    rows = []

    def related(o, n, a):
        # o is part / member of n, n a member of o, or n holds a part that
        # reaction a newly made and o carries (the moved / modified protein)
        return (o in f.closure(n) or o in f.set_closure(n) or n in f.set_closure(o)
                or bool(f.made(a) & f.closure(o) & f.closure(n)))

    for a, b in S.edges:
        outs, needs = f.outputs(a), f.needs(b)
        later = set().union(set(), *(f.needs(r) for r in nx.descendants(S, a) - {b}))
        before = set().union(set(), *(f.outputs(r) for r in nx.ancestors(S, b) - {a}))
        row = {"a": a, "b": b, "flow": C.edges[a, b, "next_step"].get("flow"),
               "inferred": bool(C.edges[a, b, "next_step"].get("inferred"))}
        row |= {k: 0 for k in OUTPUT_FATES + NEED_ORIGINS}
        fate, origin = {}, {}
        for o in outs:
            fate[o] = ("as_is" if o in needs else "inside" if any(related(o, n, a) for n in needs)
                       else "later" if any(o == n or related(o, n, a) for n in later) else "leaves")
            row[fate[o]] += 1
        for n in needs:
            origin[n] = ("from_a" if n in outs else "built_from_a" if any(related(o, n, a) for o in outs)
                         else "made_earlier" if f.supplies(before, n) else "outside")
            row[origin[n]] += 1
        if detail:
            row |= {"outputs": fate, "needs": origin}
        po, pn = f.proteins(outs), f.proteins(needs)
        row |= {"proteins_out": len(po), "proteins_kept": len(po & pn), "proteins_need": len(pn),
                "proteins_new": len(pn - po)}
        rows.append(row)
    return rows


def step_overlap(C: nx.MultiDiGraph, currency: typing.Collection[str] = CURRENCY) -> list[dict]:
    """Jaccard overlap of the entities taking part (inputs, outputs,
    catalysts, regulators; currency ignored) in consecutive steps, by
    entity state and by protein (UniProt of every part). How persistent the
    nodes of non-cumulative ``snapshots`` are."""
    f = _Flow(C, currency)
    out = []
    layers = step_layers(C)
    ents = [set().union(*(f.outputs(r) | f.needs(r) for r in layer)) for layer in layers]
    for t in range(len(layers) - 1):
        a, b = ents[t], ents[t + 1]
        pa, pb = f.proteins(a), f.proteins(b)
        out.append({"step": t, "states": len(a & b) / len(a | b) if a | b else None,
                    "proteins": len(pa & pb) / len(pa | pb) if pa | pb else None})
    return out


# ── pipeline ─────────────────────────────────────────────────────────────


def top_level_pathways(cache: str | Path | None = "data/top_level_pathways.json", species: str = "9606") -> list[dict]:
    """Reactome's top-level pathways [{"stId", "displayName", ...}] from the
    Content Service, cached as JSON."""
    if cache is not None and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    import requests

    r = requests.get(f"https://reactome.org/ContentService/data/pathways/top/{species}", timeout=60)
    r.raise_for_status()
    top = r.json()
    if cache is not None:
        Path(cache).write_text(json.dumps(top))
    return top


def build_cascades(biopax_dir: str | Path, pathways: typing.Iterable[str] | None = None,
                   exclude: typing.Iterable[str] = (DISEASE,), keep: typing.Collection[str] = FLOW,
                   repair: bool = True, min_coherence: float = 0.8, min_reactions: int = 5,
                   min_steps: int = 3, pieces: bool = True, currency: typing.Collection[str] = CURRENCY,
                   top_level_cache: str | Path | None = "data/top_level_pathways.json",
                   progress: bool = True) -> tuple[nx.MultiDiGraph, list[nx.MultiDiGraph]]:
    """Parse ``pathways`` (stable IDs; default: all human top-level pathways
    except Disease) from ``biopax_dir/<id>.xml``, merge, label flow, repair
    links and cut into cascades. Each file holds its whole sub-tree, so the
    top-level files cover everything. Returns (merged graph, cascades)."""
    from .parser import ReactomeBioPAX

    if pathways is None:
        pathways = [p["stId"] for p in top_level_pathways(top_level_cache)]
    pathways = [p for p in pathways if p not in set(exclude)]
    graphs = {}
    for pid in pathways:
        if progress:
            print(f"parsing {pid}", flush=True)
        graphs[pid] = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph(
            str(Path(biopax_dir) / f"{pid}.xml"))
    G = merge_reaction_graphs(graphs)
    label_flow(G, currency)
    if repair:
        repair_links(G, keep, currency=currency)
    return G, find_cascades(G, keep, min_coherence, min_reactions, min_steps, pieces)


def cascade_table(cascades: typing.Iterable[nx.MultiDiGraph]):
    """One row per cascade (pandas DataFrame) from the ``.graph`` summaries."""
    import pandas as pd

    rows = []
    for C in cascades:
        g = {k: v for k, v in C.graph.items() if k != "pathways"}
        g["sources"] = "; ".join(g["sources"])
        rows.append(g)
    return pd.DataFrame(rows).set_index("id")


def report(G: nx.MultiDiGraph, cascades: list[nx.MultiDiGraph], keep: typing.Collection[str] = FLOW,
           baseline: bool = True, sweep: typing.Iterable[float] = (0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Headline numbers: links by flow (against random pairs), repairs, how
    many pathways make sense at several coherence thresholds, and the
    cascades by size."""
    R = [n for n, d in G.nodes(data=True) if d["kind"] == "reaction"]
    ns = [d for _, _, k, d in G.edges(keys=True, data=True) if k == "next_step"]
    flow = collections.Counter(d["flow"] for d in ns if not d.get("inferred"))
    linked = {n for u, v, k, d in G.edges(keys=True, data=True)
              if k == "next_step" and not d.get("inferred") for n in (u, v)}
    covered = set().union(*(set(n for n, d in C.nodes(data=True) if d["kind"] == "reaction") for C in cascades))
    sizes = [C.graph["reactions"] for C in cascades]
    bins = [(5, 9), (10, 24), (25, 49), (50, 99), (100, 249), (250, 10**9)]
    scores = score_pathways(G, keep)
    out = {
        "reactions": len(R),
        "reactions_with_curated_link": len(linked),
        "curated_links": sum(flow.values()),
        "flow": {k: flow[k] for k in FLOW_KINDS},
        "inferred_links": sum(1 for d in ns if d.get("inferred")),
        "pathways": len(G.graph.get("pathways", {})),
        "pathways_with_5_reactions": sum(s["reactions"] >= 5 for s in scores.values()),
        "cascades": len(cascades),
        "cascades_pathway": sum(C.graph["kind"] == "pathway" for C in cascades),
        "cascades_piece": sum(C.graph["kind"] == "piece" for C in cascades),
        "reactions_in_cascades": len(covered),
        "reactions_in_pathway_cascades": len(set().union(*(
            set(n for n, d in C.nodes(data=True) if d["kind"] == "reaction")
            for C in cascades if C.graph["kind"] == "pathway"))),
        "cascades_by_size": {f"{a}-{b}" if b < 10**9 else f"{a}+": sum(a <= s <= b for s in sizes) for a, b in bins},
        "steps_median": sorted(C.graph["steps"] for C in cascades)[len(cascades) // 2] if cascades else 0,
        "largest": max(sizes, default=0),
        "coherence_sweep": {},
    }
    for th in sweep:
        sel = select_pathways(G, scores, min_coherence=th)
        cov = set().union(*(scores[p]["largest"] for p in sel)) if sel else set()
        out["coherence_sweep"][th] = {"cascades": len(sel), "reactions": len(cov)}
    if baseline:
        out["baseline"] = flow_baseline(G)
    return out


def save(G: nx.MultiDiGraph, cascades: list[nx.MultiDiGraph], out_dir: str | Path) -> None:
    """``reaction_graph.pkl`` (merged, flow-labelled), ``cascades.pkl`` (list
    of graphs) and ``cascades.csv`` (``cascade_table``) in ``out_dir``."""
    import pickle

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "reaction_graph.pkl", "wb") as f:
        pickle.dump(G, f)
    with open(out / "cascades.pkl", "wb") as f:
        pickle.dump(cascades, f)
    cascade_table(cascades).to_csv(out / "cascades.csv")


def _main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("biopax_dir")
    ap.add_argument("--out", default="data/cascades")
    ap.add_argument("--min-coherence", type=float, default=0.8)
    ap.add_argument("--min-reactions", type=int, default=5)
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument("--keep", nargs="+", default=list(FLOW), choices=FLOW_KINDS)
    ap.add_argument("--no-pieces", action="store_true", help="only whole pathways that make sense")
    a = ap.parse_args(argv)
    G, found = build_cascades(a.biopax_dir, keep=a.keep, min_coherence=a.min_coherence,
                              min_reactions=a.min_reactions, min_steps=a.min_steps, pieces=not a.no_pieces)
    save(G, found, a.out)
    print(json.dumps(report(G, found), indent=2))


__all__ = ["CURRENCY", "FLOW", "STRONG_FLOW", "FLOW_KINDS", "merge_reaction_graphs", "label_flow", "repair_links", "flow_baseline",
           "step_graph", "assign_steps", "cascade_subgraph", "pathway_reactions_map", "score_pathways",
           "select_pathways", "find_cascades", "step_layers", "snapshots", "handoffs", "step_overlap",
           "top_level_pathways", "build_cascades", "cascade_table", "report", "save"]


if __name__ == "__main__":
    _main()
