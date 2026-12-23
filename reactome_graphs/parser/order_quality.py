"""
How much ordering information does a Reactome BioPAX file actually carry?

All step order (``local_order``, ``global_rank``) comes from ``nextStep``
links between PathwaySteps. Where curators linked reactions into chains the
order is meaningful; where they did not — e.g. GPCR sub-pathways such as
"Chemokine receptors bind chemokines", which are catalogues of independent
receptor–ligand binding events — ``global_rank`` is only a deterministic
tie-break and should not be read as time.

Per reaction (``parser.reaction_order_confidence``):
    chain     on a nextStep chain of >= 3 steps
    linked    has a nextStep link, but the longest chain through it is < 3
    unlinked  no nextStep link in or out — its rank is arbitrary

Per sub-pathway (``parser.subpathway_order``), from the pathway's own
pathwayOrder steps (a step listed by several pathways counts for each):
    ordered_pair_share  fraction of step pairs ordered by the nextStep DAG
    unlinked_share      fraction of steps with no nextStep link
    kind                'catalogue' (unlinked_share >= 0.5),
                        'ordered'   (ordered_pair_share >= 0.5),
                        'partial'   otherwise
"""

import networkx as nx

CHAIN_MIN_STEPS = 3
CATALOGUE_UNLINKED_SHARE = 0.5
ORDERED_PAIR_SHARE = 0.5
_CONFIDENCE_RANK = {"unlinked": 0, "linked": 1, "chain": 2}


def compute_order_quality(parser) -> None:
    """Attach order-confidence annotations to a parsed ``_ParserBase``."""
    steps = parser.reactionOrder
    D = nx.DiGraph()
    D.add_nodes_from(steps)
    for sid, (_, next_steps) in steps.items():
        D.add_edges_from((sid, n) for n in next_steps if n in steps)

    C = nx.condensation(D)
    mapping = C.graph["mapping"]
    topo = list(nx.topological_sort(C))

    # longest chain (in steps) through each SCC = up + down + 1
    up = dict.fromkeys(C, 0)
    down = dict.fromkeys(C, 0)
    for c in topo:
        for s in C.successors(c):
            up[s] = max(up[s], up[c] + 1)
    for c in reversed(topo):
        for s in C.successors(c):
            down[c] = max(down[c], down[s] + 1)

    step_conf: dict[str, str] = {}
    for sid in steps:
        if D.degree(sid) == 0:
            step_conf[sid] = "unlinked"
        else:
            c = mapping[sid]
            chain = up[c] + down[c] + 1
            step_conf[sid] = "chain" if chain >= CHAIN_MIN_STEPS else "linked"

    reaction_conf: dict[str, str] = {}
    for sid, (details, _) in steps.items():
        rid = details[0]
        if rid is None:
            continue
        prev = reaction_conf.get(rid)
        if prev is None or _CONFIDENCE_RANK[step_conf[sid]] > _CONFIDENCE_RANK[prev]:
            reaction_conf[rid] = step_conf[sid]
    for rid in parser.reactions:  # reactions with no PathwayStep at all
        reaction_conf.setdefault(rid, "unlinked")

    # step-level reachability (descendant SCCs expanded to their steps)
    desc_scc = {c: nx.descendants(C, c) for c in C}

    def ordered(a: str, b: str) -> bool:
        ca, cb = mapping[a], mapping[b]
        return ca == cb or cb in desc_scc[ca] or ca in desc_scc[cb]

    sub: dict[str, dict] = {}
    for pid, step_ids in parser.pathway_to_steps.items():
        ss = [
            s for s in dict.fromkeys(step_ids)
            if s in steps and steps[s][0][0] in parser.reactions
        ]
        if not ss:
            continue
        n = len(ss)
        pairs = n * (n - 1) // 2
        n_ordered = sum(
            ordered(ss[i], ss[j]) for i in range(n) for j in range(i + 1, n)
        )
        ordered_share = n_ordered / pairs if pairs else 1.0
        unlinked_share = sum(step_conf[s] == "unlinked" for s in ss) / n
        if unlinked_share >= CATALOGUE_UNLINKED_SHARE:
            kind = "catalogue"
        elif ordered_share >= ORDERED_PAIR_SHARE:
            kind = "ordered"
        else:
            kind = "partial"
        sub[pid] = {
            "name": parser.pathway_names.get(pid, pid),
            "n_steps": n,
            "ordered_pair_share": ordered_share,
            "unlinked_share": unlinked_share,
            "kind": kind,
        }

    parser.step_order_confidence = step_conf
    parser.reaction_order_confidence = reaction_conf
    parser.subpathway_order = sub
    parser._order_summary = _summarise(parser, mapping, desc_scc, step_conf)


def _summarise(parser, mapping, desc_scc, step_conf) -> dict:
    rsteps = [s for s, (d, _) in parser.reactionOrder.items() if d[0] in parser.reactions]
    n = len(rsteps)
    if n == 0:
        return {"reactions": len(parser.reactions), "stepped_reactions": 0}
    # ordered pairs among reaction steps, via SCC reachability
    scc_count: dict = {}
    for s in rsteps:
        scc_count[mapping[s]] = scc_count.get(mapping[s], 0) + 1
    n_ordered = sum(
        k * sum(scc_count.get(d, 0) for d in desc_scc[c]) + k * (k - 1) // 2
        for c, k in scc_count.items()
    )
    depth = [parser.global_step_depth[s] for s in rsteps]
    kinds = [v["kind"] for v in parser.subpathway_order.values()]
    return {
        "reactions": len(parser.reactions),
        "stepped_reactions": n,
        "depth_levels": max(depth) + 1,
        "depth0_share": depth.count(0) / n,
        "unlinked_share": sum(step_conf[s] == "unlinked" for s in rsteps) / n,
        "chain_share": sum(step_conf[s] == "chain" for s in rsteps) / n,
        "ordered_pair_share": n_ordered / (n * (n - 1) / 2) if n > 1 else 1.0,
        "subpathways": len(kinds),
        "subpathways_ordered": kinds.count("ordered"),
        "subpathways_partial": kinds.count("partial"),
        "subpathways_catalogue": kinds.count("catalogue"),
    }


def order_report(parser, verbose: bool = True) -> dict:
    """File-level ordering summary plus per-sub-pathway rows.

    Returns ``{"summary": {...}, "subpathways": [row, ...]}`` with rows sorted
    from least to most ordered. With ``verbose`` it also prints a table.
    """
    rows = sorted(
        parser.subpathway_order.values(),
        key=lambda r: (r["ordered_pair_share"], -r["unlinked_share"]),
    )
    summary = parser._order_summary
    if verbose:
        s = summary
        print(
            f"{s['stepped_reactions']}/{s['reactions']} reactions stepped, "
            f"{s['depth_levels']} depth levels\n"
            f"  depth-0 share {s['depth0_share']:.0%}, unlinked {s['unlinked_share']:.0%}, "
            f"on chains {s['chain_share']:.0%}, ordered pairs {s['ordered_pair_share']:.1%}\n"
            f"  sub-pathways: {s['subpathways_ordered']} ordered, "
            f"{s['subpathways_partial']} partial, {s['subpathways_catalogue']} catalogue"
        )
        for r in rows:
            print(
                f"  {r['kind']:9s} {r['ordered_pair_share']:5.2f} ordered "
                f"{r['unlinked_share']:4.0%} unlinked  n={r['n_steps']:<4d} {r['name']}"
            )
    return {"summary": summary, "subpathways": rows}
