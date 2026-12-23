"""
Propagation: what a cascade can still do when something is missing.

Composition (``context.presence``) says which reactions a cell *could* run:
every input and the catalyst present, through complexes (AND) and sets
(OR). It does not say whether the inputs are ever *made*. A cascade's flow
links do: ``A -> B`` means B needs something A makes. Propagation walks
the cascade in step order and marks each reaction

    fires       possible, and every need that the cascade makes is made
                by at least one reaction that fires
    absent      not possible by composition: a gene knocked out or not
                expressed, so an input / the catalyst is missing
    blocked     removed outright (a loss-of-function variant, a drug)
    cut         possible, but a need is only made upstream and no
                producer fires

Needs nothing in the cascade makes (the starting material) count as
supplied. Per need the producers are alternatives (OR); a reaction needs
all its made needs (AND). A link whose need can't be pinned down
(``new_part`` / ``shared_part`` with no single matching need) is its own
requirement. Feedback loops (``loop``) run once entered: a loop's members
fire unless a member's needs fail even with the rest of the loop firing
(greatest fixpoint inside the loop, monotone outside it).

``forced`` reactions fire whatever happens upstream (gain-of-function
variants: a constitutively active mutant doesn't wait for its signal).

    from reactome_graphs.propagate import propagate, knockout, scenario
    status = propagate(C, absent=knockout(C, ["ZAP70"]))
    s = scenario(C, genes=["ZAP70"])                       # same, with counts
    s = scenario(C, context="Jurkat")                      # after CellContext.apply
    s = scenario(C, genes=["EGF"], variants="EGFR")       # after overlay_disease

Disease reactions (``overlay_disease``) are linked to the normal reaction
they corrupt by ``variant_of``. ``variant_effects`` turns them into a
scenario: a FailedReaction blocks its normal reaction, a gain-of-function
reaction forces it.
"""

from __future__ import annotations

import collections
import typing

import networkx as nx

from .cascades import CURRENCY, _Flow, step_graph
from .context import presence, required_parts

FIRES, ABSENT, BLOCKED, CUT = "fires", "absent", "blocked", "cut"
_ANY = ("direct", "set_member", "new_part", "in_complex", "shared_part", "same_protein", "none")
# The roles through which an agonist drives a reaction (``agonist_effects``):
# the target must act on the reaction, not merely be consumed by it.
ACTS = ("catalyst", "regulator")


def _healthy(C: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """``C`` without disease nodes (``overlay_disease``)."""
    return nx.subgraph_view(C, filter_node=lambda n: not C.nodes[n].get("disease"))


def _composition(flow: _Flow, n) -> frozenset:
    """The UniProt accessions ``n`` is built from, modification state and
    compartment ignored.

    Entity nodes are keyed by ``state_key``, so a phospho-TP53 tetramer and
    a plain TP53 tetramer are different nodes and ``_Flow.supplies`` does not
    match them. That is right for flow classification -- the states really
    are different molecules -- but it leaves a reaction's need looking as if
    nothing upstream makes it, so ``requirements_by_need`` files it as
    starting material and no upstream perturbation can ever reach it.
    Comparing whole compositions (not "shares a subunit", which would let a
    single shared protein leak a block across unrelated complexes) reunites
    the states without that. Empty for anything with no protein in it, which
    never matches."""
    return frozenset(
        acc.split("-")[0] for x in flow.closure(n)
        if (acc := str(flow.G.nodes[x].get("uniprot") or ""))
    )


def knockout(C: nx.MultiDiGraph, genes: typing.Iterable[str]) -> set:
    """Nodes absent when ``genes`` are knocked out (every state of their
    proteins, mutants included), through complexes (AND) and sets (OR)."""
    genes = set(genes)
    pres = presence(C, lambda n, d: d.get("gene") not in genes)
    return {n for n, p in pres.items() if not p}


def context_absent(C: nx.MultiDiGraph, context: str) -> set:
    """Nodes absent in ``context`` (``CellContext.apply`` first)."""
    return {n for n, d in C.nodes(data=True) if d.get("present", {}).get(context) is False}


def _basal(G: nx.MultiDiGraph, flow: _Flow, n) -> bool:
    """No modified residue and no small molecule (GTP included) anywhere in
    ``n``: a resting protein or complex, not an activated one."""
    stack, seen = [n], set()
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        d = G.nodes[x]
        if d.get("modifications") or d.get("entity_type") == "small_molecule":
            return False
        stack += flow.parts[x]
    return True


def requirements_by_need(C: nx.MultiDiGraph, S: nx.DiGraph | None = None,
                         external: typing.Collection[str] = ("extracellular region",),
                         state_tolerant: bool = True) -> dict:
    """{reaction: {need: {producers}}} over the cascade's flow links. A key
    is a needed entity, or ``("link", producer)`` for a link that supplies
    no single need. Starting material (see below) and needs located in
    ``external`` compartments (ligands: supplied by the medium or other
    cells) are not keys.

    ``state_tolerant`` (default) also treats a need as supplied by a
    producer that makes the same protein composition in another
    modification state -- see ``_composition``. Pass False for the matching
    used up to 2026-12-11, which left 416 reactions unreachable by any
    upstream perturbation."""
    H = _healthy(C)
    S = step_graph(H, keep=_ANY) if S is None else S
    flow = _Flow(H, CURRENCY)
    comp = {} if state_tolerant else None

    def composition(n) -> frozenset:
        if comp is None:
            return frozenset()
        if n not in comp:
            comp[n] = _composition(flow, n)
        return comp[n]

    def same_state(outs, n) -> bool:
        """Does some output share ``n``'s whole protein composition?"""
        want = composition(n)
        return bool(want) and any(composition(o) == want for o in outs)

    out: dict = {}
    for r in S:
        groups: dict = collections.defaultdict(set)
        needs = flow.needs(r)
        for p in S.predecessors(r):
            outs = flow.outputs(p)
            made = flow.made(p)
            oc = set().union(*(flow.closure(x) for x in outs)) if outs else set()
            hit = [n for n in needs if flow.supplies(outs, n)]
            if not hit:
                hit = [n for n in needs if made & flow.closure(n)]
            if not hit:
                hit = [n for n in needs if oc & flow.closure(n)]
            if not hit:
                hit = [n for n in needs if same_state(outs, n)]
            for n in hit or [("link", p)]:
                groups[n].add(p)
        out[r] = dict(groups)
    # starting material: needed by a reaction that nothing upstream of it
    # makes, so it is there from the start (basal Lck that Csk inactivates
    # is also what CD45 regenerates later); its producers are then not
    # required anywhere. Curated links skip, so "not linked" isn't enough:
    # TRAF6-ub reaches NEMO ubiquitination without a direct link.
    # Inside a feedback loop every need has a producer upstream (the loop
    # itself), so also: a need made only within the reaction's own loop
    # and _basal (the resting insulin receptor that its recycling loop
    # regenerates) is there from the start.
    # Two reasons a need can be starting material, and they do not have the
    # same scope.
    #
    # unfed -- nothing upstream of the consumer makes it, so it is simply
    #   there at rest, for the whole cascade. Basal Lck, which Csk
    #   inactivates and CD45 regenerates, is this case: "Inactivation of Lck
    #   by Csk" has no upstream producer, and the exemption has to reach
    #   "Activation of Lck" too or knocking out the inhibitor Csk cuts all
    #   of TCR signalling.
    #
    # basal -- it *is* made upstream, but only inside the consumer's own
    #   feedback loop, so for that loop it is present from the start. This
    #   is local to the loop. A TP53 tetramer is made by "TP53 forms
    #   homotetramers"; four phosphorylations sharing a loop with it see it
    #   as basal, but seventeen other reactions are fed it directly, and
    #   exempting it cascade-wide left all seventeen unreachable by any
    #   perturbation.
    #
    # Both cases look identical by consumer counts -- each has some
    # consumers declaring and some fed -- so the arm, not the count, decides
    # the scope.
    external = set(external)
    loop_of = {r: i for i, comp in enumerate(nx.strongly_connected_components(S)) for r in comp}
    start = {n for n in H if H.nodes[n].get("location") in external}
    basal_local: dict = collections.defaultdict(set)
    for r in S:
        up = nx.ancestors(S, r)
        outside = {p for p in up if loop_of[p] != loop_of[r]}
        for n in flow.needs(r):
            fed = lambda ps: any(flow.supplies(flow.outputs(p), n) or flow.made(p) & flow.closure(n)
                                 or same_state(flow.outputs(p), n) for p in ps)
            if not fed(up):
                start.add(n)
            elif len(up) > len(outside) and not fed(outside) and _basal(H, flow, n):
                basal_local[n].add(r)
    return {r: {n: ps for n, ps in g.items()
                if n not in start and r not in basal_local.get(n, ())}
            for r, g in out.items()}


def propagate(C: nx.MultiDiGraph, absent: typing.Collection = (), blocked: typing.Collection = (),
              forced: typing.Collection = ()) -> dict[str, str]:
    """{reaction: fires / absent / blocked / cut} for the healthy reactions of
    cascade ``C``. ``absent``: nodes missing by composition (``knockout``,
    ``context_absent``; reactions in it, or with an absent input /
    catalyst, are absent). ``blocked``: reactions removed. ``forced``:
    reactions that fire regardless of upstream."""
    H = _healthy(C)
    S = step_graph(H, keep=_ANY)
    absent, blocked, forced = set(absent), set(blocked), set(forced)
    need = required_parts(H)
    status: dict = {}
    for r in S:
        if r in blocked:
            status[r] = BLOCKED
        elif r not in forced and (r in absent or any(u in absent for u in need.get(r, ()))):
            status[r] = ABSENT
    groups = requirements_by_need(C, S)
    fired: set = set()
    cond = nx.condensation(S)
    members = {c: cond.nodes[c]["members"] for c in cond}
    for c in nx.topological_sort(cond):
        alive = {r for r in members[c] if r not in status}

        def ok(r) -> bool:
            return r in forced or all(ps & (fired | alive) for ps in groups[r].values())

        changed = True
        while changed:                     # greatest fixpoint inside a loop
            drop = {r for r in alive if not ok(r)}
            alive -= drop
            changed = bool(drop)
        fired |= alive
        for r in members[c]:
            status.setdefault(r, FIRES if r in alive else CUT)
    return status


def variant_effects(C: nx.MultiDiGraph, genes: typing.Iterable[str] | str | None = None,
                    absent: typing.Collection = ()) -> dict:
    """{"blocked": {normal reactions}, "forced": {...}} from the disease
    reactions on ``C`` (``overlay_disease``), optionally only those whose
    variant protein is one of ``genes``. A gain-of-function reaction forces
    its normal reaction only if its own participants are there (not in
    ``absent``): a constitutive mutant skips the signal, not its parts."""
    if isinstance(genes, str):
        genes = [genes]
    genes = set(genes) if genes is not None else None
    out = {"blocked": set(), "forced": set()}
    for d_r, n, k, e in C.edges(keys=True, data=True):
        if k != "variant_of":
            continue
        if genes is not None and not genes & variant_genes(C, d_r):
            continue
        if e.get("failed"):
            out["blocked"].add(n)
        elif e.get("effect") == "gain_of_function" and d_r not in absent:
            out["forced"].add(n)
    out["forced"] -= out["blocked"]
    return out


def containing(C: nx.MultiDiGraph, nodes: typing.Iterable) -> set:
    """``nodes`` and every complex or set they are part of, transitively."""
    up: dict = collections.defaultdict(set)
    for u, v, k in C.edges(keys=True):
        if k in ("component", "member"):
            up[u].add(v)
    stack, seen = list(nodes), set()
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack += [x for x in up[n] if x not in seen]
    return seen


def agonist_effects(C: nx.MultiDiGraph, genes: typing.Iterable[str] | None = None,
                    absent: typing.Collection = (),
                    external: typing.Collection[str] = ("extracellular region",)) -> dict:
    """``{"forced": {reactions}, "supplied": {entities}}`` for an agonist
    or activator acting at ``genes``.

    Two things an agonist does, and both are needed:

    forced    it drives the reactions its target ACTS ON -- as catalyst
              or regulator, directly or inside a complex or set --
              without the upstream signal normally required. Reactions
              where the target is only an *output* are not forced
              (making a protein is not activating it), and neither are
              those where it is only an *input*: a protein consumed or
              carried by a reaction is not driving it. Without that
              second rule a channel annotated as trafficked cargo drives
              the trafficking machinery, so agonising GRIA1 "rescues" a
              PREB knockout of COPII vesicle budding and agonising CFTR
              "rescues" PRKN loss in aggrephagy. Dropping input-role
              reactions leaves the EGFR controls below unchanged,
              because once the ligand slot is supplied they fire anyway.
    supplied  an agonist IS a ligand, so it fills the natural ligand's
              slot. Without this an agonist could never rescue a ligand
              knockout, which is the main thing agonists are for: with
              all seven EGF-like ligands knocked out, the ligand:EGFR
              complexes are absent by composition and nothing can fire.
              So the target's ``external`` co-components -- the entities
              in extracellular compartments that share a complex with it
              -- stop counting as absent. The same compartments that
              ``requirements_by_need`` already treats as supplied from
              the medium.

    The receptor itself and everything downstream still have to be
    present: if the target protein is absent the agonist does nothing.
    Like treating inhibition as a knockout, this is a first approximation
    -- blind to partial agonism, biased signalling and graded occupancy."""
    H = _healthy(C)
    genes = set(genes) if genes is not None else None
    absent = set(absent)
    targets = {n for n, d in H.nodes(data=True)
               if d.get("entity_type") == "protein"
               and (genes is None or d.get("gene") in genes)}
    if not targets or targets <= absent:
        return {"forced": set(), "supplied": set(), "absent": set(absent)}

    carriers = containing(H, targets)
    external = set(external)
    # the ligand slot: absent extracellular entities sharing a complex
    # with the target
    supplied = {u for u, v, k in H.edges(keys=True)
                if k in ("component", "member") and v in carriers
                and u in absent and H.nodes[u].get("location") in external}
    # Re-derive absence with those slots filled, walking the AND/OR logic
    # so nested ligand:receptor complexes recover too. ``presence`` cannot
    # be used directly: it only consults the leaf test on nodes that need
    # nothing, and "EGF-like ligands" is an OR set over seven knocked-out
    # proteins, so it would be recomputed as absent however it is marked.
    # A supplied node is present by fiat, requirements or not.
    need = required_parts(H)
    memo: dict = {}

    def ok(n) -> bool:
        if n in supplied:
            return True
        if n in memo:
            return memo[n]
        memo[n] = True                                   # cycle guard
        parts = need.get(n)
        if parts:
            got = [ok(u) for u in parts]
            v = any(got) if H.nodes[n].get("logic") == "OR" else all(got)
        else:
            v = n not in absent
        memo[n] = v
        return v

    still = {n for n in H if not ok(n)}

    forced = set()
    for u, r, k in H.edges(keys=True):
        if k not in ACTS or u not in carriers:
            continue
        if H.nodes[r].get("kind") != "reaction":
            continue
        if any(x in still for x in need.get(r, ())):
            continue
        forced.add(r)
    return {"forced": forced, "supplied": supplied, "absent": still}


def variant_genes(C: nx.MultiDiGraph, disease_reaction) -> set:
    """Genes of the mutant proteins taking part in a disease reaction."""
    nodes = {u for u, _, k in C.in_edges(disease_reaction, keys=True) if k != "variant_of"}
    nodes |= {v for _, v, k in C.out_edges(disease_reaction, keys=True) if k != "variant_of"}
    stack, seen, genes = list(nodes), set(), set()
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        d = C.nodes[n]
        if d.get("variants") and d.get("gene"):
            genes.add(d["gene"])
        stack += [u for u, _, k in C.in_edges(n, keys=True) if k in ("component", "member")]
    return genes


def scenario(C: nx.MultiDiGraph, genes: typing.Iterable[str] = (), context: str | None = None,
             variants: typing.Iterable[str] | str | None = None, blocked: typing.Collection = (),
             forced: typing.Collection = (),
             agonise: typing.Iterable[str] | None = None) -> dict:
    """Propagate a combination of knockouts, a cell context, variants
    (genes whose disease reactions apply; "all" for every one on ``C``)
    and agonists (``agonise``: genes an agonist or activator acts at, see
    ``agonist_effects``); returns {"status": {...}, "counts": {...},
    "last_step": ...} where ``last_step`` is the deepest step still
    firing."""
    absent = knockout(C, genes) if genes else set()
    if context is not None:
        absent |= context_absent(C, context)
    if variants is None:
        variants = {}
    else:
        variants = variant_effects(C, None if variants == "all" else variants, absent)
    forced = set(forced) | variants.get("forced", set())
    if agonise:
        ag = agonist_effects(C, agonise, absent)
        forced |= ag["forced"]
        absent = ag["absent"]                 # the agonist fills the ligand slot
    status = propagate(C, absent, set(blocked) | variants.get("blocked", set()), forced)
    counts = collections.Counter(status.values())
    steps = [C.nodes[r].get("step", 0) for r, s in status.items() if s == FIRES]
    return {"status": status, "counts": {k: counts.get(k, 0) for k in (FIRES, ABSENT, BLOCKED, CUT)},
            "last_step": max(steps, default=None)}


__all__ = ["FIRES", "ABSENT", "BLOCKED", "CUT", "knockout", "context_absent", "requirements_by_need",
           "containing", "agonist_effects",
           "propagate", "variant_effects", "variant_genes", "scenario"]
