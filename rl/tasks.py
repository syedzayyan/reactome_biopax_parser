"""
Tasks (env + train / test scenario split) and evaluation shared by the
GNN agents (dqn.py, ppo.py).

    fixed     the tabular benchmark: TCR -> NF-kB under WT and the ZAP70,
              BCL10, CSK, LAT knockouts; train = test.
    heldout   WT + every single-gene knockout in the cascade, split by
              gene (stratified by whether the target stays reachable);
              test genes are never seen in training.
    mutation  heldout, plus synthetic reaction-level mutations in training
              (loss of function: 1-3 reactions blocked; gain of function:
              1-3 reactions forced, half of them on top of a knockout) and
              Reactome's real disease variants only in test (needs a
              cascade with ``overlay_disease`` applied): each variant gene
              alone, and knockout + variant wherever the variant changes
              whether the target is reachable (a gain-of-function rescue,
              or a loss of function blocking what the knockout left).
              ``env.groups`` names the test groups.
    newgene   heldout, but the test genes are "new": their protein nodes
              are unwired (no edges, in every scenario; see graph_obs), so
              only their features say where they belong. A third of the
              training genes are unwired too, and their true links train
              the soft-link attention (``link`` loss). Groups: "new_ko"
              (test genes knocked out, the test), "unwired_ko_train".
    drug      WT + single knockouts (all genes) + GtoPdb inhibitors as
              graph nodes (rl/drugs.py; the drug's targets are inhibited
              = knocked out, but only the drug node is flagged). Drugs are
              grouped by target set, groups split 70/30 (stratified by
              reachability). Test sets' drugs alternate between
              "drug_known" (wired to their targets: an unseen target
              combination) and "drug_new" (unwired: only the fingerprint
              says what they hit); "drug_new_seen" = a quarter of the
              drugs of training sets, unwired (a new chemotype for a known
              mechanism). Half the remaining training drugs are unwired,
              for the link loss. Unwired = in every scenario (graph_obs).
    reroute   lesions on the route instead of knockouts of a gene: a
              reaction on a goal's wild-type route is blocked, and in half
              the scenarios a reaction downstream of it is forced, so the
              goal is reachable again by a route that starts partway down
              (rl/reroute.py). Pairs are labelled ``dead`` / ``intact`` /
              ``rewire`` / ``detour`` / ``bypass``; on the last three both
              trivial rungs are wrong, which the knockout tasks could not
              arrange. Split by lesion *site*: test lesions are at
              positions never blocked in training.
    cellline  WT + one scenario per cell line (``context``: genes not
              expressed are absent; pass ``expression`` and apply nothing
              beforehand) + cell line x single knockout pairs. Cell lines
              with the same absent cascade proteins are merged (named by
              the first, ``env.line_groups`` lists them), then split by
              cell line, stratified by reachability: test lines and all
              their knockouts are unseen.
"""

from __future__ import annotations

import collections
import dataclasses
import pickle
import random

import networkx as nx
import numpy as np
import torch

from .env import CascadeEnv, find_reaction
from .q_learning import fires_to, min_fires, need_graph, shortest_fire_path

FIXED_GENES = ["", "ZAP70", "BCL10", "CSK", "LAT"]

# goal depth tiers (fewest fires from nothing, in the wild type). A task whose
# goals are all shallow is not testing much, and a mean over mixed depths hides
# that, so every rate is also reported per tier. Depth 0 is a goal already
# satisfied at reset -- STOP is immediately optimal -- and counts as shallow;
# before 2026-12-21 the table started at 1 and ``tier_of(0)`` raised
# StopIteration, which any target firing in the wild type at depth 0 hit.
TIERS = (("shallow", 0, 2), ("mid", 3, 8), ("deep", 9, 1 << 30))


def tier_of(depth: int | None) -> str:
    if depth is None:
        return "unreachable"
    return next((name for name, lo, hi in TIERS if lo <= depth <= hi), "unreachable")


@dataclasses.dataclass
class Task:
    """A task is a set of **(scenario, goal) pairs**, not a set of scenarios.

    ``scenario`` indexes ``env.scenarios`` (the perturbation: knockout, cell
    context, variant, drug); ``goal`` indexes ``env.targets`` (the reaction to
    reach). Goal 0 is the task's own target, so a task built with ``n_goals=0``
    holds exactly the pairs ``(s, 0)`` and behaves as before the goals existed.

    ``depth[g]`` is the wild-type depth of goal ``g`` (fewest fires), and
    ``tier[g]`` buckets it; ``groups`` keeps the named test groups, expanded
    to pairs."""

    env: CascadeEnv
    names: list[str]                                   # scenario names
    train: list[tuple[int, int]]
    test: list[tuple[int, int]]
    groups: dict[str, list[tuple[int, int]]]
    eval_goals: list[int]                              # goals that are evaluated
    curriculum_goals: list[int]                        # training only, never evaluated
    depth: dict[int, int | None]
    kind: dict[tuple[int, int], str] = dataclasses.field(default_factory=dict)

    @property
    def tier(self) -> dict[int, str]:
        return {g: tier_of(d) for g, d in self.depth.items()}

    def goal_name(self, g: int) -> str:
        return self.env.name(self.env.targets[g])

    def pair_name(self, pair: tuple[int, int]) -> str:
        s, g = pair
        return self.names[s] if len(self.eval_goals) == 1 else f"{self.names[s]} -> {self.goal_name(g)}"

    def scenarios(self, pairs=None) -> list[int]:
        return sorted({s for s, _ in (self.train + self.test if pairs is None else pairs)})


def load_cascade(path: str, cascade_id: str):
    with open(path, "rb") as f:
        return next(c for c in pickle.load(f) if c.graph["id"] == cascade_id)


def make_task(C, target: str, task: str = "fixed", test_frac: float = 0.3, seed: int = 0, mode: str = "goal",
              goals: bool = False, n_synth: int = 120, expression=None, supplied=(), n_ko: int = 4,
              drugs=None, per_set: int = 8, n_goals: int = 0, goals_per_scenario: int | None = None,
              min_goal_depth: int = 1, all_sinks: bool = False) -> Task:
    """Build a ``Task``: an env, scenario names, and train / test **(scenario,
    goal) pairs**.

    ``n_goals``  extra goals to evaluate on besides the task's own target,
                 drawn evenly across the depth tiers from the reactions that
                 are reachable in the wild type. 0 (the default) keeps the
                 single-target behaviour every result before 2026-12 used.
    ``all_sinks``  every wild-type-reachable terminal reaction becomes a
                 goal. Prefer this to ``n_goals`` for coverage: with one
                 target a reaction that is no ancestor of it cannot change
                 the reward, so no perturbation there is learnable, and the
                 single deepest target leaves 37% of the corpus invisible.
                 Tier-sampled goals only reach 90% of reactions at
                 ``n_goals=8`` and stall on wide, shallow cascades
                 (SUMOylation 22%, TP53 10%). All sinks give 99.6% corpus
                 coverage and 100% on every cascade carrying agonist data,
                 at a median of 2 goals (mean 4, max 88) -- use
                 ``goals_per_scenario`` to cap the pair count. See
                 analysis/goal_coverage.py.
    ``goals_per_scenario``  sample this many goals per scenario instead of
                 pairing every scenario with every goal.
    ``goals``    the training curriculum: every reaction upstream of the
                 target becomes a goal for training only, never evaluated.
    """
    if task == "reroute":
        # goals have to exist before the scenarios, which are built from their
        # routes, so this task does its own finalising.
        return _reroute_task(C, target, test_frac=test_frac, seed=seed, mode=mode, n_goals=n_goals,
                             min_goal_depth=max(min_goal_depth, 3))
    env, names, train_scen, test_scen = _build_scenarios(
        C, target, task, test_frac, seed, mode, n_synth, expression, supplied, n_ko, drugs, per_set)
    return _finalise(env, names, train_scen, test_scen, n_goals=n_goals, curriculum=goals,
                     goals_per_scenario=goals_per_scenario, min_goal_depth=min_goal_depth, seed=seed,
                     all_sinks=all_sinks)


def _select_goals(env: CascadeEnv, n: int, rng: random.Random, exclude: set[int], min_depth: int) -> list[int]:
    """``n`` reaction indices, spread evenly over the depth tiers. Only
    reactions reachable in the wild type qualify: one that can never fire is
    a goal whose answer is always STOP."""
    by_tier: dict[str, list[tuple[int, int]]] = {}
    for r in range(env.n):
        if r in exclude:
            continue
        d = fires_to(env, 0, r)
        if d is None or d < min_depth:
            continue
        by_tier.setdefault(tier_of(d), []).append((d, r))
    for v in by_tier.values():
        rng.shuffle(v)
    out, tiers = [], [t for t, _, _ in TIERS if by_tier.get(t)]
    while len(out) < n and tiers:
        for t in list(tiers):
            if not by_tier[t]:
                tiers.remove(t)
                continue
            out.append(by_tier[t].pop()[1])
            if len(out) == n:
                break
    return out


def _sink_goals(env) -> list[int]:
    """Wild-type-reachable terminal reactions, as action indices. A sink that
    can never fire is a goal whose answer is always STOP, so it is dropped."""
    from reactome_graphs.cascades import step_graph
    from reactome_graphs.propagate import _ANY, _healthy

    S = step_graph(_healthy(env.C), keep=_ANY)
    out = []
    for r in S:
        if S.out_degree(r) or r not in env.index:
            continue
        i = env.index[r]
        if fires_to(env, 0, i) is not None:
            out.append(i)
    return sorted(out)


def _finalise(env, names, train_scen, test_scen, n_goals: int, curriculum: bool,
              goals_per_scenario: int | None, min_goal_depth: int, seed: int,
              all_sinks: bool = False) -> Task:
    rng = random.Random(seed + 101)
    depth = {0: fires_to(env, 0, env.targets[0])}
    eval_goals = [0]

    def add_goal(r: int) -> int:
        env.targets.append(r)
        g = len(env.targets) - 1
        depth[g] = fires_to(env, 0, r)
        return g

    if all_sinks:
        for r in _sink_goals(env):
            if r not in set(env.targets):
                eval_goals.append(add_goal(r))
    if n_goals:
        for r in _select_goals(env, n_goals, rng, exclude=set(env.targets), min_depth=min_goal_depth):
            eval_goals.append(add_goal(r))
    curriculum_goals = []
    if curriculum:
        for r in upstream(env, env.targets[0]):
            if r not in set(env.targets):
                curriculum_goals.append(add_goal(r))

    def pairs(scen, gs):
        if not gs:
            return []
        if goals_per_scenario is None or goals_per_scenario >= len(gs):
            return [(s, g) for s in scen for g in gs]
        # per-scenario, deterministic: groups must be a subset of train/test,
        # so a scenario's goal sample cannot depend on call order.
        return [(s, g) for s in scen
                for g in random.Random(f"{seed}|{s}|{gs}").sample(gs, goals_per_scenario)]

    train = pairs(train_scen, eval_goals + curriculum_goals)
    test = pairs(test_scen, eval_goals)
    groups = {k: p for k, v in getattr(env, "groups", {}).items() if (p := pairs(v, eval_goals))}
    return Task(env=env, names=names, train=train, test=test, groups=groups,
                eval_goals=eval_goals, curriculum_goals=curriculum_goals, depth=depth)


def _build_scenarios(C, target: str, task: str, test_frac: float, seed: int, mode: str, n_synth: int,
                     expression, supplied, n_ko: int, drugs, per_set: int):
    """-> (env, names, train scenario indices, test scenario indices), with
    ``env.groups`` set. Goals are added afterwards by ``_finalise``."""
    if task == "fixed":
        names = [g or "WT" for g in FIXED_GENES]
        scen = [{"genes": [g]} if g else {} for g in FIXED_GENES]
    elif task in ("heldout", "mutation", "newgene"):
        genes = sorted({d["gene"] for _, d in C.nodes(data=True) if d.get("gene") and not d.get("disease")})
        names = ["WT"] + genes
        scen = [{}] + [{"genes": [g]} for g in genes]
    elif task == "cellline":
        return _cellline_task(C, target, expression, supplied, test_frac, seed, mode, n_ko)
    elif task == "drug":
        return _drug_task(C, target, drugs, test_frac, seed, mode, per_set)
    elif task == "agonist":
        return _agonist_task(C, target, drugs, test_frac, seed, mode, per_set, n_ko)
    else:
        raise ValueError(task)
    t = find_reaction(C, target)
    env = CascadeEnv(C, scenarios=scen, targets=[t], mode=mode, seed=seed)
    idx = list(range(len(scen)))
    if task == "fixed":
        env.groups = {"train": idx}
        return env, names, idx, idx
    rng = random.Random(seed)
    reach = {i: min_fires(env, i) is not None for i in idx[1:]}
    test = []
    for flag in (True, False):
        group = [i for i in idx[1:] if reach[i] == flag]
        rng.shuffle(group)
        test += group[:round(test_frac * len(group))]
    train = [0] + sorted(set(idx[1:]) - set(test))
    env.groups = {"ko_test": sorted(test)}
    if task == "heldout":
        return env, names, train, sorted(test)
    if task == "newgene":
        return _add_new_genes(env, names, train, sorted(test), seed=seed)
    return _add_mutations(env, names, train, sorted(test), genes, rng, n_synth)


def _add_new_genes(env, names, train, ko_test, unwired_frac: float = 1 / 3, seed: int = 0):
    rng = random.Random(seed + 7)
    C = env.C
    tr_genes = [names[i] for i in train[1:]]
    rng.shuffle(tr_genes)
    uw_train = set(tr_genes[:round(unwired_frac * len(tr_genes))])
    test_genes = {names[i] for i in ko_test}
    nodes = lambda genes: {n for n, d in C.nodes(data=True)
                           if d.get("entity_type") == "protein" and d.get("gene") in genes and not d.get("disease")}
    env.unwired = nodes(uw_train | test_genes)
    env.unwired_train = nodes(uw_train)
    env.unwired_groups = {"train": sorted(env.unwired_train, key=str), "test": sorted(nodes(test_genes), key=str)}
    env.groups = {"unwired_ko_train": [i for i in train[1:] if names[i] in uw_train], "new_ko": ko_test}
    return env, names, train, ko_test


def _agonist_task(C, target, drugs, test_frac, seed, mode, per_set, n_ko: int = 4):
    """The gain-of-function counterpart of ``_drug_task``.

    An agonist alone usually changes nothing -- the pathway it drives is
    already firing in the wild type, which is exactly why Reactome's 211
    gain-of-function reactions were all vacuous. So the informative
    scenario is the RESCUE: knock out something the pathway needs, then
    agonise the target and see whether the goal comes back. Scenarios are
    therefore WT, single knockouts, each agonist alone, and each agonist
    paired with knockouts that break its own pathway.

    Split by target set, as for drugs, so a held-out agonist is a new
    mechanism rather than a new chemotype of a seen one.
    """
    from reactome_graphs.drugs import add_drug_nodes, load_activators

    rng = random.Random(seed)
    drugs = drugs if drugs is not None else load_activators(C)
    by_set: dict = {}
    for d in sorted(drugs, key=lambda d: (not d["approved"], d["id"])):
        by_set.setdefault(tuple(d["targets"]), []).append(d)
    by_set = {k: v[:per_set] for k, v in by_set.items()}
    kept = [d for v in by_set.values() for d in v]
    if not kept:
        raise ValueError("no activating ligands on this cascade (reactome_graphs.drugs.load_activators)")
    C = add_drug_nodes(C, kept)
    genes = sorted({d["gene"] for _, d in C.nodes(data=True) if d.get("gene") and not d.get("disease")})
    names, scen = ["WT"], [{}]
    for g in genes:
        names.append(g); scen.append({"genes": [g]})
    t = find_reaction(C, target)
    env = CascadeEnv(C, scenarios=scen, targets=[t], mode=mode, seed=seed)
    env.drugs = {d["id"]: d for d in kept}

    # knockouts worth rescuing: those that cost the wild type something
    wt = len(env.scenarios[0].can_fire)
    breakers = [i for i in range(1, len(scen)) if len(env.scenarios[i].can_fire) < wt]
    groups: dict = {}

    def add(spec, name, group):
        env.scenarios.append(env._make(spec))
        names.append(name)
        groups.setdefault(group, []).append(len(env.scenarios) - 1)

    sets = sorted(by_set)
    rng.shuffle(sets)
    n_test = max(1, round(test_frac * len(sets))) if len(sets) > 1 else 0
    test_sets = set(sets[:n_test])
    for ts in sets:
        split = "test" if ts in test_sets else "train"
        for d in by_set[ts]:
            tag = f"{d['name']} [{','.join(d['targets'])}]"
            add({"agonise": list(d["targets"]), "drugs": [d["id"]]},
                f"agonise {tag}", f"agonist_alone_{split}")
            for i in rng.sample(breakers, min(n_ko, len(breakers))):
                add({"genes": list(env.scenarios[i].spec["genes"]),
                     "agonise": list(d["targets"]), "drugs": [d["id"]]},
                    f"{names[i]} KO + agonise {tag}", f"rescue_{split}")
    env.groups = groups
    train = [0] + breakers + groups.get("agonist_alone_train", []) + groups.get("rescue_train", [])
    test = groups.get("agonist_alone_test", []) + groups.get("rescue_test", [])
    return env, names, sorted(set(train)), sorted(test)


def _drug_task(C, target, drugs, test_frac, seed, mode, per_set):
    from reactome_graphs.drugs import add_drug_nodes, load_inhibitors

    rng = random.Random(seed)
    drugs = drugs if drugs is not None else load_inhibitors(C)
    by_set: dict = {}
    for d in sorted(drugs, key=lambda d: (not d["approved"], d["id"])):
        by_set.setdefault(tuple(d["targets"]), []).append(d)
    by_set = {k: v[:per_set] for k, v in by_set.items()}
    kept = [d for v in by_set.values() for d in v]
    C = add_drug_nodes(C, kept)
    genes = sorted({d["gene"] for _, d in C.nodes(data=True) if d.get("gene") and not d.get("disease")})
    names = ["WT"] + genes
    scen = [{}] + [{"genes": [g]} for g in genes]
    t = find_reaction(C, target)
    env = CascadeEnv(C, scenarios=scen, targets=[t], mode=mode, seed=seed)
    env.drugs = {d["id"]: d for d in kept}
    groups = {}
    unwired, unwired_train, uw_groups = set(), set(), {"train": [], "test_new": [], "test_new_seen": []}
    def add(d, wired, group):
        env.scenarios.append(env._make({"inhibit": d["targets"], "drugs": [d["id"]]}))
        names.append(("new " if not wired else "") + f"{d['name']} [{','.join(d['targets'])}]")
        groups.setdefault(group, []).append(len(env.scenarios) - 1)
        if not wired:
            unwired.add(d["id"])
            if group.endswith("train"):
                unwired_train.add(d["id"]); uw_groups["train"].append(d["id"])
            else:
                uw_groups["test_" + group.removeprefix("drug_")].append(d["id"])
    # split target sets, stratified by whether the target stays reachable
    reach = {}
    for k in by_set:
        probe = env._make({"inhibit": list(k)})
        reach[k] = env.target in probe.can_fire
    test_sets = []
    for flag in (True, False):
        ks = sorted(k for k in by_set if reach[k] == flag)
        rng.shuffle(ks)
        test_sets += ks[:round(test_frac * len(ks))]
    for k, ds in by_set.items():
        ds = ds[:]
        rng.shuffle(ds)
        if k in test_sets:
            for j, d in enumerate(ds):
                add(d, j % 2 == 0, "drug_known" if j % 2 == 0 else "drug_new")
            continue
        n_hold = len(ds) // 4 if len(ds) >= 2 else 0
        for d in ds[:n_hold]:
            add(d, False, "drug_new_seen")
        for j, d in enumerate(ds[n_hold:]):
            add(d, j % 2 == 0, "drug_train" if j % 2 == 0 else "drug_new_train")
    env.unwired, env.unwired_train, env.unwired_groups = unwired, unwired_train, uw_groups
    env.groups = groups
    train = list(range(len(scen))) + groups.get("drug_train", []) + groups.get("drug_new_train", [])
    test = groups.get("drug_known", []) + groups.get("drug_new", []) + groups.get("drug_new_seen", [])
    return env, names, train, sorted(test)


def _cellline_task(C, target, expression, supplied, test_frac, seed, mode, n_ko):
    from reactome_graphs.context import CellContext
    from reactome_graphs.propagate import context_absent

    C = C.copy()
    CellContext(expression, supplied=supplied).apply(C)
    leaf = {n for n, d in C.nodes(data=True) if d.get("entity_type") == "protein" and not d.get("disease")}
    pattern: dict = {}
    for ctx in expression.contexts:
        pattern.setdefault(frozenset(context_absent(C, ctx) & leaf), []).append(ctx)
    lines = [v[0] for v in pattern.values()]
    t = find_reaction(C, target)
    rng = random.Random(seed)
    genes = sorted({d["gene"] for _, d in C.nodes(data=True) if d.get("gene") and not d.get("disease")})
    names, scen = ["WT"], [{}]
    for ln in lines:
        names.append(ln); scen.append({"context": ln})
    env = CascadeEnv(C, scenarios=scen, targets=[t], mode=mode, seed=seed)
    env.line_groups = {v[0]: v for v in pattern.values()}
    reach = {i: min_fires(env, i) is not None for i in range(1, len(scen))}
    test_lines = []
    for flag in (True, False):
        group = [i for i in reach if reach[i] == flag]
        rng.shuffle(group)
        test_lines += group[:round(test_frac * len(group))]
    groups = {"line_train": sorted(set(reach) - set(test_lines)), "line_test": sorted(test_lines)}
    # line x knockout: only lines where the target is reachable (else STOP is trivially right)
    for g_name in ("line_train", "line_test"):
        ko = []
        for i in groups[g_name]:
            if not reach[i]:
                continue
            for g in rng.sample(genes, min(n_ko, len(genes))):
                env.scenarios.append(env._make({"context": names[i], "genes": [g]}))
                names.append(f"{names[i]}+{g}")
                ko.append(len(env.scenarios) - 1)
        groups[g_name.replace("line", "line_ko")] = ko
    env.groups = {k: v for k, v in groups.items() if v}
    train = [0] + groups["line_train"] + groups["line_ko_train"]
    test = groups["line_test"] + groups.get("line_ko_test", [])
    return env, names, train, sorted(test)


def _add_mutations(env, names, train, ko_test, genes, rng, n_synth, max_combos: int = 10):
    """See ``mutation`` in the module docstring. Scenarios are appended to
    ``env.scenarios`` (the env is otherwise unchanged)."""
    from reactome_graphs.propagate import variant_genes

    C = env.C
    train_genes = [names[i] for i in train if i]
    def add(spec, name, group):
        env.scenarios.append(env._make(spec))
        names.append(name)
        groups.setdefault(group, []).append(len(env.scenarios) - 1)
    groups = env.groups
    # synthetic: half loss of function, half gain of function; 80% train, 20% held out
    seen = set()
    for k in range(n_synth):
        rs = tuple(sorted(rng.sample(env.reactions, rng.randint(1, 3))))
        if k % 2 == 0:
            spec, name = {"blocked": list(rs)}, "LoF:" + ",".join(str(env.index[r]) for r in rs)
        else:
            g = rng.choice(train_genes) if rng.random() < 0.5 else None
            spec = {"forced": list(rs)} | ({"genes": [g]} if g else {})
            name = (f"{g}+" if g else "") + "GoF:" + ",".join(str(env.index[r]) for r in rs)
        if name in seen:
            continue
        seen.add(name)
        add(spec, name, "synth_train" if rng.random() < 0.8 else "synth_test")
    # real Reactome variants (test only)
    vg = sorted(set().union(set(), *(variant_genes(C, u) for u, _, k in C.edges(keys=True) if k == "variant_of")))
    for v in vg:
        add({"variants": v}, f"var:{v}", "variant")
    ko_reach = {g: min_fires(env, i) for i, g in enumerate(names) if i and g in genes}
    for v in vg:
        kept = 0
        for g in rng.sample(genes, len(genes)):
            if g == v or kept >= max_combos:
                continue
            add({"genes": [g], "variants": v}, f"{g}+var:{v}", "ko+variant")
            i = len(env.scenarios) - 1
            if (min_fires(env, i) is None) == (ko_reach[g] is None):  # variant doesn't change reachability
                env.scenarios.pop(); names.pop(); groups["ko+variant"].pop()
            else:
                kept += 1
    groups = {k: v for k, v in groups.items() if v}
    env.groups = groups
    train = train + groups.get("synth_train", [])
    test = sorted(set().union(*(set(v) for k, v in groups.items() if k != "synth_train")))
    return env, names, train, test


def _reroute_task(C, target: str, test_frac: float = 0.3, seed: int = 0, mode: str = "goal",
                  n_goals: int = 8, min_goal_depth: int = 3, max_lesions_per_goal: int = 20,
                  rescues: int = 2, max_per_kind: int = 80, balance: bool = True,
                  min_kind: int = 10) -> Task:
    """See ``reroute`` in the module docstring. Built goals-first: the
    scenarios are lesions on the goals' own wild-type routes, so the goals
    have to be chosen before ``env.scenarios`` is filled.

    Every (scenario, goal) pair is labelled by what the lesion did to that
    goal's route (``reroute.route_kind``). ``balance`` then caps every label
    that has at least ``min_kind`` test pairs to the smallest such label, so
    no trivial rung can score well by answering the majority kind: left
    uncapped the pairs come out ~2/3 ``intact`` and ``wild_type_path`` alone
    scores 0.66. Rarer labels keep what they have (``rewire`` is a handful on
    a cascade with almost no redundancy) and every rate is reported per
    label regardless, so the balancing changes the pooled mean but hides
    nothing.

    The split is over lesion **sites**: a test pair's blocked reaction was
    never blocked in training. The *rescue* position is not held out as well,
    so a test bypass can force a reaction that some training scenario also
    forced (9 of 100 scenarios at seed 0, 15 at seed 1). That was checked
    rather than assumed: splitting the held-out bypass pairs by whether their
    forced reaction was ever forced in training gives the same score either
    way (seeds 0-3: 0.933 / 1.000 / 1.000 / 1.000 seen against 1.000 / 1.000 /
    1.000 / 1.000 novel), so it is not what the score rests on.
    """
    from .reroute import KINDS, lesions_for_goal, route_kind

    rng = random.Random(seed)
    t = find_reaction(C, target)
    env = CascadeEnv(C, scenarios=[{}], targets=[t], mode=mode, seed=seed)
    names = ["WT"]

    # goals first
    depth = {0: fires_to(env, 0, env.targets[0])}
    eval_goals = [0]
    grng = random.Random(seed + 101)
    for r in _select_goals(env, n_goals, grng, exclude={env.targets[0]}, min_depth=min_goal_depth):
        env.targets.append(r)
        depth[len(env.targets) - 1] = fires_to(env, 0, r)
        eval_goals.append(len(env.targets) - 1)

    # lesions from each goal's route, deduplicated across goals
    seen: dict[tuple, int] = {}
    sites: dict[int, list[int]] = {}                 # lesion site -> scenario indices
    for g in eval_goals:
        ls = lesions_for_goal(env, env.targets[g], rescues=rescues, rng=rng)
        by_site: dict[int, list] = {}
        for les in ls:
            by_site.setdefault(les.site, []).append(les)
        keep = list(by_site)
        if len(keep) > max_lesions_per_goal:         # spread along the route, not clustered
            step = len(keep) / max_lesions_per_goal
            keep = [keep[int(i * step)] for i in range(max_lesions_per_goal)]
        for site in keep:
            for les in by_site[site]:
                key = (frozenset(les.spec.get("blocked", ())), frozenset(les.spec.get("forced", ())))
                if key in seen:
                    continue
                env.scenarios.append(env._make(les.spec))
                names.append(les.name)
                seen[key] = len(env.scenarios) - 1
                sites.setdefault(site, []).append(seen[key])

    # split by site, stratified by whether the site has a rescue scenario
    has_rescue = {site: any(len(names[i].split("+")) > 1 for i in idxs) for site, idxs in sites.items()}
    test_sites: list[int] = []
    for flag in (True, False):
        group = sorted(s for s in sites if has_rescue[s] == flag)
        rng.shuffle(group)
        test_sites += group[:round(test_frac * len(group))]
    test_scen = sorted(i for s in test_sites for i in sites[s])
    train_scen = [0] + sorted(set(range(1, len(env.scenarios))) - set(test_scen))

    # label every pair, then cap the test pairs per label
    wt = {g: (depth[g], shortest_fire_path(env, 0, env.targets[g])) for g in eval_goals}
    def labelled(scen):
        out = {}
        for si in scen:
            for g in eval_goals:
                d, path = wt[g]
                out[(si, g)] = route_kind(env, si, env.targets[g], d, path)
        return out
    train_kind, test_kind = labelled(train_scen), labelled(test_scen)
    counts = collections.Counter(test_kind.values())
    cap = max_per_kind
    if balance and (big := [k for k in KINDS if counts[k] >= min_kind]):
        cap = min(cap, min(counts[k] for k in big))
    test: list[tuple[int, int]] = []
    for k in KINDS:
        ps = sorted(p for p, v in test_kind.items() if v == k)
        rng.shuffle(ps)
        test += ps[:cap if counts[k] >= min_kind else counts[k]]
    test = sorted(test)
    kind = {**train_kind, **{p: test_kind[p] for p in test}}
    env.groups = {"rerouted_test": sorted(p for p in test if test_kind[p] in ("rewire", "detour", "bypass")),
                  "dead_test": sorted(p for p in test if test_kind[p] == "dead"),
                  "intact_test": sorted(p for p in test if test_kind[p] == "intact")}
    env.groups = {k: v for k, v in env.groups.items() if v}
    return Task(env=env, names=names, train=sorted(train_kind), test=test, groups=env.groups,
                eval_goals=eval_goals, curriculum_goals=[], depth=depth, kind=kind)


def upstream(env: CascadeEnv, t: int) -> list[int]:
    """Reactions (indices) that can help enable ``t``, excluding ``t``."""
    return sorted(nx.ancestors(need_graph(env), t) - {t})


def reset_with_prefix(env: CascadeEnv, rng, scenario: int, target: int, p: float = 0.0):
    """Reset, then with probability ``p`` fire a random valid prefix of
    k ~ U{0..reachable} reactions (none being the target): a start-state
    (reverse) curriculum, so deep states are visited in training. Training
    only; evaluation always starts from nothing fired."""
    env.reset(scenario=scenario, target=target)
    if p <= 0 or rng.random() >= p:
        return
    k = rng.randrange(len(env.sc.can_fire) + 1)
    for _ in range(k):
        opts = sorted(env.enabled() - {env.target})
        if not opts:
            break
        env.fired = env.fired | {rng.choice(opts)}


@torch.no_grad()
def greedy_rollout(env: CascadeEnv, model, si: int, ti: int = 0, sample: bool = False):
    """Greedy (argmax of the model's outputs) episode -> (return, trace)."""
    env.reset(scenario=si, target=ti)
    t_act = torch.tensor([env.target])
    done, ret, trace = False, 0.0, []
    while not done:
        fired = torch.zeros(1, env.n)
        fired[0, list(env.fired)] = 1.0
        out, _ = model(torch.tensor([si]), t_act, fired)
        a = int(torch.distributions.Categorical(logits=out[0]).sample()) if sample else int(out[0].argmax())
        _, r, term, trunc, info = env.step(a)
        ret += r
        trace.append((a, info["outcome"]))
        done = term or trunc
    return ret, trace


@torch.no_grad()
def alignment_accuracy(env: CascadeEnv, model) -> float:
    """Event-to-entity retrieval accuracy at the WT empty state (towers
    models; for an unaligned model this shows how aligned it got on its own)."""
    model = getattr(model, "net", model)                 # unwrap ppo.AffordPolicy
    if model.enc.arch != "towers":
        return float("nan")
    o = model(torch.tensor([0]), torch.tensor([env.targets[0]]), torch.zeros(1, env.n), return_all=True)
    return model.alignment_accuracy(o["towers"])


def optimum(env: CascadeEnv, si: int, ti: int = 0) -> float:
    k = min_fires(env, si, ti)
    R = env.rewards
    return R["stop_right"] if k is None else k * R["fire"] + R["goal"]


def as_pairs(pairs) -> list[tuple[int, int]]:
    """Accept bare scenario indices as ``(scenario, goal 0)``."""
    return [(p, 0) if isinstance(p, (int, np.integer)) else tuple(p) for p in pairs]


def evaluate(env: CascadeEnv, model, pairs, names=None, optima: dict | None = None,
             task: Task | None = None) -> dict:
    """Per (scenario, goal) pair: return, optimum, optimal?, correct outcome
    (goal reached / right STOP), mistakes. Plus summary rates, the always-STOP
    base rate on the same pairs, and a breakdown by goal depth tier."""
    rows = []
    for si, ti in as_pairs(pairs):
        ret, trace = greedy_rollout(env, model, si, ti)
        best = optima.get((si, ti)) if optima is not None else None
        if best is None:  # cache misses (e.g. group pairs outside train/test)
            best = optimum(env, si, ti)
        last = trace[-1][1]
        reachable = min_fires(env, si, ti) is not None
        rows.append({"scenario": names[si] if names else si, "goal": env.name(env.targets[ti]),
                     "goal_index": ti, "tier": tier_of(task.depth.get(ti)) if task else None,
                     "kind": task.kind.get((si, ti)) if task else None,
                     "return": ret, "optimum": best, "optimal": abs(ret - best) < 1e-6,
                     "correct": last in ("goal", "stop_right"), "reachable": reachable,
                     "mistakes": sum(o in ("invalid", "repeat", "stop_wrong") for _, o in trace),
                     "steps": len(trace), "end": last})
    mean = lambda rs, k: float(np.mean([r[k] for r in rs])) if rs else float("nan")
    out = {"rows": rows,
           "optimal_rate": mean(rows, "optimal"),
           "correct_rate": mean(rows, "correct"),
           "mean_regret": float(np.mean([r["optimum"] - r["return"] for r in rows])) if rows else float("nan"),
           # always-STOP is right exactly when the goal cannot be reached
           "stop_rate": float(np.mean([not r["reachable"] for r in rows])) if rows else float("nan")}
    if task is not None and len(task.eval_goals) > 1:
        out["by_tier"] = {t: {"n": len(rs), "correct_rate": mean(rs, "correct"),
                              "optimal_rate": mean(rs, "optimal"),
                              "stop_rate": float(np.mean([not r["reachable"] for r in rs]))}
                          for t in {r["tier"] for r in rows}
                          if (rs := [r for r in rows if r["tier"] == t])}
    if task is not None and task.kind:
        out["by_kind"] = {k: {"n": len(rs), "correct_rate": mean(rs, "correct"),
                              "optimal_rate": mean(rs, "optimal"),
                              "stop_rate": float(np.mean([not r["reachable"] for r in rs]))}
                          for k in {r["kind"] for r in rows} if k is not None
                          and (rs := [r for r in rows if r["kind"] == k])}
    return out


__all__ = ["TIERS", "Task", "alignment_accuracy", "as_pairs", "make_task", "tier_of", "upstream",
           "reset_with_prefix", "load_cascade", "greedy_rollout", "evaluate", "optimum"]
