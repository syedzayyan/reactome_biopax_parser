"""Which catalytic OR sets are genuinely redundant, and which have one member
doing the work?

Reactome groups interchangeable entities into an OR set: any member
satisfies the requirement. For a complex component that is cheap, but for a
**catalyst** it is a substantive claim -- a set of paralogs may really be
one competent enzyme plus relatives that happen to share a domain. Collapsing
them is the over-permissiveness that already showed up as KSR1 and the
seven-member EGFR ligand set, and expanding every set is impossible (the
product of member counts reaches 1e76 for one cascade), so the catalytic
sets are the tractable target: a few hundred, each a real claim.

DepMap is the independent check. If a set's members are truly
interchangeable, knocking out any one should be tolerated, because the
others cover it; if one member carries the activity, that member alone
should score as a dependency.

    redundant      no member is a dependency in any appreciable fraction of
                   lines -- consistent with Reactome's OR
    single driver  exactly one member is a common dependency -- the OR
                   overstates redundancy, and that member is the real catalyst
    several        more than one member is a common dependency -- the set
                   probably merges distinct activities

Caveat stated up front: a knockout being tolerated is not proof of
redundancy within the set (the whole pathway may be dispensable in culture),
and essentiality can come from a moonlighting role elsewhere. This ranks
sets for inspection; it does not adjudicate them.

    PYTHONPATH=. uv run --no-sync python -m analysis.catalytic_sets
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

import numpy as np

CASCADES = "data/cascades/cascades.pkl"
GENE_EFFECT = "data/depmap/CRISPRGeneEffect.csv"
HPA_TABLE = "data/hpa/rna_celline_cascade_genes.tsv"
DEPENDENCY = -0.5      # conventional Chronos cutoff for "a dependency"
PAN = 0.9              # a dependency in >= this share of lines = pan-essential
COMMON = 0.5           # a dependency in >= this share of lines = "common"
SOMETIMES = 0.1        # ... in >= this share = "sometimes"


def catalytic_sets(path: str = CASCADES) -> list[dict]:
    """Every (cascade, OR set) pair where the set catalyses a reaction.

    ``member`` and ``component`` edges run child -> parent, so a set's
    members are its IN-edges, not its successors.
    """
    cascades = pickle.load(open(path, "rb"))
    rows = []
    for C in cascades:
        for n, d in C.nodes(data=True):
            if d.get("logic") != "OR":
                continue
            reactions = [t for _, t, ed in C.out_edges(n, data=True)
                         if ed["type"] == "catalyst"]
            if not reactions:
                continue
            members = [s for s, _, ed in C.in_edges(n, data=True)
                       if ed["type"] == "member"]
            genes, ungened = [], 0
            for m in members:
                md = C.nodes[m]
                if md.get("gene"):
                    genes.append(md["gene"])
                else:
                    ungened += 1
            rows.append({
                "cascade": C.graph.get("name", ""),
                "cascade_id": C.graph.get("id", ""),
                "set_id": n,
                "set": d.get("name", ""),
                "n_members": len(members),
                "genes": sorted(dict.fromkeys(genes)),
                "members_without_gene": ungened,
                "reactions": [C.nodes[r].get("name", "") for r in reactions],
            })
    return rows


def gene_effect(genes: set[str], path: str = GENE_EFFECT) -> dict[str, dict]:
    """``{gene: {mean, frac_dependency, n_lines}}`` for ``genes`` only.

    One pass over the 497 MB table, keeping just the wanted columns.
    """
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        names = [h.split(" (")[0] for h in header[1:]]
        keep = [i for i, g in enumerate(names) if g in genes]
        if not keep:
            return {}
        total = np.zeros(len(keep))
        count = np.zeros(len(keep))
        dep = np.zeros(len(keep))
        for row in reader:
            vals = np.array([np.nan if row[i + 1] == "" else float(row[i + 1])
                             for i in keep])
            ok = ~np.isnan(vals)
            total[ok] += vals[ok]
            count[ok] += 1
            dep[ok] += vals[ok] <= DEPENDENCY
    out = {}
    for j, i in enumerate(keep):
        if count[j]:
            out[names[i]] = {"mean": total[j] / count[j],
                             "frac_dependency": dep[j] / count[j],
                             "n_lines": int(count[j])}
    return out


def expression_share(genes: set[str], path: str = HPA_TABLE,
                     threshold: float = 1.0) -> dict[str, float]:
    """``{gene: share of HPA cell lines expressing it}``.

    The confound for every "single driver" call: a member that cannot
    compensate because it is not transcribed in a cancer line (DNM1 is
    neuronal, DNM3 testis) says nothing about catalytic competence. If the
    other members ARE expressed and the driver is still a dependency, the
    OR is genuinely too permissive.
    """
    expressed: collections.Counter = collections.Counter()
    seen: collections.Counter = collections.Counter()
    with open(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for gene, _line, ntpm in reader:
            if gene in genes:
                seen[gene] += 1
                if float(ntpm) >= threshold:
                    expressed[gene] += 1
    return {g: expressed[g] / seen[g] for g in seen if seen[g]}


def classify(genes: list[str], effects: dict[str, dict]) -> tuple[str, list[str]]:
    """-> (verdict, the members that carry the dependency).

    A pan-essential member is checked for FIRST and reported separately: a
    gene knocked out lethally in ~every line (PLK1, EEF1A1, RACGAP1, ECT2)
    says nothing about whether it is the set's only competent catalyst,
    because its essentiality comes from somewhere else entirely -- cytokinesis
    or translation, not the reaction the set catalyses. Those cases cannot
    discriminate redundancy and must not be read as "the OR is wrong".
    The informative class is a member that is a dependency in a substantial
    but not universal share of lines.
    """
    known = [g for g in genes if g in effects]
    if not known:
        return "no depmap data", []
    pan = [g for g in known if effects[g]["frac_dependency"] >= PAN]
    if pan:
        return "pan-essential member", pan
    common = [g for g in known if effects[g]["frac_dependency"] >= COMMON]
    if len(common) == 1:
        return "single driver", common
    if len(common) > 1:
        return "several drivers", common
    sometimes = [g for g in known if effects[g]["frac_dependency"] >= SOMETIMES]
    if sometimes:
        return "context-dependent", sometimes
    return "redundant", []


def report(write: str = "results/catalytic_sets.csv") -> dict:
    rows = catalytic_sets()
    genes = {g for r in rows for g in r["genes"]}
    print(f"catalytic OR sets: {len(rows)} (cascade, set) pairs, "
          f"{len({r['set_id'] for r in rows})} distinct sets, "
          f"{len(genes)} distinct member genes")
    print(f"loading DepMap gene effect for {len(genes)} genes ...")
    effects = gene_effect(genes)
    print(f"  {len(effects)} of them are in DepMap\n")

    verdicts = collections.Counter()
    for r in rows:
        r["verdict"], r["drivers"] = classify(r["genes"], effects)
        known = [g for g in r["genes"] if g in effects]
        r["n_genes_in_depmap"] = len(known)
        r["worst_mean"] = min((effects[g]["mean"] for g in known), default=None)
        r["max_frac_dep"] = max((effects[g]["frac_dependency"] for g in known),
                                default=None)
        verdicts[r["verdict"]] += 1

    total = len(rows)
    print("verdict over (cascade, set) pairs")
    for v, n in verdicts.most_common():
        print(f"  {v:20s} {n:5d}  {n / total:6.1%}")

    # Sets with no gene at all are small-molecule / complex sets: DepMap
    # cannot speak to them, and they are not the paralog claim at issue.
    nogene = sum(1 for r in rows if not r["genes"])
    print(f"\n(of which {nogene} sets have no member gene at all -- small "
          f"molecules or complexes, outside DepMap's reach)")

    print("\nsingle-driver sets, selective dependency "
          "(the informative class: the OR may overstate redundancy)")
    single = [r for r in rows if r["verdict"] == "single driver"]
    single.sort(key=lambda r: r["worst_mean"])
    seen = set()
    for r in single:
        if r["set_id"] in seen:
            continue
        seen.add(r["set_id"])
        g = r["drivers"][0]
        others = [x for x in r["genes"] if x != g]
        print(f"  {g:8s} mean {effects[g]['mean']:6.2f}  dep in "
              f"{effects[g]['frac_dependency']:5.1%} of lines   set "
              f"{r['set'][:34]:36s} vs {', '.join(others[:4]) or '-'}")
        if len(seen) >= 20:
            break

    if single:
        print("\n  ... are the other members simply not expressed? "
              "(share of HPA lines expressing each)")
        share = expression_share({g for r in single for g in r["genes"]})
        for sid in seen:
            r = next(x for x in single if x["set_id"] == sid)
            d = r["drivers"][0]
            others = [g for g in r["genes"] if g != d]
            rest = ", ".join(f"{g} {share.get(g, float('nan')):.0%}" for g in others)
            print(f"  {r['set'][:24]:26s} driver {d:8s} "
                  f"{share.get(d, float('nan')):4.0%}   others: {rest or '-'}")

    print("\npan-essential members (NOT evidence against the OR -- these are "
          "essential for unrelated reasons)")
    pan_gene = collections.Counter()
    for r in rows:
        if r["verdict"] == "pan-essential member":
            pan_gene.update(r["drivers"])
    for g, n in pan_gene.most_common(10):
        print(f"  {g:9s} dep in {effects[g]['frac_dependency']:5.1%} of lines, "
              f"named as the essential member of {n} set(s)")

    print("\nredundant sets with the most members (Reactome's OR looks right)")
    red = [r for r in rows if r["verdict"] == "redundant" and r["n_genes_in_depmap"] > 1]
    red.sort(key=lambda r: -r["n_genes_in_depmap"])
    seen = set()
    for r in red:
        if r["set_id"] in seen:
            continue
        seen.add(r["set_id"])
        print(f"  {r['n_genes_in_depmap']:2d} genes, none essential   "
              f"{r['set'][:36]:38s} {', '.join(r['genes'][:5])}")
        if len(seen) >= 10:
            break

    if write:
        out = Path(write)
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cascade", "cascade_id", "set", "set_id", "n_members",
                        "genes", "n_genes_in_depmap", "verdict", "drivers",
                        "worst_mean_effect", "max_frac_dependency",
                        "members_without_gene", "reactions"])
            for r in rows:
                w.writerow([
                    r["cascade"], r["cascade_id"], r["set"], r["set_id"],
                    r["n_members"], "|".join(r["genes"]), r["n_genes_in_depmap"],
                    r["verdict"], "|".join(r["drivers"]),
                    "" if r["worst_mean"] is None else f"{r['worst_mean']:.3f}",
                    "" if r["max_frac_dep"] is None else f"{r['max_frac_dep']:.3f}",
                    r["members_without_gene"], "|".join(r["reactions"][:6]),
                ])
        print(f"\nwrote {out}")
    return {"rows": rows, "effects": effects, "verdicts": verdicts}


if __name__ == "__main__":
    report()
