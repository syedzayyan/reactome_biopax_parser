"""Does ``scenario()`` agree with Reactome's curated disease consequences?

Two checks, and they are not equally strong:

1. DIRECT (weak, near-tautological). A FailedReaction's normal reaction
   should not fire; a gain-of-function reaction's normal reaction should.
   ``variant_effects`` feeds exactly these into ``propagate``, so this
   mostly catches plumbing bugs: a variant whose normal reaction was
   already dead for another reason, or a forced reaction whose own parts
   are missing.

2. CONSEQUENCE (the real test). Reactome says this variant causes disease.
   Does applying it change anything *downstream* of the reaction it
   annotates, relative to wild type in the same cascade? This is not
   circular: nothing in the overlay says how far the effect spreads. A
   curated variant with no simulated consequence is a finding either way
   -- the propagator may be missing the mechanism, or the cascade may not
   contain the part of the pathway where the variant matters.

    PYTHONPATH=. uv run --no-sync python -m analysis.disease_validation
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

from reactome_graphs.propagate import FIRES, scenario, variant_genes

CASCADES = "data/cascades/cascades_disease.pkl"
LOF, GOF = "loss_of_function", "gain_of_function"


def labelled(C) -> list[tuple[str, str]]:
    """``(disease reaction, effect)`` for every effect-labelled reaction."""
    return [(n, d["effect"]) for n, d in C.nodes(data=True)
            if d.get("kind") == "reaction" and d.get("disease") and d.get("effect")]


def normal_of(C, disease_reaction) -> set:
    return {v for _, v, k in C.out_edges(disease_reaction, keys=True)
            if k == "variant_of"}


def check(C) -> list[dict]:
    """One row per labelled disease reaction in one cascade."""
    wt = scenario(C)["status"]
    name = C.graph.get("name")
    rows = []
    for d_r, effect in labelled(C):
        genes = variant_genes(C, d_r)
        if not genes:
            continue
        status = scenario(C, variants=sorted(genes))["status"]
        normals = normal_of(C, d_r)

        # 1. direct
        if effect == LOF:
            direct = all(status.get(n) != FIRES for n in normals)
            # a reaction already dead in wild type proves nothing
            vacuous = all(wt.get(n) != FIRES for n in normals)
        else:
            direct = all(status.get(n) == FIRES for n in normals)
            vacuous = all(wt.get(n) == FIRES for n in normals)

        # 2. consequence, excluding the annotated reactions themselves
        changed = {r for r in status
                   if status[r] != wt.get(r) and r not in normals}
        wt_fires = sum(1 for r, s in wt.items() if s == FIRES)
        var_fires = sum(1 for r, s in status.items() if s == FIRES)

        rows.append({
            "cascade": name, "effect": effect,
            "genes": "|".join(sorted(genes)),
            "reaction": str(C.nodes[d_r].get("name", d_r))[:70],
            "direct": direct, "vacuous": vacuous,
            "changed": len(changed),
            "wt_fires": wt_fires, "var_fires": var_fires,
            "delta_fires": var_fires - wt_fires,
        })
    return rows


def report(rows: list[dict]) -> None:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["effect"]].append(r)

    print(f"{len(rows)} labelled disease reactions with an identifiable "
          f"variant gene, over {len({r['cascade'] for r in rows})} cascades\n")

    for effect in (LOF, GOF):
        g = by[effect]
        if not g:
            continue
        n = len(g)
        direct = sum(1 for r in g if r["direct"])
        vac = sum(1 for r in g if r["vacuous"])
        live = [r for r in g if not r["vacuous"]]
        silent = [r for r in live if r["changed"] == 0]
        moved = [r for r in live if r["changed"]]
        print(f"{effect}  n={n}")
        print(f"  direct check passes      {direct:4d}  {direct / n:6.1%}")
        print(f"  ... of which vacuous     {vac:4d}  "
              f"(normal reaction already {'dead' if effect == LOF else 'firing'} in WT)")
        print(f"  non-vacuous              {len(live):4d}")
        if live:
            print(f"    no downstream change   {len(silent):4d}  {len(silent) / len(live):6.1%}")
            print(f"    changes something      {len(moved):4d}  {len(moved) / len(live):6.1%}")
        if moved:
            deltas = sorted(r["delta_fires"] for r in moved)
            mid = deltas[len(deltas) // 2]
            print(f"    median delta fires    {mid:+4d}   "
                  f"range {deltas[0]:+d} .. {deltas[-1]:+d}")
            wrong = [r for r in moved
                     if (effect == LOF and r["delta_fires"] > 0)
                     or (effect == GOF and r["delta_fires"] < 0)]
            print(f"    wrong-sign delta      {len(wrong):4d}  "
                  f"({'LoF that increases' if effect == LOF else 'GoF that decreases'} firing)")
        print()

    print("largest consequences")
    for r in sorted(rows, key=lambda r: -abs(r["delta_fires"]))[:10]:
        print(f"  {r['delta_fires']:+4d} fires  {r['effect'][:3]}  "
              f"{r['genes'][:22]:22s}  {r['cascade'][:36]}")

    print("\nnon-vacuous but silent, by cascade")
    silent = collections.Counter(
        r["cascade"] for r in rows if not r["vacuous"] and r["changed"] == 0)
    for name, c in silent.most_common(10):
        print(f"  {c:4d}  {name[:60]}")


def save(rows: list[dict], path: str = "results/disease_validation.csv") -> Path:
    out = Path(path)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


if __name__ == "__main__":
    cascades = pickle.load(open(CASCADES, "rb"))
    rows = [r for C in cascades for r in check(C)]
    report(rows)
    print(f"\nwrote {save(rows)}")
