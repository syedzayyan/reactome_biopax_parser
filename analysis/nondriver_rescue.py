"""How many reactions does the propagator keep alive through a non-driver
member of a catalytic OR set?

`results.catalytic_sets` found 14 catalytic sets where DepMap says one
member carries the activity while the others, though expressed, cannot
compensate -- and several of those sets merge functionally distinct enzymes
(`AKT1/PDK1`, `Src-kinases` = {BTK, PTK2}). Reactome's OR semantics let any
member satisfy the catalyst requirement, so knocking out the real catalyst
leaves the reaction firing through a member that cannot run it.

This measures the consequence, per set:

  held_alive      the set's reaction still fires after the driver gene is
                  knocked out (the over-permissive case)
  driver_only     reactions lost by knocking out the driver alone
  whole_set       reactions lost by knocking out every member gene -- what
                  the cascade would lose if the set were treated as one
                  catalyst rather than an OR
  extra           whole_set - driver_only: the reactions the OR hides

The gap between ``driver_only`` and ``whole_set`` is the over-permissiveness
attributable to these sets. It is an upper bound on the correction: knocking
out all members also removes any genuinely independent contribution the
other members make elsewhere in the cascade.

    PYTHONPATH=. uv run --no-sync python -m analysis.nondriver_rescue
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

from reactome_graphs.propagate import FIRES, scenario

CASCADES = "data/cascades/cascades.pkl"
SETS = "results/catalytic_sets.csv"


def load_sets(path: str = SETS, verdicts=("single driver",)) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        if r["verdict"] in verdicts:
            r["genes"] = r["genes"].split("|") if r["genes"] else []
            r["drivers"] = r["drivers"].split("|") if r["drivers"] else []
            r["reactions"] = r["reactions"].split("|") if r["reactions"] else []
            rows.append(r)
    return rows


def measure(cascades_path: str = CASCADES, sets_path: str = SETS,
            verdicts=("single driver",)) -> list[dict]:
    cascades = {C.graph.get("id"): C for C in pickle.load(open(cascades_path, "rb"))}
    out = []
    for r in load_sets(sets_path, verdicts):
        C = cascades.get(r["cascade_id"])
        if C is None:
            continue
        driver = r["drivers"][0]
        others = [g for g in r["genes"] if g != driver]

        wt = scenario(C)["status"]
        base = {n for n, s in wt.items() if s == FIRES}
        ko_driver = scenario(C, genes=[driver])["status"]
        ko_all = scenario(C, genes=r["genes"])["status"]
        fires_driver = {n for n, s in ko_driver.items() if s == FIRES}
        fires_all = {n for n, s in ko_all.items() if s == FIRES}

        # the set's own catalysed reactions, by name (ids are not in the csv)
        names = set(r["reactions"])
        own = [n for n in C.nodes
               if C.nodes[n].get("kind") == "reaction" and C.nodes[n].get("name") in names]
        held = [n for n in own if n in fires_driver]

        out.append({
            "cascade": r["cascade"], "cascade_id": r["cascade_id"],
            "set": r["set"], "driver": driver, "others": others,
            "cascade_reactions": len(base),
            "own_reactions": len(own),
            "held_alive": len(held),
            "driver_only_lost": len(base - fires_driver),
            "whole_set_lost": len(base - fires_all),
            "extra": len(fires_driver - fires_all),
            "held_names": [C.nodes[n].get("name", "")[:60] for n in held],
        })
    return out


def report(write: str = "results/nondriver_rescue.csv") -> list[dict]:
    rows = measure()
    print(f"{len(rows)} (cascade, single-driver set) pairs\n")
    print(f"{'set':26s} {'driver':9s} {'cat':>4s} {'held':>5s} "
          f"{'KO drv':>7s} {'KO set':>7s} {'extra':>6s}  cascade")
    for r in sorted(rows, key=lambda x: -x["extra"]):
        print(f"{r['set'][:25]:26s} {r['driver']:9s} {r['own_reactions']:4d} "
              f"{r['held_alive']:5d} {r['driver_only_lost']:7d} "
              f"{r['whole_set_lost']:7d} {r['extra']:6d}  {r['cascade'][:30]}")

    held = sum(r["held_alive"] for r in rows)
    own = sum(r["own_reactions"] for r in rows)
    extra = sum(r["extra"] for r in rows)
    print(f"\ncatalysed reactions in these sets: {own}")
    print(f"  still firing after the driver is knocked out: {held}"
          f"  ({held / own:.0%})" if own else "")
    print(f"downstream reactions hidden by the OR (sum of extra): {extra}")
    no_effect = sum(1 for r in rows if r["driver_only_lost"] == 0)
    print(f"sets where knocking out the driver costs the cascade nothing: "
          f"{no_effect} / {len(rows)}")

    if write:
        out = Path(write)
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cascade", "cascade_id", "set", "driver", "others",
                        "cascade_reactions", "own_reactions", "held_alive",
                        "driver_only_lost", "whole_set_lost", "extra",
                        "held_names"])
            for r in rows:
                w.writerow([r["cascade"], r["cascade_id"], r["set"], r["driver"],
                            "|".join(r["others"]), r["cascade_reactions"],
                            r["own_reactions"], r["held_alive"],
                            r["driver_only_lost"], r["whole_set_lost"],
                            r["extra"], "|".join(r["held_names"])])
        print(f"\nwrote {out}")
    return rows


if __name__ == "__main__":
    report()
