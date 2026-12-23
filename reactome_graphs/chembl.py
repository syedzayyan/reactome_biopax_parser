"""
Ligand -> target pairs from ChEMBL, to widen the reference set of the drug
link prior (rl/link_prior.DrugKNN, which transfers the targets of the most
similar known ligands and so only works where a close analogue exists).

``fetch`` queries the ChEMBL REST API for binding assays (``assay_type=B``)
with pChEMBL >= ``min_pchembl`` against the UniProt accessions of some
cascades, and writes one row per (molecule, accession) with the best
pChEMBL to ``data/chembl/activities.csv``. ``load`` reads it back in the
shape of ``link_prior.gtopdb_pairs``.

ChEMBL measures binding, not direction: an activity says nothing about
whether the ligand inhibits or activates. The drug task only models
inhibition (reactome_graphs/drugs.py), so these pairs are used for *which protein a
molecule binds*, and the cascade effect still comes from the GtoPdb
annotation of the drug being tested.

    python -m reactome_graphs.chembl --cascades data/cascades/cascades.pkl \
        --cascade R-HSA-177929 --cascade R-HSA-202403

Re-running keeps the rows already fetched (by accession) unless --refresh.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import time
import urllib.parse
import urllib.request

API = "https://www.ebi.ac.uk/chembl/api/data"
OUT = "data/chembl/activities.csv"
FIELDS = ("molecule_chembl_id", "canonical_smiles", "target_chembl_id", "pchembl_value")


def _get(path: str, params: dict, tries: int = 4) -> dict:
    import json
    url = f"{API}/{path}.json?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            # generic client name: no user or project details in the request
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/chembl-fetch"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:                                           # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"    retry {i + 1} ({e})", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError


def single_protein_targets(accessions) -> dict:
    """accession -> [ChEMBL target ids] (human single-protein targets)."""
    out: dict = {}
    accs = sorted(accessions)
    for i in range(0, len(accs), 20):
        chunk = accs[i:i + 20]
        off = 0
        while True:
            d = _get("target", {"target_components__accession__in": ",".join(chunk), "organism": "Homo sapiens",
                                "target_type": "SINGLE PROTEIN", "limit": 200, "offset": off})
            for t in d["targets"]:
                for c in t.get("target_components", []):
                    if c.get("accession") in chunk:
                        out.setdefault(c["accession"], []).append(t["target_chembl_id"])
            if not d["page_meta"].get("next"):
                break
            off += 200
    return out


def fetch(accessions, min_pchembl: float = 6.0, out: str = OUT, refresh: bool = False, log=print) -> str:
    rows: dict = {}
    if os.path.exists(out) and not refresh:
        with open(out) as f:
            for r in csv.DictReader(f):
                rows[(r["molecule_chembl_id"], r["accession"])] = r
    have = {r["accession"] for r in rows.values()}
    tmap = single_protein_targets(set(accessions) - have)
    log(f"  {len(tmap)} of {len(set(accessions) - have)} new accessions are ChEMBL single-protein targets")
    for n, (acc, tids) in enumerate(sorted(tmap.items()), 1):
        got, off = 0, 0
        while True:
            d = _get("activity", {"target_chembl_id__in": ",".join(tids), "pchembl_value__gte": min_pchembl,
                                  "assay_type": "B", "only": ",".join(FIELDS), "limit": 1000, "offset": off})
            for a in d["activities"]:
                smi, p = a.get("canonical_smiles"), a.get("pchembl_value")
                if not smi or p is None:
                    continue
                k = (a["molecule_chembl_id"], acc)
                if k not in rows or float(p) > float(rows[k]["pchembl"]):
                    rows[k] = {"molecule_chembl_id": k[0], "smiles": smi, "accession": acc, "pchembl": p}
                got += 1
            if not d["page_meta"].get("next") or off > 50000:
                break
            off += 1000
        log(f"  [{n}/{len(tmap)}] {acc}: {got} activities", flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["molecule_chembl_id", "smiles", "accession", "pchembl"])
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    log(f"  wrote {len(rows)} rows ({len({k[0] for k in rows})} molecules, {len({k[1] for k in rows})} targets) -> {out}")
    return out


def load(path: str = OUT, min_pchembl: float = 6.0) -> dict:
    """-> {"chembl:<id>": {"smiles", "targets": set of accessions}}."""
    out: dict = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r["pchembl"]) < min_pchembl:
                continue
            d = out.setdefault(f"chembl:{r['molecule_chembl_id']}", {"smiles": r["smiles"], "targets": set()})
            d["targets"].add(r["accession"])
    return out


def _main(argv=None):
    from .link_prior import _acc
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", action="append", default=[], help="repeatable; default: every cascade")
    ap.add_argument("--min-pchembl", type=float, default=6.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    with open(a.cascades, "rb") as f:
        cs = pickle.load(f)
    if a.cascade:
        cs = [c for c in cs if c.graph["id"] in set(a.cascade)]
    accs = {_acc(d) for c in cs for _, d in c.nodes(data=True) if _acc(d)}
    print(f"{len(cs)} cascades, {len(accs)} accessions")
    fetch(accs, a.min_pchembl, a.out, a.refresh)


if __name__ == "__main__":
    _main()


__all__ = ["fetch", "load", "single_protein_targets"]
