"""
Drugs from the IUPHAR/BPS Guide to Pharmacology (data/gtopdb/interactions.csv,
ligands.csv) as nodes on a cascade, for the ``drug`` task (rl/tasks.py).

Two directions, both filtered to human targets of the cascade bound with
pAffinity >= ``min_affinity`` (6 = 1 uM; median, else high, else low; an
interaction without affinity counts if it is the ligand's primary target).

inhibition  ``load_inhibitors``: type Inhibitor / Antagonist / Antibody /
            Channel blocker / Gating inhibitor, or a negative allosteric
            modulator. Modelled as a knockout of the target (every state
            of the protein): a first approximation, blind to e.g.
            scaffolding roles that a kinase inhibitor leaves intact.
activation  ``load_activators``: type Agonist / Activator, or a positive
            allosteric modulator. Modelled by
            ``propagate.agonist_effects`` -- the target's reactions fire
            without upstream signal, and the agonist fills the natural
            ligand's slot. Blind to partial agonism and biased
            signalling.

GtoPdb's interactions.csv carries 8,366 Inhibitor rows against 7,084
Agonist + 747 Activator, so the activating half is comparable in size and
was simply unused.

``add_drug_nodes`` puts each drug on the graph as an entity
(``entity_type="drug"``) with ``inhibits`` or ``activates`` edges to its
targets' protein nodes, by the drug's ``action``. ``fingerprints`` gives
Morgan (r=2, 2048 bit) vectors from SMILES; antibodies and peptides have
none.
"""

from __future__ import annotations

from pathlib import Path
import collections

import networkx as nx
import numpy as np
import pandas as pd

INHIBIT_TYPES = {"Inhibitor", "Antagonist", "Antibody", "Channel blocker", "Gating inhibitor"}
ACTIVATE_TYPES = {"Agonist", "Activator"}


def load_inhibitors(C: nx.MultiDiGraph, gtopdb: str = "data/gtopdb", min_affinity: float = 6.0) -> list[dict]:
    """Ligands that inhibit a cascade target; ``action`` is "inhibit"."""
    return _load(C, "inhibit", gtopdb, min_affinity)


def load_activators(C: nx.MultiDiGraph, gtopdb: str = "data/gtopdb", min_affinity: float = 6.0) -> list[dict]:
    """Ligands that activate a cascade target; ``action`` is "activate"."""
    return _load(C, "activate", gtopdb, min_affinity)


def _load(C: nx.MultiDiGraph, action: str, gtopdb: str = "data/gtopdb",
          min_affinity: float = 6.0) -> list[dict]:
    genes = {d["gene"] for _, d in C.nodes(data=True) if d.get("gene") and not d.get("disease")}
    # Say what fetches this. Left to pandas it is a bare FileNotFoundError from
    # inside read_csv, which names the path but not the command that supplies it.
    for name in ("interactions.csv", "ligands.csv"):
        if not Path(f"{gtopdb}/{name}").exists():
            raise SystemExit(
                f"{gtopdb}/{name} not found. The inhibit and agonise classes read\n"
                f"Guide to Pharmacology; data/ is not in git, so a fresh clone has none.\n"
                f"\n"
                f"  scripts/download_data.sh gtopdb")
    df = pd.read_csv(f"{gtopdb}/interactions.csv", skiprows=1, low_memory=False)
    df = df[(df["Target Species"] == "Human") & df["Target Gene Symbol"].isin(genes)]
    if action == "inhibit":
        keep = df["Type"].isin(INHIBIT_TYPES) | ((df["Type"] == "Allosteric modulator") & (df["Action"] == "Negative"))
    else:
        keep = df["Type"].isin(ACTIVATE_TYPES) | ((df["Type"] == "Allosteric modulator") & (df["Action"] == "Positive"))
    df = df[keep]
    aff = pd.to_numeric(df["Affinity Median"], errors="coerce")
    aff = aff.fillna(pd.to_numeric(df["Affinity High"], errors="coerce")).fillna(pd.to_numeric(df["Affinity Low"], errors="coerce"))
    primary = df["Primary Target"].astype(str).str.lower() == "true"
    df = df[(aff >= min_affinity) | (aff.isna() & primary)]
    lig = pd.read_csv(f"{gtopdb}/ligands.csv", skiprows=1, low_memory=False).set_index("Ligand ID")
    out = []
    for lid, g in df.groupby("Ligand ID"):
        row = lig.loc[lid] if lid in lig.index else None
        smiles = row["SMILES"] if row is not None and isinstance(row["SMILES"], str) else None
        out.append({"id": f"drug:{lid}", "name": g["Ligand"].iloc[0], "targets": sorted(set(g["Target Gene Symbol"])),
                    "smiles": smiles, "approved": str(g["Approved"].iloc[0]).lower() == "true",
                    "action": action,
                    "type": collections.Counter(g["Type"]).most_common(1)[0][0]})
    return out


def add_drug_nodes(C: nx.MultiDiGraph, drugs: list[dict]) -> nx.MultiDiGraph:
    C = C.copy()
    by_gene = collections.defaultdict(list)
    for n, d in C.nodes(data=True):
        if d.get("entity_type") == "protein" and d.get("gene") and not d.get("disease"):
            by_gene[d["gene"]].append(n)
    for dr in drugs:
        C.add_node(dr["id"], kind="entity", entity_type="drug", name=dr["name"], logic=None, location=None)
        edge = "activates" if dr.get("action") == "activate" else "inhibits"
        for g in dr["targets"]:
            for n in by_gene[g]:
                C.add_edge(dr["id"], n, key=edge)
    return C


def fingerprints(drugs: list[dict], n_bits: int = 2048) -> dict:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = {}
    for dr in drugs:
        m = Chem.MolFromSmiles(dr["smiles"]) if dr["smiles"] else None
        if m is not None:
            out[dr["id"]] = np.asarray(gen.GetFingerprintAsNumPy(m), dtype=np.float32)
    return out


__all__ = ["load_inhibitors", "add_drug_nodes", "fingerprints", "INHIBIT_TYPES"]
