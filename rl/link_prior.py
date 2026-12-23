"""
Pretrained link predictors for "new" (unwired) nodes, trained once outside
the RL loop and used frozen as the soft-link scores (gnn.Encoder).

gene  an unwired protein node -> which cascade nodes it is wired to
      (go.links: complexes / sets it is a member of, reactions it takes
      part in). Trained over every cascade in ``cascades.pkl``. A node is
      described by its member proteins (UniProt accessions in its
      state_key; a reaction by its participants'), pooled ESM-2, plus its
      type, location and size; the query by its own ESM-2, location and
      modified flag. The query's own accession is removed from every
      node's members (as when it is unwired in the RL graph), and the
      held-out accessions (``exclude``) are removed everywhere: never a
      query, never a member, so nothing about them is learned.

drug  a ligand -> its target proteins. ``DrugKNN`` transfers the targets
      of the most Tanimoto-similar known ligands (GtoPdb, optionally plus
      ChEMBL); ``DrugLinker`` is the learned fingerprint x ESM-2 variant,
      which scored no better than the best constant guess. Held-out
      ligands are dropped from the reference set, by id and by structure.

Both score with a dot product of two MLP embeddings and a multi-positive
softmax over the candidates. ``prior_matrix`` turns them into an [N, N]
log-score matrix over a GraphObs: one row per unwired node, the rest 0.
"""

from __future__ import annotations

import collections
import pickle
import random
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from reactome_graphs.propagate import _healthy

from reactome_graphs.features import LOCATIONS, NODE_TYPES, node_type, onehot as _onehot

from .graph_obs import EDGE_KINDS

ACC = re.compile(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")
PARTICIPANT = ("input", "output", "catalyst", "regulator")


def _loc(d):
    return _onehot(str(d.get("location") or "").lower() or None, LOCATIONS, lambda v, x: x.lower() in v) \
        if d.get("kind") != "reaction" else [0.0] * len(LOCATIONS)


def _acc(d):
    return str(d.get("uniprot") or "").split("-")[0] if d.get("entity_type") == "protein" else ""


def node_members(C, nodes) -> list[set]:
    """Accessions inside each node: an entity's from its state_key, a
    reaction's from its participants'."""
    ent = {n: set(ACC.findall(str(C.nodes[n].get("state_key") or ""))) | ({_acc(C.nodes[n])} - {""})
           for n in nodes if C.nodes[n].get("kind") != "reaction"}
    out = []
    for n in nodes:
        if C.nodes[n].get("kind") == "reaction":
            s = set()
            for u, v, k in list(C.in_edges(n, keys=True)) + list(C.out_edges(n, keys=True)):
                if k in PARTICIPANT:
                    s |= ent.get(v if u == n else u, set())
            out.append(s)
        else:
            out.append(ent[n])
    return out


def graph_tensors(C, esm: dict, removed: set = frozenset(), nodes=None):
    """-> dict for one cascade: node list, static node features, member
    count matrix [N, A] over the accessions ``accs`` that have ESM (minus
    ``removed``), protein query rows, neighbour lists."""
    H = _healthy(C)
    nodes = list(nodes) if nodes is not None else [n for n in H.nodes if H.nodes[n].get("entity_type") != "drug"]
    idx = {n: i for i, n in enumerate(nodes)}
    mem = node_members(H, nodes)
    accs = sorted({a for m in mem for a in m if a in esm and a not in removed})
    aix = {a: i for i, a in enumerate(accs)}
    M = torch.zeros(len(nodes), len(accs))
    for i, m in enumerate(mem):
        for a in m:
            if a in aix:
                M[i, aix[a]] = 1.0
    feat = torch.tensor([_onehot(node_type(H.nodes[n]), NODE_TYPES) + _loc(H.nodes[n]) for n in nodes])
    nb = [set() for _ in nodes]
    for u, v, k in H.edges(keys=True):
        if k in EDGE_KINDS and k != "next_step" and u in idx and v in idx:
            nb[idx[u]].add(idx[v]); nb[idx[v]].add(idx[u])
    return {"nodes": nodes, "idx": idx, "feat": feat, "M": M, "E": torch.stack([torch.as_tensor(esm[a]) for a in accs])
            if accs else torch.zeros(0, 480), "aix": aix, "nb": nb,
            "qacc": [_acc(H.nodes[n]) for n in nodes],
            "qfeat": torch.tensor([_loc(H.nodes[n]) + [float(bool(H.nodes[n].get("modifications")))] for n in nodes])}


class GeneLinker(nn.Module):
    def __init__(self, d_esm=480, d=128):
        super().__init__()
        nf, nq = len(NODE_TYPES) + len(LOCATIONS), len(LOCATIONS) + 1
        self.pz = nn.Linear(d_esm, d)                                   # linear, so pooling commutes
        self.node = nn.Sequential(nn.Linear(d + nf + 2, d), nn.ReLU(), nn.Linear(d, d))
        self.query = nn.Sequential(nn.Linear(d_esm + nq, d), nn.ReLU(), nn.Linear(d, d))

    def scores(self, g, q_rows, q_esm, drop_cols):
        """Scores [Q, N] of query nodes ``q_rows`` (ESM ``q_esm`` [Q, 480])
        against every node of graph ``g``; ``drop_cols`` [Q] the member
        column of each query's own accession (-1: none)."""
        Z = self.pz(g["E"]) if len(g["E"]) else torch.zeros(0, self.pz.out_features)
        S = g["M"] @ Z                                                  # [N, d] member sums
        n = g["M"].sum(1)                                               # [N]
        Q = len(q_rows)
        S = S[None].expand(Q, -1, -1).clone()
        n = n[None].expand(Q, -1).clone()
        has = drop_cols >= 0
        if has.any():
            c = g["M"][:, drop_cols[has]].T                             # [Qh, N]
            S[has] -= c[..., None] * Z[drop_cols[has]][:, None]
            n[has] -= c
        pooled = S / n.clamp(min=1)[..., None]
        nf = g["feat"][None].expand(Q, -1, -1)
        x = torch.cat([pooled, nf, torch.log1p(n)[..., None], (n == 0).float()[..., None]], -1)
        hn = self.node(x)                                               # [Q, N, d]
        hq = self.query(torch.cat([q_esm, g["qfeat"][q_rows]], -1))     # [Q, d]
        return (hn @ hq[..., None]).squeeze(-1) / hq.shape[-1] ** 0.5


def _multi_pos_loss(S, pos):
    logp = torch.log_softmax(S, -1)
    return -torch.logsumexp(logp.masked_fill(~pos, -1e9), -1).mean()


def _gene_batch(m, g, rows, esm):
    qe = torch.stack([torch.as_tensor(esm[g["qacc"][r]]) for r in rows])
    drop = torch.tensor([g["aix"].get(g["qacc"][r], -1) for r in rows])
    S = m.scores(g, rows, qe, drop)
    S[torch.arange(len(rows)), rows] = -1e9                             # not itself
    pos = torch.zeros_like(S, dtype=torch.bool)
    for j, r in enumerate(rows):
        pos[j, list(g["nb"][r])] = True
    return S, pos


def train_gene_linker(cascades: str, esm: dict, exclude: set, epochs: int = 4, seed: int = 0, log=print,
                      max_q: int = 64, val_frac: float = 0.0, lr: float = 1e-3) -> GeneLinker:
    """``val_frac``: also hold out that share of the other accessions (as
    queries only) and log their top-1, for tuning."""
    torch.manual_seed(seed); rng = random.Random(seed)
    with open(cascades, "rb") as f:
        cs = pickle.load(f)
    pool = sorted(set(esm) - set(exclude))
    val = set(random.Random(seed + 1).sample(pool, round(val_frac * len(pool)))) if val_frac else set()
    graphs = []
    for C in cs:
        g = graph_tensors(C, esm, removed=set(exclude) | val)
        rows = [i for i, a in enumerate(g["qacc"]) if a in g["aix"] and g["nb"][i]]
        g["rows"] = rows
        if val:
            gv = graph_tensors(C, esm, removed=set(exclude))
            g["vrows"] = [i for i, a in enumerate(gv["qacc"]) if a in val and gv["nb"][i]]
            g["gv"] = gv
        if rows or g.get("vrows"):
            graphs.append(g)
    m = GeneLinker(d_esm=len(next(iter(esm.values()))))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        rng.shuffle(graphs)
        tot, hit, cnt = 0.0, 0, 0
        for g in graphs:
            if not g["rows"]:
                continue
            rows = rng.sample(g["rows"], min(max_q, len(g["rows"])))
            S, pos = _gene_batch(m, g, rows, esm)
            loss = _multi_pos_loss(S, pos)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(rows); cnt += len(rows)
            hit += pos[torch.arange(len(rows)), S.argmax(-1)].sum().item()
        msg = f"  gene linker epoch {ep}: loss {tot / cnt:.3f}  top1 {hit / cnt:.3f}"
        if val:
            vh = vn = 0
            with torch.no_grad():
                for g in graphs:
                    if g["vrows"]:
                        gv = g["gv"]
                        # the val gene is unwired: drop it from members, as in the RL graph
                        S, pos = _gene_batch(m, gv, g["vrows"], esm)
                        vh += pos[torch.arange(len(g["vrows"])), S.argmax(-1)].sum().item(); vn += len(g["vrows"])
            msg += f"  val top1 {vh / max(vn, 1):.3f} (n={vn})"
        log(msg)
    return m.eval()


# ---------------------------------------------------------------- drugs

def gtopdb_pairs(gtopdb: str = "data/gtopdb", min_affinity: float = 6.0) -> dict:
    """ligand id -> {"smiles", "targets": set of UniProt accessions} (human, any action)."""
    import pandas as pd
    df = pd.read_csv(f"{gtopdb}/interactions.csv", skiprows=1, low_memory=False)
    df = df[(df["Target Species"] == "Human") & df["Target UniProt ID"].notna()]
    aff = pd.to_numeric(df["Affinity Median"], errors="coerce")
    aff = aff.fillna(pd.to_numeric(df["Affinity High"], errors="coerce")).fillna(pd.to_numeric(df["Affinity Low"], errors="coerce"))
    primary = df["Primary Target"].astype(str).str.lower() == "true"
    df = df[(aff >= min_affinity) | (aff.isna() & primary)]
    lig = pd.read_csv(f"{gtopdb}/ligands.csv", skiprows=1, low_memory=False).set_index("Ligand ID")
    out = {}
    for lid, g in df.groupby("Ligand ID"):
        smi = lig.loc[lid, "SMILES"] if lid in lig.index else None
        if not isinstance(smi, str):
            continue
        accs = {a.strip() for x in g["Target UniProt ID"] for a in str(x).split("|")}
        out[f"drug:{lid}"] = {"smiles": smi, "targets": accs}
    return out


class DrugLinker(nn.Module):
    def __init__(self, n_bits=2048, d_esm=480, d=128):
        super().__init__()
        self.drug = nn.Sequential(nn.Linear(n_bits, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, d))
        self.prot = nn.Sequential(nn.Linear(d_esm, 256), nn.ReLU(), nn.Linear(256, d))

    def scores(self, fp, pe):
        return self.drug(fp) @ self.prot(pe).T / self.prot[-1].out_features ** 0.5


def train_drug_linker(esm: dict, exclude: set, gtopdb: str = "data/gtopdb", epochs: int = 60, seed: int = 0,
                      log=print, batch: int = 256) -> DrugLinker:
    from reactome_graphs.drugs import fingerprints
    torch.manual_seed(seed)
    pairs = {k: v for k, v in gtopdb_pairs(gtopdb).items() if k not in exclude}
    fps = fingerprints([{"id": k, "smiles": v["smiles"]} for k, v in pairs.items()])
    accs = sorted(esm)
    aix = {a: i for i, a in enumerate(accs)}
    keys = [k for k in pairs if k in fps and any(a in aix for a in pairs[k]["targets"])]
    X = torch.tensor(np.stack([fps[k] for k in keys]))
    Y = torch.zeros(len(keys), len(accs), dtype=torch.bool)
    for i, k in enumerate(keys):
        Y[i, [aix[a] for a in pairs[k]["targets"] if a in aix]] = True
    E = torch.stack([torch.as_tensor(esm[a]) for a in accs])
    m = DrugLinker(X.shape[1], E.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(keys))
        tot = 0.0
        for b in perm.split(batch):
            loss = _multi_pos_loss(m.scores(X[b], E), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 20 == 19 or ep == epochs - 1:
            log(f"  drug linker epoch {ep}: loss {tot / len(keys):.3f}  ({len(keys)} ligands, {int(Y.any(0).sum())} targets)")
    return m.eval()


def skeleton(smiles: str) -> str | None:
    """InChIKey skeleton (first block): ignores stereochemistry, salts and
    protonation, so a held-out drug can be recognised in another source."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToInchiKey(m).split("-")[0] if m is not None else None


class DrugKNN:
    """Targets of the ``k`` most Tanimoto-similar known ligands, weighted by
    similarity: score(drug, acc) = sum_j sim(drug, j)^p [acc in targets(j)].

    Reference set: GtoPdb (``gtopdb``) plus, if given, ChEMBL binding
    activities (``chembl``, from reactome_graphs/chembl.py; binding only, so these say
    which protein a molecule binds, not what it does to it).

    The drugs under test must not be in it. ``exclude`` drops them by id,
    and ``exclude_smiles`` also drops any reference ligand with the same
    InChIKey skeleton -- the same molecule reaching the reference set from
    the other source, under another id, would be a leak. A close analogue
    is left in: transferring from analogues is the point.
    """

    def __init__(self, exclude: set, gtopdb: str = "data/gtopdb", k: int = 10, p: float = 3.0,
                 chembl: str | None = None, exclude_smiles=(), log=None):
        from reactome_graphs.drugs import fingerprints
        pairs = {k_: v for k_, v in gtopdb_pairs(gtopdb).items() if k_ not in exclude}
        n_gt = len(pairs)
        if chembl:
            from reactome_graphs import chembl as ch
            for k_, v in ch.load(chembl).items():
                if k_ in exclude:
                    continue
                if k_ in pairs:
                    pairs[k_]["targets"] |= v["targets"]
                else:
                    pairs[k_] = v
        bad = {x for x in (skeleton(s) for s in exclude_smiles if s) if x}
        if bad:
            pairs = {k_: v for k_, v in pairs.items() if skeleton(v["smiles"]) not in bad}
        fps = fingerprints([{"id": k_, "smiles": v["smiles"]} for k_, v in pairs.items()])
        self.keys = [k_ for k_ in pairs if k_ in fps]
        self.X = torch.tensor(np.stack([fps[k_] for k_ in self.keys]))
        self.targets = [pairs[k_]["targets"] for k_ in self.keys]
        self.k, self.p = k, p
        if log:
            log(f"  DrugKNN: {len(self.keys)} reference ligands ({n_gt} GtoPdb"
                f"{f' + {len(pairs) - n_gt} ChEMBL' if chembl else ''}, {len(bad)} test skeletons removed)")

    def acc_scores(self, fp) -> dict:
        x = torch.as_tensor(fp)
        inter = self.X @ x
        sim = inter / (self.X.sum(1) + x.sum() - inter).clamp(min=1)
        top = sim.topk(min(self.k, len(sim)))
        out = collections.Counter()
        for s, j in zip(top.values.tolist(), top.indices.tolist()):
            for a in self.targets[j]:
                out[a] += s ** self.p
        return out


# ---------------------------------------------------------------- into the RL graph

@torch.no_grad()
def prior_matrix(go, esm: dict, gene: GeneLinker | None = None, drug: "DrugLinker | DrugKNN | None" = None,
                 drug_fp: dict | None = None) -> torch.Tensor:
    """[N, N] log-softmax link scores from each unwired node of ``go`` (rows)
    to every node; 0 rows elsewhere. Members of the unwired nodes are
    removed from every node, as in the RL graph."""
    C = go.env.C
    P = torch.zeros(go.N, go.N)
    unwired = [go.nodes[int(i)] for i in go.unwired]
    removed = {_acc(C.nodes[x]) for x in unwired} - {""}
    if gene is not None:
        g = graph_tensors(C, esm, removed=removed, nodes=go.nodes)
        rows = [go.idx[x] for x in unwired if C.nodes[x].get("entity_type") == "protein" and _acc(C.nodes[x]) in esm]
        if rows:
            qe = torch.stack([torch.as_tensor(esm[_acc(C.nodes[go.nodes[r]])]) for r in rows])
            S = gene.scores(g, rows, qe, torch.full((len(rows),), -1, dtype=torch.long))
            S[:, go.unwired] = -1e9
            P[rows] = torch.log_softmax(S, -1)
    if drug is not None and drug_fp:
        prot = [i for i, x in enumerate(go.nodes) if _acc(C.nodes[x]) and x not in set(unwired)
                and (isinstance(drug, DrugKNN) or _acc(C.nodes[x]) in esm)]
        for x in unwired:
            if C.nodes[x].get("entity_type") == "drug" and x in drug_fp:
                s = torch.full((go.N,), -1e9)
                if isinstance(drug, DrugKNN):
                    sc = drug.acc_scores(drug_fp[x])
                    # log score, ties broken towards the unmodified protein state
                    s[prot] = torch.tensor([float(np.log(sc.get(_acc(C.nodes[go.nodes[i]]), 0) + 1e-6))
                                            - 1e-3 * bool(C.nodes[go.nodes[i]].get("modifications")) for i in prot])
                else:
                    pe = torch.stack([torch.as_tensor(esm[_acc(C.nodes[go.nodes[i]])]) for i in prot])
                    s[prot] = drug.scores(torch.as_tensor(drug_fp[x])[None], pe)[0]
                P[go.idx[x]] = torch.log_softmax(s, -1)
    return P


def top1(go, P, nodes) -> float:
    hits = [int(P[go.idx[x]].argmax()) in go.links[go.idx[x]] for x in nodes if x in go.idx]
    return float(np.mean(hits)) if hits else float("nan")


__all__ = ["GeneLinker", "DrugLinker", "train_gene_linker", "train_drug_linker", "DrugKNN", "skeleton", "prior_matrix", "top1", "gtopdb_pairs"]
