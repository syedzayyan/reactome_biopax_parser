"""Does GproteinDb coupling data reach the corpus, and can the propagator use it?

`paper_files/database.md` §6 records that the agonist model is "blind to partial
agonism, biased signalling and graded occupancy". Two of those three are
semantics limits, not data limits, but until now there was also no quantitative
coupling layer to test them against: the local `data/gpcrdb/mutants/` dump
carries Emax on only 22 cascade receptors and 10 mutant+ligand pairs with both
an arrestin and a G-protein readout.

The GPCRdb reference-data repository carries the GproteinDb 2024 aggregation,
which is a different and much larger object: seven biosensor datasets over a
shared receptor set, each annotated with the **downstream step** it reads out
(0 = nucleotide exchange, 5 = TGF-alpha shedding). Four questions, measured:

1. **Coverage** -- how many receptors each dataset carries, how many map to a
   gene, and how many of those genes are cascade proteins.
2. **Gbeta-gamma** -- the Martemyanov free-Gbeta-gamma sensor reports a
   per-Galpha-subtype activation rate (s^-1), so the graded quantity the
   boolean propagator cannot hold is quantified here rather than assumed.
3. **Paired bias** -- only the Bouvier GEMTA set has arrestin readouts
   (beta-arrestin1/2 +/- GRK2) in the same assay as the G protein families.
   Counting receptors with *both* is the real ceiling on biased signalling.
4. **Corpus reception** -- whether a bias label has anywhere to land. It does
   not: ARRB1/ARRB2 are present in the corpus but carry no reaction edges in
   any signalling cascade, so there is no arrestin arm to bias toward. This is
   a structural constraint, independent of how much bias data exists.

Sources, pulled from https://github.com/protwis/gpcrdb_data (master, no repo
licence asserted; cite the per-sheet DOIs, which the workbook carries in its
`DOI` column, not the repository):

    mkdir -p data/gpcrdb/gprotein
    B=https://raw.githubusercontent.com/protwis/gpcrdb_data/master/g_protein_data
    for f in GPCR-G_protein_couplings.xlsx iuphar_coupling_data.csv \
             barcode_data.csv CGN_lookup.csv gprotein_orthologs.csv \
             g_protein_display_names.yaml; do
      curl -sSL -A reactome-graphs/0.1 -o "data/gpcrdb/gprotein/$f" "$B/$f"
    done
    M=https://raw.githubusercontent.com/protwis/gpcrdb_data/master/mutational_landscape
    for f in 170715_lof_exac.csv 180724_disease_mutations_clinvar.csv; do
      curl -sSL -A reactome-graphs/0.1 -o "data/gpcrdb/gprotein/$f" "$M/$f"
    done

    PYTHONPATH=. uv run --no-sync python -m analysis.gpcr_coupling
"""

from __future__ import annotations

import collections
import csv
import json
import pickle
from pathlib import Path

import openpyxl

from reactome_graphs.propagate import FIRES, scenario

GPROTEIN = Path("data/gpcrdb/gprotein")
COUPLINGS = GPROTEIN / "GPCR-G_protein_couplings.xlsx"
CLINVAR = GPROTEIN / "180724_disease_mutations_clinvar.csv"
LOF_EXAC = GPROTEIN / "170715_lof_exac.csv"
RECEPTORS = "data/gpcrdb/human_receptors.json"
CASCADES = "data/cascades/cascades.pkl"

# The quantitative biosensor sheets, with the downstream step each reads out
# (workbook "Metadata" tab). GtoPdb is qualitative and kept separate.
SENSORS = {
    "Lambert-RGB-GDP_Efficacy": ("RGB-GDP", "Efficacy", 0),
    "Lambert-RGB-GDP_Econst": ("RGB-GDP", "Econstitutive", 0),
    "Inoue-NanoBiT-G": ("NanoBiT-G", "log(Emax/EC50)", 1),
    "Roth-TRUPATH": ("TRUPATH", "log(Emax/EC50)", 1),
    "Martemyanov-FreeG\u03b2\u03b3-Nluc": ("FreeG\u03b2\u03b3-Nluc", "Activation rate (s-1)", 2),
    "Bouvier-GEMTA": ("GEMTA", "log(Emax/EC50)", 3),
    "Inoue-TGFa": ("TGF\u03b1", "log(Emax/EC50)", 5),
}
# Free-Gbeta-gamma release rate, per Galpha subtype.
GBG_RATES = ("Act rate GsL", "Act rate GoA", "Act rate Gq", "Act rate G15", "Act rate G13")
# The only arrestin readouts in the workbook (Bouvier-GEMTA).
ARRESTIN_EMAX = ("Emax \u03b2arr1 /GRK2", "Emax \u03b2arr2", "Emax \u03b2arr2 /GRK2")
ARRESTIN_PEC50 = ("pEC50 \u03b21/GRK2", "pEC50 \u03b22", "pEC50 \u03b22/GRK2")
ARRESTIN_GENES = ("ARRB1", "ARRB2")


def receptor_genes(path: str = RECEPTORS) -> dict[str, list[str]]:
    """``{UniProt entry-name prefix: [gene]}`` -- the workbook keys receptors
    by the prefix (``ACM3``), while the corpus keys proteins by gene
    (``CHRM3``), so every join below goes through this map.
    """
    with open(path) as fh:
        rec = json.load(fh)
    return {k.split("_")[0].upper(): v["genes"] for k, v in rec.items()}


def _header(ws) -> list[str]:
    row = next(ws.iter_rows(max_row=1, values_only=True))
    return [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]


def _col(header: list[str], name: str) -> int | None:
    """First index of ``name``. The GEMTA sheet repeats several headers
    (``Emax GsL`` at 51 and 66, ``Emax GoA`` at 69 and 70), so columns are
    taken by position and never by zipping the header into a dict.
    """
    return header.index(name) if name in header else None


def _sheet(wb, name: str) -> tuple[list[str], list[tuple]]:
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    return _header(ws), [r for r in rows[1:] if r and r[0]]


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def cascade_proteins(cascades) -> set[str]:
    out: set[str] = set()
    for C in cascades:
        for _, d in C.nodes(data=True):
            g = d.get("gene") or d.get("genes")
            out.update({g} if isinstance(g, str) else set(g or ()))
    return out


def coverage(wb, code2gene: dict, corpus: set[str]) -> list[dict]:
    """Per biosensor sheet: receptors carried, mapped to a gene, in the corpus.

    ``unpublished`` counts rows whose ``DOI`` cell reads "Unpublished". Both
    Lambert RGB-GDP sheets carry them (22 of 41 Efficacy rows, 8 of 75
    Econstitutive rows), so anything cited from those two needs filtering on
    the DOI column first; the other five sheets are fully published.
    """
    out = []
    for name in list(SENSORS) + ["GtoPdb"]:
        if name not in wb.sheetnames:
            continue
        header, rows = _sheet(wb, name)
        codes = {str(r[0]).strip().upper() for r in rows}
        mapped = {c for c in codes if c in code2gene}
        inc = {c for c in mapped if set(code2gene[c]) & corpus}
        doi = _col(header, "DOI")
        unpub = sum(1 for r in rows if doi is not None and doi < len(r)
                    and str(r[doi]).strip() == "Unpublished")
        dois = sorted({str(r[doi]).strip() for r in rows
                       if doi is not None and doi < len(r) and r[doi]
                       and str(r[doi]).strip() != "Unpublished"})
        sensor, param, step = SENSORS.get(name, ("GtoPdb", "qualitative", None))
        out.append({"sheet": name, "biosensor": sensor, "parameter": param,
                    "downstream_step": step, "receptors": len(codes),
                    "mapped": len(mapped), "in_cascades": len(inc),
                    "rows": len(rows), "unpublished": unpub, "dois": "|".join(dois),
                    "genes": "|".join(sorted(g for c in inc for g in code2gene[c] if g in corpus))})
    return out


def gbg_rates(wb, code2gene: dict, corpus: set[str]) -> list[dict]:
    """Free-Gbeta-gamma activation rate per Galpha subtype, cascade receptors only.

    This is the graded quantity the boolean propagator has no slot for: a rate
    in s^-1 per subtype, not a fires/absent call.
    """
    header, rows = _sheet(wb, "Martemyanov-FreeG\u03b2\u03b3-Nluc")
    idx = {k: _col(header, k) for k in GBG_RATES}
    out = []
    for r in rows:
        code = str(r[0]).strip().upper()
        genes = [g for g in code2gene.get(code, []) if g in corpus]
        if not genes:
            continue
        rates = {k.replace("Act rate ", ""): _num(r[i])
                 for k, i in idx.items() if i is not None and i < len(r)}
        if not any(v is not None for v in rates.values()):
            continue
        out.append({"receptor": code, "gene": genes[0], "rates": rates,
                    "n_subtypes": sum(1 for v in rates.values() if v)})
    return sorted(out, key=lambda d: -d["n_subtypes"])


def arrestin_pairs(wb, code2gene: dict, corpus: set[str]) -> list[dict]:
    """GEMTA receptors carrying both an arrestin and a G-protein readout.

    The workbook's INFO tab states "Only the Bouvier-GEMTA data set has
    arrestin data". A receptor with both in one assay is a genuine bias
    observation; the count of these is the ceiling on any bias modelling.
    """
    header, rows = _sheet(wb, "Bouvier-GEMTA")
    a_emax = [i for i in (_col(header, k) for k in ARRESTIN_EMAX) if i is not None]
    a_pec = [i for i in (_col(header, k) for k in ARRESTIN_PEC50) if i is not None]
    fam = [i for i in (_col(header, k) for k in
                       ("Gs-fam", "Gi/o-fam", "Gq/11-fam", "G12/13-fam")) if i is not None]
    out = []
    for r in rows:
        code = str(r[0]).strip().upper()
        genes = [g for g in code2gene.get(code, []) if g in corpus]
        if not genes:
            continue
        n_arr = sum(1 for i in a_emax if i < len(r) and _num(r[i]) is not None)
        n_pec = sum(1 for i in a_pec if i < len(r) and _num(r[i]) is not None)
        n_fam = sum(1 for i in fam if i < len(r) and _num(r[i]))
        if n_arr or n_pec:
            out.append({"receptor": code, "gene": genes[0], "arrestin_emax": n_arr,
                        "arrestin_pec50": n_pec, "g_families": n_fam,
                        "paired": bool(n_arr and n_fam)})
    return sorted(out, key=lambda d: (-d["paired"], -d["arrestin_emax"]))


def constitutive(wb, code2gene: dict, corpus: set[str]) -> list[dict]:
    """Lambert RGB-GDP ligand-free constitutive coupling (``* Econst``).

    Constitutive activity is the one graded quantity that maps onto existing
    boolean semantics: a receptor coupling without ligand is what ``forced``
    already means.

    Values are reported raw and ranked by their maximum across subtypes. They
    are *not* counted against zero: the sheet carries small negative readings
    (GPR18 Gq = -0.00167), so a "number of coupled subtypes" would be counting
    assay noise. Any cutoff separating real constitutive activity from noise
    is a modelling choice and is left to the caller.
    """
    header, rows = _sheet(wb, "Lambert-RGB-GDP_Econst")
    idx = {h: i for i, h in enumerate(header) if h.endswith("Econst")}
    out = []
    for r in rows:
        code = str(r[0]).strip().upper()
        genes = [g for g in code2gene.get(code, []) if g in corpus]
        if not genes:
            continue
        vals = {h.replace(" Econst", ""): _num(r[i]) for h, i in idx.items() if i < len(r)}
        vals = {k: v for k, v in vals.items() if v is not None}
        if vals:
            out.append({"receptor": code, "gene": genes[0],
                        "max_econst": max(vals.values()),
                        "subtypes": "|".join(f"{k}={v:.3g}" for k, v in sorted(vals.items()))})
    return sorted(out, key=lambda d: -d["max_econst"])


def arrestin_arm(cascades) -> list[dict]:
    """Where beta-arrestin sits in the corpus, and whether it is wired.

    A bias label needs a second downstream branch to select. Per cascade this
    reports the reaction edges ARRB1/ARRB2 carry: zero means the protein is
    present but isolated, so there is no arm for a bias label to act on.
    """
    out = []
    for C in cascades:
        nodes = []
        for n, d in C.nodes(data=True):
            g = d.get("gene") or d.get("genes")
            gs = {g} if isinstance(g, str) else set(g or ())
            if gs & set(ARRESTIN_GENES):
                nodes.append((n, sorted(gs & set(ARRESTIN_GENES))))
        if not nodes:
            continue
        roles: collections.Counter = collections.Counter()
        for n, _ in nodes:
            for u, v, k in list(C.in_edges(n, keys=True)) + list(C.out_edges(n, keys=True)):
                if any(C.nodes[c].get("kind") == "reaction" for c in (u, v)):
                    roles[k] += 1
        out.append({"cascade": C.graph["name"], "cascade_id": C.graph["id"],
                    "reactions": int(C.graph["reactions"]),
                    "genes": "|".join(sorted({g for _, gs in nodes for g in gs})),
                    "reaction_edges": sum(roles.values()),
                    "roles": "|".join(f"{k}={v}" for k, v in sorted(roles.items())) or "none"})
    return sorted(out, key=lambda d: d["reaction_edges"])


def or_set_subunits(cascades, families: dict[str, tuple[str, ...]] = None) -> list[dict]:
    """Are the G-protein beta/gamma subunits individually blockable?

    They are not. Reactome represents them as interchangeable OR-set members,

        GNG3 --[member]--> [OR] G-protein gamma subunit --> G-beta:G-gamma

    so knocking out any single subunit costs a cascade nothing while knocking
    out the whole family kills it. Per cascade this reports the worst single
    knockout against the whole-family knockout; ``max_single`` of 0 with a
    large ``whole_family`` is the OR-set signature.

    This is the structural claim that the Tennakoon/Hebert review contradicts
    with citations -- receptor pairing is subtype-specific (its Table 8) and
    Ggamma translocation half-times span 54-fold (its Table 10), both extracted
    by ``results.hebert_gbg_tables``. Same over-permissiveness family as the
    KSR1 and 7-member EGFR ligand OR sets.
    """
    families = families or {
        "G\u03b2": tuple(f"GNB{i}" for i in range(1, 6)),
        "G\u03b3": ("GNG2", "GNG3", "GNG4", "GNG5", "GNG7", "GNG8", "GNG10",
                    "GNG11", "GNG12", "GNG13", "GNGT1", "GNGT2"),
    }
    out = []
    for C in cascades:
        present = {g for _, d in C.nodes(data=True)
                   for g in ({d.get("gene")} if isinstance(d.get("gene"), str)
                             else set(d.get("genes") or ()))}
        for fam, members in families.items():
            hit = sorted(present & set(members))
            if len(hit) < 2:
                continue
            wt = sum(1 for s in scenario(C)["status"].values() if s == FIRES)
            if not wt:
                continue
            singles = {g: wt - sum(1 for s in scenario(C, genes=[g])["status"].values()
                                   if s == FIRES) for g in hit}
            whole = wt - sum(1 for s in scenario(C, genes=hit)["status"].values()
                             if s == FIRES)
            out.append({"cascade": C.graph["name"], "cascade_id": C.graph["id"],
                        "family": fam, "n_members": len(hit), "wt_fires": wt,
                        "max_single": max(singles.values()),
                        "n_single_nonzero": sum(1 for v in singles.values() if v),
                        "whole_family": whole,
                        "nonzero": "|".join(f"{g}={v}" for g, v in sorted(singles.items()) if v)})
    return sorted(out, key=lambda d: (-d["whole_family"], d["cascade"]))


def clinvar_variants(corpus: set[str], path: Path = CLINVAR) -> dict:
    """GPCR ClinVar variants from the repo's mutational landscape, by call."""
    sig: collections.Counter = collections.Counter()
    genes: set[str] = set()
    rows = 0
    with open(path) as fh:
        for row in csv.DictReader(fh):
            gene = (row.get("GeneSymbol") or "").strip()
            if gene not in corpus:
                continue
            rows += 1
            genes.add(gene)
            sig[(row.get("ClinicalSignificance") or "").strip()] += 1
    return {"rows": rows, "genes": len(genes), "significance": dict(sig.most_common(8))}


def report() -> dict:
    code2gene = receptor_genes()
    cascades = pickle.load(open(CASCADES, "rb"))
    corpus = cascade_proteins(cascades)

    wb = openpyxl.load_workbook(COUPLINGS, read_only=True, data_only=True)
    cov = coverage(wb, code2gene, corpus)
    gbg = gbg_rates(wb, code2gene, corpus)
    arr = arrestin_pairs(wb, code2gene, corpus)
    const = constitutive(wb, code2gene, corpus)
    union = set()
    for row in cov:
        if row["sheet"] in SENSORS and row["genes"]:
            union.update(row["genes"].split("|"))
    wb.close()

    arm = arrestin_arm(cascades)
    subs = or_set_subunits(cascades)
    clin = clinvar_variants(corpus)

    print(f"corpus proteins: {len(corpus)};  GPCRdb receptor codes: {len(code2gene)}")
    print("\ncoverage by biosensor dataset (downstream step from the Metadata tab):")
    print(f"  {'sheet':28s} {'parameter':22s} {'step':>4} {'recep':>6} {'mapped':>7} "
          f"{'cascade':>8} {'unpub':>6}")
    for row in cov:
        step = "-" if row["downstream_step"] is None else row["downstream_step"]
        print(f"  {row['sheet']:28s} {row['parameter']:22s} {str(step):>4} "
              f"{row['receptors']:6d} {row['mapped']:7d} {row['in_cascades']:8d} "
              f"{row['unpublished']:6d}")
    print("  source DOIs (cite these, not the repository):")
    for row in cov:
        if row["dois"]:
            print(f"    {row['sheet']:28s} {row['dois']}")
    print(f"\nunion of cascade receptors with quantitative coupling: {len(union)} genes")

    print(f"\nfree-Gbeta-gamma activation rates: {len(gbg)} cascade receptors")
    multi = sum(1 for d in gbg if d["n_subtypes"] >= 2)
    print(f"  with a non-zero rate for >=2 Galpha subtypes: {multi}")
    for d in gbg[:5]:
        print("   ", d["gene"], {k: v for k, v in d["rates"].items() if v})

    paired = [d for d in arr if d["paired"]]
    print(f"\nGEMTA arrestin readouts: {len(arr)} cascade receptors, "
          f"{len(paired)} paired with a G-protein family readout")
    print(f"  arrestin Emax columns present: {ARRESTIN_EMAX}")

    print(f"\nligand-free constitutive coupling: {len(const)} cascade receptors "
          f"(raw Econst, ranked by max; no noise cutoff applied)")
    for d in const[:5]:
        print(f"    {d['gene']:8s} max={d['max_econst']:.3g}  {d['subtypes']}")

    isolated = [d for d in arm if d["reaction_edges"] == 0]
    print(f"\nbeta-arrestin in the corpus: {len(arm)} cascades, "
          f"{len(isolated)} with zero reaction edges")
    for d in arm:
        print(f"    edges {d['reaction_edges']:3d}  {d['roles']:28s} {d['cascade']}")

    vac = [d for d in subs if d["max_single"] == 0 and d["whole_family"] > 0]
    print(f"\nG-protein subunit OR sets: {len(subs)} (cascade, family) pairs, "
          f"{len(vac)} where NO single subunit knockout costs anything but the "
          f"whole family does")
    for d in subs[:8]:
        print(f"    {d['family']} n={d['n_members']:2d}  wt {d['wt_fires']:3d}  "
              f"max single -{d['max_single']:<3d} whole family -{d['whole_family']:<3d} "
              f"{d['cascade'][:44]}")
    odd = [d for d in subs if d["max_single"]]
    print(f"  exceptions, where some single subunit DOES matter: {len(odd)}")
    for d in odd[:6]:
        print(f"    {d['family']} {d['cascade'][:44]:46s} {d['nonzero']}")

    print(f"\nClinVar GPCR variants on corpus genes: {clin['rows']} rows over "
          f"{clin['genes']} genes")
    for k, v in clin["significance"].items():
        print(f"    {v:5d}  {k}")

    return {"coverage": cov, "union": sorted(union), "gbg": gbg, "arrestin": arr,
            "paired": len(paired), "constitutive": const, "arm": arm,
            "subunits": subs, "clinvar": clin}


def save(result: dict, path: str = "results/gpcr_coupling.csv") -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "biosensor", "parameter", "downstream_step",
                    "receptors", "mapped", "in_cascades", "rows", "unpublished", "dois"])
        for row in result["coverage"]:
            w.writerow([row["sheet"], row["biosensor"], row["parameter"],
                        row["downstream_step"], row["receptors"], row["mapped"],
                        row["in_cascades"], row["rows"], row["unpublished"], row["dois"]])
        fh.write("\n")
        w.writerow(["summary", "key", "value"])
        w.writerow(["summary", "union_cascade_receptors", len(result["union"])])
        w.writerow(["summary", "gbg_receptors", len(result["gbg"])])
        w.writerow(["summary", "arrestin_receptors", len(result["arrestin"])])
        w.writerow(["summary", "arrestin_paired", result["paired"]])
        w.writerow(["summary", "constitutive_receptors", len(result["constitutive"])])
        w.writerow(["summary", "arrestin_cascades", len(result["arm"])])
        w.writerow(["summary", "arrestin_cascades_isolated",
                    sum(1 for d in result["arm"] if d["reaction_edges"] == 0)])
        w.writerow(["summary", "subunit_or_sets", len(result["subunits"])])
        w.writerow(["summary", "subunit_or_sets_fully_vacuous",
                    sum(1 for d in result["subunits"]
                        if d["max_single"] == 0 and d["whole_family"] > 0)])
        w.writerow(["summary", "clinvar_rows", result["clinvar"]["rows"]])
        w.writerow(["summary", "clinvar_genes", result["clinvar"]["genes"]])
        fh.write("\n")
        w.writerow(["receptor", "gene"] + [k.replace("Act rate ", "") for k in GBG_RATES])
        for d in result["gbg"]:
            w.writerow([d["receptor"], d["gene"]]
                       + [d["rates"].get(k.replace("Act rate ", "")) for k in GBG_RATES])
        fh.write("\n")
        w.writerow(["receptor", "gene", "arrestin_emax", "arrestin_pec50",
                    "g_families", "paired"])
        for d in result["arrestin"]:
            w.writerow([d["receptor"], d["gene"], d["arrestin_emax"],
                        d["arrestin_pec50"], d["g_families"], d["paired"]])
        fh.write("\n")
        w.writerow(["receptor", "gene", "max_econst", "subtypes"])
        for d in result["constitutive"]:
            w.writerow([d["receptor"], d["gene"], d["max_econst"], d["subtypes"]])
        fh.write("\n")
        w.writerow(["cascade", "cascade_id", "family", "n_members", "wt_fires",
                    "max_single", "n_single_nonzero", "whole_family", "nonzero"])
        for d in result["subunits"]:
            w.writerow([d["cascade"], d["cascade_id"], d["family"], d["n_members"],
                        d["wt_fires"], d["max_single"], d["n_single_nonzero"],
                        d["whole_family"], d["nonzero"]])
        fh.write("\n")
        w.writerow(["cascade", "cascade_id", "reactions", "genes", "reaction_edges", "roles"])
        for d in result["arm"]:
            w.writerow([d["cascade"], d["cascade_id"], d["reactions"], d["genes"],
                        d["reaction_edges"], d["roles"]])
    return Path(path)


if __name__ == "__main__":
    save(report())
