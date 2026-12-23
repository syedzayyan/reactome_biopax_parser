"""Extract the two usable tables from the Tennakoon/Hebert Gbeta-gamma review.

Tennakoon et al., "Subtype-Dependent Regulation of Gbetagamma Signalling",
Cell Signal 2021;82:109947, doi 10.1016/j.cellsig.2021.109947, PMC8026654.

The paper is a narrative review with no supplementary dataset, so it is not a
source in the usual sense. Two of its main-body tables are nevertheless curated
data of exactly the shape this project already consumes from Badonyi -- one row
per claim, each carrying its own primary citation:

  Table 8   Galpha + Gbetagamma combination -> interacting GPCR -> function.
            20 rows, 14 distinct primary references.
  Table 10  Pre-CAAX sequence, plasma-membrane translocation half-time and PM
            affinity class for all 12 Ggamma subunits, from Senarath et al.
            2018 (PMID 29317505). Tt-half spans 5 +/- 1 s (Ggamma9) to
            270 +/- 4 s (Ggamma3).

Why these matter here rather than only in a discussion section: the corpus
represents every Ggamma as an interchangeable OR-set member,

    GNG3 --[member]--> [OR] G-protein gamma subunit --> G-beta:G-gamma

so no single Ggamma knockout costs a cascade anything (see
``results.gpcr_coupling.or_set_subunits``). These two tables are the cited
evidence that the subunits are *not* interchangeable -- receptor pairing is
subtype-specific (Table 8) and translocation kinetics span 54-fold (Table 10).
That makes the review a falsification target for a structural choice in the
corpus, in the same family as the KSR1 and 7-member-EGFR-ligand OR sets.

PMC blocks direct fetches of the article and its /table/ pages with a CAPTCHA;
E-utilities serves the full JATS XML with every table intact:

    curl -A reactome-graphs/0.1 --get \
      https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi \
      --data-urlencode db=pmc --data-urlencode id=8026654 \
      --data-urlencode retmode=xml -o <cache>

    PYTHONPATH=. uv run --no-sync python -m analysis.hebert_gbg_tables

Writes data/gpcrdb/gprotein/hebert_t8_combinations.tsv and
hebert_t10_ggamma_translocation.tsv. Gene symbols are this module's mapping,
not the paper's; ambiguous receptor families (olfactory, taste, somatostatin)
are left blank rather than guessed at a single gene.
"""

from __future__ import annotations

import csv
import html
import re
import urllib.parse
import urllib.request
from pathlib import Path

PMCID = "8026654"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OUT = Path("data/gpcrdb/gprotein")
CACHE = Path("data/gpcrdb/gprotein/.pmc8026654.xml")

# Subunit name -> HGNC symbol. Note Ggamma1 is GNGT1 (rod transducin gamma) and
# Ggamma8 is GNGT2 (cone), which is why they are not GNG1/GNG8.
SUBUNIT = {
    "G\u03b11": "GNAI1", "G\u03b1i": "GNAI1|GNAI2|GNAI3", "G\u03b1i1": "GNAI1",
    "G\u03b1i/o": "GNAI1|GNAI2|GNAI3|GNAO1",
    "G\u03b1o1": "GNAO1", "G\u03b1o2": "GNAO1", "G\u03b1t": "GNAT1|GNAT2",
    "G\u03b1(olf)": "GNAL", "G\u03b1(gustducin)": "GNAT3",
    "G\u03b1s": "GNAS", "G\u03b1q": "GNAQ",
    **{f"G\u03b2{i}": f"GNB{i}" for i in range(1, 6)},
    "G\u03b31": "GNGT1", "G\u03b38": "GNGT2",
    **{f"G\u03b3{i}": f"GNG{i}" for i in (2, 3, 4, 5, 7, 10, 11, 12, 13)},
}
# Receptor label -> gene symbol(s). Blank where the paper names a family whose
# membership is too large or too uncertain to pin to genes.
RECEPTOR = {
    "\u03b12-adrenergic": "ADRA2A|ADRA2B|ADRA2C",
    "Auto-\u03b12-adrenergic": "ADRA2A|ADRA2B|ADRA2C",
    "Hetero-non-adrenergic": "",
    "Adenosine A1": "ADORA1",
    "Adenosine A2A": "ADORA2A",
    "Neurotensin 1": "NTSR1",
    "\u03bc-opioid": "OPRM1",
    "5-HT1A": "HTR1A",
    "M3-muscarinic": "CHRM3",
    "M4-muscarinic": "CHRM4",
    "Somatostatin": "",
    "Cone photoreceptors": "OPN1SW|OPN1MW|OPN1LW",
    "Rod photoreceptors": "RHO",
    "Olfactory receptors": "",
    "Taste receptors": "",
    "\u03b2-adrenergic": "ADRB1|ADRB2|ADRB3",
    "\u03b21-adrenergic": "ADRB1",
    "N-type Ca2+ channels and endogenous GPCRs": "CACNA1B",
}


def fetch(cache: Path = CACHE) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf8", errors="replace")
    q = urllib.parse.urlencode({"db": "pmc", "id": PMCID, "retmode": "xml"})
    req = urllib.request.Request(f"{EFETCH}?{q}", headers={"User-Agent": "reactome-graphs/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        xml = r.read().decode("utf8", errors="replace")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(xml, encoding="utf8")
    return xml


def _text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _refs(xml: str) -> dict[str, str]:
    """``{ref id: PMID}`` from the article's reference list."""
    out = {}
    for m in re.finditer(r'<ref id="([^"]+)".*?</ref>', xml, re.S):
        pmid = re.search(r'pub-id-type="pmid">(.*?)</pub-id>', m.group(0))
        if pmid:
            out[m.group(1)] = pmid.group(1).strip()
    return out


def _rows(xml: str, tid: str) -> list[tuple[list[str], list[str]]]:
    m = re.search(rf'<table-wrap[^>]*id="{tid}".*?</table-wrap>', xml, re.S)
    if not m:
        raise KeyError(tid)
    out = []
    for tr in re.findall(r"<tr>(.*?)</tr>", m.group(0), re.S):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)
        rids = [r for c in cells for r in re.findall(r'rid="([^"]+)"', c)]
        vals = [_text(c) for c in cells]
        if any(vals):
            out.append((vals, rids))
    return out


def _norm(s: str) -> str:
    """Strip the spacing JATS leaves around superscripts: 'G\u03b1 i 1' -> 'G\u03b1i1'.

    Only for subunit combinations and the Ggamma/pre-CAAX cells. Do NOT apply it
    to receptor labels: it would turn "Adenosine A1" into "AdenosineA1" and miss
    every ``RECEPTOR`` lookup.
    """
    return re.sub(r"\s+", "", s).replace("\u2009", "")


def _label(s: str) -> str:
    """Tidy a receptor label: close up the spaces JATS leaves around a
    superscript or subscript, but keep the words apart.
    """
    s = re.sub(r"\s+", " ", s.replace("\u2009", " ")).strip()
    s = re.sub(r"(?<=[A-Za-z\u03b1-\u03c9])\s+(\d)\s*(?=-)", r"\1", s)  # "α 2 -adrenergic"
    return re.sub(r"\s+(2\+)", r"\1", s)                                 # "Ca 2+" -> "Ca2+"


def _subunits(combo: str) -> tuple[str, str, str]:
    """``(Galpha, Gbeta list, Ggamma list)`` parsed out of a Table 8 combination."""
    c = _norm(combo)
    alpha = re.match(r"(G\u03b1[^\s]*?)(?=with|G\u03b2|G\u03b3|,|$)", c)
    a = alpha.group(1) if alpha else ""
    for key in ("G\u03b1(gustducin)", "G\u03b1(olf)", "G\u03b1i/o"):
        if c.startswith(_norm(key)):
            a = key
    betas = sorted(set(re.findall(r"G\u03b2(\d)", c)))
    gammas = sorted(set(re.findall(r"G\u03b3(\d+)", c)), key=int)
    return a, "|".join(f"G\u03b2{b}" for b in betas), "|".join(f"G\u03b3{g}" for g in gammas)


def _genes(names: str) -> str:
    out = []
    for n in filter(None, names.split("|")):
        g = SUBUNIT.get(n)
        if g:
            out.extend(g.split("|"))
    return "|".join(dict.fromkeys(out))


def table8(xml: str, refs: dict[str, str]) -> list[dict]:
    rows = _rows(xml, "T8")[1:]
    out = []
    for vals, rids in rows:
        if len(vals) < 3:
            continue
        combo, receptor, function = vals[0], _label(vals[1]), vals[2]
        a, b, g = _subunits(combo)
        out.append({
            "g_alpha": a, "g_alpha_genes": _genes(a),
            "g_beta": b, "g_beta_genes": _genes(b),
            "g_gamma": g, "g_gamma_genes": _genes(g),
            "receptor": receptor, "receptor_genes": RECEPTOR.get(receptor, ""),
            "function": re.sub(r"\s*\[\s*\d+\s*\]\s*$", "", function),
            "pmid": "|".join(refs.get(r, "") for r in rids).strip("|"),
            "combination_verbatim": combo,
        })
    return out


def table10(xml: str, refs: dict[str, str]) -> list[dict]:
    rows = _rows(xml, "T10")
    header, body = rows[0][0], rows[1:]
    out, affinity = [], ""
    for vals, _ in body:
        if len(vals) < 3:
            continue
        name = _norm(vals[0])
        # PM affinity is a vertically merged cell in the source table, so a
        # blank inherits the value above it.
        if len(vals) > 3 and vals[3]:
            affinity = vals[3]
        half = _norm(vals[2])
        m = re.match(r"([\d.]+)\u00b1([\d.]+)", half)
        out.append({
            "g_gamma": name, "gene": _genes(name),
            "pre_caax": _norm(vals[1]),
            "t_half_s": m.group(1) if m else half,
            "t_half_sd": m.group(2) if m else "",
            "pm_affinity": affinity,
            "pmid": "29317505",
        })
    return out


def save(rows: list[dict], path: Path) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return path


def report() -> dict:
    xml = fetch()
    refs = _refs(xml)
    t8, t10 = table8(xml, refs), table10(xml, refs)
    OUT.mkdir(parents=True, exist_ok=True)
    p8 = save(t8, OUT / "hebert_t8_combinations.tsv")
    p10 = save(t10, OUT / "hebert_t10_ggamma_translocation.tsv")

    print(f"Table 8: {len(t8)} rows, {len({r['pmid'] for r in t8 if r['pmid']})} distinct PMIDs "
          f"-> {p8}")
    for r in t8:
        print(f"  {r['g_alpha']:18s} {r['g_beta']:14s} {r['g_gamma']:22s} "
              f"{r['receptor']:28s} PMID {r['pmid']}")
    print(f"\nTable 10: {len(t10)} rows -> {p10}")
    for r in t10:
        print(f"  {r['g_gamma']:7s} {r['gene']:7s} {r['pre_caax']:20s} "
              f"t1/2 {r['t_half_s']:>5s} +/- {r['t_half_sd']:<4s} {r['pm_affinity']}")
    unmapped = [r["receptor"] for r in t8 if not r["receptor_genes"]]
    print(f"\nreceptor labels deliberately left unmapped: {sorted(set(unmapped))}")
    return {"t8": t8, "t10": t10}


if __name__ == "__main__":
    report()
