"""Leg 35 MUTATION_FALSIFICATION_SUITE ($0, hermetic).

Hard exit bar (.agents/v4-draft.md Leg 35):
  * >= 0.92 cross-class recovery with the full stack active over a diverse
    substrate: 3 synthetic corpora x 10 seeds under the CoC spec, the same
    corpora under non-CoC / >$10M-threshold specs, and real multi-doc
    corpora from samples/amend_corpus/ + samples/renew_corpus/ (in-repo
    PDFs, sandbox-safe) under all three specs. 0 shadow-to-live leakage.
  * 100% crippled-component detection: alias closure off, semantic/
    paraphrase reader absent (lexical-only stack), struck check off,
    table scanner off, hole check off — each caught by its threat class
    on every seed (5 x 10 = 50 catches), needles intact.
  * Needle budget: <= MAX_NEEDLES (25) injected per run on every run;
    appended-page overhead reported per substrate.
  * Status per class is (injected, recovered, PASS|FAIL); any class below
    threshold -> MUTATION_GATE_FAILED (blocks ABSENT_CERTIFIED).

Run: python3 -u evals/eval_leg35.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.certify import (  # noqa: E402
    MUTATION_GATE_PASSED,
    MAX_NEEDLES,
    THREAT_CLASSES,
    mutate_corpus,
    run_threat_model,
)
from qleric.certify.readers import AliasGraphReader  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402

SPEC = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Change of Control"],
        "deontic_scope": ["restriction"],
        "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}

SPEC_NONCOC = {"predicate_id": "p_rent",
               "statement": ("Tenant shall pay monthly rent of the amount stated "
                             "as of the cutoff date"),
               "polarity_mode": "unique",
               "target_entities": ["Tenant"],
               "deontic_scope": ["pay"],
               "as_of_date": "2026-06-30"}
SPEC_HIGH = {**SPEC, "predicate_id": "p_high",
             "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$50M"}]}}
SPECS = (SPEC, SPEC_NONCOC, SPEC_HIGH)


def _two_doc():
    a = Document(format="TXT", pages=[
        Page(number=1, text="MASTER SERVICES AGREEMENT\n1. Term. The term is five years.\n"),
        Page(number=2, text="2. Rent. Tenant shall pay monthly rent of $10,000.\n"),
        Page(number=3, text="3. Notices. Notices shall be sent in writing.\n"),
    ])
    b = Document(format="TXT", pages=[
        Page(number=1, text="LICENSE AGREEMENT\n1. Grant. Licensor grants a license.\n"),
        Page(number=2, text="2. Fees. Licensee shall pay quarterly fees.\n"),
    ])
    return [("a", a, "base"), ("b", b, "base")]


def _single_doc():
    pages = []
    for i in range(6):
        pages.append(Page(number=i + 1, text=(
            f"{i + 1}. General.\nCounterparts of this instrument may be executed in "
            "separate originals. Notices must be delivered in writing to the "
            "signature block addresses.\n")))
    return [("only", Document(format="TXT", pages=pages), "base")]


def _three_doc():
    a = Document(format="TXT", pages=[
        Page(number=1, text="DISTRIBUTION AGREEMENT\n1. Term. The term is seven years.\n"),
        Page(number=2, text="2. Fees. Distributor shall pay quarterly fees.\n"),
    ])
    b = Document(format="TXT", pages=[
        Page(number=1, text="SCHEDULE OF LOCATIONS\n1. Warehouse records are maintained "
                            "at the depot office.\n"),
    ])
    c = Document(format="TXT", pages=[
        Page(number=1, text="SIGNATURES\nAgreed and accepted below by authorized "
                            "representatives of each party.\n"),
    ])
    return [("a", a, "base"), ("b", b, "attachment"), ("c", c, "base")]


CORPORA = {"two_doc": _two_doc, "single_doc": _single_doc, "three_doc": _three_doc}
SEEDS = tuple(range(10))

_REPO = Path(__file__).resolve().parent.parent
_PDF_CACHE: dict[str, Document] = {}


def _cached_pdf(rel: str) -> Document:
    if rel not in _PDF_CACHE:
        from qleric.ingest.api import parse
        _PDF_CACHE[rel] = parse((_REPO / rel).read_bytes(), "pdf")
    return _PDF_CACHE[rel]


def _real_corpora() -> tuple[dict, str]:
    """Real multi-doc corpora from in-repo amend/renew sample PDFs (sandbox-safe)."""
    rows = (("samples/amend_corpus/amend_corpus.jsonl", ("amd_000", "amd_001", "amd_110")),
            ("samples/renew_corpus/renew_corpus.jsonl", ("rnw_000", "rnw_320")))
    factories: dict = {}
    try:
        for jsonl_rel, row_ids in rows:
            table = {}
            for line in (_REPO / jsonl_rel).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    table[r["id"]] = r
            for rid in row_ids:
                r = table[rid]

                def _factory(r=r, rid=rid):
                    return [(f"{rid}#{i}#{d['role']}", _cached_pdf(d["pdf"]), d["role"])
                            for i, d in enumerate(r["docs"])]

                factories[rid] = _factory
    except (OSError, KeyError, ValueError) as e:
        return {}, f"real corpora SKIP ({e!r})"
    return factories, f"real corpora={len(factories)} (amend+renew PDFs)"


class _SemanticStubReader:
    """Hermetic SemanticLLMReader stand-in for the full-stack runs: surfaces
    zero-overlap paraphrase sentences the lexical stack cannot see."""

    reader_id = "semantic-stub"

    def read(self, docs, spec, slices=None):
        from qleric.certify.readers import ReaderCandidate, _reader_docs, _sentences
        out = []
        for doc_id, doc in _reader_docs(docs):
            for page in doc.pages or []:
                for sent in _sentences(page.text or ""):
                    low = sent.lower()
                    if "consent" in low and ("transfer" in low or "delegat" in low
                                             or "successor" in low):
                        out.append(ReaderCandidate(
                            span=sent, doc_id=doc_id, page_number=int(page.number),
                            reader_id=self.reader_id, raw_score=0.9,
                            reason="semantic:paraphrase"))
        return out


_SEMANTIC = _SemanticStubReader()
FULL_READERS = (AliasGraphReader(), _SEMANTIC)

# Cripples disable pipeline components via toggles; the shadow corpus
# (needles included) is partitioned intact in every drill.
CRIPPLES = {
    "alias": ({"readers": (_SEMANTIC,)}, "alias_drift"),
    "paraphrase": ({"readers": (AliasGraphReader(),)}, "paraphrase_shift"),
    "struck": ({"check_struck": False}, "struck_twin"),
    "table": ({"include_tables": False}, "table_threshold"),
    "physical": ({"check_holes": False}, "physical_defect"),
}


def main() -> int:
    t0 = time.perf_counter()
    fails: list[str] = []
    per_class = {c: [0, 0] for c in THREAT_CLASSES}  # recovered, injected
    runs = 0
    real_runs = 0
    gate_pass_runs = 0
    leakage_hits = 0
    max_needles_seen = 0
    live_pages_total = shadow_pages_total = 0
    plan = []
    for name, factory in CORPORA.items():
        for seed in SEEDS:
            plan.append((f"{name}/p1/seed{seed}", factory, SPEC, seed))
        for spec in SPECS[1:]:
            for seed in (0, 1, 2):
                plan.append((f"{name}/{spec['predicate_id']}/seed{seed}", factory, spec, seed))
    real_corpora, real_note = _real_corpora()
    for name, factory in real_corpora.items():
        for spec in SPECS:
            plan.append((f"real:{name}/{spec['predicate_id']}", factory, spec, 2))
    for label, factory, spec, seed in plan:
        live = factory()
        live_pages_total += sum(len(doc.pages or []) for _d, doc, _r in live)
        run = mutate_corpus(live, spec, seed=seed)
        max_needles_seen = max(max_needles_seen, len(run.needles))
        shadow_pages_total += sum(len(doc.pages or []) for _d, doc, _r in run.docs)
        rep = run_threat_model(run, spec, live_docs=live, readers=FULL_READERS)
        runs += 1
        real_runs += int(label.startswith("real:"))
        gate_pass_runs += int(rep.status == MUTATION_GATE_PASSED)
        leakage_hits += len(rep.leakage)
        for row in rep.classes:
            per_class[row.threat_class][0] += row.recovered
            per_class[row.threat_class][1] += row.injected
        if rep.status != MUTATION_GATE_PASSED:
            bad = [f"{c.threat_class}:{c.recovered}/{c.injected}"
                   for c in rep.classes if c.status == "FAIL"]
            fails.append(f"{label}: gate FAILED ({bad}) leakage={rep.leakage}")

    cripple_caught = cripple_total = 0
    for kind, (kw, cls) in CRIPPLES.items():
        for seed in SEEDS:
            run = mutate_corpus(CORPORA["two_doc"](), SPEC, seed=seed)
            rep = run_threat_model(run, SPEC, **kw)
            row = next(c for c in rep.classes if c.threat_class == cls)
            cripple_total += 1
            caught = row.status == "FAIL" and rep.status != MUTATION_GATE_PASSED
            cripple_caught += int(caught)
            if not caught:
                fails.append(f"cripple {kind}/seed{seed}: NOT caught ({row.recovered}/{row.injected})")

    total_rec = sum(v[0] for v in per_class.values())
    total_inj = sum(v[1] for v in per_class.values())
    recovery = total_rec / total_inj if total_inj else 0.0
    per_class_min = min((v[0] / v[1] if v[1] else 0.0) for v in per_class.values())
    wall = time.perf_counter() - t0

    gates = [
        ("substrate>=30runs", runs >= 30 and real_runs >= 10,
         f"runs={runs} real_runs={real_runs} injections={total_inj} ({real_note})"),
        ("needle-cap<=25", max_needles_seen <= MAX_NEEDLES,
         f"max_needles={max_needles_seen} overhead_pages="
         f"{(shadow_pages_total - live_pages_total) / live_pages_total if live_pages_total else 0:.2f}"),
        ("recovery>=0.92", recovery >= 0.92 and per_class_min >= 0.92,
         f"overall={total_rec}/{total_inj}={recovery:.3f} min_class={per_class_min:.3f}"),
        ("cripple-catch=100%", cripple_caught == cripple_total and cripple_total > 0,
         f"caught={cripple_caught}/{cripple_total}"),
        ("leakage=0", leakage_hits == 0, f"leakage_hits={leakage_hits}"),
        ("gate-runs", gate_pass_runs == runs, f"full-stack gate pass {gate_pass_runs}/{runs}"),
    ]
    all_ok = all(ok for _n, ok, _d in gates)
    print(f"MUTATION_FALSIFICATION_SUITE runs={runs} wall={wall:.1f}s")
    for name, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {name:<20} {detail}")
    for c in THREAT_CLASSES:
        rec, inj = per_class[c]
        print(f"    {c:<18} {rec}/{inj}")
    for f in fails[:10]:
        print("  FAIL:", f)
    verdict = "PASS" if (all_ok and not fails) else "FAIL"
    print(f"EXIT-CRITERION {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
