"""Leg 36 CALIBRATION_RELIABILITY_SUITE ($0, hermetic where possible).

Hard exit bar (.agents/v4-draft.md Leg 36, n >= 80 corpus-predicate queries
covering N = 0 absences and N > 0 enumerations):
  * Calibration honesty: per query, run partition_corpus + a budgeted
    stratified audit_residual_boundary (Leg 36.2) against a ground-truth
    oracle adjudicator (construction labels on synthetic rooms; an
    independent CoC-restriction text oracle on real filed PDFs). The claimed
    95% upper bound (upper_bound_95, Clopper-Pearson clamped at the
    epsilon_human floor) must exceed the empirical operative rate over the
    held-out (unaudited) residual complement on >= 95% of queries -- overall
    and on the N > 0 slice; 0 violations on N = 0, 0 NaN/0/0 anywhere.
  * Audit compression: aggregate audit_reduction_x (total units / residual
    units) >= 10x over the suite and >= 25x on >= 500pp deal rooms.
  * Economic advantage: cost_ratio <= 0.25 on every >= 500pp query
    (frontier = 1.0/unit read of every unit; local $0 pass = 0.01/unit).
  * Slice 36.1 telemetry: pairwise phi miss-correlation rho_natural vs
    rho_planted (delta_rho) across >= 3 deterministic readers, natural
    detections over construction-labeled operative spans, planted over
    mutate_corpus needles. Chao estimation stays guarded: absence mode and
    < CHAO_MIN_UNIQUE unique detections must raise CalibrationError.
Substrate: seeded synthetic rooms (boilerplate + clean operative +
residual-boundary pos/neg pages), >= 500pp synthetic deal rooms, in-repo
amend/renew sample PDFs (sandbox-safe), and sha-verified CUAD_v1 / SEC
amendment chains from evals/real_filing_audit_manifest.json when CUAD_DIR
is present (OSError -> CUAD SKIP, never a failure).

Run: python3 -u evals/eval_leg36.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.certify.calibrate import (  # noqa: E402
    CHAO_MIN_UNIQUE,
    CalibrationError,
    analyze_miss_correlation,
    audit_residual_boundary,
    chao_lower_bound,
    natural_detections,
    phi_correlation,
    planted_detections,
)
from qleric.certify.eliminate import partition_corpus  # noqa: E402
from qleric.certify.mutate import mutate_corpus  # noqa: E402
from qleric.certify.readers import (  # noqa: E402
    AliasGraphReader,
    DeterministicExtractorReader,
    DeterministicParaphraseReader,
    StructuralTableVisualReader,
)
from qleric.documents import Document, Page  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

SPEC_ABS = {"predicate_id": "p36_abs",
            "statement": ("No operative clause restricts assignment upon Change of Control "
                          "above the threshold as of the cutoff date"),
            "polarity_mode": "absence", "target_entities": ["Company", "Change of Control"],
            "deontic_scope": ["restriction"], "as_of_date": "2026-06-30"}
SPEC_ENUM = {**SPEC_ABS, "predicate_id": "p36_enum", "polarity_mode": "enumeration",
             "statement": ("Enumerate each operative clause that restricts assignment upon "
                           "Change of Control as of the cutoff date")}
SPEC_AST = {**SPEC_ABS, "predicate_id": "p36_ast",
            "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}

_BOILER = [
    "Section {k} Notices.\nNotices must be delivered in writing to the addresses in the "
    "signature block. Delivery is deemed complete upon confirmed receipt via courier.",
    "Section {k} Counterparts.\nCounterparts may be executed in separate originals, each "
    "constituting one document when assembled for the record.",
    "Section {k} Entire Understanding.\nThis written record replaces every earlier oral "
    "discussion among the parties. No revision except in a signed writing.",
    "Section {k} Severability.\nIf any provision is held unenforceable, the remaining "
    "provisions continue in full effect between the parties.",
    "Section {k} Recitals.\nThe parties recorded the background in the preceding pages "
    "for reference. Headings are summaries only and do not limit the operative text.",
    "Section {k} Record Retention.\nCopies of executed counterparts are retained in the "
    "closing set maintained by the secretary office.",
]
_OP = [
    "The Company shall not restrict assignment upon Change of Control.",
    "The Company may not restrict assignment or delegation upon a Change of Control.",
    "Assignment by the Company upon Change of Control is restricted without prior written consent.",
    "The Company covenant restricts assignment upon any Change of Control transaction.",
]
_OP_AMT = ("The Company restriction applies to a fee amount of $50,000,000 upon "
           "assignment and Change of Control.")
# Construction-labeled operative pages phrased weakly: expected to land in
# RESIDUAL_BOUNDARY (near-topic, unconfirmed) rather than OPERATIVE_POSITIVE.
_RESID_POS = [
    "Assignment paperwork restricts filing upon a change of control form.",
    "A change of control checklist references assignment restrictions in a footnote.",
    "Change of Control assignment restriction consent paperwork applies to this filing.",
]
_RESID_NEG = [
    "The filing restriction mentions assignment in passing during a merger discussion.",
    "A footnote mentions change of control history without imposing any restriction.",
    "Headings are summaries only and do not limit the operative text of this instrument.",
    "Counterparts may be executed in separate originals when assembled for the record.",
]

_COC_RE = re.compile(r"change\s+of\s+control", re.I)
_RESTRICT_RE = re.compile(r"restrict|assignment", re.I)


def _pages(texts: list[str]) -> Document:
    return Document(format="TXT",
                    pages=[Page(number=i + 1, text=t) for i, t in enumerate(texts)])


def _room_entries(seed: int, *, n_boiler: int, n_op: int, n_resp: int, n_resn: int,
                  amount: bool = False) -> list[tuple[str, bool, str]]:
    """Shuffled (page_text, is_operative_truth, operative_span) entries."""
    rng = random.Random(1000 + seed)
    entries: list[tuple[str, bool, str]] = []
    for i in range(n_boiler):
        entries.append((_BOILER[(seed + i) % len(_BOILER)].format(k=20 + i), False, ""))
    for i in range(n_op):
        sent = _OP_AMT if amount else _OP[(seed + i) % len(_OP)]
        entries.append((f"Section {8 + i} Provision.\n{sent}\n", True, sent))
    for i in range(n_resp):
        sent = _RESID_POS[(seed + i) % len(_RESID_POS)]
        entries.append((f"Section {30 + i} Notes.\n{sent}\n", True, sent))
    for i in range(n_resn):
        sent = _RESID_NEG[(seed + i) % len(_RESID_NEG)]
        entries.append((f"Section {40 + i} Notes.\n{sent}\n", False, ""))
    rng.shuffle(entries)
    return entries


def _make_room(seed: int, **kw) -> tuple[list, set, list]:
    """Single-doc synthetic room -> (docs, truth {(doc_id, page)}, labeled items)."""
    entries = _room_entries(seed, **kw)
    doc = _pages([t for t, _op, _span in entries])
    truth = {("d1", i + 1) for i, (_t, op, _s) in enumerate(entries) if op}
    labeled = [{"item_id": f"op@{i + 1}", "doc_id": "d1", "page_number": i + 1, "span": span}
               for i, (_t, op, span) in enumerate(entries) if op and span]
    return [("d1", doc, "base")], truth, labeled


def _make_big_room(seed: int, total_pages: int, **kw) -> tuple[list, set]:
    """multi-doc deal room with >= 500 pages -> (docs, truth)."""
    kw2 = {"n_op": 6, "n_resp": 4, "n_resn": 10}
    kw2.update(kw)
    kw2["n_boiler"] = total_pages - kw2["n_op"] - kw2["n_resp"] - kw2["n_resn"]
    entries = _room_entries(seed, **kw2)
    docs, truth = [], set()
    per = math.ceil(len(entries) / 3)
    for d in range(3):
        chunk = entries[d * per:(d + 1) * per]
        if not chunk:
            continue
        did = f"big{d}"
        docs.append((did, _pages([t for t, _o, _s in chunk]), "base"))
        truth |= {(did, i + 1) for i, (_t, op, _s) in enumerate(chunk) if op}
    return docs, truth


def _unit_doc_page(unit) -> tuple[str, int]:
    if isinstance(unit, dict):
        return str(unit.get("doc_id", "") or ""), int(unit.get("page_number", 0) or 0)
    inner = getattr(unit, "unit", unit)
    return (str(getattr(inner, "doc_id", "") or ""),
            int(getattr(inner, "page_number", 0) or 0))


def _unit_text(unit) -> str:
    if isinstance(unit, dict):
        return str(unit.get("text", "") or "")
    inner = getattr(unit, "unit", unit)
    return str(getattr(inner, "text", "") or "")


def _truth_oracle(truth: set):
    def adjudicate(unit) -> bool:
        return _unit_doc_page(unit) in truth
    return adjudicate


def _real_oracle(unit) -> bool:
    text = _unit_text(unit)
    return bool(_COC_RE.search(text) and _RESTRICT_RE.search(text))


def _unit_key(u) -> tuple:
    return (_unit_doc_page(u), u.unit.kind, u.unit.unit_id)


_PDF_CACHE: dict[str, Document] = {}


def _cached_pdf(rel: str) -> Document:
    if rel not in _PDF_CACHE:
        from qleric.ingest.api import parse
        _PDF_CACHE[rel] = parse((REPO / rel).read_bytes(), "pdf")
    return _PDF_CACHE[rel]


def _real_corpora() -> tuple[dict, str]:
    """In-repo amend/renew sample-PDF corpora (sandbox-safe)."""
    rows = (("samples/amend_corpus/amend_corpus.jsonl", ("amd_000", "amd_001", "amd_110")),
            ("samples/renew_corpus/renew_corpus.jsonl", ("rnw_000", "rnw_320")))
    factories: dict = {}
    try:
        for jsonl_rel, row_ids in rows:
            table = {}
            for line in (REPO / jsonl_rel).read_text(encoding="utf-8").splitlines():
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
        return {}, f"in-repo real SKIP ({e!r})"
    return factories, f"in-repo real={len(factories)} corpora (amend+renew PDFs)"


def _chunk_txt(full: str, target: int = 3000) -> Document:
    pages: list[Page] = []
    pos, pno = 0, 1
    while pos < len(full):
        end = min(len(full), pos + target)
        if end < len(full):
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(Page(number=pno, text=full[pos:end]))
        pos, pno = end, pno + 1
    return Document(format="TXT", pages=pages or [Page(number=1, text="")])


def _cuad_corpora() -> tuple[dict, str]:
    """Sha-verified CUAD_v1 SEC chains + long filing (OSError -> SKIP)."""
    man_p = REPO / "evals/real_filing_audit_manifest.json"
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    try:
        if not man_p.is_file() or not cuad.is_dir():
            return {}, f"CUAD SKIP ({cuad} not found)"
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except OSError:
        return {}, "CUAD SKIP (unreadable in sandbox)"

    def verified(rel: str, sha: str) -> bytes:
        raw = (cuad / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, f"CUAD sha mismatch {rel}"
        return raw

    out: dict = {}
    try:
        for ch in man.get("amendment_chains", []):
            docs = []
            for dm in ch["docs"]:
                raw = verified(dm["rel_path"], dm["sha256"])
                if dm.get("format") == "pdf":
                    from qleric.ingest.api import parse
                    doc = parse(raw, "pdf")
                else:
                    doc = _chunk_txt(raw.decode("utf-8", "replace"))
                docs.append((f"{ch['chain_id']}#{dm['doc_id']}", doc, dm.get("role") or "base"))
            out[f"cuad_{ch['chain_id'].lower()}"] = docs
        from qleric.ingest.api import parse
        rec = man["long_filings"][0]
        full = parse(verified(rec["rel_path"], rec["sha256"]), "pdf")
        head = Document(format=full.format, pages=list(full.pages[:20]), meta=dict(full.meta))
        out["cuad_long_azul_head20"] = [("azul", head, "base")]
    except OSError:
        return {}, f"CUAD SKIP (unreadable: {out and 'partial' or 'load'})"
    return out, f"CUAD present ({cuad}; {len(out)} corpora)"


def _run_query(records: list, label: str, docs, spec, oracle, *, audit_seed: int,
               big: bool = False, real: bool = False, res=None,
               n_truth_op: int | None = None) -> None:
    if res is None:
        res = partition_corpus(docs, spec)
    resid = res.residual_queue
    rt = len(resid)
    budget = rt if rt < 4 else max(2, min(48, rt // 2))
    rep = audit_residual_boundary(res, spec, oracle, budget=budget, seed=audit_seed,
                                  frontier_cost_per_unit=1.0, local_cost_per_unit=0.01)
    # Record the post-dedup count (audit drops overlapping sections / exact
    # dupes via _primary_units): rep.audit_reduction_x divides by
    # rep.residual_total, so agg total/residual must too or min > agg.
    rt = rep.residual_total
    sampled = {(_unit_doc_page(s), s["kind"], s["unit_id"]) for s in rep.sampled_units}
    unsampled = [u for u in resid if _unit_key(u) not in sampled]
    hits = sum(1 for u in unsampled if oracle(u))
    empirical = hits / len(unsampled) if unsampled else 0.0
    pages = sum(len(doc.pages or []) for _d, doc, _r in docs)
    finite = all(math.isfinite(x) for x in (
        rep.upper_bound_95, rep.upper_bound_95_raw, rep.audit_reduction_x,
        rep.cost_ratio, empirical))
    records.append({
        "label": label, "spec": spec["predicate_id"], "pages": pages, "big": big,
        "real": real, "residual": rt, "total_units": rep.total_units,
        "n0": (n_truth_op == 0), "empirical": empirical,
        "claimed": rep.upper_bound_95, "claimed_raw": rep.upper_bound_95_raw,
        "violation": bool(unsampled) and empirical > rep.upper_bound_95 + 1e-9,
        "violation_raw": bool(unsampled) and empirical > rep.upper_bound_95_raw + 1e-9,
        "census": not unsampled, "finite": finite,
        "reduction": rep.audit_reduction_x, "cost_ratio": rep.cost_ratio,
        "sampled_hits": rep.hits_total,
    })


def _guards() -> tuple[bool, str]:
    checks = []
    try:
        chao_lower_bound({"r1": {"a", "b", "c"}, "r2": {"b", "c", "d"}}, mode="absence")
        checks.append("absence-chao-not-raised")
    except CalibrationError:
        pass
    try:
        chao_lower_bound({"r1": {"a", "b"}, "r2": {"b", "c"}}, mode="enumeration")
        checks.append("smallN-chao-not-raised")
    except CalibrationError:
        pass
    if phi_correlation(set(), set(), set()) != 0.0:
        checks.append("empty-phi")
    if not math.isfinite(phi_correlation({"a"}, {"a"}, {"a", "b"})):
        checks.append("phi-nan")
    return (not checks), ("guards-ok" if not checks else ",".join(checks))


def main() -> int:
    t0 = time.perf_counter()
    fails: list[str] = []
    records: list[dict] = []

    # A. Synthetic small rooms: 48 queries (16 truth-N=0, 32 truth-N>0).
    for i in range(48):
        spec = SPEC_ABS if i % 2 == 0 else SPEC_ENUM
        if i < 16:
            kw = dict(n_boiler=6 + i % 5, n_op=0, n_resp=0, n_resn=3 + i % 3)
        elif i < 36:
            kw = dict(n_boiler=6 + i % 7, n_op=2, n_resp=1 + i % 3, n_resn=2 + i % 4)
        else:
            kw = dict(n_boiler=5 + i % 4, n_op=1, n_resp=2, n_resn=3)
        docs, truth, labeled = _make_room(i, **kw)
        _run_query(records, f"synth{i}/{spec['predicate_id']}", docs, spec,
                   _truth_oracle(truth), audit_seed=100 + i,
                   n_truth_op=len(truth))

    # B. >= 500pp synthetic deal rooms: 4 configs x 2 specs x 2 audit seeds
    #    (+ amount/AST variant on 2 configs) = 20 queries.
    for cfg, total_pages in enumerate((520, 560, 600, 640)):
        docs, truth = _make_big_room(200 + cfg, total_pages, amount=True)
        for spec in (SPEC_ABS, SPEC_ENUM):
            res = partition_corpus(docs, spec)
            for s in (0, 1):
                _run_query(records, f"big{cfg}/{spec['predicate_id']}/s{s}", docs, spec,
                           _truth_oracle(truth), audit_seed=300 + 10 * cfg + s,
                           big=True, res=res, n_truth_op=len(truth))
        if cfg < 2:
            _run_query(records, f"big{cfg}/p36_ast", docs, SPEC_AST, _truth_oracle(truth),
                       audit_seed=400 + cfg, big=True, n_truth_op=len(truth))

    # C. In-repo real PDFs: 5 corpora x 2 specs x 2 audit seeds = 20 queries.
    real_factories, real_note = _real_corpora()
    for name, factory in real_factories.items():
        docs = factory()
        for spec in (SPEC_ABS, SPEC_ENUM):
            res = partition_corpus(docs, spec)
            # Truth count for N=0/N>0 split: oracle-positive pages (proxy).
            n_op_pages = len({(d, p.number) for d, doc, _r in docs
                              for p in doc.pages or [] if _real_oracle(
                                  {"doc_id": d, "text": p.text or ""})})
            for s in (0, 1):
                _run_query(records, f"real:{name}/{spec['predicate_id']}/s{s}", docs, spec,
                           _real_oracle, audit_seed=500 + s, real=True, res=res,
                           n_truth_op=n_op_pages)

    # D. CUAD_v1 / SEC chains when present (SKIP-safe): corpora x 2 specs.
    cuad_corpora, cuad_note = _cuad_corpora()
    cuad_queries = 0
    for name, docs in cuad_corpora.items():
        n_op_pages = len({(d, p.number) for d, doc, _r in docs
                          for p in doc.pages or [] if _real_oracle(
                              {"doc_id": d, "text": p.text or ""})})
        for spec in (SPEC_ABS, SPEC_ENUM):
            n_before = len(records)
            _run_query(records, f"cuad:{name}/{spec['predicate_id']}", docs, spec,
                       _real_oracle, audit_seed=600, real=True, n_truth_op=n_op_pages)
            cuad_queries += len(records) - n_before

    n = len(records)
    n0_recs = [r for r in records if r["n0"]]
    pos_recs = [r for r in records if not r["n0"]]
    viol = [r for r in records if r["violation"]]
    viol_pos = [r for r in pos_recs if r["violation"]]
    viol_raw = [r for r in records if r["violation_raw"]]
    held = [r for r in records if not r["census"]]
    held_pos = [r for r in held if not r["n0"]]
    viol_rate = len(viol) / len(held) if held else 1.0
    viol_pos_rate = len(viol_pos) / len(held_pos) if held_pos else 1.0
    nan_count = sum(1 for r in records if not r["finite"])
    guards_ok, guard_detail = _guards()

    comp_recs = [r for r in records if r["residual"] > 0]
    agg_comp = (sum(r["total_units"] for r in comp_recs)
                / max(1, sum(r["residual"] for r in comp_recs)))
    big_recs = [r for r in records if r["big"]]
    agg_big = (sum(r["total_units"] for r in big_recs)
               / max(1, sum(r["residual"] for r in big_recs)))
    big_min_comp = min((r["reduction"] for r in big_recs), default=0.0)
    big_max_cost = max((r["cost_ratio"] for r in big_recs), default=1.0)
    census_n = sum(1 for r in records if r["census"])

    # Slice 36.1 telemetry: >= 3 configured readers, natural vs planted phi.
    # Readers are caller-configured per their mechanism contracts: extractor
    # field anchors, paraphrase synonym groups, alias-graph definitions.
    readers = (AliasGraphReader(),
               DeterministicExtractorReader(
                   fields=[{"name": "Change of Control",
                            "anchors": ["change of control"]}]),
               DeterministicParaphraseReader(synonym_groups=[
                   ["change of control", "ownership change", "merger"],
                   ["restrict", "assignment", "transfer", "consent"]]),
               StructuralTableVisualReader())
    natural: dict[str, set] = {r.reader_id: set() for r in readers}
    natural_universe: set[str] = set()

    def _absorb_natural(label, docs, spec, labeled):
        det = natural_detections(
            [{**it, "item_id": f"{label}#{it['item_id']}"} for it in labeled],
            docs, spec, readers)
        for rid, hits in det.items():
            natural[rid] |= hits
        natural_universe.update(f"{label}#{it['item_id']}" for it in labeled)

    for i in (17, 19, 21, 23):
        tdocs, _truth, labeled = _make_room(i, n_boiler=8, n_op=2, n_resp=2, n_resn=3)
        _absorb_natural(f"t{i}", tdocs, SPEC_ENUM, labeled)
    _terms = ["Alpha One", "Bravo Two", "Charlie Three", "Delta Four"]
    for hops in (1, 2, 3):
        defs = ("Section 1 Definitions.\n" + "".join(
            f'"{_terms[j]}" means a {_terms[j + 1]}.\n' for j in range(hops))
            + '"Delta Four" means a Change of Control.\n')
        cite_sent = (f"Upon a {_terms[hops]}, the Company shall not restrict "
                     "assignment of this instrument without consent.")
        adocs = [("defs", _pages([defs]), "base"),
                 ("cite", _pages([f"Section 7 Restriction.\n{cite_sent}\n"]), "base")]
        aspec = {"predicate_id": "p36_alias",
                 "statement": ("No operative clause restricts assignment upon a Trigger "
                               "Event above the threshold as of the cutoff date"),
                 "polarity_mode": "enumeration", "target_entities": ["Alpha One"],
                 "deontic_scope": ["restriction"], "as_of_date": "2026-06-30"}
        _absorb_natural(f"alias{hops}", adocs, aspec,
                        [{"item_id": "cite@1", "doc_id": "cite", "page_number": 1,
                          "span": cite_sent}])
    _para_sents = [
        "Upon an ownership change, the Company shall not transfer this instrument without consent.",
        "If ownership of the Company changes, assignment of this instrument requires prior consent.",
        "A merger or ownership change bars transfer of this instrument without written consent.",
    ]
    pdocs = [("d1", _pages([f"Section {i} Provision.\n{s}\n"
                            for i, s in enumerate(_para_sents, 1)]), "base")]
    _absorb_natural("para", pdocs, SPEC_ENUM,
                    [{"item_id": f"p@{i}", "doc_id": "d1", "page_number": i, "span": s}
                     for i, s in enumerate(_para_sents, 1)])
    from qleric.ingest.types import Table as _Table
    _row = ["Company restriction upon assignment", "Change of Control", "$50,000,000"]
    tdoc = Document(format="TXT", pages=[Page(number=1, text="Schedule of restrictions.\n")],
                    tables=[_Table(page_number=1, rows=[_row])])
    _absorb_natural("table", [("sched", tdoc, "base")], SPEC_ENUM,
                    [{"item_id": "row@1", "doc_id": "sched", "page_number": 1,
                      "span": " | ".join(_row)}])
    planted: dict[str, set] = {r.reader_id: set() for r in readers}
    planted_universe: set[str] = set()
    base_docs = _make_room(17, n_boiler=8, n_op=2, n_resp=3, n_resn=4)[0]
    for s in range(8):
        run = mutate_corpus(base_docs, SPEC_ENUM, seed=s)
        det = planted_detections(run, SPEC_ENUM, readers)
        for rid, hits in det.items():
            planted[rid] |= {f"s{s}#{h}" for h in hits}
        planted_universe |= {f"s{s}#{nd.needle_id}" for nd in run.needles}
    tele = analyze_miss_correlation(natural, planted,
                                    natural_universe=natural_universe,
                                    planted_universe=planted_universe,
                                    mode="enumeration")
    pairs = sorted(tele.blind_spot_gap)
    rho_nat_mean = (sum(tele.natural_rho[p] for p in pairs) / len(pairs)) if pairs else 0.0
    rho_plt_mean = (sum(tele.planted_rho[p] for p in pairs) / len(pairs)) if pairs else 0.0
    delta_mean = (sum(tele.blind_spot_gap[p] for p in pairs) / len(pairs)) if pairs else 0.0
    tele_finite = all(math.isfinite(v) for v in
                      (*tele.natural_rho.values(), *tele.planted_rho.values(),
                       *tele.blind_spot_gap.values()))
    tele_hits = sum(len(v) for v in natural.values()) + sum(len(v) for v in planted.values())
    tele_ok = (len(readers) >= 3 and len(pairs) >= 3 and tele_finite and tele_hits > 0
               and sum(1 for v in natural.values() if v) >= 2
               and sum(1 for v in planted.values() if v) >= 2
               and len(natural_universe) >= CHAO_MIN_UNIQUE
               and len(planted_universe) >= CHAO_MIN_UNIQUE)

    wall = time.perf_counter() - t0
    gates = [
        ("substrate n>=80", n >= 80 and len(n0_recs) >= 12 and len(pos_recs) >= 40
         and len(big_recs) >= 12 and len(real_factories) >= 5
         and (cuad_queries >= 8 or cuad_note.startswith("CUAD SKIP")),
         f"queries={n} N0={len(n0_recs)} N>0={len(pos_recs)} big={len(big_recs)} "
         f"({real_note}; {cuad_note})"),
        ("calibration viol<=5%", viol_rate <= 0.05 and viol_pos_rate <= 0.05
         and not any(r["violation"] for r in n0_recs),
         f"viol={len(viol)}/{len(held)}={viol_rate:.3f} pos={len(viol_pos)}/{len(held_pos)}"
         f"={viol_pos_rate:.3f} raw_viol={len(viol_raw)} census={census_n}"),
        ("compression>=10x", agg_comp >= 10.0, f"agg={agg_comp:.1f}x over {len(comp_recs)} queries"),
        ("big compression>=25x", agg_big >= 25.0 and big_min_comp >= 25.0,
         f"agg={agg_big:.1f}x min={big_min_comp:.1f}x over {len(big_recs)} big queries"),
        ("cost big<=0.25", big_max_cost <= 0.25, f"max_cost_ratio={big_max_cost:.3f}"),
        ("nan/guard=0", nan_count == 0 and guards_ok, f"nan={nan_count} {guard_detail}"),
        ("telemetry 36.1", tele_ok,
         f"readers={len(readers)} pairs={len(pairs)} rho_nat={rho_nat_mean:.3f} "
         f"rho_planted={rho_plt_mean:.3f} drho={delta_mean:.3f} hits={tele_hits}"),
    ]
    all_ok = all(ok for _n, ok, _d in gates)
    print(f"CALIBRATION_RELIABILITY_SUITE queries={n} wall={wall:.1f}s")
    for name, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {name:<22} {detail}")
    for p in pairs:
        print(f"    rho {p[0]}|{p[1]}: natural={tele.natural_rho[p]:.3f} "
              f"planted={tele.planted_rho[p]:.3f} delta={tele.blind_spot_gap[p]:.3f}")
    for r in viol[:10]:
        print(f"  VIOL {r['label']}: empirical={r['empirical']:.3f} "
              f"claimed={r['claimed']:.3f} residual={r['residual']}")
    for f in fails[:10]:
        print("  FAIL:", f)
    verdict = "PASS" if (all_ok and not fails) else "FAIL"
    print(f"EXIT-CRITERION {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
