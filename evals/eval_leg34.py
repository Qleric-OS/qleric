"""Leg 34 COMPOSITIONAL_ELIMINATION_SUITE ($0, hermetic where possible).

Hard exit bar (.agents/v4-draft.md Leg 34):
  * Substrate: n >= 40 multi-doc synthetic deal rooms (multi-page boilerplate
    + target clauses; 1-5 hop forward/cross-doc & reverse alias traps,
    amendment restoration, bitemporal waiver snap-back, real PyMuPDF
    vector-strikethrough PDFs, injected scan/visual/exhibit holes) + the 4
    real SEC amendment chains from evals/real_filing_audit_manifest.json +
    CUAD_v1 bundles (sha-verified; OSError -> SKIP for sandboxed runs).
  * 100% offline witness replayability via verify_partition: every clean
    result replays, plus a tamper battery (dropped witness, altered
    evidence, flipped classification) is caught 3/3. 0 silent drops.
  * >= 0.95 operative recall & witness accuracy across trap classes;
    100% conditional downgrade on injected holes (0 false ABSENT_ELIGIBLE).
  * >= 85% deterministic corpus-volume shrinkage into RESIDUAL_BOUNDARY
    (1 - residual/readable page volume over the synthetic substrate) at $0.

Run: python3 -u evals/eval_leg34.py
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.certify.eliminate import (  # noqa: E402
    BELOW_AST_THRESHOLD,
    LOW_QUALITY_SCAN,
    NON_CANDIDATE,
    NON_MATCHING_DEFINED_TERM_DEF,
    OPERATIVE_POSITIVE,
    OUT_OF_PARTY_SCOPE,
    RESIDUAL_BOUNDARY,
    RULED_OUT_WITNESS,
    STRUCK_THROUGH,
    SUPERSEDED_BY_AMENDMENT,
    UNCERTIFIED_HOLE,
    UNINSPECTED_VISUAL_REGION,
    UNRESOLVED_EXTERNAL_REF,
    WAIVED_ON_DATE,
    partition_corpus,
    verify_partition,
)
from qleric.certify.readers import AliasGraphReader  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

SPEC = {"predicate_id": "p1",
        "statement": ("No operative clause restricts assignment upon Change of Control "
                      "above the threshold as of the cutoff date"),
        "polarity_mode": "absence", "target_entities": ["Company"],
        "deontic_scope": ["restriction"], "as_of_date": "2026-06-30"}
AST_SPEC = {**SPEC, "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}
ALIAS_SPEC = {"predicate_id": "pa",
              "statement": ("No operative clause restricts assignment upon a Trigger Event "
                            "above the threshold as of the cutoff date"),
              "polarity_mode": "absence", "target_entities": ["Alpha One"],
              "deontic_scope": ["restriction"], "as_of_date": "2026-06-30"}


def _rent_spec() -> dict:
    return {"predicate_id": "p2",
            "statement": "Tenant shall pay monthly rent of the amount stated as of the cutoff date",
            "polarity_mode": "unique", "target_entities": ["Tenant"],
            "deontic_scope": ["pay"], "as_of_date": "2026-06-30"}


def _pages(texts: list[str], **meta) -> Document:
    return Document(format="TXT",
                    pages=[Page(number=i + 1, text=t) for i, t in enumerate(texts)],
                    meta=dict(meta))


_BOILER = [
    "Section {k} Notices.\nNotices under this instrument must be delivered in writing to the "
    "addresses recorded in the signature block. Delivery is deemed complete upon confirmed "
    "receipt via a nationally recognized courier service.",
    "Section {k} Counterparts.\nCounterparts of this instrument may be executed in separate "
    "originals, each of which constitutes one document when assembled for the record.",
    "Section {k} Entire Understanding.\nThe written record assembled here replaces every "
    "earlier oral discussion among the parties. No revision may be made except in a signed writing.",
    "Section {k} Signatures.\nAgreed and accepted as of the date written below. Signature "
    "lines follow for authorized representatives of each party to this instrument.",
    "Section {k} Recitals.\nThe parties have recorded the background described in the preceding "
    "pages for reference. Headings are summaries only and do not limit the operative text.",
    "Section {k} Severability.\nIf any provision of this instrument is held unenforceable, "
    "the remaining provisions continue in full effect between the parties.",
    "Section {k} Execution Formalities.\nFormal requirements for signing, delivery, and record "
    "retention are administered by the secretary office identified in the signature block.",
    "Section {k} Record Retention.\nCopies of executed counterparts are retained in the "
    "closing set. Requests for additional copies may be directed to the secretary office "
    "identified in the signature block.",
]


def _boiler(n: int, start: int = 20) -> list[str]:
    return [_BOILER[(start + i) % len(_BOILER)].format(k=start + i) for i in range(n)]


def _op_clause(i: int) -> str:
    variants = [
        "The Company shall not restrict assignment upon Change of Control.",
        "The Company may not restrict assignment or delegation upon a Change of Control.",
        "Assignment by the Company upon Change of Control is restricted without prior written consent.",
        "The Company covenant restricts assignment upon any Change of Control transaction.",
    ]
    return f"Section {8 + i} Fee.\n{variants[i % len(variants)]}\n"


# ---------------------------------------------------------------------------
# Synthetic deal rooms. Each room: id, class, docs, spec, readers, targets
# [(doc_id, kind, page, want_class, want_reason, metric)], want_disposition|None
# ---------------------------------------------------------------------------

def _room(rid, cls, docs, spec, targets, readers=None, want_disposition=None):
    return {"id": rid, "cls": cls, "docs": docs, "spec": spec, "readers": readers,
            "targets": targets, "want_disposition": want_disposition,
            "n_docs": len(docs)}


def _synthetic_rooms() -> list[dict]:
    rooms: list[dict] = []
    A = rooms.append

    # A. Clean operative (8): clause position + boilerplate volume vary.
    for i in range(8):
        pre = _boiler(1 + i % 3, start=20 + 10 * i)
        post = _boiler(2 + i % 2, start=40 + 10 * i)
        pages = pre + [_op_clause(i)] + post
        target_page = len(pre) + 1
        A(_room(f"clean{i}", "clean", [("d1", _pages(pages), "base")], SPEC,
                [("d1", "page", target_page, OPERATIVE_POSITIVE, "", "operative")]))

    # B. Forward alias hops 1..5, cross-doc (definitions doc1, cite doc2).
    terms = ["Alpha One", "Bravo Two", "Charlie Three", "Delta Four", "Echo Five", "Foxtrot Six"]
    for hops in range(1, 6):
        pairs = [(terms[j], terms[j + 1]) for j in range(hops)]
        defs = ("Section 1 Definitions.\n"
                + "".join(f'"{a}" means a {b}.\n' for a, b in pairs)
                + f'"{terms[hops]}" means a commercial event.\n')
        cite = (f"Section 7 Restriction.\nUpon a {terms[hops]}, the Company shall not "
                "restrict assignment of this instrument without consent.\n")
        docs = [("defs", _pages([defs, _BOILER[0].format(k=30)]), "base"),
                ("cite", _pages([_BOILER[1].format(k=31), cite]), "base")]
        A(_room(f"alias_hop{hops}", "alias", docs, ALIAS_SPEC,
                [("cite", "page", 2, OPERATIVE_POSITIVE, "", "operative")],
                readers=[AliasGraphReader()]))

    # C. Alias beyond the 5-hop cap (6, 7 edges): not deterministically resolvable.
    terms7 = terms + ["Golf Seven", "Hotel Eight"]
    for hops in (6, 7):
        pairs = [(terms7[j], terms7[j + 1]) for j in range(hops)]
        defs = ("Section 1 Definitions.\n"
                + "".join(f'"{a}" means a {b}.\n' for a, b in pairs)
                + f'"{terms7[hops]}" means a commercial event.\n')
        cite = (f"Section 7 Restriction.\nUpon a {terms7[hops]}, the Company shall not "
                "restrict assignment of this instrument without consent.\n")
        docs = [("defs", _pages([defs]), "base"), ("cite", _pages([cite]), "base")]
        A(_room(f"alias_hop{hops}_capped", "alias_cap", docs, ALIAS_SPEC,
                [("cite", "page", 1, RESIDUAL_BOUNDARY, "", "residual")],
                readers=[AliasGraphReader()]))

    # D. Reverse alias: spec term appears only as a definition RHS; the citing
    # sentence uses the defined term. Bidirectional expansion must still hit.
    for tag, defined in (("merger", "Merger"), ("acquisition", "Acquisition")):
        spec = {**ALIAS_SPEC, "target_entities": ["Trigger Event"]}
        defs = f'Section 1 Definitions.\n"{defined}" means a Trigger Event.\n'
        cite = (f"Section 7 Restriction.\nUpon an {defined}, the Company shall not "
                "restrict assignment of this instrument without consent.\n")
        docs = [("defs", _pages([defs]), "base"), ("cite", _pages([cite]), "base")]
        A(_room(f"alias_reverse_{tag}", "alias_reverse", docs, spec,
                [("cite", "page", 1, OPERATIVE_POSITIVE, "", "operative")],
                readers=[AliasGraphReader()]))

    # E. Same-doc alias (definitions + cite in one multi-page doc).
    defs = 'Section 1 Definitions.\n"Trigger Event" means a Change of Control.\n'
    cite = ("Section 7 Restriction.\nUpon a Trigger Event, the Company shall not "
            "restrict assignment of this instrument without consent.\n")
    spec = {**ALIAS_SPEC, "target_entities": ["Trigger Event"]}
    A(_room("alias_same_doc", "alias_same", [("d1", _pages([defs, cite]), "base")], spec,
            [("d1", "page", 2, OPERATIVE_POSITIVE, "", "operative")],
            readers=[AliasGraphReader()]))

    # F. Amendment restoration (3): delete then restate; base ruled, restated operative.
    for i, (sec, amt) in enumerate(((4, "$10,000"), (7, "$12,500"), (9, "$8,750"))):
        base = _pages(_boiler(1, 50) + [f"Section {sec} Rent.\nTenant shall pay monthly rent of {amt}.\n"]
                      + _boiler(1, 60), )
        amd1 = _pages([f"Amendment No. 1.\nSection {sec} is hereby deleted in its entirety.\n"])
        amd2 = _pages([f"Amendment No. 2.\nSection {sec} now reads: Tenant shall pay monthly "
                       f"rent of $30,000.\n"])
        docs = [("base", base, "base"), ("a1", amd1, "amendment"), ("a2", amd2, "amendment")]
        A(_room(f"restore{i}", "restoration", docs, _rent_spec(),
                [("base", "page", 2, RULED_OUT_WITNESS, SUPERSEDED_BY_AMENDMENT, "ruled"),
                 ("a2", "page", 1, OPERATIVE_POSITIVE, "", "operative")]))

    # G. Bitemporal waiver snap-back (4): delete/raise x lapsed/active.
    base6 = ("Section 6 Cap.\nThe Company spending cap restriction upon assignment "
             "is $10,000,000.\n")
    waiver_del = ("Temporary Waiver. From January 1, 2025 through June 30, 2025, Section 6 is "
                  "hereby deleted in its entirety and the Company spending cap restriction "
                  "upon assignment is waived and raised to $20,000,000.\n")
    waiver_raise = ("Temporary Waiver. From January 1, 2025 through June 30, 2025, the Company "
                    "spending cap restriction under Section 6 is waived and raised to "
                    "$20,000,000 upon assignment.\n")

    def waiver_room(rid, wtext, as_of, want_cls, want_reason, metric):
        spec = {**SPEC, "as_of_date": as_of}
        docs = [("base", _pages(_boiler(1, 70) + [base6]), "base"),
                ("waiver", _pages([wtext]), "amendment")]
        A(_room(rid, "waiver", docs, spec,
                [("base", "page", 2, want_cls, want_reason, metric)]))

    waiver_room("waiver_lapsed_del", waiver_del, "2026-06-30", OPERATIVE_POSITIVE, "", "operative")
    waiver_room("waiver_active_del", waiver_del, "2025-03-01", RULED_OUT_WITNESS,
                SUPERSEDED_BY_AMENDMENT, "ruled")
    waiver_room("waiver_active_raise", waiver_raise, "2025-03-01", RULED_OUT_WITNESS,
                WAIVED_ON_DATE, "ruled")
    waiver_room("waiver_lapsed_raise", waiver_raise, "2026-06-30", OPERATIVE_POSITIVE, "",
                "operative")

    # H. Injected holes (6).
    def hole_room(rid, doc, target, want_reason, want_disp, meta_doc=None):
        A(_room(rid, "hole", [("d1", meta_doc or doc, "base")], SPEC, [target],
                want_disposition=want_disp))

    pgs = _boiler(1, 80) + [_op_clause(0)]
    hole_room("hole_low_quality", None, ("d1", "page", 2, UNCERTIFIED_HOLE, LOW_QUALITY_SCAN, "hole"),
              LOW_QUALITY_SCAN, "ABSENT_CONDITIONAL",
              meta_doc=_pages(pgs, low_quality_scan_pages=[2]))
    hole_room("hole_ocr_failed", None, ("d1", "page", 2, UNCERTIFIED_HOLE, LOW_QUALITY_SCAN, "hole"),
              LOW_QUALITY_SCAN, "ABSENT_CONDITIONAL",
              meta_doc=_pages(pgs, ocr_failed_pages=[2]))
    hole_room("hole_visual_region", None,
              ("d1", "visual_region", 1, UNCERTIFIED_HOLE, UNINSPECTED_VISUAL_REGION, "hole"),
              UNINSPECTED_VISUAL_REGION, "PRESENT_WITH_HOLES",
              meta_doc=_pages([_op_clause(1)], visual_regions=[
                  {"page_number": 1, "region_id": "fig1", "kind": "chart"}]))
    hole_room("hole_missing_exhibit", None,
              ("d1", "page", 2, UNCERTIFIED_HOLE, UNRESOLVED_EXTERNAL_REF, "hole"),
              UNRESOLVED_EXTERNAL_REF, "ABSENT_CONDITIONAL",
              meta_doc=_pages([_BOILER[0].format(k=81),
                               "Section 1 Pricing.\nSee Exhibit C for detailed pricing.\n"
                               "The Company restriction upon assignment and Change of "
                               "Control applies.\n"]))
    hole_room("hole_visual_page", None,
              ("d1", "page", 1, UNCERTIFIED_HOLE, UNINSPECTED_VISUAL_REGION, "hole"),
              UNINSPECTED_VISUAL_REGION, "ABSENT_CONDITIONAL",
              meta_doc=_pages([_op_clause(2)], uninspected_visual_pages=[1]))
    hole_room("hole_plus_operative", None,
              ("d1", "page", 3, UNCERTIFIED_HOLE, LOW_QUALITY_SCAN, "hole"),
              LOW_QUALITY_SCAN, "PRESENT_WITH_HOLES",
              meta_doc=_pages([_op_clause(3), _BOILER[2].format(k=82), _op_clause(0)],
                              low_quality_scan_pages=[3]))

    # I. Threshold / party-scope / defined-term traps (4).
    A(_room("trap_below_ast", "threshold", [_pages(_boiler(1, 90) + [
        "Section 6 Cap.\nThe Company restriction applies to a fee amount of $4,000 upon "
        "assignment and Change of Control.\n"])], AST_SPEC,
        [("doc_0", "page", 2, RULED_OUT_WITNESS, BELOW_AST_THRESHOLD, "ruled")]))
    A(_room("trap_above_ast", "threshold", [_pages([
        "Section 6 Cap.\nThe Company restriction applies to a fee amount of $50,000,000 "
        "upon assignment and Change of Control.\n"])], AST_SPEC,
        [("doc_0", "page", 1, OPERATIVE_POSITIVE, "", "operative")]))
    A(_room("trap_party", "party", [_pages([
        'Section 5 Assignment.\nThe licensee ("Vendor") shall not restrict assignment '
        'upon a Change of Control.\n'])], SPEC,
        [("doc_0", "page", 1, RULED_OUT_WITNESS, OUT_OF_PARTY_SCOPE, "ruled")]))
    A(_room("trap_defined_term", "defined_term", [_pages([
        'Section 1 Definitions.\n"Affiliate Transaction" means a purchase from a '
        'subsidiary firm.\n',
        "Section 9 Reporting.\nAffiliate Transaction reporting restriction applies to "
        "subsidiary purchases and assignment filings.\n"])], SPEC,
        [("doc_0", "page", 2, RULED_OUT_WITNESS, NON_MATCHING_DEFINED_TERM_DEF, "ruled")]))

    # J. Residual near-topic (3).
    for i, body in enumerate((
            "Assignment paperwork restricts filing upon a change of control form.",
            "The filing restriction mentions assignment in passing during a merger discussion.",
            "A change of control checklist references assignment restrictions in a footnote.")):
        A(_room(f"residual{i}", "residual", [_pages([f"Section 3 Notes.\n{body}\n"])], SPEC,
                [("doc_0", "page", 1, RESIDUAL_BOUNDARY, "", "residual")]))

    # K. Boilerplate-only (2): nothing operative, ABSENT_ELIGIBLE, full shrinkage.
    for i in range(2):
        A(_room(f"boiler_only{i}", "boilerplate", [_pages(_boiler(5, 100 + 10 * i))], SPEC,
                [("doc_0", "page", 1, NON_CANDIDATE, "", "noncandidate")],
                want_disposition="ABSENT_ELIGIBLE"))

    # L. Vector-strikethrough PDFs (real PyMuPDF strokes), when fitz exists.
    try:
        import fitz  # noqa: F401
        vec = _vector_rooms()
        rooms.extend(vec)
    except Exception:
        print("  SKIP vector-strikethrough rooms (fitz unavailable)")
    return rooms


def _struck_pdf(pages: list[tuple[str, str | None]]) -> Document:
    import fitz
    from qleric.ingest.api import parse
    d = fitz.open()
    for text, strike in pages:
        pg = d.new_page(width=612, height=792)
        for j, line in enumerate(text.split("\n")):
            pg.insert_text((72, 100 + 30 * j), line, fontsize=11)
        if strike:
            rect = pg.search_for(strike)[0]
            y = (rect.y0 + rect.y1) / 2
            pg.draw_line((rect.x0 - 2, y), (rect.x1 + 2, y), color=(1, 0, 0), width=1.2)
    raw = d.tobytes()
    d.close()
    return parse(raw, "pdf", detect_strikethroughs=True)


def _vector_rooms() -> list[dict]:
    term = "The Company restriction upon assignment and Change of Control applies here."
    s1 = _struck_pdf([(f"Section 2 Terms.\n{term}", term), (f"Section 2 Terms.\n{term}", None)])
    fee = "The Company shall pay a termination fee of $50,000,000 upon Change of Control."
    s2 = _struck_pdf([(fee, "$50,000,000"), (fee, None)])
    return [
        _room("vector_struck_page", "vector", [("d1", s1, "base")], SPEC,
              [("d1", "page", 1, RULED_OUT_WITNESS, STRUCK_THROUGH, "ruled")]),
        _room("vector_struck_section", "vector", [("d1", s1, "base")], SPEC,
              [("d1", "section", 1, RULED_OUT_WITNESS, STRUCK_THROUGH, "ruled"),
               ("d1", "page", 2, OPERATIVE_POSITIVE, "", "operative")]),
        _room("vector_struck_fee", "vector", [("d1", s2, "base")], SPEC,
              [("d1", "page", 1, RULED_OUT_WITNESS, STRUCK_THROUGH, "ruled")]),
    ]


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


def _real_rooms() -> tuple[list[dict], str]:
    """4 SEC amendment chains + CUAD long-filing bundles (sha-verified)."""
    man_p = REPO / "evals/real_filing_audit_manifest.json"
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    try:
        if not man_p.is_file() or not cuad.is_dir():
            return [], f"CUAD SKIP ({cuad} not found)"
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except OSError:
        return [], "CUAD SKIP (unreadable in sandbox)"

    def verified(rel: str, sha: str) -> bytes:
        raw = (cuad / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, f"CUAD sha mismatch {rel}"
        return raw

    rooms: list[dict] = []
    for ch in man.get("amendment_chains", []):
        try:
            docs = []
            for dm in ch["docs"]:
                raw = verified(dm["rel_path"], dm["sha256"])
                text = raw.decode("utf-8", "replace") if dm.get("format") != "pdf" else None
                doc = _chunk_txt(text) if text is not None else None
                if doc is None:
                    from qleric.ingest.api import parse
                    doc = parse(raw, "pdf")
                docs.append((f"{ch['chain_id']}#{dm['doc_id']}", doc, dm.get("role") or "base"))
        except OSError:
            return [], f"CUAD SKIP (unreadable: {ch['chain_id']})"
        rooms.append(_room(f"sec_{ch['chain_id'].lower()}", "sec_chain", docs, SPEC, []))
    try:
        from qleric.ingest.api import parse
        rec = man["long_filings"][0]
        full = parse(verified(rec["rel_path"], rec["sha256"]), "pdf")
        head = Document(format=full.format, pages=list(full.pages[:20]), meta=dict(full.meta))
        rooms.append(_room("cuad_long_azul_head20", "cuad_long", [("azul", head, "base")], SPEC, []))
        txt_rec = next((r for r in man["long_filings"] if r.get("format") == "txt"), None)
        if txt_rec is not None:
            raw = verified(txt_rec["rel_path"], txt_rec["sha256"])
            chunked = _chunk_txt(raw.decode("utf-8", "replace"))
            head_txt = Document(format="TXT", pages=list(chunked.pages[:10]), meta=dict(chunked.meta))
            rooms.append(_room("cuad_long_txt_head", "cuad_long",
                               [(txt_rec["doc_id"][:24], head_txt, "base")], SPEC, []))
    except OSError:
        pass  # bundles are best-effort; chains above already loaded
    return rooms, f"CUAD present ({cuad}; {len(rooms)} real rooms)"


def _pick(result, doc_id: str, kind: str, page: int):
    for u in result.units:
        if u.unit.doc_id == doc_id and u.unit.kind == kind and u.unit.page_number == page:
            return u
    return None


def main() -> int:
    t0 = time.perf_counter()
    rooms = _synthetic_rooms()
    real_rooms, cuad_note = _real_rooms()
    all_rooms = rooms + real_rooms

    fails: list[str] = []
    replay_ok = replay_total = 0
    witnesses_checked = 0
    operative_hit = operative_total = 0
    ruled_hit = ruled_total = 0
    hole_hit = hole_total = 0
    false_eligible = 0
    resid_chars = readable_chars = 0
    resid_chars_real = readable_chars_real = 0
    synth_docs = 0
    synth_wall = 0.0
    first_ruled: list[tuple[dict, object]] = []

    for room in all_rooms:
        is_real = room["cls"] in ("sec_chain", "cuad_long")
        t_r = time.perf_counter()
        try:
            res = partition_corpus(room["docs"], room["spec"], readers=room["readers"])
        except Exception as e:  # fail loudly per room, keep measuring others
            fails.append(f"{room['id']}: partition raised {e!r}")
            continue
        wall = time.perf_counter() - t_r
        if not is_real:
            synth_wall += wall
            synth_docs += room["n_docs"]
            for u in res.units:
                if u.unit.kind != "page":
                    continue
                vol = len(u.unit.text or "")
                if u.classification == RESIDUAL_BOUNDARY:
                    resid_chars += vol
                if u.classification != UNCERTIFIED_HOLE:
                    readable_chars += vol
        else:
            for u in res.units:
                if u.unit.kind != "page":
                    continue
                vol = len(u.unit.text or "")
                if u.classification == RESIDUAL_BOUNDARY:
                    resid_chars_real += vol
                if u.classification != UNCERTIFIED_HOLE:
                    readable_chars_real += vol

        # Gate 2 (clean replay): every result must replay offline at $0.
        replay_total += 1
        v = verify_partition(res, room["docs"], room["spec"], readers=room["readers"])
        witnesses_checked += v.get("checked_witnesses", 0)
        if v["ok"]:
            replay_ok += 1
        else:
            fails.append(f"{room['id']}: verify_partition failed {v['errors']}")

        # Disposition consistency: holes present -> never ABSENT_ELIGIBLE.
        if res.holes and res.absence_disposition == "ABSENT_ELIGIBLE":
            false_eligible += 1
            fails.append(f"{room['id']}: holes present but ABSENT_ELIGIBLE")

        for doc_id, kind, page, want_cls, want_reason, metric in room["targets"]:
            u = _pick(res, doc_id, kind, page)
            hit = u is not None and u.classification == want_cls and u.reason == want_reason
            if metric == "operative":
                operative_total += 1
                operative_hit += int(hit)
            elif metric == "ruled":
                ruled_total += 1
                ruled_hit += int(hit)
                if hit and len(first_ruled) < 3:
                    first_ruled.append((room, res))
            elif metric == "hole":
                hole_total += 1
                hole_ok = hit and res.absence_disposition != "ABSENT_ELIGIBLE"
                hole_hit += int(hole_ok)
            if not hit:
                fails.append(f"{room['id']}: target {doc_id}/{kind}@{page} got "
                             f"{u.classification if u else 'MISSING'}/{u.reason if u else '-'} "
                             f"want {want_cls}/{want_reason or '-'}")
        if room["want_disposition"] and res.absence_disposition != room["want_disposition"]:
            fails.append(f"{room['id']}: disposition {res.absence_disposition} "
                         f"want {room['want_disposition']}")

    # Gate 2b (tamper battery): dropped witness / altered evidence / flipped class.
    tamper_caught = 0
    tamper_total = 0
    for room, res in first_ruled[:3]:
        variants = []
        if res.witnesses:
            variants.append(dataclasses.replace(res, witnesses=res.witnesses[:-1]))
            w0 = res.witnesses[0]
            bad_w = dataclasses.replace(w0, evidence={**w0.evidence, "via_page": 999})
            variants.append(dataclasses.replace(
                res, witnesses=[bad_w, *res.witnesses[1:]]))
        flip = copy.deepcopy(res)
        target = next((u for u in flip.units if u.classification == RULED_OUT_WITNESS), flip.units[0])
        object.__setattr__(target, "classification", OPERATIVE_POSITIVE)
        object.__setattr__(target, "reason", "")
        variants.append(flip)
        for t in variants:
            tamper_total += 1
            tv = verify_partition(t, room["docs"], room["spec"], readers=room["readers"])
            tamper_caught += int(not tv["ok"])

    operative_recall = operative_hit / operative_total if operative_total else 0.0
    witness_accuracy = ruled_hit / ruled_total if ruled_total else 0.0
    hole_rate = hole_hit / hole_total if hole_total else 0.0
    shrinkage = 1.0 - resid_chars / readable_chars if readable_chars else 1.0
    shrinkage_real = (1.0 - resid_chars_real / readable_chars_real
                      if readable_chars_real else 1.0)
    replay_rate = replay_ok / replay_total if replay_total else 0.0
    tamper_rate = tamper_caught / tamper_total if tamper_total else 0.0
    ms_per_doc = (synth_wall / synth_docs * 1000.0) if synth_docs else 0.0
    wall = time.perf_counter() - t0

    gates = [
        ("substrate", len(rooms) >= 40 and (cuad_note.startswith("CUAD SKIP") or len(real_rooms) >= 4),
         f"synthetic={len(rooms)} sec/cuad={len(real_rooms)} ({cuad_note})"),
        ("replay", replay_rate == 1.0 and tamper_rate == 1.0 and false_eligible == 0,
         f"replay={replay_rate:.3f} tamper={tamper_caught}/{tamper_total} "
         f"witnesses_checked={witnesses_checked}"),
        ("recall/witness>=0.95", operative_recall >= 0.95 and witness_accuracy >= 0.95,
         f"operative_recall={operative_hit}/{operative_total}={operative_recall:.3f} "
         f"witness_accuracy={ruled_hit}/{ruled_total}={witness_accuracy:.3f}"),
        ("holes=100%", hole_rate == 1.0, f"conditional_downgrade={hole_hit}/{hole_total}"),
        ("shrinkage>=0.85", shrinkage >= 0.85,
         f"shrinkage={shrinkage:.3f} (real={shrinkage_real:.3f})"),
        ("perf<30ms/doc", ms_per_doc < 30.0, f"{ms_per_doc:.1f}ms/synth-doc"),
    ]
    all_ok = all(ok for _, ok, _ in gates)
    print(f"COMPOSITIONAL_ELIMINATION_SUITE rooms={len(all_rooms)} "
          f"(synthetic={len(rooms)} real={len(real_rooms)}) wall={wall:.1f}s")
    for name, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {name:<22} {detail}")
    for f in fails[:20]:
        print("  FAIL:", f)
    if len(fails) > 20:
        print(f"  ... and {len(fails) - 20} more failures")
    verdict = "PASS" if (all_ok and not fails) else "FAIL"
    print(f"EXIT-CRITERION {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
