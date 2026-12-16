"""Hermetic $0 unit tests for Phase 7 Leg 21: CorpusGraph & cross-doc closure."""
from __future__ import annotations

import json
from qleric import (
    build_corpus_graph,
    expand_corpus_closure,
    grounding,
)
from qleric.documents import Document as DocCls, Page as PageCls
from qleric.layout.graph import expand_dependency_closure


def _doc(pages_text: list[str], fmt: str = "PDF") -> DocCls:
    return DocCls(
        format=fmt,
        pages=[PageCls(number=i + 1, text=t) for i, t in enumerate(pages_text)],
    )


def _assert_all_grounded(corpus, closure_out=None):
    for g in corpus.resolved_gaps:
        src_pages = corpus.docs[g.citing_doc_id].doc.pages
        tgt_pages = corpus.docs[g.target_doc_id].doc.pages
        assert grounding.locate(g.citing_verbatim, src_pages, exact=True), g
        assert grounding.locate(g.target_verbatim, tgt_pages, exact=True), g
    for g in corpus.unresolved_gaps:
        src_pages = corpus.docs[g.citing_doc_id].doc.pages
        assert grounding.locate(g.citing_verbatim, src_pages, exact=True), g
    for ov in corpus.cross_doc_overrides:
        src_pages = corpus.docs[ov.source_doc_id].doc.pages
        assert grounding.locate(ov.source_verbatim, src_pages, exact=True), ov
    if closure_out is not None:
        for item in closure_out.get("cross_doc_entries", []):
            tgt_pages = corpus.docs[item["doc_id"]].doc.pages
            assert grounding.locate(item["verbatim"], tgt_pages, exact=True), item


class TestCorpusGraphResolution:
    def test_heading_filename_and_embedded_peer_resolution(self):
        base = _doc([
            "1. Scope\n"
            "Services shall be priced strictly per Schedule B (Fee Tiers) and delivered per Exhibit 10.2.\n"
            "Audit mechanics are described in Appendix C.\n"
            "Disaster recovery rules appear in Annex D (missing from room).",
        ])
        sched_b = _doc([
            "SCHEDULE B (Fee Tiers)\n"
            "Tier 1 Fee Rate: $2,500 per month.\nTier 2 Overage: $0.05 per call.",
        ])
        ex_no_head = _doc([
            "Monthly SLA Delivery Uptime Requirement: 99.95% across all regions.\n"
            "Credits apply within 15 days.",
        ])
        binder = _doc([
            "1. General Overview\nSummary sheet.",
            "APPENDIX C\nAnnual Third-Party Audit Protocol\nNotice window is 30 days.",
        ])

        cg = build_corpus_graph({
            "agreement.pdf": base,
            "Sched_Fee_File.pdf": sched_b,          # heading-matched ("SCHEDULE B")
            "Exhibit_10.2.pdf": ex_no_head,         # filename-matched ("Exhibit 10.2")
            "Master_Binder.pdf": binder,            # page-2 embedded attachment ("APPENDIX C")
        })

        resolved_refs = {g.ref_kind + ":" + g.ref_token: g for g in cg.resolved_by_doc["agreement.pdf"]}
        assert "schedule:b" in resolved_refs
        assert resolved_refs["schedule:b"].target_doc_id == "Sched_Fee_File.pdf"
        assert resolved_refs["schedule:b"].match_source == "heading"
        assert "exhibit:10.2" in resolved_refs
        assert resolved_refs["exhibit:10.2"].target_doc_id == "Exhibit_10.2.pdf"
        assert resolved_refs["exhibit:10.2"].match_source == "filename"
        assert "appendix:c" in resolved_refs
        assert resolved_refs["appendix:c"].target_doc_id == "Master_Binder.pdf"
        assert resolved_refs["appendix:c"].target_page == 2

        unresolved_refs = {g.ref_kind + ":" + g.ref_token for g in cg.unresolved_by_doc["agreement.pdf"]}
        assert "annex:d" in unresolved_refs
        _assert_all_grounded(cg)
        # JSON round-trip check
        serialized = json.dumps(cg.to_dict())
        assert "RESOLVED_IN_CORPUS" in serialized and "CORPUS_EXTERNAL_GAP" in serialized

    def test_adversarial_false_resolution_guards(self):
        base = _doc([
            "1. Terms\n"
            "Rules apply under Schedule B, Appendix M, Exhibit K, and Annex Q.",
        ])
        wrong_kind = _doc(["EXHIBIT B\nThis is Exhibit B, not Schedule B."])
        contradictory_fn = _doc(["APPENDIX N\nActual body belongs to Appendix N."])
        prose_only = _doc([
            "Table of Contents\nExhibit K ............. 14\n\n"
            "1. Background\nPursuant to Exhibit K, nothing is attached here.",
        ])
        dup_1 = _doc(["ANNEX Q\nOption 1 terms: $100."])
        dup_2 = _doc(["ANNEX Q\nOption 2 terms: $200."])

        cg = build_corpus_graph({
            "main.pdf": base,
            "Exhibit_B.pdf": wrong_kind,           # kind mismatch for Schedule B
            "Appendix_M.pdf": contradictory_fn,    # Page 1 says APPENDIX N -> refuse filename M
            "Notes_Exhibit_K.pdf": prose_only,     # TOC + prose ref -> not an attachment header
            "Annex_Q_1.pdf": dup_1,                # indistinguishable duplicate
            "Annex_Q_2.pdf": dup_2,
        })

        assert cg.resolved_by_doc["main.pdf"] == []
        unresolved = {(g.ref_kind, g.ref_token): g.reason for g in cg.unresolved_by_doc["main.pdf"]}
        assert ("schedule", "b") in unresolved
        assert ("appendix", "m") in unresolved
        assert ("exhibit", "k") in unresolved
        assert unresolved.get(("annex", "q")) == "ambiguous attachment match"
        _assert_all_grounded(cg)

    def test_subtitle_disambiguation(self):
        base = _doc([
            "1. Fees\nSee Schedule B (Pricing) for rate cards.",
        ])
        s_price = _doc(["SCHEDULE B\n(Pricing)\nAnnual fee is $12,000."])
        s_sec = _doc(["SCHEDULE B\n(Security)\nAES-256 encryption at rest required."])
        cg = build_corpus_graph({
            "base.pdf": base,
            "sb1.pdf": s_sec,
            "sb2.pdf": s_price,
        })
        assert len(cg.resolved_by_doc["base.pdf"]) == 1
        assert cg.resolved_by_doc["base.pdf"][0].target_doc_id == "sb2.pdf"
        _assert_all_grounded(cg)

    def test_role_ordering_supersession_and_section_patch(self):
        base = _doc([
            "Master Service Terms\nDated January 10, 2024\n"
            "1. Introduction\nBaseline terms apply.\n"
            "2. Cross Reference Clause\nFee obligations are detailed in Section 8.\n"
            "3. Payment Terms\nPayment due Net 30.\n"
            "8. Detailed Schedule Reference\nPricing tiers are attached in Schedule B.\n",
        ])
        amd1 = _doc([
            "FIRST AMENDMENT\nDated June 1, 2024\n"
            "Section 3 is deleted in its entirety and replaced to read: Payment due Net 45 days from receipt.",
        ])
        amd2 = _doc([
            "SECOND AMENDMENT\nDated November 5, 2024\n"
            "Section 3 is revised to read: Payment due Net 60 days from receipt.",
        ])
        sched_old = _doc([
            "SCHEDULE B\nDated January 10, 2024\nOld Fee: $1,000/month.",
        ])
        sched_new = _doc([
            "AMENDED AND RESTATED SCHEDULE B\nDated July 1, 2024\nNew Tier 1 Fee: $1,450/month.",
        ])

        # Supply in shuffled order!
        cg = build_corpus_graph([
            ("amd2.pdf", amd2),
            ("sched_old.pdf", sched_old),
            ("base.pdf", base),
            ("sched_new.pdf", sched_new),
            ("amd1.pdf", amd1),
        ])

        # Base first, then amendments 1 & 2 ordered chronologically, then attachments (old before amended)
        assert cg.ordered_doc_ids[0] == "base.pdf"
        assert cg.ordered_doc_ids[1:3] == ("amd1.pdf", "amd2.pdf")
        assert cg.ordered_doc_ids.index("sched_old.pdf") < cg.ordered_doc_ids.index("sched_new.pdf")

        # Schedule B resolution skips superseded sched_old and selects sched_new
        resolved = cg.resolved_by_doc["base.pdf"]
        assert len(resolved) == 1
        assert resolved[0].target_doc_id == "sched_new.pdf"

        # Section patches recorded targeting base.pdf Section 3
        patch_srcs = {
            ov.source_doc_id
            for ov in cg.overrides_targeting_doc["base.pdf"]
            if ov.kind == "section_patch" and "3" in ov.target_section_id
        }
        assert patch_srcs == {"amd1.pdf", "amd2.pdf"}

        # Closure from Section 3 pulls BOTH cross-doc section patches
        out_s3 = expand_dependency_closure(
            cg.docs["base.pdf"].graph,
            ["Section 3"],
            corpus_graph=cg,
            doc_id="base.pdf",
        )
        blobs_s3 = "\n".join(item["text"] for item in out_s3["cross_doc_entries"])
        assert "Net 45 days" in blobs_s3
        assert "Net 60 days" in blobs_s3

        # 2-hop closure from Section 2 -> intra-doc Section 8 -> Amended Schedule B ($1,450/month)
        out_2hop = expand_corpus_closure(
            cg,
            "base.pdf",
            ["Section 2"],
            query_terms=["fee", "tier", "pricing"],
        )
        blobs_2hop = "\n".join(item["text"] for item in out_2hop["cross_doc_entries"])
        assert "New Tier 1 Fee: $1,450/month" in blobs_2hop
        assert out_2hop["resolved_gaps"][0].target_doc_id == "sched_new.pdf"
        _assert_all_grounded(cg, out_s3)
        _assert_all_grounded(cg, out_2hop)
