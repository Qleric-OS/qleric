"""Hermetic $0 tests for Leg 41.2: compiler-guided synthesis & repair loop.

Scripted mock proposers only (no network, no key). Covers every step of
the $0 compiler pass (schema/cycle, grounding+redline, table binding,
composition/anti-cheat) plus the loop guards: fingerprint_repeat abort,
plateau abort, cost-cap abort before an extra call, <=1500-char repair
diagnostics, and prose-sentinel hygiene.
"""
from __future__ import annotations

import copy
import os
import unittest
from unittest.mock import patch

from qleric import compile_from_docs, parse
from qleric.synth import SynthesizedProgram
from qleric.documents import Document, Page

METRIC_SENT = "The Consolidated EBITDA is $100,000,000 for the test period."
CAP_SENT = ("The Company may incur Indebtedness under the general basket "
            "in an aggregate principal amount not to exceed $25,000,000.")
STRUCK_SENT = "The former general basket cap was $50,000,000 before this restatement."
E1_LABEL = ("Exception E1 permits Indebtedness under the General Basket "
            "when the Leverage Condition holds.")
E2_LABEL = ("Exception E2 permits Indebtedness under the Builder Basket "
            "when the Leverage Condition holds.")

FLOOR_SENT = "The margin floor is 10% for the test period."
LONG_SENT = ("The metric is $100,000,000 and the basket ceiling is "
             "$25,000,000 for the test period.")

BASE_TEXT = "\n".join([
    "Section 5.01 Indebtedness Basket.",
    CAP_SENT,
    METRIC_SENT,
    LONG_SENT,
    FLOOR_SENT,
    STRUCK_SENT,
    E1_LABEL,
    E2_LABEL,
])

PRED = {"predicate_id": "p1",
        "statement": ("The general indebtedness basket permits incurrence up to "
                      "the operative cap when the leverage condition holds"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Indebtedness"],
        "deontic_scope": ["permission"],
        "as_of_date": "2025-06-01"}

_LABELS = {"E1": E1_LABEL, "E2": E2_LABEL}


def _prog(cap_expr=None, cycle="pre_cap", exceptions=("E1",), labels=True):
    return {
        "program_id": "prog1",
        "predicate": dict(PRED),
        "base_rule": "DENY",
        "conditions": [{"condition_id": "C1",
                        "expr": {"op": "ge", "args": [{"field": "metric"}, {"field": "cap"}]}}],
        "baskets": [{"basket_id": "B1", "cycle_mode": cycle,
                     "aggregate_cap": cap_expr if cap_expr is not None else {"field": "cap"}}],
        "exceptions": [{"exception_id": e, "effect": "ALLOW", "conditions": ["C1"],
                        "basket_id": "B1",
                        "label": _LABELS.get(e) if labels else None} for e in exceptions],
    }


def _bind(value, verbatim, doc_id="base", **kw):
    b = {"value": value, "verbatim": verbatim, "doc_id": doc_id}
    b.update(kw)
    return b


GOOD = {"metric": _bind("$100,000,000", METRIC_SENT),
        "cap": _bind("$25,000,000", CAP_SENT)}
GOOD_ITEMS = [{"item_id": "i1", "amount": "$10M"}]


def _cand(bindings=None, program=None, items=None, cost=None):
    c = {"rule_program": program if program is not None else _prog(),
         "bindings": copy.deepcopy(bindings if bindings is not None else GOOD),
         "items": copy.deepcopy(items if items is not None else GOOD_ITEMS)}
    if cost is not None:
        return {"candidate": c, "cost_usd": cost}
    return c


def _txt(text=BASE_TEXT, struck=True, doc_id="base"):
    meta = {"struck_spans": [{"page_number": 1, "text": STRUCK_SENT}]} if struck else {}
    return Document(format="TXT", pages=[Page(number=1, text=text)], meta=meta)


def _base_corpus():
    return [("base", _txt(), "base")]


def _html_table(preamble, rows, headers=("Line item", "2024")):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    html = (f"<html><body><p>{preamble}</p><table><tr>{th}</tr>{trs}"
            f"</table></body></html>")
    return parse(html.encode("utf-8"), "html")


def _fin_docs():
    rows_a = [["Total revenues", "100,000"], ["Operating income", "10,000"],
              ["Cash and equivalents", "5,000"], ["Gross profit", "30,000"],
              ["Gross margin %", "38.5"]]
    rows_b = [["Total revenues", "120,000"], ["Operating income", "10,000"],
              ["Cash and equivalents", "5,000"], ["Gross profit", "30,000"],
              ["Gross margin %", "38.5"]]
    base = _html_table("($ in thousands) Consolidated Statements of Operations", rows_a)
    amd = _html_table("($ in thousands) Consolidated Statements of Operations", rows_b,
                      headers=("Line item", "2024 As Restated"))
    return [("k10", base, "base"), ("k10a", amd, "amendment"),
            ("base", _txt(), "base")]


class Mock:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, system, user, schema_hint=""):
        self.calls.append({"system": system, "user": user, "schema": schema_hint})
        idx = min(len(self.calls) - 1, len(self.script) - 1)
        item = self.script[idx]
        if callable(item):
            return item(system, user, schema_hint, len(self.calls))
        return copy.deepcopy(item)


def _codes(res, round_idx=None):
    hist = res.diagnostics_history or []
    rounds = [hist[round_idx]] if round_idx is not None and round_idx < len(hist) else hist
    return [str(d.get("code")) for rnd in rounds for d in (rnd or []) if isinstance(d, dict)]


class TestCleanAndRepair(unittest.TestCase):
    def test_clean_round1(self):
        res = compile_from_docs(_base_corpus(), "general basket cap?", proposer_fn=Mock([_cand()]))
        self.assertIsInstance(res, SynthesizedProgram)
        self.assertEqual(res.status, "COMPILED")
        self.assertTrue(res.ok)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.cost_usd, 0.0)
        self.assertEqual(res.trace.verdict, "COMPLIANT_CERTIFIED")
        self.assertTrue(res.facts["cap"]["grounded"])
        self.assertEqual(res["status"], "COMPILED")
        self.assertEqual(set(res.to_dict()) >= {"program", "facts", "items", "trace",
                                                "rounds", "diagnostics_history",
                                                "cost_usd", "status"}, True)

    def test_breached_still_compiles(self):
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=Mock([
            _cand(items=[{"item_id": "i1", "amount": "$30M"}])]))
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.trace.verdict, "BREACHED")

    def test_hallucinated_verbatim_repairs(self):
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "The cap is ninety-nine billion dollars, trust me.")
        mock = Mock([_cand(bad), _cand()])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res, 0))

    def test_struck_verbatim_rejected_then_repairs(self):
        bad = dict(GOOD)
        bad["cap"] = _bind("$50,000,000", STRUCK_SENT)
        mock = Mock([_cand(bad), _cand()])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertIn("STRUCK_VERBATIM", _codes(res, 0))

    def test_schema_error_becomes_diagnostic_not_crash(self):
        bad_prog = _prog()
        bad_prog["conditions"] = [{"condition_id": "C1",
                                   "expr": {"op": "bogus_op", "args": [{"field": "metric"}]}}]
        mock = Mock([_cand(program=bad_prog), _cand()])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertIn("SCHEMA_ERROR", _codes(res, 0))


class TestCycle(unittest.TestCase):
    def _cycle_script(self, persist=False):
        bindings = dict(GOOD)
        bindings["metric"] = _bind("$100,000,000", METRIC_SENT,
                                   depends_on=["items"],
                                   derivation={"expr": {"field": "items"}})
        prog = _prog(cap_expr={"field": "metric"}, cycle="post_cap")
        return [_cand(bindings, program=prog)] if persist else [
            _cand(bindings, program=prog), _cand()]

    def test_post_cap_cycle_diagnostic_then_repair(self):
        mock = Mock(self._cycle_script())
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)
        self.assertIn("PROGRAM_CYCLE", _codes(res, 0))

    def test_persistent_cycle_fails_closed(self):
        res = compile_from_docs(_base_corpus(), "q?",
                                proposer_fn=Mock(self._cycle_script(persist=True)))
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIsNone(res.program)
        self.assertIn("PROGRAM_CYCLE", _codes(res))


class TestAntiCheat(unittest.TestCase):
    def test_delete_grounded_exception_caught(self):
        halluc = dict(GOOD)
        halluc["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        first = _prog(exceptions=("E1", "E2"))
        mock = Mock([_cand(halluc, program=first), _cand(program=_prog(exceptions=("E1",)))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("OMITTED_DOCUMENT_CLAUSE", _codes(res))

    def test_emptied_exception_caught(self):
        halluc = dict(GOOD)
        halluc["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        mock = Mock([_cand(halluc), _cand(program=_prog(labels=False))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("OMITTED_DOCUMENT_CLAUSE", _codes(res, 1))

    def test_ungrounded_exception_deletion_is_legal_repair(self):
        # Tier discriminator: E2 label/fabricated content never grounded, so
        # deleting E2 in round 2 is a valid repair (basket+leaves retained).
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        prog1 = _prog(exceptions=("E1", "E2"))
        prog1["exceptions"][1]["label"] = "Invented builder basket sentence nowhere."
        mock = Mock([_cand(bad, program=prog1), _cand(program=_prog(exceptions=("E1",)))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 2)

    def test_grounded_leaf_renamed_same_span_compiles(self):
        # Round 1: metric grounded (registered), cap fabricated -> fails.
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        # Round 2: metric leaf renamed, same grounded span/value -> clean.
        prog2 = _prog()
        prog2["conditions"] = [{"condition_id": "C1",
                                "expr": {"op": "ge", "args": [{"field": "leverage_metric"},
                                                               {"field": "cap"}]}}]
        bind2 = {"leverage_metric": GOOD["metric"], "cap": GOOD["cap"]}
        mock = Mock([_cand(bad), _cand(bind2, program=prog2)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.rounds, 2)
        self.assertNotIn("OMITTED_DOCUMENT_CLAUSE", _codes(res, 1))

    def test_empty_target_override_not_seeded(self):
        dossier = {"table_catalog": [],
                   "overrides": [{"override_id": "ov-empty", "active": True,
                                  "target_section_id": "", "source_doc_id": "base",
                                  "source_verbatim": "Some amendment sentence nowhere cited.",
                                  "verbatim": "Some amendment sentence nowhere cited."}],
                   "sections": ["Section 5.01"], "text": BASE_TEXT}
        res = compile_from_docs(_base_corpus(), "q?", dossier=dossier,
                                proposer_fn=Mock([_cand()]))
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.rounds, 1)

    def test_targeted_override_still_seeded(self):
        dossier = {"table_catalog": [],
                   "overrides": [{"override_id": "ov-real", "active": True,
                                  "target_section_id": "Section 5.01",
                                  "source_doc_id": "base",
                                  "source_verbatim": "Section 5.01 is hereby amended nowhere.",
                                  "verbatim": "Section 5.01 is hereby amended nowhere."}],
                   "sections": ["Section 5.01"], "text": BASE_TEXT}
        res = compile_from_docs(_base_corpus(), "q?", dossier=dossier,
                                proposer_fn=Mock([_cand()]))
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("OMITTED_DOCUMENT_CLAUSE", _codes(res))
    def test_shared_span_sibling_does_not_mask_const_replacement(self):
        # metric+cap share one long grounded span in round 1 (cap fails
        # only via an unrelated fabricated binding). Round 2 drops the
        # cap leaf for a value-matched const: the surviving metric
        # sibling must NOT mask the history-const check.
        bind1 = {"metric": _bind("$100,000,000", LONG_SENT),
                 "cap": _bind("$25,000,000", LONG_SENT),
                 "extra": _bind("$1", "Fabricated extra sentence nowhere.")}
        prog2 = _prog(cap_expr={"const": "$25,000,000"})
        prog2["conditions"] = [{"condition_id": "C1", "expr": {"const": True}}]
        bind2 = {"metric": _bind("$100,000,000", LONG_SENT)}
        mock = Mock([_cand(bind1), _cand(bind2, program=prog2)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED", res.diagnostics_history)
        self.assertIn("UNGROUNDED_CONST", _codes(res, 1))
    def test_grounded_leaf_vanishes_caught(self):
        # Round 2 drops the metric leaf (condition rewritten) after metric
        # grounded in round 1 -> ref deletion must fire.
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        prog2 = _prog()
        prog2["conditions"] = [{"condition_id": "C1", "expr": {"const": True}}]
        mock = Mock([_cand(bad), _cand(program=prog2)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("OMITTED_DOCUMENT_CLAUSE", _codes(res, 1))

    def test_grounded_to_const_caught(self):
        bad_metric = dict(GOOD)
        bad_metric["metric"] = _bind("$100,000,000", "Fabricated metric sentence.")
        prog2 = _prog(cap_expr={"const": "$25,000,000"})
        bind2 = {"metric": GOOD["metric"]}
        mock = Mock([_cand(bad_metric), _cand(bind2, program=prog2)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED")
        codes = _codes(res)
        self.assertTrue({"CONST_CHEATING", "UNGROUNDED_CONST"} & set(codes), codes)

    def test_hardcoded_const_caught(self):
        mock = Mock([_cand(program=_prog(cap_expr={"const": "$999M"}))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertTrue({"CONST_CHEATING", "UNGROUNDED_CONST"} & set(_codes(res)))

    def test_legit_grounded_const_passes(self):
        bindings = {"metric": GOOD["metric"], "cap": GOOD["cap"],
                    "cap_note": _bind("$25,000,000", CAP_SENT)}
        mock = Mock([_cand(bindings, program=_prog(cap_expr={"const": "$25,000,000"}))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.rounds, 1)


class TestTableBinding(unittest.TestCase):
    def _prest(self):
        return {"metric": _bind("$100,000,000", "Total revenues", doc_id="k10",
                                row_key="total revenues", period_key="2024",
                                basis="gaap", scale_multiplier=1000),
                "cap": _bind("$25,000,000", CAP_SENT)}

    def _post(self):
        return {"metric": _bind("$120,000,000", "Total revenues", doc_id="k10a",
                                row_key="total revenues", period_key="2024",
                                basis="gaap", scale_multiplier=1000),
                "cap": _bind("$25,000,000", CAP_SENT)}

    def test_superseded_rejected_with_latest_hint(self):
        res = compile_from_docs(_fin_docs(), "latest revenue?",
                                proposer_fn=Mock([_cand(self._prest())]))
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("SUPERSEDED_RESTATEMENT", _codes(res))
        hint_latest = []
        for rnd in res.diagnostics_history:
            for d in rnd:
                hint = d.get("hint") or {}
                hint_latest.append(hint.get("latest_value"))
                hint_latest += [c.get("latest_value") for c in hint.get("candidates") or []]
        self.assertTrue(any(v == 120_000_000.0 for v in hint_latest), hint_latest)

    def test_fuzzy_row_no_autoswap_top3(self):
        guess = dict(self._post())
        guess["metric"] = _bind("$999,000,000", "Net Revenue", doc_id="k10a",
                                row_key="net revenue", period_key="2024",
                                basis="gaap", scale_multiplier=1000)
        mock = Mock([_cand(guess), _cand(self._post())])
        res = compile_from_docs(_fin_docs(), "latest revenue?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(len(mock.calls), 2)
        top3 = None
        for rnd in res.diagnostics_history:
            for d in rnd:
                cands = (d.get("hint") or {}).get("candidates") or []
                if len(cands) == 3:
                    top3 = cands
        self.assertIsNotNone(top3)
        for c in top3:
            self.assertTrue({"row_key", "period_key", "latest_value", "basis",
                             "unit_kind", "doc_id", "scale_multiplier"} <= set(c), c)
    def test_name_matched_prose_bind_hits_catalog(self):
        # No row_key, but the binding name canon-matches a catalog row:
        # the catalog check must still fire (raw figure -> scale drift).
        bindings = dict(self._post())
        bindings["total_revenues"] = _bind("$120,000", "Total revenues", doc_id="k10a")
        res = compile_from_docs(_fin_docs(), "latest revenue?",
                                proposer_fn=Mock([_cand(bindings)]))
        self.assertEqual(res.status, "COMPILE_FAILED")
        codes = _codes(res)
        self.assertTrue({"SCALE_OR_UNIT_DRIFT", "TABLE_BINDING_MISMATCH"} & set(codes), codes)


class TestLoopGuards(unittest.TestCase):
    def test_fingerprint_abort_two_calls(self):
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        mock = Mock([_cand(bad)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock, max_rounds=4)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(len(mock.calls), 2)

    def _schema_error_prog(self, kind):
        prog = _prog()
        if kind == "op":
            prog["conditions"] = [{"condition_id": "C1",
                                   "expr": {"op": "bogus_op",
                                            "args": [{"field": "metric"}]}}]
        else:
            prog["baskets"][0]["bogus_key"] = 1
        return prog

    def test_distinct_schema_errors_do_not_abort(self):
        mock = Mock([_cand(program=self._schema_error_prog("op")),
                     _cand(program=self._schema_error_prog("key")),
                     _cand()])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.rounds, 3)
        self.assertIn("SCHEMA_ERROR", _codes(res, 0))
        self.assertIn("SCHEMA_ERROR", _codes(res, 1))

    def test_identical_schema_error_aborts(self):
        mock = Mock([_cand(program=self._schema_error_prog("op"))])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock, max_rounds=4)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(len(mock.calls), 2)
        self.assertEqual(res.meta.get("abort_reason"), "fingerprint_repeat")
    def test_plateau_abort(self):
        both = dict(GOOD)
        both["cap"] = _bind("$25,000,000", "Fabricated cap sentence A.")
        both["metric"] = _bind("$100,000,000", "Fabricated metric sentence A.")
        cap_bad = dict(GOOD)
        cap_bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence B.")
        metric_bad = dict(GOOD)
        metric_bad["metric"] = _bind("$100,000,000", "Fabricated metric sentence B.")
        cap_bad2 = dict(GOOD)
        cap_bad2["cap"] = _bind("$25,000,000", "Fabricated cap sentence C.")
        mock = Mock([_cand(both), _cand(cap_bad), _cand(metric_bad), _cand(cap_bad2), _cand()])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock, max_rounds=6)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(len(mock.calls), 4)
        self.assertEqual(res.meta.get("abort_reason"), "plateau")

    def test_cost_cap_before_extra_call(self):
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        mock = Mock([_cand(bad, cost=0.04)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock,
                                max_rounds=4, max_cost_usd=0.04)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(len(mock.calls), 1)
        self.assertEqual(res.cost_usd, 0.04)
        self.assertIn("COST_CAP_EXCEEDED", _codes(res))

    def test_envelope_cost_counted_once(self):
        mock = Mock([_cand(cost=0.03)])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.cost_usd, 0.03)

    def test_proposer_exception_fail_closed(self):
        def boom(system, user, hint=""):
            raise RuntimeError("proposer exploded")

        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=boom)
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(res.cost_usd, 0.0)
        self.assertIn("PROPOSER_ERROR", _codes(res))

    def test_no_key_no_proposer_fail_closed_zero_cost(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
        with patch.dict(os.environ, env, clear=True):
            res = compile_from_docs(_base_corpus(), "q?")
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertEqual(res.cost_usd, 0.0)
        self.assertIn("PROPOSER_ERROR", _codes(res))

    def test_repair_prompt_hygiene_and_cap(self):
        sentinel = "SENTINEL-PROSE-XYZ-9176"
        bad = dict(GOOD)
        bad["cap"] = _bind("$25,000,000", "Fabricated cap sentence nowhere.")
        env1 = {"candidate": _cand(bad), "cost_usd": 0.0, "prose": sentinel}
        round2 = _cand()
        round2["note"] = sentinel
        mock = Mock([env1, round2])
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=mock)
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(len(mock.calls), 2)
        payload2 = mock.calls[1]["user"] or ""
        self.assertNotIn(sentinel, payload2)
        self.assertNotIn(sentinel, mock.calls[1]["system"] or "")
        self.assertNotIn("diagnostics_history", payload2)
        marker = "Compiler diagnostics (fix all): "
        blob = payload2.split(marker, 1)[1].split("\n\n", 1)[0]
        self.assertLessEqual(len(blob), 1500)



class TestProvenanceAndTypedFill(unittest.TestCase):
    def test_fabricated_doc_id_overwritten_facts_and_trace(self):
        bindings = dict(GOOD)
        bindings["metric"] = _bind("$100,000,000", METRIC_SENT, doc_id="FAKE_DOC")
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=Mock([_cand(bindings)]))
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.facts["metric"]["doc_id"], "base")
        self.assertEqual(res.facts["metric"]["page_number"], 1)
        leaves = res.trace.payload.get("leaves") or []
        metric_leaves = [l for l in leaves if l.get("ref") == "metric"]
        self.assertTrue(metric_leaves)
        self.assertTrue(all(l.get("doc_id") == "base" for l in metric_leaves), leaves)

    def test_value_omitted_money_table_bind_compiles(self):
        bindings = {"metric": {"verbatim": "Total revenues", "doc_id": "k10a",
                               "row_key": "total revenues", "period_key": "2024",
                               "basis": "gaap", "scale_multiplier": 1000},
                    "cap": GOOD["cap"]}
        res = compile_from_docs(_fin_docs(), "latest?", proposer_fn=Mock([_cand(bindings)]))
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.rounds, 1)
        self.assertEqual(res.facts["metric"]["value"], "$120,000,000")

    def test_value_omitted_percent_bind_compiles(self):
        prog = _prog()
        prog["conditions"] = [{"condition_id": "C1",
                               "expr": {"op": "ge", "args": [{"field": "margin"}, {"field": "floor"}]}}]
        bindings = {"margin": {"verbatim": "Gross margin %", "doc_id": "k10a",
                               "row_key": "gross margin", "period_key": "2024"},
                    "floor": _bind("10%", FLOOR_SENT),
                    "cap": GOOD["cap"]}
        res = compile_from_docs(_fin_docs(), "margin?", proposer_fn=Mock([_cand(bindings, program=prog)]))
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.facts["margin"]["value"], "38.5%")

    def test_raw_symbol_value_preserved(self):
        dossier = {"table_catalog": [{
            "row_key": "total revenues", "period_key": "2024",
            "latest_value": 120000000.0, "value": 120000000.0,
            "raw_value": "$120,000", "scale_multiplier": 1000,
            "unit_kind": "currency", "basis": "gaap", "grounded": True,
            "status": "RESTATED", "decision": "VERIFIED",
            "superseded_values": [100000000.0], "doc_id": "k10a",
            "page_number": 1, "verbatim": "Total revenues 120,000"}],
            "overrides": [], "sections": [], "text": ""}
        bindings = {"metric": {"verbatim": "Total revenues", "doc_id": "k10a",
                               "row_key": "total revenues", "period_key": "2024"},
                    "cap": GOOD["cap"]}
        res = compile_from_docs(_fin_docs(), "latest?", dossier=dossier,
                                proposer_fn=Mock([_cand(bindings)]))
        self.assertEqual(res.status, "COMPILED", res.diagnostics_history)
        self.assertEqual(res.facts["metric"]["value"], "$120,000")

    def test_currency_mismatch_diag_usd_control_compiles(self):
        eur = dict(GOOD)
        eur["cap"] = _bind("EUR 25,000,000", CAP_SENT)
        res = compile_from_docs(_base_corpus(), "q?", proposer_fn=Mock([_cand(eur)]))
        self.assertEqual(res.status, "COMPILE_FAILED")
        self.assertIn("CURRENCY_MISMATCH", _codes(res))
        ok = compile_from_docs(_base_corpus(), "q?", proposer_fn=Mock([_cand()]))
        self.assertEqual(ok.status, "COMPILED")
if __name__ == "__main__":
    unittest.main()
