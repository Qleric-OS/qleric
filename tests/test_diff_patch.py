"""H2 controls: PATCH_AMENDMENT engine + solver witnesses.

Positive: a short standalone amendment (clause restatement / definition
restatement / insert / delete-definition directives) emits only the
directive-targeted deltas — unmentioned base sections stay unchanged,
never a deletion flood. Negative: an Amended & Restated full replacement
keeps whole-doc semantics — an omitted basket IS a deletion (pure-title
header vetoes patch mode even when the restated doc is short and carries
amending cues). Solver: simultaneous pro_forma list binds at min_i(x_i),
non-monotone predicates fail closed, optimal-path witnesses coalesce to
one step per basket.
"""
from __future__ import annotations

import time
import unittest

from qleric import diff_defined_terms, locate_covenant_deltas
from qleric.documents import Document, Page
from qleric.program import LogicError, compile_rule_program
from qleric.solve import solve_optimal_path, solve_pro_forma_capacity


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(1, text)])


def _sections(ids, skip=(), cap_mult=10):
    return "".join(
        f"{i}. Section {i}\nOperative covenant number {i} shall not exceed "
        f"${i * cap_mult},000,000.\n"
        for i in ids if i not in skip)


BASE = (
    "Credit Agreement\nDated January 1, 2024\n"
    + _sections([1, 2])
    + "3. Restricted Payments\n"
      "The Borrower shall not make Restricted Payments:\n"
      "(i) in an aggregate amount not exceeding $10,000,000;\n"
      "(ii) in an aggregate amount not exceeding $40,000,000; and\n"
      "(iii) in an aggregate amount not exceeding $60,000,000.\n"
    + _sections(range(4, 13))
)

AMD_CLAUSE = (
    "Amendment No. 1 to Credit Agreement\n"
    "1. Amendments to the Credit Agreement. The Credit Agreement is hereby "
    "amended as follows:\n"
    "(a) Section 3 is hereby amended to amend and restate clause (ii) "
    "thereof in its entirety as follows:\n"
    "“(ii) in an aggregate amount not exceeding $25,000,000; and”\n"
    "2. Conditions of Effectiveness. This Amendment is effective upon execution.\n"
)


class TestPatchPositiveControl(unittest.TestCase):
    def test_clause_restatement_only_targeted_delta(self):
        res = locate_covenant_deltas(_doc(BASE), _doc(AMD_CLAUSE))
        self.assertEqual(res["mode"], "PATCH_AMENDMENT")
        self.assertTrue(res["patch_amendment"])
        self.assertEqual(len(res["deltas"]), 1)
        d = res["deltas"][0]
        self.assertEqual(d["kind"], "modified")
        self.assertEqual(d["old_section_id"], "3")
        # Clause narrowing: exactly the (ii) $40M->$25M bound, no sibling
        # clause bounds reported as removed.
        self.assertEqual(len(d["numeric_deltas"]), 1)
        nd = d["numeric_deltas"][0]
        self.assertEqual(nd["change"], "modified")
        self.assertEqual(nd["old_value"], 40_000_000.0)
        self.assertEqual(nd["new_value"], 25_000_000.0)
        # Every unmentioned base section is unchanged, none deleted.
        self.assertEqual([x for x in res["deltas"] if x["kind"] == "deleted"], [])
        self.assertEqual(len(res["unchanged_section_ids"]), 11)
        self.assertEqual(res["transitions"][0]["kind"], "patch_amendment")

    def test_pair_forms_agree(self):
        by_pair = locate_covenant_deltas(_doc(BASE), _doc(AMD_CLAUSE))
        by_dict = locate_covenant_deltas({"base.txt": _doc(BASE), "amd.txt": _doc(AMD_CLAUSE)})
        by_tuple = locate_covenant_deltas([_doc(BASE), _doc(AMD_CLAUSE)])
        for res in (by_pair, by_dict, by_tuple):
            self.assertEqual(len(res["deltas"]), 1)
            self.assertEqual(res["deltas"][0]["old_section_id"], "3")


class TestRestatedNegativeControls(unittest.TestCase):
    def test_omitted_section_is_deleted_in_restatement(self):
        restated = (
            "Amended and Restated Credit Agreement\nDated June 1, 2025\n"
            + _sections(range(1, 13), skip=(4,)))
        docs = {"base.txt": _doc(BASE), "restated.txt": _doc(restated)}
        res = locate_covenant_deltas(docs)
        self.assertEqual(res["mode"], "FULL")
        deleted = {d["section_id"] for d in res["deltas"] if d["kind"] == "deleted"}
        self.assertIn("4", deleted)

    def test_pure_title_header_vetoes_patch_even_when_short(self):
        # Short doc + amending cue, but a pure Amended-and-Restated title:
        # full-replacement semantics must win (ratio alone would patch).
        restated = (
            "Amended and Restated Credit Agreement\n"
            "The Credit Agreement is hereby amended and restated as follows:\n"
            + _sections([1, 2, 3]))
        res = locate_covenant_deltas(_doc(BASE), _doc(restated))
        self.assertEqual(res["mode"], "FULL")
        deleted = {d["section_id"] for d in res["deltas"] if d["kind"] == "deleted"}
        self.assertTrue({"5", "6", "7"} <= deleted)


class TestDefinedTermsPatch(unittest.TestCase):
    OLD = (
        "Credit Agreement\n1. Definitions\n"
        "“Alpha Cap” means $10,000,000.\n"
        "“Beta Cap” means $20,000,000.\n"
        "“Gamma Cap” means $30,000,000.\n"
        "2. Covenants\nThe Borrower shall not exceed $50,000,000.\n"
        + "".join(f"{i}. Covenant {i}\nFiller covenant text number {i} applies.\n"
                  for i in range(3, 14)))
    NEW = (
        "Amendment No. 1\n"
        "1. Amendments. Section 1.01 of the Credit Agreement is hereby amended "
        "by amending and restating the definition of “Beta Cap” to read as follows:\n"
        "“Beta Cap” means $25,000,000.\n"
        "2. Conditions. This Amendment is effective upon execution.\n")

    def test_unmentioned_terms_unchanged_not_removed(self):
        res = diff_defined_terms(_doc(self.OLD), _doc(self.NEW))
        removed = [m for m in res["mutations"] if m["kind"] == "DEFINITION_REMOVED"]
        self.assertEqual(removed, [])
        self.assertEqual(set(res["unchanged_terms"]), {"alpha cap", "gamma cap"})
        self.assertTrue(any(m.get("term") == "Beta Cap" for m in res["mutations"]))

    def test_explicit_delete_definition_still_removes(self):
        new = self.NEW.replace(
            "2. Conditions.",
            "(b) Section 1.01 of the Credit Agreement is hereby amended by "
            "deleting the definition of “Gamma Cap”.\n2. Conditions.")
        res = diff_defined_terms(_doc(self.OLD), _doc(new))
        removed = {m.get("term") for m in res["mutations"] if m["kind"] == "DEFINITION_REMOVED"}
        self.assertEqual(removed, {"Gamma Cap"})
        self.assertIn("alpha cap", res["unchanged_terms"])


_COND = [{"condition_id": "C1", "expr": {"const": True}}]
_LEV = {"op": "le", "args": [{"op": "div", "args": [
    {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
    {"field": "ebitda"}]}, {"const": 4.5}]}
_FCCR = {"op": "ge", "args": [{"op": "div", "args": [
    {"field": "ebitda"},
    {"op": "add", "args": [{"field": "interest"},
                           {"op": "mul", "args": [{"const": 0.08}, {"field": "x"}]}]}]},
    {"const": 2.0}]}


def _prog(pid, pro_forma, agg=None):
    b = {"basket_id": "B_RATIO", "cycle_mode": "pre_cap", "pro_forma": pro_forma}
    if agg is not None:
        b["aggregate_cap"] = agg
    return {"program_id": pid, "base_rule": "DENY", "conditions": _COND,
            "baskets": [b],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B_RATIO"}]}


class TestSimultaneousProForma(unittest.TestCase):
    def test_leverage_plus_fccr_binds_at_min(self):
        prog = compile_rule_program(_prog("multi_pf", [
            {"var": "x", "currency": "USD", "expr": _LEV},
            {"var": "x", "currency": "USD", "expr": _FCCR},
        ], agg={"const": "$300M"}))
        # IR round-trip preserves the list verbatim.
        self.assertEqual(compile_rule_program(prog.to_dict()).to_dict(), prog.to_dict())
        facts = {"debt": "$400M", "ebitda": "$100M", "interest": "$30M"}
        t0 = time.perf_counter()
        res = solve_pro_forma_capacity(prog, facts, "B_RATIO")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(res["verified"] and res["feasible"])
        # Leverage binds: (400+x)/100 <= 4.5 -> 50M; FCCR allows 250M.
        self.assertAlmostEqual(res["binding_cap"], 50_000_000.0, delta=1e4)
        self.assertEqual(len(res["pro_forma_caps"]), 2)
        self.assertAlmostEqual(res["pro_forma_caps"][0], 50_000_000.0, delta=1e4)
        self.assertAlmostEqual(res["pro_forma_caps"][1], 250_000_000.0, delta=5e4)
        self.assertLess(wall_ms, 50.0)

    def test_non_monotone_fails_closed(self):
        nm = {"op": "or", "args": [
            {"op": "le", "args": [{"field": "x"}, {"const": 10.0}]},
            {"op": "ge", "args": [{"field": "x"}, {"const": 100.0}]}]}
        prog = compile_rule_program(_prog("nm_pf", {"var": "x", "expr": nm}))
        with self.assertRaises(Exception) as cm:
            solve_pro_forma_capacity(prog, {}, "B_RATIO")
        self.assertIn("SOLVE_UNDERSPECIFIED", str(cm.exception))
        self.assertIn("non-monotone", str(cm.exception))

    def test_differing_vars_and_bad_list_fail_closed(self):
        prog = compile_rule_program(_prog("dv_pf", [
            {"var": "x", "expr": _LEV}, {"var": "y", "expr": _FCCR}]))
        with self.assertRaises(Exception) as cm:
            solve_pro_forma_capacity(
                prog, {"debt": "$400M", "ebitda": "$100M", "interest": "$30M"}, "B_RATIO")
        self.assertIn("SOLVE_UNDERSPECIFIED", str(cm.exception))
        with self.assertRaises(LogicError):
            compile_rule_program(_prog("bad_pf", [{"var": "x", "expr": {"const": 42}}]))
        with self.assertRaises(LogicError):
            compile_rule_program(_prog("empty_pf", []))


class TestCoalescedPathWitness(unittest.TestCase):
    def test_one_step_per_pf_basket_no_residue(self):
        prog = compile_rule_program(_prog(
            "fccr_path", {"var": "x", "currency": "USD", "expr": _FCCR},
            agg={"const": "$300M"}))
        res = solve_optimal_path(
            prog, {"ebitda": "$100M", "interest": "$30M"})
        self.assertTrue(res["witness_verified"])
        self.assertAlmostEqual(res["max_capacity"], 250_000_000.0, delta=5e4)
        self.assertEqual(len(res["steps"]), 1)
        self.assertEqual(res["steps"][0]["basket_id"], "B_RATIO")
        self.assertEqual(res["steps"][0]["action"], "incur")
        self.assertAlmostEqual(res["steps"][0]["amount"], 250_000_000.0, delta=5e4)

    def test_simultaneous_path_one_step(self):
        prog = compile_rule_program(_prog("multi_path", [
            {"var": "x", "currency": "USD", "expr": _LEV},
            {"var": "x", "currency": "USD", "expr": _FCCR},
        ], agg={"const": "$300M"}))
        res = solve_optimal_path(
            prog, {"debt": "$400M", "ebitda": "$100M", "interest": "$30M"})
        self.assertTrue(res["witness_verified"])
        self.assertAlmostEqual(res["max_capacity"], 50_000_000.0, delta=1e4)
        self.assertEqual([s["basket_id"] for s in res["steps"]], ["B_RATIO"])


if __name__ == "__main__":
    unittest.main()
