"""v8 Slice 4: indenture shard discovery + derived/governance cold-start."""
from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from qleric.documents import Document, Page
from qleric.program import compile_rule_program
from qleric.synth import compile_from_docs
from qleric.synth.cegis import merge_shard_results
from qleric.synth.compile import _syn_collect_leaves
from qleric.synth.dossier import discover_covenant_shards

PAD = " Additional operative terms and conditions apply to the Company and its Subsidiaries for the applicable test period hereunder." * 4

INDENTURE_TEXT = (
    "ARTICLE IV COVENANTS\n"
    "Section 4.03. Limitation on Indebtedness. The Company will not Incur Indebtedness "
    "unless Consolidated EBITDA for such period is $200,000,000. Synergies are capped at "
    "25% of Consolidated EBITDA and cash interest is $50,000,000 for the test period." + PAD + "\n"
    "Section 4.06. Asset Sales. The Company will not consummate an Asset Sale unless it "
    "receives consideration of at least 75% of Fair Market Value." + PAD + "\n"
    "Section 4.11. Liens. The Company will not create Liens securing Indebtedness in "
    "excess of $150,000,000." + PAD + "\n"
    "Section 4.12. Designation of Restricted and Unrestricted Subsidiaries. The Company "
    "may designate an Unrestricted Subsidiary only in accordance with this Section." + PAD + "\n"
    "ARTICLE IX AMENDMENTS AND WAIVERS\n"
    "Section 9.01. Without Consent of Holders. The Company and the Trustee may amend this "
    "Indenture without consent of any Holder to cure any ambiguity or defect." + PAD + "\n"
    "Section 9.02. With Consent of Holders. The Company, the Trustee and the Holders of at "
    "least a majority in aggregate principal amount of the Notes then outstanding may amend "
    "this Indenture with such consent. However, without the consent of each Holder affected, "
    "no amendment may reduce the rate of interest on any Note." + PAD + "\n"
)

SUPPLEMENT_TEXT = (
    "ARTICLE 2. GENERAL TERMS AND CONDITIONS OF THE SENIOR NOTES\n"
    "Section 2.10. Limitation on Liens. The Company will not, directly or indirectly, create "
    "Liens upon any Principal Property securing Indebtedness in excess of $75,000,000." + PAD + "\n"
    "Section 2.11. Limitation on Sale and Leaseback Transactions. The Company will not enter "
    "into any Sale and Leaseback Transaction unless the Attributable Debt does not exceed "
    "$40,000,000." + PAD + "\n"
)

MAJORITY_SENT = ("The Company, the Trustee and the Holders of at least a majority in "
                 "aggregate principal amount of the Notes then outstanding may amend "
                 "this Indenture with such consent.")
SACRED_SENT = ("without the consent of each Holder affected, no amendment may reduce "
               "the rate of interest on any Note.")
EBITDA_SENT = "Consolidated EBITDA for such period is $200,000,000."
SYNERGY_SENT = ("Synergies are capped at 25% of Consolidated EBITDA and cash interest "
                "is $50,000,000 for the test period.")


def _doc(text):
    return Document(format="text", pages=[Page(number=1, text=text)])


class _Mock:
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


def _codes(res):
    return [str(d.get("code")) for rnd in (res.diagnostics_history or [])
            for d in (rnd or []) if isinstance(d, dict)]


class TestIndentureDiscovery(unittest.TestCase):
    def test_indenture_covenant_and_amendment_shards(self):
        shards = discover_covenant_shards({"notes": _doc(INDENTURE_TEXT)})
        ids = {s["section_id"]: s["category"] for s in shards}
        self.assertEqual(ids.get("4.11"), "liens")
        self.assertEqual(ids.get("4.06"), "asset_sales")
        self.assertEqual(ids.get("4.12"), "designations")
        self.assertEqual(ids.get("9.01"), "amendments")
        self.assertEqual(ids.get("9.02"), "amendments")
        amend = next(s for s in shards if s["section_id"] == "9.02")
        self.assertIn("governance_rules", amend["query"])

    def test_supplemental_general_terms_shards(self):
        shards = discover_covenant_shards({"supp": _doc(SUPPLEMENT_TEXT)})
        ids = {s["section_id"]: s["category"] for s in shards}
        self.assertEqual(ids.get("2.10"), "liens")
        self.assertEqual(ids.get("2.11"), "sale_leaseback")

    def test_boilerplate_amendment_and_false_positive_headings_filtered(self):
        noisy = (
            "ARTICLE IV COVENANTS\n"
            "Section 4.18. Suspension of Covenants on Achievement of Investment Grade Status. "
            "Covenants are suspended upon investment grade ratings." + PAD + "\n"
            "Section 4.19. Trustee Not Fiduciary for Holders of Senior Indebtedness. "
            "The Trustee shall not be deemed to owe any fiduciary duty." + PAD + "\n"
            "ARTICLE IX AMENDMENTS AND WAIVERS\n"
            "Section 9.02. With Consent of Holders. Holders of a majority in principal amount "
            "may amend this Indenture with consent." + PAD + "\n"
            "Section 9.03. Compliance with Trust Indenture Act. Every amendment shall comply "
            "with the TIA.\n"
            "Section 9.04. Notation on or Exchange of Notes. The Trustee may place a notation "
            "on authenticated Notes." + PAD + "\n"
            "Section 9.05. Trustee to Sign Amendments. The Trustee shall sign any amendment "
            "authorized pursuant to this Article." + PAD + "\n"
        )
        shards = discover_covenant_shards({"noisy": _doc(noisy)})
        ids = [s["section_id"] for s in shards]
        self.assertEqual(ids, ["9.02"])


class TestDerivedGrounding(unittest.TestCase):
    def _prog(self):
        return compile_rule_program({
            "program_id": "g1", "base_rule": "DENY",
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "adj_metric"}}],
            "derived_fields": [{"name": "adj_metric", "expr": {"op": "add", "args": [
                {"field": "ebitda"},
                {"op": "mul", "args": [{"const": 0.25}, {"field": "synergy_base"}]}]}}],
        })

    def test_collect_leaves_includes_derived_exprs(self):
        leaves = _syn_collect_leaves(self._prog())
        paths = {l["path"] for l in leaves}
        self.assertTrue(any(p.startswith("derived_fields.adj_metric") for p in paths))
        names = {l["name"] for l in leaves if l["kind"] == "field"}
        self.assertIn("synergy_base", names)


class TestShardMergeCarryThrough(unittest.TestCase):
    def _shard(self, section, pct, govs):
        raw = {
            "program_id": f"sh{section}", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "adj_metric"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1"}],
            "derived_fields": [{"name": "adj_metric", "expr": {"op": "add", "args": [
                {"field": "ebitda"},
                {"op": "mul", "args": [{"const": pct}, {"field": "synergy_base"}]}]}}],
            "governance_rules": govs,
        }
        facts = {
            "ebitda": {"value": "$200,000,000", "verbatim": EBITDA_SENT},
            "synergy_base": {"value": "$50,000,000", "verbatim": SYNERGY_SENT},
        }
        return SimpleNamespace(program=compile_rule_program(raw), status="COMPILED",
                               facts=facts, items=[], derived_specs=None)

    def test_merge_carries_derived_and_governance(self):
        r1 = self._shard("4.11", 0.25, [
            {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.02", "verbatim": MAJORITY_SENT},
            {"rule_id": "G_LIEN", "threshold_pct": 66.7,
             "scope_tags": ["lien_release"], "target_ids": ["B1"]}])
        r2 = self._shard("9.02", 0.5, [
            {"rule_id": "G_DEF2", "threshold_pct": 50.1, "is_default": True,
             "section_id": "9.02", "verbatim": MAJORITY_SENT},
            {"rule_id": "G_PAY", "threshold_pct": 100.0,
             "scope_tags": ["payment_terms"]}])
        candidate, diags, _ren = merge_shard_results([
            {"shard_id": "s0", "section_id": "4.11", "result": r1},
            {"shard_id": "s1", "section_id": "9.02", "result": r2}])
        prog = candidate["rule_program"]
        names = [d["name"] for d in prog["derived_fields"]]
        self.assertEqual(names[0], "adj_metric")
        self.assertEqual(len(names), 2)
        self.assertNotEqual(names[1], "adj_metric")
        caps = [b["aggregate_cap"] for b in prog["baskets"]]
        self.assertEqual(caps[0], {"field": "adj_metric"})
        self.assertEqual(caps[1], {"field": names[1]})
        govs = prog["governance_rules"]
        self.assertEqual(sum(1 for g in govs if g.get("is_default")), 1)
        lien = next(g for g in govs if g["rule_id"] == "G_LIEN")
        self.assertEqual(lien["target_ids"], [prog["baskets"][0]["basket_id"]])
        self.assertIn("GOVERNANCE_DEFAULT_DEDUPED", [d.get("code") for d in diags])

    def test_merge_symbolic_null_derived_inputs_no_self_cycle(self):
        verb = "greater of $2.5 billion and 15% of Consolidated Net Tangible Assets"
        raw = {
            "program_id": "sh_sym", "base_rule": "DENY",
            "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "lien_cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                            "conditions": ["C1"], "basket_id": "B1"}],
            "derived_fields": [{"name": "lien_cap", "expr": {"op": "max", "args": [
                {"const": 2_500_000_000.0},
                {"op": "mul", "args": [{"const": 0.15}, {"field": "cnta"}]}]}}],
        }
        facts = {
            "lien_cap": {"value": None, "verbatim": verb},
            "cnta": {"value": None, "verbatim": verb},
            "goodwill": {"value": None, "verbatim": verb},
        }
        r1 = SimpleNamespace(program=compile_rule_program(raw), status="COMPILED",
                             facts=facts, items=[], derived_specs=None)
        r2 = SimpleNamespace(program=compile_rule_program(raw), status="COMPILED",
                             facts=facts, items=[], derived_specs=None)
        candidate, _diags, _ren = merge_shard_results([
            {"shard_id": "s0", "section_id": "2.10", "result": r1},
            {"shard_id": "s1", "section_id": "2.11", "result": r2}])
        compiled = compile_rule_program(candidate["rule_program"])
        self.assertEqual(len(compiled.derived_fields), 1)
        self.assertIn("cnta", candidate["bindings"])
        self.assertIn("goodwill", candidate["bindings"])
        self.assertNotIn("lien_cap", candidate["bindings"])
        from qleric.synth.cegis import run_global_verification

        g_diags, g_sum = run_global_verification(
            compiled, {"cnta": {"value": None, "grounded": True, "verbatim": verb}})
        self.assertEqual(g_diags, [])
        self.assertTrue(g_sum["path_witness_verified"])
        # Also verify money-typed sibling constants (e.g. "$2,500,000,000")
        raw_usd = copy.deepcopy(raw)
        raw_usd["derived_fields"][0]["expr"]["args"][0] = {"const": "$2,500,000,000"}
        g_diags_usd, g_sum_usd = run_global_verification(
            compile_rule_program(raw_usd),
            {"cnta": {"value": None, "grounded": True, "verbatim": verb}})
        self.assertEqual(g_diags_usd, [])
        self.assertTrue(g_sum_usd["path_witness_verified"])


class TestMockEndToEnd(unittest.TestCase):
    def _candidate(self, gov_verbatim=MAJORITY_SENT):
        return {
            "rule_program": {
                "program_id": "notes_prog",
                "predicate": {
                    "predicate_id": "p1",
                    "statement": "incurred_amount must not exceed adj_metric",
                    "polarity_mode": "absence",
                    "target_entities": ["Company"],
                    "deontic_scope": ["indebtedness"],
                    "as_of_date": "2024-01-01",
                    "threshold_ast": {"field": "adj_metric"},
                },
                "base_rule": "DENY",
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                "conditions": ["C1"], "basket_id": "B1"}],
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "aggregate_cap": {"field": "adj_metric"}}],
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "temporal_windows": [],
                "derived_fields": [{"name": "adj_metric", "expr": {"op": "add", "args": [
                    {"field": "ebitda"},
                    {"op": "mul", "args": [{"const": "25%"},
                                           {"field": "synergy_base"}]}]}}],
                "governance_rules": [
                    {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                     "section_id": "9.02", "verbatim": gov_verbatim},
                    {"rule_id": "G_PAY", "threshold_pct": 100.0,
                     "scope_tags": ["payment_terms"], "section_id": "9.02",
                     "verbatim": SACRED_SENT}],
            },
            "bindings": {
                "ebitda": {"value": "$200,000,000", "verbatim": EBITDA_SENT},
                "synergy_base": {"value": "$50,000,000", "verbatim": SYNERGY_SENT},
            },
            "items": [],
        }

    def test_mock_compile_extracts_derived_and_governance(self):
        doc = _doc(INDENTURE_TEXT)
        res = compile_from_docs([("notes", doc, "base")], "maximum permitted debt?",
                                proposer_fn=_Mock([self._candidate()]))
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.program.derived_fields[0].name, "adj_metric")
        self.assertEqual([g.rule_id for g in res.program.governance_rules],
                         ["G_DEF", "G_PAY"])
        self.assertNotIn("UNGROUNDED_LEAF", _codes(res))

    def test_invented_governance_verbatim_rejected(self):
        doc = _doc(INDENTURE_TEXT)
        bad = self._candidate(gov_verbatim="holders of ninety percent may amend at will")
        res = compile_from_docs([("notes", doc, "base")], "maximum permitted debt?",
                                proposer_fn=_Mock([bad]))
        self.assertNotEqual(res.status, "COMPILED")
        self.assertIn("UNGROUNDED_VERBATIM", _codes(res))

    def test_ungrounded_table_leaf_rejected(self):
        doc = _doc(INDENTURE_TEXT)
        bad = self._candidate()
        bad["rule_program"]["baskets"][0]["aggregate_cap"] = {
            "table": "commitments", "row": "total", "column": "2024"}
        res = compile_from_docs([("notes", doc, "base")], "maximum permitted debt?",
                                proposer_fn=_Mock([bad]))
        self.assertNotEqual(res.status, "COMPILED")
        self.assertIn("UNGROUNDED_TABLE_REF", _codes(res))

    def test_governance_only_shard_compiles_without_bindings(self):
        doc = _doc(INDENTURE_TEXT)
        gov_only = {
            "rule_program": {
                "program_id": "amend_prog",
                "predicate": {
                    "predicate_id": "p1",
                    "statement": "amendment_threshold must not exceed majority_pct",
                    "polarity_mode": "absence",
                    "target_entities": ["Company"],
                    "deontic_scope": ["amendments"],
                    "as_of_date": "2024-01-01",
                    "threshold_ast": None,
                },
                "base_rule": "DENY",
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": []}],
                "baskets": [], "conditions": [], "temporal_windows": [],
                "governance_rules": [
                    {"rule_id": "G_DEF", "threshold_pct": 50.1, "is_default": True,
                     "section_id": "9.02", "verbatim": MAJORITY_SENT},
                    {"rule_id": "G_PAY", "threshold_pct": 100.0,
                     "scope_tags": ["payment_terms"], "section_id": "9.02",
                     "verbatim": SACRED_SENT}],
            },
            "bindings": {}, "items": [],
        }
        res = compile_from_docs([("notes", doc, "base")], "amendment consent thresholds",
                                proposer_fn=_Mock([gov_only]))
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(len(res.program.governance_rules), 2)
        self.assertNotIn("EMPTY_PROGRAM", _codes(res))

    def test_symbolic_derived_fields_with_null_input_compiles(self):
        cnta_doc = _doc(
            "ARTICLE I DEFINITIONS\n"
            "\"Consolidated Net Tangible Assets\" means Total Assets less goodwill and intangibles." + PAD + "\n"
            "ARTICLE IV COVENANTS\n"
            "Section 4.11. Limitation on Liens. The Company will not create Liens securing debt "
            "exceeding 15% of Consolidated Net Tangible Assets." + PAD + "\n"
        )
        cand = {
            "rule_program": {
                "program_id": "liens_prog",
                "predicate": {
                    "predicate_id": "p1",
                    "statement": "secured_debt must not exceed cnta_cap",
                    "polarity_mode": "absence",
                    "target_entities": ["Company"],
                    "deontic_scope": ["liens"],
                    "as_of_date": "2024-01-01",
                    "threshold_ast": {"field": "cnta_cap"},
                },
                "base_rule": "DENY",
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                "conditions": ["C1"], "basket_id": "B1"}],
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "aggregate_cap": {"field": "cnta_cap"}}],
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "temporal_windows": [],
                "derived_fields": [{"name": "cnta_cap", "expr": {"op": "mul", "args": [
                    {"const": 0.15}, {"field": "consolidated_net_tangible_assets"}]}}],
            },
            "bindings": {
                "consolidated_net_tangible_assets": {
                    "value": None,
                    "verbatim": "exceeding 15% of Consolidated Net Tangible Assets."}},
            "items": [],
        }
        res = compile_from_docs([("notes", cnta_doc, "base")], "maximum permitted liens",
                                proposer_fn=_Mock([cand]))
        self.assertEqual(res.status, "COMPILED")
        self.assertEqual(res.program.derived_fields[0].name, "cnta_cap")

    def test_shard_dossier_injects_referenced_definitions(self):
        from qleric.synth.dossier import build_shard_dossier

        cnta_doc = _doc(
            "ARTICLE I DEFINITIONS\n"
            "\"Consolidated Net Tangible Assets\" means Total Assets less goodwill and intangibles "
            "as shown on the consolidated balance sheet." + PAD + "\n"
            "ARTICLE IV COVENANTS\n"
            "Section 4.11. Limitation on Liens. The Company will not create Liens securing debt "
            "exceeding 15% of Consolidated Net Tangible Assets." + PAD + "\n"
        )
        shards = discover_covenant_shards({"notes": cnta_doc})
        lien = next(s for s in shards if s["section_id"] == "4.11")
        doss = build_shard_dossier({"notes": cnta_doc}, lien)
        self.assertIn("Referenced Definitions", doss["text"])
        self.assertIn("Consolidated Net Tangible Assets", doss.get("defined_terms") or [])

    def test_stress_stack_fills_null_placeholder_from_state_statements(self):
        from qleric.state import IssuerState, statements_from_claims
        from qleric.surface import _bind_program_statement_facts, stress_state

        st = IssuerState.from_dict({
            "schema_version": "7.1",
            "statements": {"fy24": statements_from_claims("fy24", [
                {"statement_type": "balance_sheet", "row_key": "total_assets",
                 "period_key": "2024", "scaled_value": 1_000_000_000.0}])},
            "programs": {"notes": {
                "program_id": "notes", "base_rule": "DENY",
                "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
                "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                             "aggregate_cap": {"field": "asset_cap"}}],
                "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                                "conditions": ["C1"], "basket_id": "B1"}],
                "derived_fields": [{"name": "asset_cap", "expr": {"op": "mul", "args": [
                    {"const": 0.15}, {"field": "total_assets"}]}}],
            }},
            "facts": {"total_assets": {"value": None, "grounded": True,
                                       "verbatim": "15% of Total Assets"}},
        })
        self.assertEqual(_bind_program_statement_facts(st), 1)
        out = stress_state(st, op="stack")
        self.assertTrue(out["ok"])
        self.assertAlmostEqual(out["stack_max_capacity"], 150_000_000.0, places=1)


if __name__ == "__main__":
    unittest.main()
