"""Leg 45 slice 45.3: opt-in cheap neural confirmation gate ($0 core).

Rule -> test mapping (EDGE brief):
- R1 SUPPRESS_COSMETIC: exact comparative $ identity -> suppressed, calls==0;
  multi-candidate / no-comparative variants -> ESCALATE_NEURAL.
- R2 SUPPRESS_IMMATERIAL: AND-semantics percent-point floors; below floor
  suppressed calls==0; exactly-at-floor passes; near band escalates.
- R3 SUPPRESS_FORMATTING: equal normalized atom sets -> suppressed calls==0;
  differing atoms pass on merits; partial overlap escalates.
- R4 BLOCK_PERIOD_MISMATCH_MAGNITUDE: 3M/6M/9M/FY/UNKNOWN; mismatch or
  unknown blocks magnitude only; structural findings still escalate.
- Genuine drift is never over-suppressed; disabled/keyless paths spend $0.
"""
from __future__ import annotations

import copy
import time
import unittest
from unittest.mock import patch

from qleric.confirm import (
    BLOCK_PERIOD_MISMATCH_MAGNITUDE, CONFIRMED_COSMETIC_RENAME,
    CONFIRMED_GENUINE_DRIFT, ESCALATE_NEURAL, SUPPRESS_COSMETIC,
    SUPPRESS_FORMATTING, SUPPRESS_IMMATERIAL, ConfirmConfig,
    ambiguous_reasons, classify_ambiguous_finding, confirm_ambiguous_findings,
    is_ambiguous_finding, normalize_duration, triage_finding,
)
from qleric import parse, scan_comparative_drift
from qleric.discover import rank_findings


def _scan_doc(rows, headers):
    # Corner cell included: extractor treats col 0 as the label column, so
    # a header row shorter than data rows would shift period keys onto the
    # wrong values (and force positional 'col N' pairing, which the
    # COLUMN_SHIFT guard in drift.py rightly blocks).
    trs = ["<tr><th></th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        trs.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return parse(("<html><body><table>" + "".join(trs) + "</table></body></html>").encode(), "html")


class FakeChat:
    """Counting lm.chat stand-in: (system, user, schema_hint, model=) -> dict."""

    def __init__(self, verdict="GENUINE_DRIFT", reason="labels name different adjustments", raw=None, exc=None):
        self.calls = 0
        self.prompts: list[str] = []
        self._verdict, self._reason, self._raw, self._exc = verdict, reason, raw, exc

    def __call__(self, system, user, schema_hint=None, model=None):
        self.calls += 1
        self.prompts.append(user)
        if self._exc is not None:
            raise self._exc
        if self._raw is not None:
            return self._raw
        return {"verdict": self._verdict, "reason": self._reason}


def _ambiguous(**kw):
    """Material label-changed drift with no comparative proof -> neural zone."""
    f = {
        "kind": "SILENT_DRIFT", "status": "SILENT_DRIFT", "issuer": "ACME",
        "old_label": "Restructuring costs",
        "new_label": "Restructuring and related charges",
        "old_value": 14_200_000.0, "new_value": 20_000_000.0,
        "impact_usd_abs": 5_800_000.0, "pct_of_headline": 2.0,
        "headline_value": 290_000_000.0,
        "period_old": "2023", "period_new": "2024",
    }
    f.update(kw)
    return f


def _run(findings, fake=None, **cfg_kw):
    cfg_kw.setdefault("enabled", True)
    return confirm_ambiguous_findings(findings, config=ConfirmConfig(**cfg_kw), chat_fn=fake)


class TestSuppressCosmetic(unittest.TestCase):
    def test_suppress_cosmetic_exact_comparative_identity_calls0(self):
        f = _ambiguous(new_value=14_200_000.0, impact_usd_abs=0.0, pct_of_headline=0.0,
                       rename_candidates=[{"label": "Restructuring costs", "value": 14_200_000.0,
                                           "period": "2023", "row_key": "restructuring",
                                           "side": "dropped"}])
        fake = FakeChat()
        res = _run([f], fake)
        out = res["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_COSMETIC)
        self.assertTrue(out["cosmetic_rename"])
        self.assertEqual(res["report"]["calls"], 0)
        self.assertEqual(res["report"]["estimated_cost_usd"], 0.0)

    def test_suppress_cosmetic_period_values_identity_calls0(self):
        f = _ambiguous(period_values_old={"2023": 14_200_000.0},
                       period_values_new={"2023": 14_200_000.0})
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_COSMETIC)

    def test_cosmetic_multi_candidate_escalates(self):
        f = _ambiguous(rename_candidates=[
            {"label": "Restructuring costs", "value": 14_200_000.0, "period": "2023"},
            {"label": "Severance charges", "value": 14_200_000.0, "period": "2023"}])
        self.assertIn("multi_candidate_rename", ambiguous_reasons(f))
        fake = FakeChat(verdict="COSMETIC_RENAME", reason="same restructuring line")
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_COSMETIC_RENAME)
        self.assertTrue(out["cosmetic_rename"])

    def test_cosmetic_no_comparative_escalates(self):
        f = _ambiguous()
        self.assertTrue(is_ambiguous_finding(f))
        fake = FakeChat()
        out = classify_ambiguous_finding(f, config=ConfirmConfig(enabled=True), chat_fn=fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)
        self.assertTrue(out["confirmed_genuine_drift"])
        self.assertEqual(out["kind"], "SILENT_DRIFT")  # original kind preserved


class TestSuppressImmaterialAndUnits(unittest.TestCase):
    def test_suppress_immaterial_50k_on_500m_calls0(self):
        f = {"kind": "ADDED_ADJUSTMENT", "issuer": "ACME",
             "old_label": "Other adjustments", "new_label": "Other adjustments",
             "old_value": 0.0, "new_value": 50_000.0,
             "impact_usd_abs": 50_000.0, "headline_value": 500_000_000.0}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_IMMATERIAL)

    def test_immaterial_pct_points_boundary_at_floor(self):
        # Exactly 1.0 percent-point of headline + abs floor met -> material.
        f = _ambiguous(new_value=19_200_000.0, impact_usd_abs=5_000_000.0,
                       pct_of_headline=1.0, headline_value=500_000_000.0)
        tri = triage_finding(f)
        self.assertNotEqual(tri["outcome"], SUPPRESS_IMMATERIAL)
        self.assertEqual(tri["outcome"], ESCALATE_NEURAL)
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)

    def test_pct_field_not_rescaled_and_fraction_trap(self):
        # pct_of_headline_abs=0.01 is 0.01 percent-points -> below 1.0 floor.
        below = _ambiguous(new_value=19_200_000.0, impact_usd_abs=5_000_000.0,
                           pct_of_headline_abs=0.01, headline_value=500_000_000.0)
        fake = FakeChat()
        out = _run([below], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_IMMATERIAL)
        # rel_impact=0.01 is a FRACTION (=1.0pp) -> at floor, not suppressed.
        at_floor = _ambiguous(new_value=19_200_000.0, impact_usd_abs=5_000_000.0,
                              pct_of_headline=None, rel_impact=0.01,
                              headline_value=None)
        at_floor.pop("pct_of_headline", None)
        tri = triage_finding(at_floor)
        self.assertNotEqual(tri["outcome"], SUPPRESS_IMMATERIAL)
        self.assertAlmostEqual(tri["rel_impact_pct"], 1.0)

    def test_drift_dual_pct_and_fraction_fields(self):
        # DRIFT dual-emits *_pct (pp) + *_fraction; pp floor wins, converted once.
        f = _ambiguous(new_value=19_200_000.0, impact_usd_abs=5_000_000.0,
                       min_rel_impact_pct=1.0, min_rel_impact_fraction=0.01,
                       pct_of_headline=0.5, headline_value=1_000_000_000.0)
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_IMMATERIAL)
        # thresholds-dict form (45.1) is consumed as primary source.
        f2 = _ambiguous(new_value=19_200_000.0, impact_usd_abs=5_000_000.0,
                        pct_of_headline=0.5, headline_value=1_000_000_000.0,
                        thresholds={"min_abs_usd": 100_000.0, "min_rel_impact_pct": 1.0,
                                    "semantics": "AND"})
        self.assertEqual(triage_finding(f2)["outcome"], SUPPRESS_IMMATERIAL)

    def test_immaterial_near_floor_escalates(self):
        # Both floors in the near band (0.5x..1x): escalate, don't guess.
        f = _ambiguous(new_value=14_280_000.0, impact_usd_abs=80_000.0,
                       pct_of_headline=0.8, headline_value=10_000_000.0)
        self.assertIn("near_floor", ambiguous_reasons(f))
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)


_ATOMS = {"bounds": [{"value": 25.0, "unit": "%", "currency": None, "raw": "25%", "operator": ">="}],
          "operators": ["greater_of"], "crossrefs": ["section 4.2"]}


class TestSuppressFormatting(unittest.TestCase):
    def test_suppress_formatting_equal_atoms_calls0(self):
        f = {"kind": "CLAUSE_FORMATTING_DIFF", "issuer": "ACME",
             "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(_ATOMS), "atoms_new": copy.deepcopy(_ATOMS)}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_FORMATTING)

    def test_formatting_atoms_differ_not_suppressed(self):
        new_atoms = copy.deepcopy(_ATOMS)
        new_atoms["bounds"] = [{"value": 26.0, "unit": "%", "currency": None, "raw": "26%", "operator": ">="}]
        f = {"kind": "DEFINED_TERM_DRIFT", "issuer": "ACME",
             "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(_ATOMS), "atoms_new": new_atoms,
             "impact_usd": 5_000_000.0, "rel_delta": 0.04}
        tri = triage_finding(f)
        self.assertNotEqual(tri["outcome"], SUPPRESS_FORMATTING)

    def test_formatting_partial_atoms_escalate(self):
        new_atoms = copy.deepcopy(_ATOMS)
        new_atoms["operators"] = ["lesser_of"]
        f = {"kind": "CLAUSE_FORMATTING_DIFF", "issuer": "ACME",
             "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(_ATOMS), "atoms_new": new_atoms,
             "impact_usd": 5_000_000.0, "rel_delta": 0.04}
        self.assertIn("partial_atom_overlap", ambiguous_reasons(f))
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)


class TestDiffFinalShapes(unittest.TestCase):
    def test_diff_atoms_lists_dedupe_and_raw_excluded_calls0(self):
        # DIFF-final: lists with duplicates + respelled raw ("15%" vs "15.0%").
        bound_old = {"value": 15.0, "unit": "%", "currency": None, "raw": "15%", "operator": ">="}
        bound_new = {"value": 15.0, "unit": "%", "currency": None, "raw": "15.0%", "operator": ">="}
        f = {"kind": "CLAUSE_FORMATTING_DIFF", "issuer": "ACME",
             "old_label": "Cap (a)", "new_label": "Cap (i)",
             "atoms_old": {"bounds": [bound_old], "operators": [">="], "crossrefs": ["section 4.2(a)"]},
             "atoms_new": {"bounds": [bound_new, dict(bound_new)], "operators": [">=", ">="],
                           "crossrefs": ["section 4.2(a)", "section 4.2(a)"]}}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_FORMATTING)

    def test_diff_cosmetic_suggestion_verified_not_adopted(self):
        # gate_confirmed=False + suggested outcome: deterministic checks decide.
        atoms = {"bounds": [{"value": 25.0, "unit": "%", "currency": None, "raw": "25%", "operator": ">="}],
                 "operators": ["greater_of"], "crossrefs": ["section 4.2"]}
        f = {"kind": "COSMETIC_RENAME", "classification": "COSMETIC_RENAME",
             "gate_confirmed": False, "suggested_gate_outcome": "SUPPRESS_COSMETIC",
             "issuer": "ACME", "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(atoms), "atoms_new": copy.deepcopy(atoms)}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        # Not adopted (SUPPRESS_COSMETIC) and COSMETIC_RENAME is never
        # R3-eligible: equal atoms do not formatting-suppress it; the
        # ambiguous middle escalates to the (fake) model instead.
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)
        # Differing atoms + suggestion only -> NOT suppressed on suggestion alone.
        new_atoms = copy.deepcopy(atoms)
        new_atoms["bounds"] = [{"value": 30.0, "unit": "%", "currency": None, "raw": "30%", "operator": ">="}]
        f2 = {**f, "atoms_new": new_atoms, "kind": "DEFINITION_REMOVED",
              "impact_usd": 5_000_000.0, "rel_delta": 0.05}
        tri = triage_finding(f2)
        self.assertNotIn(tri["outcome"], (SUPPRESS_COSMETIC, SUPPRESS_FORMATTING))

    def test_diff_ambiguous_rename_candidate_escalates(self):
        f = {"kind": "DEFINITION_REMOVED", "issuer": "ACME", "old_term": "Old Cap",
             "impact_usd": 5_000_000.0, "rel_delta": 0.05,
             "rename_candidates": [{"old_term": "Old Cap", "new_term": "New Cap",
                                    "classification": "AMBIGUOUS_RENAME",
                                    "shared_bounds": [{"value": 25.0, "unit": "%",
                                                       "currency": None, "raw": "25%",
                                                       "operator": ">="}]}]}
        self.assertTrue(is_ambiguous_finding(f))
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)


class TestPeriodMismatch(unittest.TestCase):
    def test_period_6m_vs_9m_blocks_magnitude_only_calls0(self):
        f = _ambiguous(kind="ADJUSTMENT_MAGNITUDE_SURGE", status="ADJUSTMENT_MAGNITUDE_SURGE",
                       period_duration_old="6M", period_duration_new="9M")
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], BLOCK_PERIOD_MISMATCH_MAGNITUDE)
        self.assertTrue(out["magnitude_blocked"])

    def test_period_6m_same_duration_not_blocked(self):
        f = _ambiguous(kind="ADJUSTMENT_MAGNITUDE_SURGE", status="ADJUSTMENT_MAGNITUDE_SURGE",
                       period_duration_old="6M", period_duration_new="6M")
        tri = triage_finding(f)
        self.assertFalse(tri["magnitude_blocked"])
        self.assertNotEqual(tri["outcome"], BLOCK_PERIOD_MISMATCH_MAGNITUDE)

    def test_period_unknown_blocks_magnitude_never_assumes_match(self):
        f = _ambiguous(kind="ADJUSTMENT_MAGNITUDE_SURGE", status="ADJUSTMENT_MAGNITUDE_SURGE",
                       period_duration_old="UNKNOWN", period_duration_new="9M")
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], BLOCK_PERIOD_MISMATCH_MAGNITUDE)

    def test_period_structural_finding_not_blanket_blocked(self):
        f = _ambiguous(kind="ADDED_ADJUSTMENT", status="ADDED_ADJUSTMENT",
                       period_duration_old="3M", period_duration_new="9M")
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)
        self.assertTrue(out["magnitude_blocked"])
        self.assertTrue(out["confirmation"]["magnitude_blocked"])

    def test_period_lowercase_normalized(self):
        self.assertEqual(normalize_duration("6m"), "6M")
        self.assertEqual(normalize_duration("nine months"), "9M")
        self.assertEqual(normalize_duration("3-month"), "3M")
        self.assertEqual(normalize_duration("full year"), "FY")
        self.assertEqual(normalize_duration("not-a-period"), "UNKNOWN")
        f = _ambiguous(period_duration_old="6m", period_duration_new="6M")
        self.assertFalse(triage_finding(f)["magnitude_blocked"])


class TestGenuineNotOverSuppressed(unittest.TestCase):
    def test_genuine_drift_not_over_suppressed(self):
        f = _ambiguous(new_label="New restructuring reserve")
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertEqual(out["gate_outcome"], CONFIRMED_GENUINE_DRIFT)
        self.assertNotIn("cosmetic_rename", out)

    def test_same_label_certain_drift_passes_through_untouched(self):
        f = _ambiguous(new_label="Restructuring costs")
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertNotIn("confirmation", out)
        self.assertEqual(out["old_value"], f["old_value"])


class TestGateMechanics(unittest.TestCase):
    def test_disabled_default_zero_calls(self):
        fake = FakeChat()
        with patch("qleric.lm.chat") as mock_chat:
            res = confirm_ambiguous_findings([_ambiguous()])  # disabled, no transport
        mock_chat.assert_not_called()
        self.assertEqual(fake.calls, 0)
        self.assertEqual(res["report"]["status"], "disabled")
        self.assertEqual(res["report"]["calls"], 0)
        self.assertEqual(res["report"]["estimated_cost_usd"], 0.0)
        self.assertEqual(res["findings"][0]["gate_outcome"], "UNCONFIRMED")

    def test_no_key_clean_zero(self):
        with patch("qleric.lm.has_key", return_value=False), \
                patch("qleric.lm.chat") as mock_chat:
            res = confirm_ambiguous_findings([_ambiguous()], config=ConfirmConfig(enabled=True))
        mock_chat.assert_not_called()
        self.assertEqual(res["report"]["status"], "no_key")
        self.assertEqual(res["report"]["calls"], 0)
        self.assertEqual(res["findings"][0]["confirmation"]["source"], "no_key")

    def test_budget_tiny_blocks_all_calls(self):
        fake = FakeChat()
        res = _run([_ambiguous()], fake, max_cost_usd=1e-9)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(res["findings"][0]["confirmation"]["source"], "budget")
        self.assertEqual(res["report"]["estimated_cost_usd"], 0.0)

    def test_call_cap_and_per_issuer_budget(self):
        same = [_ambiguous(), _ambiguous(), _ambiguous()]
        fake = FakeChat()
        res = _run(same, fake, max_calls=1)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(res["report"]["per_issuer"]["ACME"]["calls"], 1)
        two = [_ambiguous(issuer="AAA"), _ambiguous(issuer="BBB")]
        fake2 = FakeChat()
        res2 = _run(two, fake2, max_calls=1)
        self.assertEqual(fake2.calls, 2)
        self.assertLessEqual(res2["report"]["estimated_cost_usd"], res2["report"]["budget_usd_per_issuer"] * 2)

    def test_invalid_and_error_responses_fail_closed(self):
        for fake in (FakeChat(raw={}), FakeChat(raw={"verdict": "MAYBE", "reason": "x"}),
                     FakeChat(raw="not-a-dict"), FakeChat(exc=RuntimeError("boom")),
                     FakeChat(verdict="UNCERTAIN", reason="cannot tell")):
            f = _ambiguous()
            out = _run([f], fake)["findings"][0]
            self.assertEqual(fake.calls, 1)
            self.assertEqual(out["gate_outcome"], "UNCONFIRMED")
            self.assertEqual(out["old_value"], f["old_value"])  # evidence preserved
            self.assertNotIn("cosmetic_rename", out)

    def test_inputs_not_mutated(self):
        f = _ambiguous(old={"row_label": "Restructuring costs", "scaled_value": 14_200_000.0,
                            "period_key": "2023"},
                       new={"row_label": "Restructuring and related charges",
                            "scaled_value": 20_000_000.0, "period_key": "2024"})
        snapshot = copy.deepcopy(f)
        _run([f], FakeChat())
        self.assertEqual(f, snapshot)

    def test_producer_flag_and_optout(self):
        flagged = _ambiguous(new_label="Restructuring costs", ambiguous=True,
                              impact_usd_abs=5_800_000.0, pct_of_headline=2.0)
        self.assertTrue(is_ambiguous_finding(flagged))
        optout = _ambiguous(ambiguous=False)
        self.assertFalse(is_ambiguous_finding(optout))
        fake = FakeChat()
        out = _run([optout], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertNotIn("confirmation", out)

    def test_explained_passthrough_and_producer_cosmetic_adopted(self):
        explained = _ambiguous(kind="EXPLAINED_RESTABEMENT".replace("TAB", "TA"))
        fake = FakeChat()
        out = _run([explained], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertNotIn("confirmation", out)
        cosmetic = _ambiguous(kind="COSMETIC_RENAME", status="COSMETIC_RENAME")
        out2 = _run([cosmetic], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out2["gate_outcome"], SUPPRESS_COSMETIC)
        amb = _ambiguous(classification="COSMETIC_RENAME_AMBIGUOUS")
        self.assertTrue(is_ambiguous_finding(amb))

    def test_drift_alias_fields_consumed(self):
        f = {"kind": "COSMETIC_RENAME", "issuer": "ACME",
             "old_label": "Restructuring costs",
             "new_label": "Restructuring and related charges",
             "prior_period_values": [14_200_000.0, 20_000_000.0],
             "impact_usd": -5_800_000.0, "impact_usd_abs": 5_800_000.0,
             "abs_delta_usd": 5_800_000.0, "pct_of_headline": 2.0,
             "headline_value_old": 290_000_000.0,
             "period_duration_old": "FY", "period_duration_new": "FY",
             "atoms_old": {"bounds": [{"cap_usd": 25_000_000.0}], "operators": ["+"],
                           "crossrefs": ["1"]},
             "atoms_new": {"bounds": [{"cap_usd": 25_000_000.0}], "operators": ["+"],
                           "crossrefs": ["1"]}}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertIn(out["gate_outcome"], (SUPPRESS_COSMETIC, SUPPRESS_FORMATTING))

    def test_diff_no_headline_no_duration_passthrough(self):
        # 45.2 stream: no headline, no durations -> pass-through, never blocked.
        f = {"kind": "DEFINED_TERM_DRIFT", "issuer": "ACME",
             "old_label": "Consolidated EBITDA", "new_label": "Consolidated EBITDA",
             "impact_usd": 5_000_000.0, "rel_delta": 0.05,
             "atoms_old": {"bounds": [{"value": 25.0, "unit": "%", "operator": ">="}],
                           "operators": ["greater_of"], "crossrefs": ["section 4.2"]},
             "atoms_new": {"bounds": [{"value": 30.0, "unit": "%", "operator": ">="}],
                           "operators": ["greater_of"], "crossrefs": ["section 4.2"]}}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertNotIn("confirmation", out)
        self.assertFalse(out.get("magnitude_blocked", False))


class TestRankerIntegration(unittest.TestCase):
    def test_ranker_suppresses_gate_outcomes(self):
        cosmetic = _ambiguous(new_value=14_200_000.0, impact_usd_abs=0.0, pct_of_headline=0.0,
                              rename_candidates=[{"label": "Restructuring costs",
                                                  "value": 14_200_000.0, "period": "2023"}])
        genuine = _ambiguous(issuer="BBB", row_key="genuine line")
        fake = FakeChat()
        gated = _run([cosmetic, genuine], fake)["findings"]
        ranked = rank_findings(gated, include_suppressed=True)
        by_outcome = {r.get("gate_outcome"): r for r in ranked}
        self.assertEqual(by_outcome[SUPPRESS_COSMETIC]["suppression_reason"], "COSMETIC_RENAME")
        self.assertTrue(by_outcome[SUPPRESS_COSMETIC]["suppressed"])
        self.assertFalse(by_outcome[CONFIRMED_GENUINE_DRIFT]["suppressed"])


_EMITTED_451_KINDS = ("ADDED_ADJUSTMENT", "DROPPED_ADJUSTMENT", "SIGN_FLIP", "CAP_WIDENED",
                      "ADJUSTMENT_MAGNITUDE_SURGE", "COSMETIC_RENAME", "COSMETIC_RENAME_AMBIGUOUS")


class TestArbitrationFixes(unittest.TestCase):
    def _equal_atoms(self):
        return {"bounds": [{"value": 5.0, "unit": "%", "currency": None, "operator": ">="}],
                "operators": ["greater_of"], "crossrefs": ["section 4.2"],
                "components": [{"row_key": "net income", "sign": "+", "value": 100.0}]}

    def test_r3_tripwire_formula_kinds_never_suppress(self):
        for kind in _EMITTED_451_KINDS:
            f = {"kind": kind, "issuer": "ACME", "old_label": "A", "new_label": "B",
                 "atoms_old": copy.deepcopy(self._equal_atoms()),
                 "atoms_new": copy.deepcopy(self._equal_atoms()),
                 "impact_usd_abs": 5_800_000.0, "pct_of_headline": 2.0}
            self.assertNotEqual(triage_finding(f)["outcome"], SUPPRESS_FORMATTING, kind)

    def test_components_difference_blocks_formatting_suppress(self):
        new_atoms = copy.deepcopy(self._equal_atoms())
        new_atoms["components"] = [{"row_key": "net income", "sign": "+", "value": 100.0},
                                    {"row_key": "stock comp", "sign": "+", "value": 12.0}]
        f = {"kind": "CLAUSE_FORMATTING_DIFF", "issuer": "ACME",
             "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(self._equal_atoms()), "atoms_new": new_atoms}
        self.assertNotEqual(triage_finding(f)["outcome"], SUPPRESS_FORMATTING)

    def test_components_only_atoms_equal_suppresses_formatting(self):
        atoms = {"bounds": [], "operators": [], "crossrefs": [],
                 "components": [{"row_key": "net income", "sign": "+", "value": 100.0}]}
        f = {"kind": "CLAUSE_FORMATTING_DIFF", "issuer": "ACME",
             "old_label": "EBITDA (a)", "new_label": "EBITDA (i)",
             "atoms_old": copy.deepcopy(atoms), "atoms_new": copy.deepcopy(atoms)}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_FORMATTING)

    def test_shared_bounds_partial_ambiguous_escalates_not_cosmetic(self):
        f = {"kind": "DEFINITION_REMOVED", "issuer": "ACME",
             "old_term": "Legacy Cap", "new_term": "Modern Cap",
             "impact_usd": 5_000_000.0, "rel_delta": 0.05,
             "atoms_old": {"bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="}],
                           "operators": ["<="], "crossrefs": []},
             "atoms_new": {"bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="},
                                      {"value": 22.0, "unit": "%", "currency": None, "raw": "22%", "operator": "<="}],
                           "operators": ["<="], "crossrefs": []},
             "shared_bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="}],
             "rename_candidates": [{"old_term": "Legacy Cap", "new_term": "Modern Cap",
                                    "classification": "AMBIGUOUS_RENAME",
                                    "shared_bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="}]}]}
        tri = triage_finding(f)
        self.assertEqual(tri["outcome"], ESCALATE_NEURAL)
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 1)
        self.assertNotEqual(out["gate_outcome"], SUPPRESS_COSMETIC)

    def test_shared_bounds_full_identity_suppresses_cosmetic(self):
        atoms = {"bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="}],
                 "operators": ["<="], "crossrefs": []}
        f = {"kind": "SILENT_DRIFT", "issuer": "ACME",
             "old_label": "Legacy Cap", "new_label": "Modern Cap",
             "old_value": 7_000_000.0, "new_value": 9_000_000.0,
             "impact_usd_abs": 2_000_000.0, "pct_of_headline": 2.0,
             "period_old": "2023", "period_new": "2024",
             "atoms_old": copy.deepcopy(atoms), "atoms_new": copy.deepcopy(atoms),
             "shared_bounds": [{"value": 7_000_000.0, "unit": None, "currency": "USD", "raw": "$7M", "operator": "<="}]}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_COSMETIC)

    def test_floors_max_semantics_boundaries(self):
        def tiny(stamp=None):
            f = {"kind": "ADDED_ADJUSTMENT", "issuer": "ACME",
                 "old_label": "Other", "new_label": "Other",
                 "old_value": 0.0, "new_value": 30_000.0,
                 "impact_usd_abs": 30_000.0, "headline_value": 1_130_000.0}
            if stamp is not None:
                f["thresholds"] = stamp
            return f
        # producer-0 + cfg default (100k) -> effective 100k -> SUPPRESS ($30k/2.65%)
        f0 = tiny({"min_abs_usd": 0.0, "min_rel_impact_pct": 1.0, "semantics": "AND"})
        self.assertEqual(triage_finding(f0)["outcome"], SUPPRESS_IMMATERIAL)
        # both-defaults anchor: no stamp -> canonical default governs -> SUPPRESS
        self.assertEqual(triage_finding(tiny())["outcome"], SUPPRESS_IMMATERIAL)
        # producer-0 + cfg=0 -> effective 0 -> abs leg passes (rel met) -> no suppress
        tri = triage_finding(f0, config=ConfirmConfig(enabled=True, min_abs_usd=0.0,
                                                       min_rel_impact_pct=0.0))
        self.assertNotEqual(tri["outcome"], SUPPRESS_IMMATERIAL)
        # producer-200k + cfg-100k -> effective 200k governs: $150k is near-band
        big = tiny({"min_abs_usd": 200_000.0, "min_rel_impact_pct": 1.0, "semantics": "AND"})
        big["new_value"] = 150_000.0
        big["impact_usd_abs"] = 150_000.0
        tri2 = triage_finding(big)
        self.assertEqual(tri2["outcome"], ESCALATE_NEURAL)
        self.assertIn("near_floor", tri2["reasons"])

    def test_exclusion_equal_atoms_not_formatting_suppressed(self):
        atoms = {"bounds": [{"value": 5_000_000.0, "unit": "money", "currency": "USD", "raw": "$5,000,000", "operator": "<="}],
                 "operators": ["<="], "crossrefs": []}
        f = {"kind": "EXCLUSION_COUNT_CHANGED", "issuer": "ACME",
             "old_label": "Basket", "new_label": "Basket",
             "atoms_old": copy.deepcopy(atoms), "atoms_new": copy.deepcopy(atoms),
             "impact_usd": 5_000_000.0, "rel_delta": 0.05}
        self.assertNotEqual(triage_finding(f)["outcome"], SUPPRESS_FORMATTING)

    def test_insufficient_atoms_candidate_escalates(self):
        f = {"kind": "DEFINITION_REMOVED", "issuer": "ACME", "old_term": "Old Cap",
             "impact_usd": 5_000_000.0, "rel_delta": 0.05,
             "rename_candidates": [{"old_term": "Old Cap", "new_term": "New Cap",
                                    "classification": "AMBIGUOUS_RENAME",
                                    "reason": "insufficient_atoms"}]}
        self.assertTrue(is_ambiguous_finding(f))


class TestSingleXrefCosmetic(unittest.TestCase):
    def test_single_xref_twin_suppresses_cosmetic_via_full_identity(self):
        # pkg05-style: only a (non-boilerplate) cross-ref shared; producer
        # record carries gate_confirmed=False — gate verifies full atom
        # identity itself and suppresses cosmetic at $0.
        atoms = {"bounds": [], "operators": [], "crossrefs": ["section 4.1"]}
        f = {"kind": "COSMETIC_RENAME", "classification": "COSMETIC_RENAME",
             "gate_confirmed": False, "suggested_gate_outcome": "SUPPRESS_COSMETIC",
             "issuer": "ACME", "old_term": "Basket", "new_term": "Basket Renamed",
             "atoms_old": copy.deepcopy(atoms), "atoms_new": copy.deepcopy(atoms),
             "shared_bounds": [],
             "rename_candidates": [{"old_term": "Basket", "new_term": "Basket Renamed",
                                    "classification": "COSMETIC_RENAME", "shared_bounds": []}]}
        fake = FakeChat()
        out = _run([f], fake)["findings"][0]
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out["gate_outcome"], SUPPRESS_COSMETIC)


class TestScannerE2E(unittest.TestCase):
    def test_leg44_aligned_rename_escalates_revenue_passes(self):
        a = _scan_doc([("Revenue", "1,000,000,000", "900,000,000"),
                       ("Restructuring costs", "14,200,000", "12,000,000")], ("2023", "2022"))
        b = _scan_doc([("Revenue", "1,200,000,000", "1,100,000,000"),
                       ("Restructuring and related charges", "20,000,000", "22,000,000")], ("2024", "2023"))
        scan = scan_comparative_drift([a, b], align_renamed=True)
        self.assertTrue(scan["alias_map"])  # aligner linked the renamed stub
        gated = _run(scan["findings"], FakeChat())["findings"]
        by_row = {}
        for g in gated:
            by_row.setdefault(g["row_key"], []).append(g)
        renamed = [g for g in gated if g["new"]["row_label"] != g["old"]["row_label"]]
        same = [g for g in gated if g["new"]["row_label"] == g["old"]["row_label"]]
        self.assertTrue(renamed)
        for g in renamed:
            self.assertEqual(g["gate_outcome"], CONFIRMED_GENUINE_DRIFT)
        for g in same:
            self.assertNotIn("confirmation", g)


class TestLatencyAndConfig(unittest.TestCase):
    def test_deterministic_path_latency(self):
        fixtures = [_ambiguous(),
                    _ambiguous(new_label="Restructuring costs"),
                    {"kind": "DEFINED_TERM_DRIFT", "atoms_old": _ATOMS, "atoms_new": copy.deepcopy(_ATOMS)}]
        times = []
        for _ in range(60):
            for f in fixtures:
                t0 = time.perf_counter()
                triage_finding(f)
                times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        median = times[len(times) // 2]
        self.assertLess(median, 10.0)  # ms per triage; $0 path budget is <100ms/pair

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ConfirmConfig(max_cost_usd=-1.0)
        with self.assertRaises(ValueError):
            ConfirmConfig(min_rel_impact_pct=-0.5)
        with self.assertRaises(TypeError):
            confirm_ambiguous_findings([], bogus_field=1)


if __name__ == "__main__":
    unittest.main()
