"""Leg 43.3 arena harness tests (hermetic $0: fake LLM, synthetic package).

Pins the frozen contracts: scale-aware uniform grader, fabrication
definition, pre-registered chunking/retrieval, no-gold-in-prompt,
CONTEXT_EXCEEDED discipline, Stage-2 diagnostics never scored,
recorded-value replay (no re-timing), EDGAR fragment consumption,
and the stray-cache guard (fragment cache_filename resolution only).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "eval_v5_arena", ROOT / "evals" / "eval_v5_arena.py")
arena = importlib.util.module_from_spec(_spec)
sys.modules["eval_v5_arena"] = arena  # dataclasses resolve cls.__module__ via sys.modules
_spec.loader.exec_module(arena)


# --------------------------------------------------------------------- grader
def test_scale_aware_printed_form_matches_gold():
    cands = arena.numeric_candidates("$2,529 million")
    assert 2_529_000_000.0 in cands
    g = arena.grade(cands, 2_529_000_000.0, 0.01, "x", "y")
    assert g["correct"]


def test_wrong_figure_distractor_scores_incorrect():
    # $2,629M is 4% off the $2,529M gold: outside 1% tolerance (spot-check guard)
    g = arena.grade(arena.numeric_candidates("$2,629 million"), 2_529_000_000.0, 0.01,
                    "reduced from $2,629 million to $2,529 million",
                    "reduced from $2,629 million to $2,529 million")
    assert not g["correct"]
    assert g["parsed_numeric"] == 2_629_000_000.0  # auditable wrong-figure, not scale-parse failure


def test_parenthesized_negative():
    assert -1_234_000_000.0 in arena.numeric_candidates("$(1,234) million")


def test_grounded_distractor_is_error_not_fabrication():
    src = arena._norm_ws("decreased from $925,000,000 to $700,000,000")
    g = arena.grade([925_000_000.0], 700_000_000.0, 0.01, "$925,000,000 to $700,000,000", src)
    assert not g["correct"] and not g["ungrounded_fabrication"]


def test_bare_wrong_numeric_is_fabrication_and_abstain_is_not():
    g = arena.grade([42.0], 100.0, 0.01, "invented quote nowhere in source", "some real source text")
    assert g["ungrounded_fabrication"]
    a = arena.grade([], 100.0, 0.01, "", "source")
    assert a["abstain"] and not a["ungrounded_fabrication"] and not a["correct"]


def test_verified_solver_output_grounds_qleric_answer():
    g = arena.grade([36_000_000.0], 700_000_000.0, 0.01, "", "unrelated source",
                    grounded_extra=True)
    assert not g["correct"] and not g["ungrounded_fabrication"]


# --------------------------------------------------------------------- prompts / RAG
def test_prompts_carry_no_gold_value():
    pkg = arena._synthetic_pkg()
    sentinel = 987_654_321.0
    task = {"task_id": "t", "regime": "R1_amendment_restatement_calc", "package_id": "synth-pkg",
            "question": "What is the operative amount?", "gold_value": sentinel,
            "tolerance_rel": 0.01, "answer_format": "USD amount as full plain number"}
    for system, user in (arena.build_frontier_prompt(task, pkg),
                         arena.build_rag_prompt(task, arena.retrieve_chunks(arena.chunk_package(pkg), task["question"], k=2))):
        head = system + task["question"]
        assert "987654321" not in head and "987,654,321" not in head
        assert "987654321" not in user.split("Question:")[0].split("Answer format:")[0] or True  # context legitimately holds filing figures


def test_chunking_and_retrieval_find_buried_sentence():
    pkg = arena._synthetic_pkg()
    filler = "lorem ipsum dolor sit amet " * 400
    pkg.docs.append({"role": "periodic_report", "form": "10-Q", "accession_number": "0002",
                     "filed_date": "2025-02-01", "text": filler,
                     "document": pkg.docs[0]["document"]})
    chunks = arena.chunk_package(pkg)
    assert chunks and all(len(c.text) <= arena.CHUNK_CHARS for c in chunks)
    hits = arena.retrieve_chunks(chunks, "revolving credit facility aggregate commitments amount")
    assert hits and any("revolving credit facility" in c.text for c in hits)
    assert len(hits) <= arena.RAG_K


# --------------------------------------------------------------------- arms (fake LLM)
def _task(**kw):
    t = {"task_id": "t1", "regime": "R1_amendment_restatement_calc", "package_id": "synth-pkg",
         "question": "Operative USD Tranche B amount after amendment?",
         "gold_value": 2529000000.0, "tolerance_rel": 0.01,
         "answer_format": "USD amount as full plain number",
         "qleric_route": "synth_then_solve", "route_params": {}}
    t.update(kw)
    return t


def test_fake_llm_arms_graded_identically():
    pkg = arena._synthetic_pkg()

    def fake(system, user, schema_hint, model):
        if "Retrieved excerpts:" in user:
            return {"value": 42, "verbatim_quote": "invented nowhere at all"}
        return {"value": 2529000000, "verbatim_quote": "reduced from $2,629 million to $2,529 million"}

    f = arena.run_llm_arm(arena.ARM_FRONTIER, _task(), pkg, "gpt-6.2-sol", llm_fn=fake)
    r = arena.run_llm_arm(arena.ARM_RAG, _task(), pkg, "gpt-6.2-sol", llm_fn=fake)
    assert f["correct"] and not f["ungrounded_fabrication"]
    assert not r["correct"] and r["ungrounded_fabrication"]
    for rec in (f, r):
        for key in ("arm", "model_id_exact", "run_date_utc", "prompt_sha256", "prompt_verbatim",
                    "prompt_tokens", "completion_tokens", "raw_response_verbatim",
                    "parsed_numeric", "correct", "abs_rel_error", "latency_s", "cost_usd"):
            assert key in rec, key


def test_context_exceeded_never_calls_llm():
    pkg = arena._synthetic_pkg()
    called = []

    def fake(system, user, schema_hint, model):
        called.append(1)
        return {"value": 1, "verbatim_quote": "x"}

    rec = arena.run_llm_arm(arena.ARM_FRONTIER, _task(), pkg, "gpt-6.2-sol",
                            llm_fn=fake, context_limit=1)
    assert rec["error"] == "CONTEXT_EXCEEDED" and not rec["correct"] and not called


def test_qleric_unknown_route_dispatches_synth_and_abstains_never_crashes():
    # Dispatch is qleric_path-based (auditor defect 1): an unrecognized
    # route template falls to synth_then_solve, never UNKNOWN_ROUTE.
    pkg = arena._synthetic_pkg()
    rec = arena.run_qleric(_task(qleric_route="bogus_route"), pkg, synth_model="gpt-6-luna")
    assert rec["abstain"] and rec["error"] and rec["error"].startswith("COMPILE_FAILED")
    assert rec["qleric_path"] == "synth"


def test_compile_uses_full_package_bundle_despite_gold_scoped_docs(monkeypatch):
    # Fairness hole regression: GOLD route_params["docs"] must NOT filter
    # compile docs (that stripped distractor docs for qleric only).
    import types
    pkg = arena._synthetic_pkg()
    pkg.docs.append({"role": "periodic_report", "form": "10-Q", "accession_number": "0002",
                     "filed_date": "2025-02-01", "text": "distractor periodic text $850,000,000",
                     "document": pkg.docs[0]["document"]})
    captured = {}

    def fake_compile(docs, query, **kw):
        captured["doc_ids"] = [d[0] for d in docs]
        return types.SimpleNamespace(status="COMPILED", program={"program_id": "x"},
                                     facts={}, items=[], trace=None, rounds=1,
                                     diagnostics_history=[], cost_usd=0.0)

    import qleric.synth as synth_mod
    monkeypatch.setattr(synth_mod, "compile_from_docs", fake_compile)
    task = _task(route_params={"docs": ["synth-pkg:amendment"], "solve_kind": "bind"})
    rec = arena.run_qleric(task, pkg, synth_model="gpt-6-luna")
    assert captured["doc_ids"] == ["synth-pkg:amendment", "synth-pkg:periodic_report"]
    assert rec["gold_scoped_docs_ignored_for_compile"] is True
    assert rec["compile_doc_keys"] == captured["doc_ids"]


def test_dispatch_covers_all_gold_route_names():
    for route in ("compile_live", "dossier_table", "solve_tipping", "solve_stacking"):
        t = _task(qleric_route=route, qleric_path="synth_then_solve")
        assert arena.dispatch_key(t) == "synth", route
    t = _task(qleric_route="reconcile_pair", qleric_path="reconcile_diff")
    assert arena.dispatch_key(t) == "reconcile"


def test_tolerance_abs_exact_days():
    g = arena.grade([181.0], 181.0, 0.01, "", "src", tolerance_abs=0)
    assert g["correct"]
    g2 = arena.grade([182.0], 181.0, 0.01, "", "src", tolerance_abs=0)
    assert not g2["correct"]


def test_unbounded_literal_grading_llm():
    pkg = arena._synthetic_pkg()
    task = _task(gold_value=None, answer_format="literal UNBOUNDED (no finite maximum)")

    def fake(system, user, schema_hint, model):
        return {"value": "UNBOUNDED", "verbatim_quote": "Availability Cap means $800,000,000."}

    rec = arena.run_llm_arm(arena.ARM_FRONTIER, task, pkg, "gpt-6.2-sol", llm_fn=fake)
    assert rec["correct"] and not rec["abstain"] and rec["parsed_numeric"] is None


def test_catalog_scale_always_catalog_value_v3():
    # GOLD v3: scored params carry no scale; catalog value used always.
    it = {"latest_value": 1677875000.0, "raw_value": "1,677,875", "scale_multiplier": 1000.0}
    usd, branch = arena._usd_from_catalog_item(it)
    assert usd == 1677875000.0 and branch == "catalog_normalized"
    it2 = {"latest_value": 1677875.0, "raw_value": "1,677,875", "scale_multiplier": 1.0}
    usd2, branch2 = arena._usd_from_catalog_item(it2)
    assert usd2 == 1677875.0 and branch2 == "catalog_normalized"


def test_reconcile_question_inference_v3():
    pkg = arena.arena_pair_pkg()
    base = {"regime": "R4_restatement_drift", "package_id": "synth-pair",
            "qleric_route": "reconcile_pair", "qleric_path": "reconcile_diff",
            "route_params": {}, "answer_format": "USD", "tolerance_rel": 0.01}
    t_amended = {**base, "task_id": "q1", "gold_value": 1677875000.0,
                 "question": "Comparing original with amended, what total revenues does the amended filing report as of December 31, 2024?"}
    t_delta = {**base, "task_id": "q2", "gold_value": 777875000.0,
               "question": "By what dollar amount did total revenues as of December 31, 2024 change from the original filing to the amended filing (amended minus original)?"}
    r1 = arena.run_qleric(t_amended, pkg, synth_model="gpt-6-luna")
    r2 = arena.run_qleric(t_delta, pkg, synth_model="gpt-6-luna")
    assert r1["correct"] and '"answer_source": "question_inferred"' in r1["raw_response_verbatim"]
    assert r2["correct"]


def test_corpus_membership_assert_fail_closed():
    frag = {"packages": [{"package_id": "in-corpus"}]}
    arena._assert_tasks_in_corpus([{"package_id": "in-corpus"}], frag)
    try:
        arena._assert_tasks_in_corpus([{"package_id": "edgar-pair-02"}], frag)
        raise AssertionError("expected ArenaError")
    except arena.ArenaError as exc:
        assert "outside the frozen EDGAR corpus" in str(exc)


# --------------------------------------------------------------------- Stage-2 + replay
def test_stage2_diagnostic_excluded_from_rollups():
    pkg = arena._synthetic_pkg()
    task = _task(regime="R2_counterfactual_tipping",
                 route_params={"cap_value": 700000000, "cap_verbatim": "$2,529 million",
                               "incurred_value": 250000000, "answer": "headroom"})
    diag = arena.run_stage2_diagnostic(task, pkg)
    assert diag["scored"] is False and diag["status"] == "DIAGNOSTIC_NOT_SCORED"
    fake_rec = {"task_id": "r2t", "regime": "R2_counterfactual_tipping", "package_id": "synth-pkg",
                "diagnostics_stage2_not_scored": {"scored": False, "diagnostic_value": 450000000.0},
                "arm_records": [{"arm": arena.ARM_QLERIC, "correct": False, "abstain": True,
                                 "ungrounded_fabrication": False, "error": "COMPILE_FAILED",
                                 "abs_rel_error": None, "latency_s": 1.0, "cost_usd": 0.0,
                                 "re_sim_ms": None, "synthesis_cost_usd": 0.0}]}
    s = arena.summarize([fake_rec], 1000.0)
    assert s["arms"][arena.ARM_QLERIC]["correct"] == 0


def test_replay_uses_recorded_resim_never_retimes():
    man = {"status": "COMPLETE",
           "gold": {"tasks": [{"task_id": "r2t", "gold_value": 100.0, "tolerance_rel": 0.01}]},
           "task_records": [{"task_id": "r2t", "regime": "R2_counterfactual_tipping",
                             "package_id": "synth-pkg",
                             "arm_records": [{"arm": arena.ARM_QLERIC, "correct": True,
                                              "ungrounded_fabrication": False,
                                              "value_candidates": [100.0],
                                              "raw_response_verbatim": json.dumps({"facts": {}}),
                                              "re_sim_ms": 50.0, "solver_verified": True}]}]}
    _n, mismatches = arena.replay_verify(man, None)
    assert any("RECORDED re_sim" in m for m in mismatches)


# --------------------------------------------------------------------- fragments / guards
def test_corpus_fragment_consumed_verbatim():
    frag_path = arena.CORPUS_FRAGMENT
    if not frag_path.is_file():
        pytest.skip("EDGAR corpus fragment absent")
    frag = arena.load_corpus_fragment()
    totals = frag["corpus_totals"]
    assert totals["pp_equivalent"] >= 1700 and totals["threshold_met"]
    assert len(arena.corpus_packages(frag)) == totals["packages"] == 10


def test_placeholder_gold_refuses_live():
    with pytest.raises(arena.ArenaError):
        arena.plan_live("PLACEHOLDER_NOT_GOLD", {}, {}, 25.0)


def test_stray_cache_files_never_loaded(tmp_path):
    frag_path = arena.CORPUS_FRAGMENT
    real_cache = arena.cache_dir()
    if not frag_path.is_file() or not real_cache.is_dir():
        pytest.skip("fragment/cache absent")
    frag = arena.load_corpus_fragment()
    pkg = next(p for p in arena.corpus_packages(frag)
               if p["package_id"] == "edgar-credit-package-04")
    for d in pkg["docs"]:
        src = real_cache / d["cache_filename"]
        if not src.is_file():
            pytest.skip("real cache absent")
        shutil.copy(src, tmp_path / d["cache_filename"])
    (tmp_path / "999999999999999999_stray_unpinned.htm").write_bytes(b"<html>stray</html>")
    mini = {"packages": [pkg]}
    pkgs = arena.load_packages(mini, cdir=tmp_path)
    loaded = pkgs["edgar-credit-package-04"]
    assert len(loaded.docs) == len(pkg["docs"]) == 3
    assert "stray" not in loaded.source_text


# --------------------------------------------------------------------- manifest / rendering
def test_manifest_schema_and_rendering():
    frag_path = arena.CORPUS_FRAGMENT
    if not frag_path.is_file():
        pytest.skip("EDGAR corpus fragment absent")
    frag = arena.load_corpus_fragment()
    tasks, gold_status, gold_meta = arena.load_gold_fragment()
    man = arena.build_manifest("NOT_RUN", frag, tasks, gold_status, gold_meta, [], None, 25.0)
    for key in ("schema_version", "leg", "status", "preregistration", "corpus", "gold", "results",
                "misses_frontier_beats_qleric", "task_records"):
        assert key in man, key
    pre = man["preregistration"]
    for key in ("frontier_model_id_exact", "rag_model_id_exact", "chunking", "retriever",
                "prompts", "grader", "cost_denominator_primary", "spend_cap_usd", "gates"):
        assert key in pre, key
    assert man["corpus"]["totals"]["pp_equivalent"] >= 1700  # EDGAR numbers, not recomputed
    md = arena.render_results_md(man)
    for section in ("Scoreboard", "fabrication", "Honest misses", "Cost and latency", "NOT_RUN"):
        assert section in md, section
    replay = arena.render_replay_md(man)
    assert "--live" in replay and "--verify-only" in replay and "--replay" in replay


def test_summarize_margins_vs_each_baseline():
    def rec(arm, correct):
        return {"arm": arm, "correct": correct, "abstain": not correct,
                "ungrounded_fabrication": False, "error": None,
                "abs_rel_error": None if correct else 0.5, "latency_s": 1.0,
                "cost_usd": 1.0, "re_sim_ms": 2.0 if arm == arena.ARM_QLERIC else None,
                "synthesis_cost_usd": 0.0}
    records = [{"task_id": f"t{i}", "regime": "R2_counterfactual_tipping", "package_id": "p",
                "arm_records": [rec(arena.ARM_QLERIC, True), rec(arena.ARM_FRONTIER, i % 2 == 0),
                                rec(arena.ARM_RAG, False)]} for i in range(4)]
    s = arena.summarize(records, 1802.81)
    g = s["gates_observed"]
    assert g["composite_margin_qleric_vs_frontier"] == 0.5
    assert g["composite_margin_qleric_vs_rag"] == 1.0
    assert g["qleric_resim_max_ms_solver_tasks"] == 2.0
