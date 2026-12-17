"""v8 Slice 4 cold-start suite: indenture sharding + live stack compilation.

Default run (hermetic, $0): shard discovery over the 4 pinned EDGAR debt
stacks in ``evals/edgar_corpus_manifest.json`` (cache at
``/tmp/qleric_edgar_cache``; SKIP when absent) — indenture covenant
categories and Article 9 amendment shards must be discovered.

``--live``: priced end-to-end compile of every bank + indenture document
in the 4 stacks via ``compile_sharded_from_docs``, assembly into one
``IssuerState`` per stack, then $0 ``stack`` / ``consent`` / ``amend``
stress queries timed locally (``amend`` targets the same $100M as
``stack``; ``ok`` gates the query, ``verified``/``feasible`` are logged).
Exit bars: >=90% shard convergence, 0 fabrications / double-counts in
merged diagnostics, stack query < 15 ms, all three queries ok.

Usage:
  python3 evals/eval_v8_coldstart.py            # hermetic, $0
  python3 evals/eval_v8_coldstart.py --live     # hermetic + priced live
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LIVE = "--live" in sys.argv
RESULTS: list[tuple[str, str, bool, str]] = []
FAB_CODES = ("UNGROUNDED_ASSUMPTION", "UNGROUNDED_VERBATIM", "UNGROUNDED_LEAF",
             "UNGROUNDED_TABLE_REF", "UNGROUNDED_CONST", "CONST_CHEATING", "STRUCK_VERBATIM")
INSTRUMENT_ROLES = ("credit_agreement", "senior_notes_indenture",
                    "convertible_indenture", "base_indenture",
                    "supplemental_indenture", "officers_certificate")


def rec(group: str, name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((group, name, bool(ok), detail))
    if not ok:
        print(f"  [FAIL] {group}/{name}: {detail}")


def _cache() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))


def _stacks() -> list[dict[str, Any]]:
    man = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json")
                     .read_text(encoding="utf-8"))
    return list(man.get("debt_stacks") or [])


def _cache_path(cache: Path, url: str) -> Path:
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _load_doc(cache: Path, url: str):
    from qleric import parse

    fp = _cache_path(cache, url)
    if not fp.is_file():
        return None
    return parse(fp.read_bytes(), "html")


def _run_hermetic() -> None:
    from qleric.synth.dossier import discover_covenant_shards

    cache = _cache()
    if not cache.is_dir():
        rec("hermetic", "discovery", True, "SKIP cache absent")
        return
    for stack in _stacks():
        ticker = str(stack["issuer"].get("ticker") or "?")
        found_cov = found_amend = False
        for d in stack["documents"]:
            if d["role"] == "periodic_report":
                continue
            doc = _load_doc(cache, d["url"])
            if doc is None:
                continue
            shards = discover_covenant_shards({ticker: doc})
            cats = {s["category"] for s in shards}
            if cats - {"amendments"}:
                found_cov = True
            if "amendments" in cats:
                found_amend = True
            print(f"  [disc] {ticker} {d['role']}: shards={len(shards)} "
                  f"cats={sorted(cats)}")
        rec("hermetic", f"{ticker}_covenant_shards", found_cov,
            "no covenant shards discovered")
        rec("hermetic", f"{ticker}_amendment_shards", found_amend,
            "no amendment shards discovered")


def _run_live() -> bool:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    from qleric import costs, lm
    from qleric.state import IssuerState
    from qleric.surface import _bind_program_statement_facts, compile_docs, stress_state
    from qleric.synth import compile_sharded_from_docs

    if not lm.has_key():
        rec("live", "provider_key", False, "no provider API key configured")
        return False
    cache = _cache()
    tot_shards = ok_shards = 0
    fabrications = double_counts = derived_total = 0
    spends: list[float] = []
    queries_ok = True

    for stack in _stacks():
        ticker = str(stack["issuer"].get("ticker") or "?")
        programs: dict[str, Any] = {}
        facts: dict[str, Any] = {}
        periodic_docs: dict[str, Any] = {}
        for d in stack["documents"]:
            if d["role"] == "periodic_report":
                pdoc = _load_doc(cache, d["url"])
                if pdoc is not None:
                    periodic_docs[f"{ticker}_{d['role']}"] = pdoc
                continue
            if d["role"] not in INSTRUMENT_ROLES:
                continue
            doc = _load_doc(cache, d["url"])
            if doc is None:
                rec("live", f"{ticker}_{d['role']}", False, "cache file missing")
                queries_ok = False
                continue
            query = ("Maximum permitted borrowing and covenant basket capacity"
                     if d["role"] == "credit_agreement" else
                     "Maximum permitted indebtedness, liens, restricted payments, "
                     "asset sales and amendment consent thresholds")
            c0 = float(costs.total().get("cost_usd") or 0.0)
            res = compile_sharded_from_docs({ticker: doc}, query,
                                            proposer_fn=None, max_cost_usd=0.05)
            spent = round(float(costs.total().get("cost_usd") or 0.0) - c0, 6)
            spends.append(spent)
            metas = res.meta.get("shards") or []
            ok_n = sum(1 for m in metas if m.get("rounds_ok"))
            tot_shards += len(metas)
            ok_shards += ok_n
            merged_codes = [str(x.get("code"))
                            for x in res.meta.get("merged_diagnostics") or []]
            fabrications += sum(1 for c in merged_codes if c in FAB_CODES)
            double_counts += sum(1 for c in merged_codes
                                 if c == "SUBLIMIT_DOUBLE_COUNT")
            d_n = len(getattr(res.program, "derived_fields", ()) or ())
            derived_total += d_n
            print(f"  [LIVE] {ticker}/{d['role']}: status={res.status} "
                  f"shards={ok_n}/{len(metas)} cost=${spent:.4f} "
                  f"gov={len(getattr(res.program, 'governance_rules', ()) or ())} "
                  f"derived={d_n}")
            if res.status == "COMPILED" and res.program is not None:
                pid = f"{ticker}_{d['role']}"
                programs[pid] = res.program.to_dict()
                for name, rec_ in (res.facts or {}).items():
                    facts.setdefault(str(name), rec_)
        if not programs:
            rec("live", f"{ticker}_compiled", False, "no instrument compiled")
            queries_ok = False
            continue
        if periodic_docs:
            st_dict = compile_docs(periodic_docs, issuer_id=ticker, no_llm=True)["state"]
            state = IssuerState.from_dict(st_dict)
            state.programs.update(programs)
            state.facts.update(facts)
            _bind_program_statement_facts(state)
        else:
            state = IssuerState.from_dict({
                "schema_version": "7.1", "programs": programs, "facts": facts})
        t0 = time.perf_counter()
        stack_out = stress_state(state, op="stack", target_amount=100_000_000.0)
        stack_ms = (time.perf_counter() - t0) * 1000.0
        gov_pids = [pid for pid, raw in programs.items()
                    if isinstance(raw, dict) and raw.get("governance_rules")]
        nogov_pids = [pid for pid in programs if pid not in gov_pids]
        changes = [{"program_id": pid, "kind": "payment_terms",
                    "tags": ["payment_terms", "cap_edit"]} for pid in gov_pids]
        t1 = time.perf_counter()
        consent_out = (stress_state(state, op="consent", proposed_changes=changes)
                       if changes else {"ok": False, "op": "consent",
                                        "errors": ["no governance_rules extracted in stack"]})
        consent_ms = (time.perf_counter() - t1) * 1000.0
        fail_closed_ok = True
        if nogov_pids:
            fc = stress_state(state, op="consent", proposed_changes=[{
                "program_id": nogov_pids[0], "kind": "payment_terms",
                "tags": ["payment_terms", "cap_edit"]}])
            fail_closed_ok = (not fc.get("ok") and any(
                "SOLVE_UNDERSPECIFIED" in str(e) for e in (fc.get("errors") or ())))
        t2 = time.perf_counter()
        amend_out = stress_state(state, op="amend", target_amount=100_000_000.0)
        amend_ms = (time.perf_counter() - t2) * 1000.0
        print(f"  [QUERY] {ticker}: stack ok={stack_out.get('ok')} "
              f"cap={stack_out.get('stack_max_capacity')} {stack_ms:.1f}ms | "
              f"consent ok={consent_out.get('ok')} gov_pids={len(gov_pids)} "
              f"max_pct={consent_out.get('max_threshold_pct')} "
              f"fail_closed={fail_closed_ok} {consent_ms:.1f}ms | "
              f"amend ok={amend_out.get('ok')} "
              f"verified={amend_out.get('verified')} "
              f"edits={amend_out.get('edit_count')} "
              f"new_cap={amend_out.get('new_stack_capacity')} {amend_ms:.1f}ms")
        rec("live", f"{ticker}_stack_query",
            bool(stack_out.get("ok")) and stack_ms < 15.0,
            f"ok={stack_out.get('ok')} ms={stack_ms:.1f} err={stack_out.get('errors')}")
        consent_ok = (bool(gov_pids) and bool(consent_out.get("ok"))
                      and consent_out.get("max_threshold_pct") is not None
                      and fail_closed_ok)
        rec("live", f"{ticker}_consent_query", consent_ok,
            f"ok={consent_out.get('ok')} gov_pids={len(gov_pids)} "
            f"max_pct={consent_out.get('max_threshold_pct')} "
            f"fail_closed={fail_closed_ok} err={consent_out.get('errors')}")
        rec("live", f"{ticker}_amend_query",
            bool(amend_out.get("ok")),
            f"ok={amend_out.get('ok')} verified={amend_out.get('verified')} "
            f"feasible={amend_out.get('feasible')} "
            f"edits={amend_out.get('edit_count')} ms={amend_ms:.1f} "
            f"err={amend_out.get('errors')} reason={amend_out.get('reason')}")
        queries_ok = (queries_ok and bool(stack_out.get("ok"))
                      and stack_ms < 15.0 and consent_ok
                      and bool(amend_out.get("ok")))

    conv = (ok_shards / tot_shards) if tot_shards else 0.0
    print(f"LIVE: shards={ok_shards}/{tot_shards} ({conv:.3f}) "
          f"derived={derived_total} fabrications={fabrications} double_counts={double_counts} "
          f"spends={spends}")
    rec("live", "convergence_90", tot_shards > 0 and conv >= 0.90,
        f"conv={conv:.3f} ({ok_shards}/{tot_shards})")
    rec("live", "no_fabrications", fabrications == 0, f"fabrications={fabrications}")
    rec("live", "no_double_counts", double_counts == 0,
        f"double_counts={double_counts}")
    return queries_ok and conv >= 0.90 and fabrications == 0 and double_counts == 0


def main() -> int:
    _run_hermetic()
    n = len(RESULTS)
    passed = sum(1 for _g, _n, ok, _d in RESULTS if ok)
    acc = passed / n if n else 0.0
    print(f"V8_COLDSTART_SUITE n={n} ok={passed} acc={acc:.4f} cost=$0 (hermetic)")
    ok_all = n >= 8 and passed == n
    if LIVE:
        ok_all = _run_live() and ok_all
    print("VERDICT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
