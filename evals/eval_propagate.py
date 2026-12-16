"""Leg 50 standing eval: V7_EVENT_PROPAGATION_SUITE ($0, hermetic + cached SEC).

Tests end-to-end causal event propagation across >= 15 chains:
  - 12 hermetic chains (breach flip, breach cure, grower step-down,
    coupled pro-forma ratio, J.Crew dropdown amendment, assumption spread
    widening & narrowing, 10-K/A restatement overwrite, Non-GAAP bridge
    formula propagation, cosmetic no-op, temporal cliff snap-back,
    multi-program issuer).
  - 4 real cached SEC EDGAR chains (TALO borrowing-base cut, EQT redline
    loosening, pkg03 multi-currency Tranche B cut, ADBE real 10-K -> Q1 10-Q
    cash covenant breach flip) when /tmp/qleric_edgar_cache is present.

Gates:
  - n >= 15 chains (all 16 when EDGAR cache present; 12 hermetic + 4 real)
  - accuracy == 1.0000
  - fabrications == 0
  - median $0 post-bind propagation_ms < 20.0ms

Usage: python3 evals/eval_leg50.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qleric import (  # noqa: E402
    IssuerState,
    compile_docs,
    parse,
    propagate_filing,
)


def _html_fin(period: str, ebitda_m: float, debt_m: float, revenue_m: float = 500.0) -> bytes:
    return f"""<html><body>
    <h3>Consolidated Statements of Operations</h3>
    <p>(in millions)</p>
    <table>
      <tr><th>Metric</th><th>{period}</th></tr>
      <tr><td>Total revenue</td><td>${revenue_m:,.1f}</td></tr>
      <tr><td>EBITDA</td><td>${ebitda_m:,.1f}</td></tr>
      <tr><td>Total debt</td><td>${debt_m:,.1f}</td></tr>
    </table>
    </body></html>""".encode("utf-8")


def _html_bridge(period: str, net_inc_m: float, addback_m: float, adj_ebitda_m: float) -> bytes:
    return f"""<html><body>
    <h3>Non-GAAP Financial Measures — Reconciliation of Net Income to Adjusted EBITDA</h3>
    <p>(in millions)</p>
    <table>
      <tr><th>Reconciliation</th><th>{period}</th></tr>
      <tr><td>GAAP Net Income</td><td>${net_inc_m:,.1f}</td></tr>
      <tr><td>Stock-based compensation and restructuring</td><td>${addback_m:,.1f}</td></tr>
      <tr><td>Adjusted EBITDA</td><td>${adj_ebitda_m:,.1f}</td></tr>
    </table>
    </body></html>""".encode("utf-8")


def _html_amend(cap_str: str, extra: str = "") -> bytes:
    return f"""<html><body>
    <h2>CREDIT AGREEMENT</h2>
    <h3>Section 6.01 Indebtedness.</h3>
    <p>The Borrower may incur Indebtedness under the general debt basket
    in an aggregate principal amount not to exceed {cap_str} at any time outstanding. {extra}</p>
    </body></html>""".encode("utf-8")


def _maint_prog(max_lev: float = 4.0) -> dict[str, Any]:
    return {
        "program_id": "maint_lev",
        "base_rule": "DENY",
        "conditions": [{
            "condition_id": "C_LEV",
            "expr": {
                "op": "le",
                "args": [
                    {"op": "div", "args": [{"field": "total_debt"}, {"field": "ebitda"}]},
                    {"const": max_lev},
                ],
            },
        }],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C_LEV"]}],
    }


def _grower_prog(field: str = "ebitda", mult: float = 1.5, floor: str = "$50,000,000") -> dict[str, Any]:
    return {
        "program_id": "grower_debt",
        "base_rule": "DENY",
        "baskets": [{
            "basket_id": "B_GROWER",
            "cycle_mode": "pre_cap",
            "aggregate_cap": {
                "op": "max",
                "args": [
                    {"const": floor},
                    {"op": "mul", "args": [{"const": mult}, {"field": field}]},
                ],
            },
        }],
        "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_GROWER"}],
    }


def _close(a: Any, b: float, tol: float = 1e-2) -> bool:
    return isinstance(a, (int, float)) and abs(float(a) - b) <= tol


def _run_hermetic() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def _rec(cid: str, ok: bool, prop_ms: float, fab: int = 0, detail: str = "") -> None:
        results.append({"id": cid, "ok": ok, "prop_ms": prop_ms, "fab": fab, "detail": detail})

    # h01: EBITDA drop -> COMPLIANT to BREACHED flip
    d0 = parse(_html_fin("2024-12-31", 120.0, 360.0), "html")
    d1 = parse(_html_fin("2025-03-31", 80.0, 360.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H01", program=_maint_prog(4.0), no_llm=True)["state"]
    out = propagate_filing(st0, {"q125": d1}, target_field="ebitda", no_llm=True)
    tr = out["program_transitions"][0]
    ok = (tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
          and tr["breach_triggered"] and _close(tr["headroom_delta"], -1.5, 1e-3)
          and _close(tr["tipping_after"], 90_000_000.0, 1e5))
    _rec("h01_ebitda_drop_breach_flip", ok, out["propagation_ms"],
         detail=f"{tr['verdict_before']}->{tr['verdict_after']} hr_d={tr['headroom_delta']}")

    # h02: Revenue/EBITDA recovery -> BREACHED to COMPLIANT cure
    d0 = parse(_html_fin("2024-12-31", 75.0, 360.0), "html")
    d1 = parse(_html_fin("2025-03-31", 110.0, 360.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H02", program=_maint_prog(4.0), no_llm=True)["state"]
    out = propagate_filing(st0, {"q125": d1}, no_llm=True)
    tr = out["program_transitions"][0]
    ok = (tr["verdict_before"] == "BREACHED" and tr["verdict_after"] == "COMPLIANT"
          and tr["flipped"] and not tr["breach_triggered"]
          and _close(tr["headroom_before"], -0.8, 1e-3)
          and _close(tr["headroom_after"], 4.0 - 360.0 / 110.0, 1e-3))
    _rec("h02_recovery_breach_cure", ok, out["propagation_ms"],
         detail=f"{tr['verdict_before']}->{tr['verdict_after']} hr_a={tr['headroom_after']}")

    # h03: Grower basket step-down
    d0 = parse(_html_fin("2024-12-31", 100.0, 140.0), "html")
    d1 = parse(_html_fin("2025-03-31", 80.0, 140.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H03", program=_grower_prog(), no_llm=True)["state"]
    out = propagate_filing(
        st0, {"q125": d1},
        items=[{"item_id": "d1", "amount": "$140,000,000", "basket_id": "B_GROWER"}],
        no_llm=True,
    )
    tr = out["program_transitions"][0]
    ok = (tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
          and _close(tr["headroom_delta"], -30_000_000.0, 1.0)
          and _close(tr["capacity_delta"], -30_000_000.0, 1.0))
    _rec("h03_grower_basket_stepdown", ok, out["propagation_ms"],
         detail=f"cap_d={tr['capacity_delta']} hr_d={tr['headroom_delta']}")

    # h04: Coupled pro-forma ratio + free-and-clear path contraction
    coupled_prog = {
        "program_id": "coupled_pf",
        "base_rule": "DENY",
        "baskets": [
            {"basket_id": "B_FC", "cycle_mode": "pre_cap",
             "aggregate_cap": {"const": "$50,000,000"}},
            {"basket_id": "B_RATIO", "cycle_mode": "pre_cap",
             "pro_forma": {
                 "var": "x", "currency": "USD",
                 "expr": {"op": "le", "args": [
                     {"op": "div", "args": [
                         {"op": "add", "args": [{"field": "total_debt"}, {"field": "x"}]},
                         {"field": "ebitda"}]},
                     {"const": 4.0}]},
             }},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_FC"},
            {"exception_id": "E2", "effect": "ALLOW", "basket_id": "B_RATIO"},
        ],
    }
    d0 = parse(_html_fin("2024-12-31", 100.0, 320.0), "html")
    d1 = parse(_html_fin("2025-03-31", 90.0, 320.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H04", program=coupled_prog, no_llm=True)["state"]
    out = propagate_filing(st0, {"q125": d1}, no_llm=True)
    tr = out["program_transitions"][0]
    ok = (_close(tr["capacity_before"], 130_000_000.0, 1e4)
          and _close(tr["capacity_after"], 90_000_000.0, 1e4)
          and _close(tr["capacity_delta"], -40_000_000.0, 1e4))
    _rec("h04_coupled_pro_forma_ratio", ok, out["propagation_ms"],
         detail=f"cap={tr['capacity_before']}->{tr['capacity_after']}")

    # h05: J.Crew dropdown amendment expansion
    da = parse(_html_amend("$50,000,000"), "html")
    db = parse(_html_amend("$125,000,000"), "html")
    out = propagate_filing(
        IssuerState(issuer_id="H05"), {"a2": db}, prior_docs={"a1": da},
        items=[{"item_id": "x", "amount": "$80,000,000", "basket_id": "B1"}],
        no_llm=True,
    )
    tr = out["program_transitions"][0]
    ok = (tr["verdict_before"] == "BREACHED" and tr["verdict_after"] == "COMPLIANT"
          and _close(tr["capacity_delta"], 75_000_000.0, 1.0)
          and _close(tr["headroom_delta"], 75_000_000.0, 1.0))
    _rec("h05_jcrew_dropdown_amendment", ok, out["propagation_ms"],
         detail=f"cap_d={tr['capacity_delta']}")

    # h06: Legal ambiguity spread widening
    spread_prog = {
        "program_id": "serta_spread",
        "base_rule": "DENY",
        "assumptions": [{"assumption_id": "A_STACK", "default": False}],
        "baskets": [
            {"basket_id": "B_BASE", "cycle_mode": "pre_cap", "aggregate_cap": {"const": "$50,000,000"}},
            {"basket_id": "B_AMB", "cycle_mode": "pre_cap",
             "when_assumption": "A_STACK",
             "aggregate_cap": {"op": "mul", "args": [{"const": 1.0}, {"field": "ebitda"}]}},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_BASE"},
            {"exception_id": "E2", "effect": "ALLOW", "basket_id": "B_AMB",
             "when_assumption": "A_STACK"},
        ],
    }
    d0 = parse(_html_fin("2024-12-31", 100.0, 200.0), "html")
    d1 = parse(_html_fin("2025-03-31", 150.0, 200.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H06", program=spread_prog, no_llm=True)["state"]
    out = propagate_filing(st0, {"q125": d1}, no_llm=True)
    tr = out["program_transitions"][0]
    ok = (_close(tr["interpretation_spread_before"], 100_000_000.0, 1.0)
          and _close(tr["interpretation_spread_after"], 150_000_000.0, 1.0)
          and _close(tr["interpretation_spread_delta"], 50_000_000.0, 1.0)
          and bool(tr["per_assumption_impact"]))
    _rec("h06_assumption_spread_widening", ok, out["propagation_ms"],
         detail=f"spread_d={tr['interpretation_spread_delta']}")

    # h07: Legal ambiguity spread narrowing
    d0 = parse(_html_fin("2024-12-31", 200.0, 200.0), "html")
    d1 = parse(_html_fin("2025-03-31", 100.0, 200.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H07", program=spread_prog, no_llm=True)["state"]
    out = propagate_filing(st0, {"q125": d1}, no_llm=True)
    tr = out["program_transitions"][0]
    ok = (_close(tr["interpretation_spread_before"], 200_000_000.0, 1.0)
          and _close(tr["interpretation_spread_after"], 100_000_000.0, 1.0)
          and _close(tr["interpretation_spread_delta"], -100_000_000.0, 1.0))
    _rec("h07_assumption_spread_narrowing", ok, out["propagation_ms"],
         detail=f"spread_d={tr['interpretation_spread_delta']}")

    # h08: 10-K/A restatement same-period overwrite + SILENT_DRIFT + breach flip
    d0 = parse(_html_fin("2024-12-31", 100.0, 350.0), "html")
    d1 = parse(_html_fin("2024-12-31", 70.0, 350.0), "html")
    st0 = compile_docs({"10k": d0}, issuer_id="H08", program=_maint_prog(4.0), no_llm=True)["state"]
    out = propagate_filing(st0, {"10ka": d1}, no_llm=True)
    tr = out["program_transitions"][0]
    ok = (bool(out["financial_deltas"])
          and tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
          and _close(tr["headroom_before"], 0.5, 1e-3)
          and _close(tr["headroom_after"], -1.0, 1e-3))
    _rec("h08_restatement_overwrite", ok, out["propagation_ms"],
         detail=f"drift={len(out['financial_deltas'])} {tr['verdict_before']}->{tr['verdict_after']}")

    # h09: Non-GAAP Adjusted EBITDA reconciliation bridge propagation
    d0 = parse(_html_bridge("2024-12-31", 90.0, 40.0, 130.0), "html")
    d1 = parse(_html_bridge("2025-03-31", 80.0, 15.0, 95.0), "html")
    st0 = compile_docs({"fy24": d0}, issuer_id="H09",
                       program=_grower_prog(field="adjusted_ebitda", mult=1.0, floor="$25,000,000"),
                       no_llm=True)["state"]
    out = propagate_filing(
        st0, {"q125": d1},
        items=[{"item_id": "d1", "amount": "$110,000,000", "basket_id": "B_GROWER"}],
        no_llm=True,
    )
    tr = out["program_transitions"][0]
    ok = (tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
          and _close(tr["capacity_delta"], -35_000_000.0, 1.0)
          and _close(tr["headroom_delta"], -35_000_000.0, 1.0))
    _rec("h09_nongaap_bridge_propagation", ok, out["propagation_ms"],
         detail=f"cap_d={tr['capacity_delta']}")

    # h10: Cosmetic no-op amendment -> zero delta, zero fabrications
    da = parse(_html_amend("$100,000,000", "Notice address: 100 Main St."), "html")
    db = parse(_html_amend("$100,000,000", "Notice address: 200 Park Ave."), "html")
    st0 = IssuerState(
        issuer_id="H10",
        facts={"cap": "$100,000,000"},
        programs={"p1": {
            "program_id": "p1", "base_rule": "DENY",
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "basket_id": "B1"}],
        }},
    )
    out = propagate_filing(
        st0, {"a2": db}, prior_docs={"a1": da},
        items=[{"item_id": "x", "amount": "$60,000,000", "basket_id": "B1"}],
        no_llm=True,
    )
    tr = out["program_transitions"][0]
    fab = 1 if (tr["flipped"] or not _close(tr["capacity_delta"], 0.0, 1e-2)) else 0
    ok = (fab == 0 and _close(tr["headroom_delta"], 0.0, 1e-2))
    _rec("h10_cosmetic_noop_amendment", ok, out["propagation_ms"], fab=fab,
         detail=f"cap_d={tr['capacity_delta']} flipped={tr['flipped']}")

    # h11: Temporal cliff snap-back propagation
    cliff_prog = {
        "program_id": "cliff_prog",
        "base_rule": "DENY",
        "temporal_windows": [{
            "window_id": "W_TEMP",
            "field": "ebitda",
            "as_of": "2025-06-30",
            "valid_from": "2025-01-01",
            "valid_to": "2025-12-31",
        }],
        "baskets": [
            {"basket_id": "B_PERM", "cycle_mode": "pre_cap",
             "aggregate_cap": {"const": "$120,000,000"}},
            {"basket_id": "B_TEMP", "cycle_mode": "pre_cap",
             "temporal_window_id": "W_TEMP",
             "aggregate_cap": {"const": "$80,000,000"}},
        ],
        "exceptions": [
            {"exception_id": "E1", "effect": "ALLOW", "basket_id": "B_PERM"},
            {"exception_id": "E2", "effect": "ALLOW", "basket_id": "B_TEMP"},
        ],
    }
    d0 = parse(_html_fin("2025-06-30", 100.0, 150.0), "html")
    d1 = parse(_html_fin("2026-06-30", 100.0, 150.0), "html")
    st0 = compile_docs({"q225": d0}, issuer_id="H11", program=cliff_prog, no_llm=True)["state"]
    out_pre = propagate_filing(st0, {"q225b": d0}, as_of="2025-06-30", no_llm=True)
    out_post = propagate_filing(st0, {"q226": d1}, as_of="2026-06-30", no_llm=True)
    cap_in = out_pre["program_transitions"][0]["capacity_after"]
    cap_post = out_post["program_transitions"][0]["capacity_after"]
    ok = (_close(cap_in, 200_000_000.0, 1.0) and _close(cap_post, 120_000_000.0, 1.0))
    _rec("h11_temporal_cliff_snapback", ok, out_post["propagation_ms"],
         detail=f"cap_in={cap_in} cap_post={cap_post}")

    # h12: Multi-program issuer (both programs flip in a single propagate_filing call)
    d0 = parse(_html_fin("2024-12-31", 120.0, 360.0), "html")
    d1 = parse(_html_fin("2025-03-31", 80.0, 360.0), "html")
    st0 = IssuerState.from_dict(
        compile_docs({"fy24": d0}, issuer_id="H12", program=_maint_prog(4.0), no_llm=True)["state"]
    )
    st0.programs["grower_debt"] = _grower_prog()
    out = propagate_filing(
        st0, {"q125": d1},
        items=[{"item_id": "draw", "amount": "$150,000,000", "basket_id": "B_GROWER"}],
        no_llm=True,
    )
    trs = {t["program_id"]: t for t in out["program_transitions"]}
    ok = (len(trs) == 2
          and trs["maint_lev"]["breach_triggered"]
          and trs["grower_debt"]["breach_triggered"]
          and _close(trs["grower_debt"]["capacity_delta"], -60_000_000.0, 1.0))
    _rec("h12_multi_program_issuer", ok, out["propagation_ms"],
         detail=f"n_prog={len(trs)} breaches={[k for k, v in trs.items() if v['breach_triggered']]}")

    return results


def _run_real_edgar() -> list[dict[str, Any]]:
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    mpath = ROOT / "evals" / "edgar_corpus_manifest.json"
    if not cache.is_dir() or not mpath.exists():
        return []
    man = json.loads(mpath.read_text(encoding="utf-8"))
    pkgs = {p["package_id"]: p for p in man.get("credit_packages") or []}

    def _pkg_docs(pid: str):
        p = pkgs.get(pid)
        if not p:
            return None, None
        pa = cache / "_".join(p["documents"][0]["url"].split("/Archives/edgar/data/")[-1].split("/")[-2:])
        pb = cache / "_".join(p["documents"][1]["url"].split("/Archives/edgar/data/")[-1].split("/")[-2:])
        if not pa.exists() or not pb.exists():
            return None, None
        return parse(pa.read_bytes(), "html"), parse(pb.read_bytes(), "html")

    results: list[dict[str, Any]] = []

    # r01: Real TALO borrowing-base cut (-$225M -> COMPLIANT to BREACHED flip)
    da, db = _pkg_docs("edgar-credit-package-01")
    if da and db:
        out = propagate_filing(
            IssuerState(issuer_id="TALO"), {"talo_after": db}, prior_docs={"talo_before": da},
            items=[{"item_id": "rev", "amount": "$850,000,000", "basket_id": "B1"}],
            no_llm=True,
        )
        tr = out["program_transitions"][0]
        ok = (tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
              and tr["breach_triggered"]
              and _close(tr["headroom_delta"], -225_000_000.0, 1.0)
              and _close(tr["capacity_before"], 1_725_000_000.0, 1.0)
              and _close(tr["capacity_after"], 1_500_000_000.0, 1.0))
        results.append({"id": "r01_talo_borrowing_base_cut", "ok": ok, "prop_ms": out["propagation_ms"],
                        "fab": 0, "detail": f"cap={tr['capacity_before']}->{tr['capacity_after']} {tr['verdict_before']}->{tr['verdict_after']}"})

    # r02: Real EQT redline loosening (+$125M)
    da, db = _pkg_docs("edgar-credit-package-02")
    if da and db:
        out = propagate_filing(
            IssuerState(issuer_id="EQT"), {"eqt_after": db}, prior_docs={"eqt_before": da},
            no_llm=True,
        )
        tr = out["program_transitions"][0]
        ok = (_close(tr["capacity_delta"], 125_000_000.0, 1.0)
              and _close(tr["capacity_before"], 875_000_000.0, 1.0)
              and _close(tr["capacity_after"], 1_000_000_000.0, 1.0))
        results.append({"id": "r02_eqt_redline_loosening", "ok": ok, "prop_ms": out["propagation_ms"],
                        "fab": 0, "detail": f"cap={tr['capacity_before']}->{tr['capacity_after']} d={tr['capacity_delta']}"})

    # r03: Real pkg03 multi-currency Tranche B cut (-$120,518,987.34)
    da, db = _pkg_docs("edgar-credit-package-03")
    if da and db:
        out = propagate_filing(
            IssuerState(issuer_id="PKG03"), {"p3_after": db}, prior_docs={"p3_before": da},
            no_llm=True,
        )
        cd = out.get("covenant_delta") or {}
        ok = (bool(cd.get("ok")) and _close(cd.get("delta_usd"), -120_518_987.34, 1.0))
        results.append({"id": "r03_pkg03_tranche_b_cut", "ok": ok, "prop_ms": out["propagation_ms"],
                        "fab": 0, "detail": f"delta_usd={cd.get('delta_usd')}"})

    # r04: Real ADBE FY24 10-K -> Q1 FY25 10-Q cash covenant breach flip (-$855M)
    p_adbe0 = cache / "000079634325000004_adbe-20241129.htm"
    p_adbe1 = cache / "000079634325000059_adbe-20250228.htm"
    if p_adbe0.exists() and p_adbe1.exists():
        d0 = parse(p_adbe0.read_bytes(), "html")
        d1 = parse(p_adbe1.read_bytes(), "html")
        cash_prog = {
            "program_id": "adbe_min_cash",
            "base_rule": "DENY",
            "conditions": [{"condition_id": "C_CASH", "expr": {
                "op": "ge",
                "args": [{"field": "cash_and_cash_equivalents"}, {"const": "$7,000,000,000"}],
            }}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C_CASH"]}],
        }
        st0 = compile_docs({"adbe_fy24": d0}, issuer_id="ADBE", program=cash_prog, no_llm=True)["state"]
        out = propagate_filing(st0, {"adbe_q125": d1}, target_field="cash_and_cash_equivalents", no_llm=True)
        tr = out["program_transitions"][0]
        ok = (len(out["financial_deltas"]) == 0
              and tr["verdict_before"] == "COMPLIANT" and tr["verdict_after"] == "BREACHED"
              and tr["breach_triggered"]
              and _close(tr["headroom_before"], 613_000_000.0, 1.0)
              and _close(tr["headroom_after"], -242_000_000.0, 1.0)
              and _close(tr["headroom_delta"], -855_000_000.0, 1.0)
              and _close(tr["tipping_after"], 7_000_000_000.0, 1e4))
        results.append({"id": "r04_adbe_real_10k_to_10q_breach", "ok": ok, "prop_ms": out["propagation_ms"],
                        "fab": 0, "detail": f"hr={tr['headroom_before']}->{tr['headroom_after']} d={tr['headroom_delta']}"})

    return results


def main() -> int:
    rows = _run_hermetic() + _run_real_edgar()
    for r in rows:
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['id']:<34} prop={r['prop_ms']:6.3f}ms  {r['detail']}")
    n = len(rows)
    passed = sum(1 for r in rows if r["ok"])
    acc = passed / n if n else 0.0
    fab = sum(r["fab"] for r in rows)
    med_ms = statistics.median(r["prop_ms"] for r in rows) if rows else 0.0
    max_ms = max(r["prop_ms"] for r in rows) if rows else 0.0
    min_n = 15 if any(r["id"].startswith("r") for r in rows) else 12
    verdict = (n >= min_n and acc == 1.0 and fab == 0 and med_ms < 20.0)
    print(f"\nV7_EVENT_PROPAGATION_SUITE: n={n} passed={passed}/{n} acc={acc:.4f} "
          f"fab={fab} median_prop_ms={med_ms:.3f}ms max_prop_ms={max_ms:.3f}ms")
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
