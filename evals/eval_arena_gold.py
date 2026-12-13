"""Leg 43.2 gold fragment verifier (hermetic $0).

Checks artifacts/v5_frontier_arena/gold_fragment.json:
  * quotas (R1>=8 R2>=8 R3>=8 R4>=6, total>=30), unique ids, contract fields
  * every package_id in EDGAR frozen corpus (corpus_fragment.json packages)
  * leakage: no filing-derived digit form (gold/distractor/filing inputs,
    comma + plain variants) inside any question text
  * arithmetic recompute from recorded derivation inputs (Fractions):
    R2 formulas, R3 component sums, R4 printed x scale / deltas
  * R2 invariance re-run (B2): perturb first filing input (x1.01; +1 day
    for dates) -> gold must move; recorded invariance_check must match
  * cache-present: SHA-256 vs manifest + verbatim_quote findable in
    normalized parsed text (cache-absent docs SKIP-pass, Leg42 pattern)
  * solver cross-check (DIAGNOSTIC label, cache-independent): evaluate /
    solve_max_capacity / find_temporal_cliffs probes must agree with gold.
    Cross-check never derives gold; mismatch = FAIL for human review.

Usage: python3 evals/eval_arena_gold.py [--fragment PATH]
Exit 0 iff all non-SKIP checks pass.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent
FRAG = ROOT / "artifacts" / "v5_frontier_arena" / "gold_fragment.json"
CORPUS = ROOT / "artifacts" / "v5_frontier_arena" / "corpus_fragment.json"
MAN = ROOT / "evals" / "edgar_corpus_manifest.json"
CACHE = Path("/tmp/qleric_edgar_cache")

RESULTS: list[tuple[str, str, bool, str]] = []


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
        if isinstance(detail, str) and detail.startswith("SKIP"):
            RESULTS.append((group, name, True, detail))
            return
    except Exception as exc:
        ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
    RESULTS.append((group, name, bool(ok), str(detail)))


PRED = {"predicate_id": "p1",
        "statement": ("The general indebtedness basket permits incurrence up to "
                      "the operative cap when the leverage condition holds"),
        "polarity_mode": "absence",
        "target_entities": ["Company", "Indebtedness"],
        "deontic_scope": ["permission"],
        "as_of_date": "2025-06-01"}


def M(v):
    return {"value": f"${int(v):,}", "verbatim": f"${int(v):,}", "grounded": True}


def prog(pid, baskets, excs, conds=None, windows=None):
    return {"program_id": pid, "predicate": dict(PRED), "base_rule": "DENY",
            "exceptions": excs, "baskets": baskets,
            "conditions": conds or [], "temporal_windows": windows or []}


def B(bid, capfield, agg=True, per=None):
    d = {"basket_id": bid, "cycle_mode": "pre_cap"}
    if agg:
        d["aggregate_cap"] = capfield if not isinstance(capfield, str) \
            else {"field": capfield}
    if per:
        d["per_item_cap"] = per if not isinstance(per, str) else {"field": per}
    return d


def E(eid, bid=None, conds=None, window=None):
    d = {"exception_id": eid, "effect": "ALLOW", "conditions": conds or []}
    if bid:
        d["basket_id"] = bid
    if window:
        d["temporal_window_id"] = window
    return d


def ITEM(bid, amt, iid="i1"):
    return {"item_id": iid, "amount": amt, "basket_id": bid}


def gold_of(formula, ins):
    if formula == "headroom_usd":
        return Fraction(ins["cap_usd"]) - Fraction(ins["drawn_usd"])
    if formula == "pct_rise":
        return (Fraction(ins["cap_usd"]) - Fraction(ins["drawn_usd"])) \
            / Fraction(ins["drawn_usd"]) * 100
    if formula == "pct_excess":
        return (Fraction(ins["max_usd"]) - Fraction(ins["avg_usd"])) \
            / Fraction(ins["avg_usd"]) * 100
    if formula == "pct_of":
        return Fraction(ins["part_usd"]) / Fraction(ins["whole_usd"]) * 100
    if formula == "date_after_days":
        return (date.fromisoformat(ins["filing_date_iso"])
                + timedelta(days=ins["window_days"] + 1)).isoformat()
    raise KeyError(formula)


def close(a, b, rel=1e-9):
    try:
        fa, fb = float(a), float(b)
    except Exception:
        return a == b
    return abs(fa - fb) <= rel * max(1.0, abs(fb))


# ------------------------------------------------------------------ corpus
def frozen_packages() -> set[str]:
    if CORPUS.is_file():
        try:
            data = json.loads(CORPUS.read_text(encoding="utf-8"))
            ids = {p.get("package_id") for p in data.get("packages") or []}
            ids.discard(None)
            if ids:
                return ids
        except Exception:
            pass
    return {"edgar-credit-package-01", "edgar-credit-package-02",
            "edgar-credit-package-03", "edgar-credit-package-04",
            "edgar-credit-package-05", "edgar-pair-04", "edgar-pair-06",
            "edgar-pair-09", "edgar-pair-10", "edgar-pair-17"}


def manifest_docs() -> dict[str, dict]:
    man = json.loads(MAN.read_text(encoding="utf-8"))
    out = {}
    for pkg in man.get("credit_packages") or []:
        for d in pkg.get("documents") or []:
            out[d["accession_number"]] = d
    for pair in man.get("restatement_pairs") or []:
        for side in ("original", "amended"):
            d = pair.get(side) or {}
            if d.get("accession_number"):
                out[d["accession_number"]] = d
    return out


def cache_path(url: str) -> Path:
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return CACHE / "_".join(parts[-2:])


_TEXTS: dict[str, str | None] = {}


def doc_text(accession: str, meta: dict) -> str | None:
    if accession in _TEXTS:
        return _TEXTS[accession]
    p = cache_path(meta["url"])
    if not p.is_file():
        _TEXTS[accession] = None
        return None
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta.get("sha256"):
        _TEXTS[accession] = None
        return None
    from qleric import parse
    doc = parse(raw, "html")
    text = "\n".join(pg.text or "" for pg in doc.pages).replace("\xa0", " ")
    _TEXTS[accession] = text
    return text


def digit_forms(v) -> list[str]:
    out = []
    if isinstance(v, (int, float)) and float(v) == int(v) and abs(v) >= 1000:
        iv = int(v)
        out += [f"{iv:,}", str(iv)]
    elif isinstance(v, float) and v:
        out += [f"{v:,.2f}", str(v)]
    return [s for s in out if len(s.replace(",", "").replace(".", "")) >= 4]


# ------------------------------------------------------------------ checks
def main() -> int:
    frag = json.loads(FRAG.read_text(encoding="utf-8"))
    tasks = frag.get("tasks") or []
    by_id = {t.get("task_id"): t for t in tasks}
    frozen = frozen_packages()
    mdocs = manifest_docs()

    def _quotas():
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t.get("regime")] = counts.get(t.get("regime"), 0) + 1
        ids = [t.get("task_id") for t in tasks]
        q = {"R1_amendment_restatement_calc": 8, "R2_counterfactual_tipping": 8,
             "R3_stacking_capacity": 8, "R4_restatement_drift": 6}
        ok = (len(ids) == len(set(ids)) and len(tasks) >= 30
              and all(counts.get(r, 0) >= n for r, n in q.items())
              and frag.get("counts") == counts)
        return ok, f"counts={counts} total={len(tasks)} header_counts_match={frag.get('counts') == counts}"
    check("structure", "quotas_unique_header", _quotas)

    def _frozen():
        bad = [t["task_id"] for t in tasks if t.get("package_id") not in frozen]
        return not bad, f"outside_frozen={bad} frozen_n={len(frozen)}"
    check("structure", "frozen_corpus_membership", _frozen)

    REGIMES = {"R1_amendment_restatement_calc", "R2_counterfactual_tipping",
               "R3_stacking_capacity", "R4_restatement_drift"}
    PATHS = {"synth_then_solve", "reconcile_diff", "oracle_facts_solve"}

    def contract(t):
        req = ["task_id", "regime", "issuer_ticker", "package_id",
               "doc_accessions", "question", "answer_format", "citations",
               "qleric_path", "qleric_route", "route_params"]
        miss = [k for k in req if k not in t]
        if miss:
            return False, f"missing={miss}"
        if t["regime"] not in REGIMES:
            return False, f"bad regime {t['regime']!r}"
        if t["qleric_path"] not in PATHS:
            return False, f"bad qleric_path {t['qleric_path']!r}"
        if t["qleric_path"] == "oracle_facts_solve":
            return False, "oracle task present (fragment design: zero)"
        gold = t.get("gold_value", "__missing__")
        if gold == "__missing__":
            return False, "gold_value missing"
        if gold is None and t.get("gold_label") != "UNBOUNDED":
            return False, "null gold without UNBOUNDED label"
        if t.get("tolerance_rel") is None and t.get("tolerance_abs") is None:
            return False, "no tolerance declared"
        if not t["citations"]:
            return False, "no citations"
        for c in t["citations"]:
            if not c.get("doc_accession") or not c.get("verbatim_quote"):
                return False, f"citation missing accession/quote: {c.get('doc_accession')}"
        return True, "ok"
    for t in tasks:
        check("contract", f"contract_{t.get('task_id')}",
              lambda t=t: contract(t))

    def leakage(t):
        q = t["question"]
        vals = list(t.get("_filing_inputs_usd") or [])
        if isinstance(t.get("distractor_value"), (int, float)):
            vals.append(t["distractor_value"])
        deriv = t.get("derivation") or {}
        for v in (deriv.get("inputs") or {}).values():
            if isinstance(v, (int, float)):
                vals.append(v)
        hits = []
        for v in vals:
            for form in digit_forms(v):
                if form in q:
                    hits.append(form)
        for c in t.get("citations") or []:
            pf = str(c.get("printed_form") or "")
            digits = pf.replace(",", "").replace("$", "").strip()
            if digits.isdigit() and len(digits) >= 4 and pf in q:
                hits.append(pf)
        return not hits, f"leaked={sorted(set(hits))}" if hits else "clean"
    for t in tasks:
        check("leakage", f"leak_{t.get('task_id')}", lambda t=t: leakage(t))

    # scored-path route_params must carry no gold metadata (fairness #2):
    # scale/row/period/accessions/bounds/R4 answer+mode are extracted by
    # ARENA from question + filing; derivation retains the audit trail.
    LEAK_KEYS = {"scale_multiplier", "row_key", "period_key", "bounds",
                 "bounds_usd", "metric_usd", "original_accession",
                 "amended_accession", "mode"}

    def route_hygiene(t):
        rp = t.get("route_params") or {}
        bad = sorted(set(rp) & LEAK_KEYS)
        if t.get("regime") == "R4_restatement_drift" and "answer" in rp:
            bad.append("answer(R4)")
        return not bad, f"leaked_keys={bad}" if bad else f"keys={sorted(rp)}"
    for t in tasks:
        check("route_hygiene", f"rhyg_{t.get('task_id')}",
              lambda t=t: route_hygiene(t))

    def arithmetic(t):
        deriv = t.get("derivation") or {}
        regime = t["regime"]
        gold = t.get("gold_value")
        if regime == "R2_counterfactual_tipping":
            ins = deriv.get("inputs") or {}
            formula = deriv.get("formula")
            want = gold_of(formula, ins)
            if formula == "date_after_days":
                ok = (t.get("gold_label") == want
                      and gold == date.fromisoformat(want).toordinal())
                return ok, f"gold_label={t.get('gold_label')} want={want} ordinal={gold}"
            return close(gold, want), f"gold={gold} recomputed={float(want)}"
        if regime == "R3_stacking_capacity":
            if gold is None:
                return t.get("gold_label") == "UNBOUNDED", "unbounded literal"
            comps = deriv.get("components_usd") or []
            return close(gold, sum(comps)), f"gold={gold} sum_components={sum(comps)}"
        # R1/R4 printed x scale / deltas
        pd, mult = deriv.get("printed_digits"), deriv.get("scale_multiplier")
        po, pn = deriv.get("printed_digits_old"), deriv.get("printed_digits_new")
        if pd and mult:
            want = int(str(pd).replace(",", "")) * int(mult)
            if close(gold, want):
                return True, f"printed x scale ok ({pd} x {mult})"
            return False, f"gold={gold} printed_x_scale={want}"
        if po and pn and mult:
            want = (int(str(pn).replace(",", "")) - int(str(po).replace(",", ""))) * int(mult)
            return close(gold, want), f"delta gold={gold} recomputed={want}"
        return True, "SKIP no printed/scale record (verbatim check still applies)"
    for t in tasks:
        check("arithmetic", f"arith_{t.get('task_id')}",
              lambda t=t: arithmetic(t))

    def invariance(t):
        deriv = t.get("derivation") or {}
        inv = deriv.get("invariance_check") or {}
        if not inv:
            return False, "invariance_check missing"
        ins = dict(deriv.get("inputs") or {})
        formula = deriv.get("formula")
        if formula == "date_after_days":
            pins = dict(ins)
            pins["filing_date_iso"] = (date.fromisoformat(ins["filing_date_iso"])
                                       + timedelta(days=1)).isoformat()
            before = gold_of(formula, ins)
            after = gold_of(formula, pins)
            ok = (inv.get("moves") is True and inv.get("gold_before") == before
                  and inv.get("gold_after") == after and after != before)
            return ok, f"before={before} after={after} recorded_match={inv.get('gold_before') == before and inv.get('gold_after') == after}"
        key0 = next(iter(ins))
        pins = dict(ins)
        pins[key0] = Fraction(ins[key0]) * Fraction(101, 100)
        before = float(gold_of(formula, ins))
        after = float(gold_of(formula, pins))
        ok = (inv.get("moves") is True and close(inv.get("gold_before"), before)
              and close(inv.get("gold_after"), after) and after != before)
        return ok, f"perturbed={key0} before={before!r} after={after!r}"
    for t in tasks:
        if t.get("regime") == "R2_counterfactual_tipping":
            check("invariance", f"inv_{t.get('task_id')}",
                  lambda t=t: invariance(t))

    def verbatim(t):
        skips, bad = [], []
        for c in t["citations"]:
            acc = c["doc_accession"]
            meta = mdocs.get(acc)
            if meta is None:
                bad.append(f"{acc}:not-in-manifest")
                continue
            text = doc_text(acc, meta)
            if text is None:
                skips.append(acc)
                continue
            if c["verbatim_quote"] not in text:
                bad.append(f"{acc}:quote-not-findable")
        if bad:
            return False, ";".join(bad)
        if skips:
            return True, f"SKIP cache/sha absent for {skips}"
        return True, f"{len(t['citations'])} quotes findable"
    for t in tasks:
        check("verbatim", f"verb_{t.get('task_id')}", lambda t=t: verbatim(t))

    # ---- solver cross-check (diagnostic label; never gold source) ----
    def crosscheck(t):
        from qleric.certify.logic import evaluate_program
        from qleric.solve import find_temporal_cliffs, solve_max_capacity
        deriv = t.get("derivation") or {}
        ins = deriv.get("inputs") or {}
        tid = t["task_id"]
        if t["regime"] == "R2_counterfactual_tipping":
            formula = deriv.get("formula")
            if formula == "date_after_days":
                days, filed = ins["window_days"], ins["filing_date_iso"]
                vt = (date.fromisoformat(filed) + timedelta(days=days)).isoformat()
                p = prog(tid, [B("B1", {"const": "$1,000,000"})],
                         [E("E1", "B1", window="W1")],
                         windows=[{"window_id": "W1", "field": "cap",
                                   "as_of": filed, "valid_from": filed,
                                   "valid_to": vt}])
                res = find_temporal_cliffs(p, {"cap": M(1_000_000)},
                                           items=[ITEM("B1", "$500,000")])
                cliffs = [c["date"] for c in res["cliffs"]]
                want = deriv.get("gold_label_iso")
                ok = want in cliffs
                # snap-back = first cliff AFTER filed + window (valid_to+1)
                snap = (date.fromisoformat(vt) + timedelta(days=1)).isoformat()
                return ok and snap == want, f"cliffs={cliffs} snap={snap} gold={want}"
            if formula in ("headroom_usd", "pct_rise"):
                cap_v, drawn_v = ins["cap_usd"], ins["drawn_usd"]
                p = prog(tid, [B("B1", {"const": f"${int(cap_v):,}"})],
                         [E("E1", "B1")])
                facts = {"cap": M(cap_v)}
                at_cap = evaluate_program(
                    p, facts, items=[ITEM("B1", f"${int(cap_v):,}")]).payload
                over = evaluate_program(
                    p, facts, items=[ITEM("B1", f"${int(cap_v) + 1:,}")]).payload
                ok = (at_cap["verdict"] == "COMPLIANT_CERTIFIED"
                      and over["verdict"] == "BREACHED")
                return ok, f"at_cap={at_cap['verdict']} over={over['verdict']} formula={formula}"
            return True, "SKIP solver shape n/a (ratio-of-leaves; hand algebra only)"
        if t["regime"] == "R3_stacking_capacity":
            kind = (t.get("route_params") or {}).get("premise_kind")
            comps = deriv.get("components_usd") or []
            gold = t.get("gold_value")
            if kind == "per_item_cap_only":
                p = prog(tid, [B("B1", None, agg=False,
                                 per={"const": f"${int(comps[0]):,}"})],
                         [E("E1", "B1")])
                res = solve_max_capacity(p, {})
                ok = (res.get("capacity") == "UNBOUNDED"
                      and close(res.get("per_item_max"), comps[0]))
                return ok, f"capacity={res.get('capacity')!r} per_item_max={res.get('per_item_max')!r}"
            if gold is None:
                return True, "SKIP unbounded gold (no finite witness to verify)"
            if kind in ("distinct_facilities_sum", "fixed_plus_pct_stack"):
                baskets = [B(f"B{i+1}", {"const": f"${int(c):,}"})
                           for i, c in enumerate(comps)]
                excs = [E(f"E{i+1}", f"B{i+1}") for i in range(len(comps))]
            else:  # shared-once / nested / guard: single basket counted once
                baskets = [B("B1", {"const": f"${int(comps[0]):,}"})]
                excs = [E("E1", "B1"), E("E2", "B1")]
            p = prog(tid, baskets, excs)
            res = solve_max_capacity(p, {})
            cap = res.get("capacity")
            ok = close(cap, gold)
            if ok and isinstance(cap, (int, float)):
                wit = res.get("witness_items") or []
                tr = evaluate_program(p, {}, items=wit).payload
                ok = tr["verdict"] == "COMPLIANT_CERTIFIED"
                return ok, f"capacity={cap} witness={tr['verdict']}"
            return ok, f"capacity={cap!r} gold={gold!r} kind={kind}"
        return True, "SKIP cross-check n/a for regime"
    for t in tasks:
        if t.get("regime") in ("R2_counterfactual_tipping", "R3_stacking_capacity"):
            check("crosscheck", f"xchk_{t.get('task_id')}",
                  lambda t=t: crosscheck(t))

    n = len(RESULTS)
    ok_n = sum(1 for _g, _nm, ok, _d in RESULTS if ok)
    skips = sum(1 for _g, _nm, _ok, d in RESULTS if d.startswith("SKIP"))
    print(f"ARENA_GOLD_FRAGMENT n={n} ok={ok_n} skips={skips} "
          f"tasks={len(tasks)} frozen={len(frozen)} cache={CACHE}")
    for g, name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAIL [{g}] {name}: {detail}")
    return 0 if ok_n == n else 1


if __name__ == "__main__":
    sys.exit(main())
