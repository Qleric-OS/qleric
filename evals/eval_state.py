"""Leg 48 V7_STATE_IDENTITY_SUITE (hermetic $0; corpus rows when cached).

* ``IssuerState`` round-trip bit-identical; SHA pins verify and detect
  tampering; wrong schema versions fail closed.
* Seam-1 keyless classification precision over labeled fixtures
  (headings + row fingerprints, incl. the HOOD income-vs-SBC trap):
  floor ``>= 0.95``.
* Cross-table collisions ``0`` on synthetic traps (HOOD income-vs-SBC,
  ADBE ``3M``-vs-``FY``, LEN maturity buckets) via both ``diff_state``
  and ``scan_comparative_drift``.
* Real-corpus rows (default when ``/tmp/qleric_edgar_cache`` exists;
  SKIP-pass cleanly when absent, Leg 42 pattern): all 18 manifest
  restatement pairs + HOOD/ADBE/LEN sequential chains compiled and
  diffed at $0, asserting per finding: real historical period,
  period year <= filing years, equal statement type, equal scope for
  ``other``, equal known durations. Violations break the gate (not a
  tautological type check — the other categories can and did fail).
* ``--live`` (spends): batched Seam-1 LLM classification over sampled
  cached HOOD/ADBE/LEN filings, precision vs issuer-caption ground
  truth ``>= 0.95`` and cost ``<= $0.003/filing``. SKIP without a key.
* ``stress`` on a loaded state: zero re-parsing (sources deleted),
  zero LLM calls, min-of-10 ``< 5ms``.

Usage: python3 evals/eval_leg48.py [--live]
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

LIVE = "--live" in sys.argv
FAILURES: list[str] = []
SKIPS: list[str] = []


def _html(heading, headers, rows, caption="(in millions)"):
    ncol = 1 + len(headers)
    trs = [f'<tr><td colspan="{ncol}">{caption}</td></tr>',
           "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    return (f"<html><body><h2>{heading}</h2><table>{''.join(trs)}</table>"
            "</body></html>").encode()


IS = "Consolidated Statements of Operations"
SBC = "Stock-Based Compensation"
PRED = {"predicate_id": "p1",
        "statement": "No operative clause restricts incurrence above threshold",
        "polarity_mode": "absence", "target_entities": ["Company"],
        "deontic_scope": ["restriction"], "as_of_date": "2026-06-30",
        "threshold_ast": {"op": "gt", "args": [{"field": "amount"}, {"const": "$5M"}]}}
RAW_PROGRAM = {
    "program_id": "surf1", "predicate": dict(PRED), "base_rule": "DENY",
    "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
    "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                 "aggregate_cap": {"const": "$110M"}}],
    "exceptions": [{"exception_id": "E1", "effect": "ALLOW",
                    "conditions": ["C1"], "basket_id": "B1"}]}


def check(cond: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(label)


def skip(label: str, why: str) -> None:
    print(f"  [SKIP] {label} — {why}")
    SKIPS.append(label)


_CAPTIONS = (
    ("income_statement", ("statements of operations", "statements of earnings")),
    ("balance_sheet", ("balance sheets",)),
    ("cash_flow", ("statements of cash flows",)),
    ("equity_rollforward", ("changes in stockholders", "changes in shareholders")),
    ("sbc_footnote", ("stock-based compensation", "share-based compensation")),
    ("debt_maturity", ("maturities of",)),
    ("segment_breakdown", ("segment information",)),
)
_CAPTION_TAILS = ("data", "years", "year", "for ", "and ", "(", ":", "january",
                  "february", "march", "april", "may", "june", "july", "august",
                  "september", "october", "november", "december")


def _caption_label(heading: str) -> str | None:
    """Ground truth from the issuer's own printed caption: the caption sits
    directly above its table, so only the final segment of the fingerprint
    heading (after running-head noise) counts, and the caption phrase must
    end that segment (or carry a caption-typical tail) — prose sentences
    mentioning a statement mid-sentence are not captions."""
    h = " ".join(str(heading or "").lower().split()).rsplit("table of contents", 1)[-1][-140:]
    for label, phrases in _CAPTIONS:
        for ph in phrases:
            idx = h.rfind(ph)
            if idx < 0:
                continue
            if label == "debt_maturity" and "debt" not in h[idx:]:
                continue
            tail = h[idx + len(ph):].strip()
            if not tail or len(tail) <= 12 or tail.startswith(_CAPTION_TAILS):
                return label
    return None


def _live_llm(cache, manifest, live, cached_file, check, skip) -> None:
    """--live: batched Seam-1 LLM vs caption GT on sampled real filings."""
    if not live:
        skip("live Seam-1 LLM", "pass --live to spend")
        return
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    from qleric import lm
    from qleric.costs import track_costs
    from qleric.identity import classify_tables
    from qleric.tables.hierarchy import _table_scope_fingerprint, tables_to_json

    if not lm.has_key():
        skip("live Seam-1 LLM", "no API key in env/.env")
        return
    samples: list[Path] = []
    for chain in manifest.get("sequential_chains") or []:
        if str((chain.get("issuer") or {}).get("ticker") or "") not in ("HOOD", "ADBE", "LEN"):
            continue
        for d in chain.get("filings") or []:
            f = cached_file(str(d.get("url") or ""))
            if f.exists() and f not in samples:
                samples.append(f)
                break
    if not samples:
        skip("live Seam-1 LLM", "no cached HOOD/ADBE/LEN filings")
        return
    correct = total = 0
    costs: list[float] = []
    for path in samples:
        from qleric import parse as _parse

        doc = _parse(path.read_bytes(), "html")
        tbls = tables_to_json(doc)
        gt: dict[int, str] = {}
        for i, tbl in enumerate(tbls):
            try:
                heading = str(_table_scope_fingerprint(tbl, doc, i).get("heading") or "")
            except Exception:
                heading = ""
            label = _caption_label(heading)
            if label:
                gt[i] = label
        if not gt:
            continue
        with track_costs() as tracker:
            labels = classify_tables(tbls, doc, chat_fn=lm.chat)
        snap = tracker.snapshot()
        costs.append(float(snap.get("cost_usd") or 0.0))
        for i, want in gt.items():
            total += 1
            correct += int(labels[i] == want)
        print(f"    {path.name}: gt={len(gt)} cost=${costs[-1]:.6f}")
    if total == 0:
        skip("live Seam-1 LLM", "no captioned tables in sampled filings")
        return
    precision = correct / total
    check(precision >= 0.95, f"live Seam-1 precision {precision:.3f} >= 0.95 ({correct}/{total})")
    check(max(costs) <= 0.003, f"live Seam-1 cost/filing ${max(costs):.6f} <= $0.003",
          f"per-filing={[round(c, 6) for c in costs]}")


def main() -> int:
    from qleric import parse
    from qleric.costs import total as cost_total
    from qleric.identity import classify_evidence
    from qleric.state import (
        IssuerState, StateError, dumps_state, load_state, loads_state,
        save_state, verify_state_pins,
    )
    from qleric.surface import compile_docs, diff_state, stress_state

    print("V7_STATE_IDENTITY_SUITE (Leg 48, hermetic $0 keyless)")
    tmp = Path(tempfile.mkdtemp(prefix="leg48-"))
    is24 = tmp / "fy24.html"
    is24.write_bytes(_html(IS, ("2024", "2023"), [
        ("Revenue", "1,000", "900"), ("Technology and development", "300", "280"),
        ("Net income (loss)", "100", "90")]))
    sbc24 = tmp / "sbc24.html"
    sbc24.write_bytes(_html(SBC, ("2024", "2023"), [
        ("Technology and development", "50", "40"),
        ("Unrecognized stock-based compensation", "22", "18"),
        ("Aggregate intrinsic value", "7", "5")]))
    is25 = tmp / "fy25.html"
    is25.write_bytes(_html(IS, ("2025", "2024"), [
        ("Revenue", "1,200", "1,100"), ("Technology and development", "320", "300"),
        ("Net income (loss)", "130", "110")]))
    sbc25 = tmp / "sbc25.html"
    sbc25.write_bytes(_html(SBC, ("2025", "2024"), [
        ("Technology and development", "99", "55"),
        ("Unrecognized stock-based compensation", "25", "22"),
        ("Aggregate intrinsic value", "9", "7")]))

    print("[state] round-trip + SHA pins")
    d24 = parse(is24.read_bytes(), "html")
    s24 = parse(sbc24.read_bytes(), "html")
    comp = compile_docs({"fy24.html": (is24.read_bytes(), d24, str(is24)),
                         "sbc24.html": (sbc24.read_bytes(), s24, str(sbc24))},
                        "", program=RAW_PROGRAM, no_llm=True)
    check(comp["ok"] and comp["state"]["schema_version"] == "7.1", "compile schema 7.1")
    check(comp["cost_usd"] == 0.0, "compile cost $0 keyless")
    state_path = tmp / "state.json"
    save_state(comp["state"], str(state_path))
    raw = state_path.read_bytes()
    check(dumps_state(load_state(str(state_path))).encode() == raw, "save/load/save bit-identical")
    check(dumps_state(loads_state(raw.decode())).encode() == raw, "loads/dumps bit-identical")
    check(verify_state_pins(load_state(str(state_path)))["ok"], "pins verify on sources")
    is24.write_bytes(b"<html>tampered</html>")
    pins = verify_state_pins(load_state(str(state_path)))
    check(not pins["ok"] and pins["mismatches"], "tamper detected by pin", str(pins["mismatches"]))
    is24.write_bytes(_html(IS, ("2024", "2023"), [
        ("Revenue", "1,000", "900"), ("Technology and development", "300", "280"),
        ("Net income (loss)", "100", "90")]))
    try:
        IssuerState.from_dict({"schema_version": "6.0"})
        check(False, "wrong schema rejected")
    except StateError:
        check(True, "wrong schema rejected")

    print("[identity] keyless classification precision (labeled fixtures)")
    cases = [
        (dict(heading="Consolidated Statements of Operations"), "income_statement"),
        (dict(heading="Consolidated Statements of Earnings"), "income_statement"),
        (dict(heading="Consolidated Balance Sheets"), "balance_sheet"),
        (dict(heading="Consolidated Statements of Financial Position"), "balance_sheet"),
        (dict(heading="Consolidated Statements of Cash Flows"), "cash_flow"),
        (dict(heading="Changes in Stockholders' Equity"), "equity_rollforward"),
        (dict(heading="Stock-Based Compensation"), "sbc_footnote"),
        (dict(heading="Share-Based Payment"), "sbc_footnote"),
        (dict(heading="Maturities of Long-Term Debt"), "debt_maturity"),
        (dict(heading="Segment Information"), "segment_breakdown"),
        (dict(heading="Non-GAAP Reconciliation of Net Income"), "nongaap_reconciliation"),
        (dict(row_labels=["Revenue", "Cost of revenue", "Gross profit", "Net income"]),
         "income_statement"),
        (dict(row_labels=["Total assets", "Total current liabilities"]), "balance_sheet"),
        (dict(row_labels=["Net cash provided by operating activities",
                          "Net cash used in investing activities"]), "cash_flow"),
        (dict(row_labels=["Unrecognized stock-based compensation",
                          "Aggregate intrinsic value"]), "sbc_footnote"),
        (dict(row_labels=["Issuance of common stock", "Total stockholders' equity"]),
         "equity_rollforward"),
        (dict(row_labels=["Widgets", "Gadgets"]), "other"),
    ]
    correct = sum(1 for kw, want in cases if classify_evidence(**kw) == want)
    precision = correct / len(cases)
    check(precision >= 0.95, f"keyless precision {precision:.3f} >= 0.95 ({correct}/{len(cases)})")

    print("[collisions] HOOD / ADBE / LEN zero cross-table")
    d = diff_state(comp["state"],
                   {"fy25.html": (is25.read_bytes(), parse(is25.read_bytes(), "html")),
                    "sbc25.html": (sbc25.read_bytes(), parse(sbc25.read_bytes(), "html"))},
                   no_llm=True)
    cross = [f for f in d["findings"]
             if f["old"]["statement_type"] != f["new"]["statement_type"]]
    check(not cross, "diff_state zero cross-type findings", f"n={len(d['findings'])}")
    from qleric.tables.drift import scan_comparative_drift

    bundle = {"fy24.html": parse(is24.read_bytes(), "html"),
              "sbc24.html": s24,
              "fy25.html": parse(is25.read_bytes(), "html"),
              "sbc25.html": parse(sbc25.read_bytes(), "html")}
    drift = scan_comparative_drift(bundle)
    dcross = [f for f in drift["findings"]
              if {f["old"].get("statement_type"), f["new"].get("statement_type")} - {"other"}
              and f["old"].get("statement_type") != f["new"].get("statement_type")]
    check(not dcross, "drift zero cross-type findings",
          f"findings={drift.get('changed_count')}")

    fy = tmp / "fy.html"
    fy.write_bytes(_html(IS, ("Twelve Months Ended December 31, 2024", "2023"),
                         [("Revenue", "1,000", "900")]))
    q3 = tmp / "q3.html"
    q3.write_bytes(_html(IS, ("Three Months Ended December 31, 2024", "2023"),
                         [("Revenue", "260", "900")]))
    dur = compile_docs({"fy.html": (fy.read_bytes(), parse(fy.read_bytes(), "html"))},
                       "", no_llm=True)
    dur_diff = diff_state(dur["state"],
                          {"q3.html": (q3.read_bytes(), parse(q3.read_bytes(), "html"))},
                          no_llm=True)
    check(dur_diff["findings"] == [], "ADBE 3M-vs-FY zero findings")

    mat1 = tmp / "mat1.html"
    mat1.write_bytes(_html("Maturities of Long-Term Debt", ("December 31, 2024",),
                           [("2025", "100"), ("2026", "200"), ("2027", "300")]))
    mat2 = tmp / "mat2.html"
    mat2.write_bytes(_html("Maturities of Long-Term Debt", ("December 31, 2025",),
                           [("2026", "150"), ("2027", "300"), ("2028", "50")]))
    m1 = parse(mat1.read_bytes(), "html")
    m1.meta["filed_as_of"] = "2025-01-30"
    m2 = parse(mat2.read_bytes(), "html")
    m2.meta["filed_as_of"] = "2026-01-30"
    mat = compile_docs({"mat1.html": (mat1.read_bytes(), m1)}, "", no_llm=True)
    mat_diff = diff_state(mat["state"], {"mat2.html": (mat2.read_bytes(), m2)}, no_llm=True)
    check(mat_diff["findings"] == [], "LEN maturity buckets zero findings")

    print("[manifest] 40-issuer pinned corpus integrity (36 dev + 4 blind held-out)")
    manifest = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json").read_text())
    counts = manifest.get("counts") or {}
    check(counts.get("distinct_issuers") == 40, "40 distinct issuers (36 dev + 4 blind)",
          str(counts.get("distinct_issuers")))
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    tally = {"bad": 0, "docs": 0}

    def _walk(obj):
        if isinstance(obj, dict):
            if "sha256" in obj and "url" in obj:
                tally["docs"] += 1
                if not sha_re.match(str(obj.get("sha256") or "")):
                    tally["bad"] += 1
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(manifest)
    check(tally["bad"] == 0 and tally["docs"] > 0, "all manifest pins well-formed",
          f"docs={tally['docs']}")

    cache = Path("/tmp/qleric_edgar_cache")
    cached = [p for p in cache.glob("*.htm*") if p.is_file()] if cache.exists() else []

    def _cached_file(url: str) -> Path:
        # fetch_edgar_corpus.py naming: <accession-dir>_<primary-document>
        parts = str(url or "").split("/Archives/edgar/data/")[-1].split("/")
        return cache / "_".join(parts[-2:])

    _REAL_PERIOD = re.compile(
        r"^(?:(?:19|20)\d{2}|(?:19|20)\d{2}-\d{2}-\d{2}|q[1-4] (?:19|20)\d{2})$")
    _viol: dict[str, int] = {"nond": 0, "future": 0, "cross_type": 0,
                             "cross_scope_other": 0, "duration": 0, "total": 0}

    def _audit(findings) -> None:
        for f in findings:
            _viol["total"] += 1
            if not _REAL_PERIOD.match(str(f.get("period_key") or "")):
                _viol["nond"] += 1
            py = None
            m = re.search(r"(?:19|20)\d{2}", str(f.get("period_key") or ""))
            if m:
                py = int(m.group())
            fyrs = []
            for side in ("old", "new"):
                fm = re.search(r"(?:19|20)\d{2}", str((f.get(side) or {}).get("filed_as_of") or ""))
                if fm:
                    fyrs.append(int(fm.group()))
            if py is not None and fyrs and py > min(fyrs):
                _viol["future"] += 1
            if (f.get("old") or {}).get("statement_type") != (f.get("new") or {}).get("statement_type"):
                _viol["cross_type"] += 1
            if f.get("statement_type") == "other" and \
                    (f.get("old") or {}).get("scope_id") != (f.get("new") or {}).get("scope_id"):
                _viol["cross_scope_other"] += 1
            do, dn = (f.get("old") or {}).get("duration"), (f.get("new") or {}).get("duration")
            if do and dn and do != dn:
                _viol["duration"] += 1

    def _compile_file(path: Path):
        data = path.read_bytes()
        return compile_docs({path.name: (data, parse(data, "html"), str(path))},
                            "", no_llm=True)

    def _diff_file(state, path: Path):
        data = path.read_bytes()
        return diff_state(state, {path.name: (data, parse(data, "html"), str(path))},
                          no_llm=True)

    print("[corpus] real cached filings: 18 pairs + HOOD/ADBE/LEN chains")
    if not cached:
        skip("real corpus rows", "/tmp/qleric_edgar_cache absent (run evals/fetch_edgar_corpus.py)")
    else:
        pairs_checked = 0
        for pair in manifest.get("pairs") or []:
            fa = _cached_file(str((pair.get("original") or {}).get("url") or ""))
            fb = _cached_file(str((pair.get("amended") or {}).get("url") or ""))
            if not (fa.exists() and fb.exists()):
                continue
            a = _compile_file(fa)
            _audit(_diff_file(a["state"], fb)["findings"])
            pairs_checked += 1
        chain_transitions = 0
        for chain in manifest.get("sequential_chains") or []:
            ticker = str((chain.get("issuer") or {}).get("ticker") or "")
            files = [_cached_file(str(d.get("url") or "")) for d in chain.get("filings") or []]
            files = [f for f in files if f.exists()]
            if len(files) < 2:
                continue
            state = _compile_file(files[0])["state"]
            for nxt in files[1:]:
                res = _diff_file(state, nxt)
                if ticker in ("HOOD", "ADBE", "LEN"):
                    _audit(res["findings"])
                state = res["state"]
                chain_transitions += 1
        check(pairs_checked > 0, "real pairs exercised (non-vacuous)", f"pairs={pairs_checked}")
        bad = {k: v for k, v in _viol.items() if k != "total" and v}
        check(not bad, "real corpus zero collision violations",
              f"pairs={pairs_checked} transitions={chain_transitions} "
              f"findings={_viol['total']} violations={bad}")

    print("[live] Seam 1 batched LLM precision + cost (--live only)")
    _live_llm(cache, manifest, LIVE, _cached_file, check, skip)

    print("[stress] loaded-state latency $0 <5ms, zero re-parsing")
    for f in (is24, sbc24):
        f.unlink()
    loaded = load_state(str(state_path))
    calls_before = cost_total()["calls"]
    times = []
    res = None
    for _ in range(10):
        t0 = time.perf_counter()
        res = stress_state(loaded.to_dict(), op="capacity", facts={})
        times.append(time.perf_counter() - t0)
    check(res is not None and res.get("ok") is True, "stress works after sources deleted")
    check(min(times) < 0.005, f"stress min-of-10 {min(times) * 1000:.3f}ms < 5ms")
    check(cost_total()["calls"] == calls_before, "zero LLM calls in stress")

    print(f"\nV7_STATE_IDENTITY_SUITE: {'FAIL' if FAILURES else 'PASS'} "
          f"(failures={len(FAILURES)} skips={len(SKIPS)} keyless_precision={precision:.3f})")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
