"""Leg 30 benchmark suite: 10-K/A restatement pack + correction-compile lift + long-recall mechanisms.

Parts ($0, hermetic, deterministic):
  A. 16 HTML filing pairs (renamed stubs, iXBRL tags, restated/drift/abstain
     controls) through reconcile_tables(align_renamed=True) + verify_corpus_proof.
  B. CORRECTION_COMPILE_SUITE: 4 fields x (3 train + 5 held-out) verbatims;
     held-out term-hit lift >= +15 pts with 0 regressions on prior fields.
  C. LONGRECALL_SUITE: 8 definition-chain + 8 paragraph-continuation probes
     over pull_cross_definition_context + expand_paragraph_window.

Live priced gates (CUAD_LONG_SUMMARY 28/45 -> 37/45, real EDGAR n>=15) run
standalone and record in evals/exit_gates.md; this file gates the $0 mechanics.

Run: python3 -u evals/eval_leg30.py
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric import (  # noqa: E402
    compile_from_corrections,
    export_corpus_proof,
    grounding,
    parse,
    reconcile_tables,
    verify_corpus_proof,
)
from qleric.coverage import (  # noqa: E402
    MapBlock,
    expand_paragraph_window,
    pull_cross_definition_context,
)
from qleric.documents import Document, Page  # noqa: E402
from qleric.layout.graph import build_graph  # noqa: E402

_WORD = r"(?<![a-z0-9])%s(?![a-z0-9])"


def _cov() -> dict:
    return {"mode": "full", "coverage_ratio": 1.0, "page_states": {"1": "INSPECTED_DEEP"},
            "budget_exceeded": False, "uninspected_pages": [], "low_quality_scan_pages": [],
            "uninspected_visual_pages": []}


def _html_table(rows: list[tuple[str, str, str]], tags: dict[str, str] | None = None,
                cue: bool = False) -> bytes:
    tags = tags or {}
    trs = ["<tr><th>Line item</th><th>2024</th><th>2023</th></tr>"]
    for stub, v24, v23 in rows:
        tag = tags.get(stub)
        cell = f'<ix:nonFraction name="{tag}" unitRef="usd">{v24}</ix:nonFraction>' if tag else v24
        trs.append(f"<tr><td>{stub}</td><td>{cell}</td><td>{v23}</td></tr>")
    # Leg 40 E1: restatement authority is per-line grounded (same-page cue),
    # filing role alone no longer supersedes.
    head = "<h2>Restatement of Previously Issued Financial Statements</h2>" if cue else ""
    return ("<html xmlns:ix=\"http://www.xbrl.org/2013/inlineXBRL\"><body>" + head + "<table>"
            + "".join(trs) + "</table></body></html>").encode()


# (stub_a, stub_b, tag_or_None, v24_a, v24_b, v23, role_b, expect_alias, expect_status_2024)
_PAIRS: list[tuple] = [
    ("Total Operating Revenue", "Total Operating Revenues", "us-gaap:Revenues",
     "1,000", "1,000", "900", "base", True, "UNCHANGED"),
    ("Net sales", "Total net revenues", None, "2,000", "2,000", "1,800", "base", True, "UNCHANGED"),
    ("Cost of goods sold", "Cost of sales", "us-gaap:CostOfGoodsSold",
     "600", "600", "550", "base", True, "UNCHANGED"),
    ("Cash and cash equivalents", "Cash, cash equivalents", "us-gaap:Cash",
     "300", "300", "280", "base", True, "UNCHANGED"),
    ("Long-term debt", "Long term borrowings", None, "900", "900", "850", "base", True, "UNCHANGED"),
    ("Accounts receivable", "Trade receivables", "us-gaap:Receivables",
     "450", "450", "420", "base", True, "UNCHANGED"),
    ("Total assets", "Total asset base", "us-gaap:Assets",
     "5,000", "5,200", "4,800", "amendment", True, "RESTATED"),
    ("Operating income", "Operating earnings", "us-gaap:OperatingIncomeLoss",
     "800", "850", "780", "amendment", True, "RESTATED"),
    ("Net income", "Net earnings attributable", "us-gaap:NetIncomeLoss",
     "1,200", "1,150", "1,100", "restatement", True, "RESTATED"),
    ("Shareholders equity", "Total stockholders equity", "us-gaap:StockholdersEquity",
     "3,000", "3,100", "2,900", "amendment", True, "RESTATED"),
    ("Revenue", "Revenues", None, "1,000", "1,500", "900", "base", True, "UNMOTIVATED_DRIFT"),
    ("Gross profit", "Gross margin total", None, "2,000", "2,600", "1,900", "base", True, "UNMOTIVATED_DRIFT"),
    ("Research expense", "Research spending", "us-gaap:ResearchAndDevelopmentExpense",
     "400", "700", "380", "base", True, "UNMOTIVATED_DRIFT"),
    ("Total Operating Revenue", "Total Operating Leases", None,
     "1,000,000,000", "500", "900", "base", False, ""),
    ("Cash reserves", "Cash dividends", None, "50,000", "12", "48,000", "base", False, ""),
    ("Deferred revenue", "Accrued liabilities", None, "3,000", "3,100", "2,900", "base", False, ""),
]


def _run_part_a() -> dict:
    tp = fp = fn = 0
    drift_hit = drift_tot = 0
    rest_hit = rest_tot = 0
    proof_ok = fg = 0
    for i, (sa, sb, tag, v24a, v24b, v23, role_b, exp_alias, exp_status) in enumerate(_PAIRS):
        da = parse(_html_table([(sa, v24a, v23)]), "html")
        db = parse(_html_table([(sb, v24b, v23)], {sb: tag} if tag else None,
                               cue=role_b.startswith(("amend", "restat"))), "html")
        docs = {f"a{i}": da, f"b{i}": db}
        r = reconcile_tables(docs, roles=["base", role_b], align_renamed=True)
        got_alias = bool(r["alias_map"])
        if exp_alias and got_alias:
            tp += 1
        elif exp_alias:
            fn += 1
            print(f"  A-MISS pair{i} expected alias {sa!r} -> {sb!r}, got none")
        elif got_alias:
            fp += 1
            print(f"  A-FP pair{i} unexpected alias {r['alias_map']}")
        if exp_status in ("UNMOTIVATED_DRIFT", "RESTATED"):
            items24 = [it for it in r["items"] if it["period_key"] == "2024"]
            if exp_status == "UNMOTIVATED_DRIFT":
                drift_tot += 1
                drift_hit += any(it["status"] == "UNMOTIVATED_DRIFT" for it in items24)
            else:
                rest_tot += 1
                rest_hit += any(it["status"] == "RESTATED" for it in items24)
            if not any(it["status"] == exp_status for it in items24):
                print(f"  A-MISS pair{i} status {[it['status'] for it in items24]} want {exp_status}")
        for it in r["items"]:
            for key in ("verbatim",):
                if it.get("grounded") and it.get(key):
                    if not grounding.locate(it[key], docs[it["doc_id"]].pages, exact=True):
                        fg += 1
            for ck in ("chain", "alternatives"):
                for c in it.get(ck) or ():
                    if c.get("verbatim") and c.get("doc_id") in docs:
                        if not grounding.locate(c["verbatim"], docs[c["doc_id"]].pages, exact=True):
                            fg += 1
            ev = it.get("alignment_evidence")
            for e in (ev if isinstance(ev, list) else ([ev] if isinstance(ev, dict) else [])):
                for side, key in (("doc_a", "verbatim_a"), ("doc_b", "verbatim_b")):
                    if e.get(side) in docs and e.get(key):
                        if not grounding.locate(e[key], docs[e[side]].pages, exact=True):
                            fg += 1
        bundle = export_corpus_proof(docs, {}, tables_reconciliation=r, roles=["base", role_b],
                                     coverage_by_doc={k: _cov() for k in docs})
        ver = verify_corpus_proof(bundle, docs)
        proof_ok += ver["ok"]
        if not ver["ok"]:
            print(f"  A-MISS pair{i} proof errors: {ver['errors'][:2]}")
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1, "drift_hit": drift_hit,
            "drift_tot": drift_tot, "rest_hit": rest_hit, "rest_tot": rest_tot,
            "proof_ok": proof_ok, "n": len(_PAIRS), "fg": fg}


# ---------------------------------------------------------------------------
# Part B: correction-compile held-out lift
# ---------------------------------------------------------------------------

_FIELDS: dict[str, tuple[list[str], list[str]]] = {
    "fee": (["Service Fee 500", "Monthly service charge applies", "Fee schedule revised upward"],
            ["service fee waiver granted", "Annual service charge total", "service schedule confirmed",
             "Revised service fee notice", "service charge dispute filed"]),
    "cap": (["Liability cap set", "Maximum liability ceiling applies", "Cap amount renegotiated"],
            ["liability cap increase approved", "ceiling amount updated", "liability ceiling review",
             "renegotiated cap schedule", "maximum liability cap filing"]),
    "term": (["Initial term period", "Term renewal option included", "Extended term schedule"],
            ["term period extension signed", "renewal option exercised", "extended term period notice",
             "Initial term renewal letter", "term schedule amendment"]),
    "rate": (["Rebate rate percent", "Annual rebate calculation", "Rate adjustment quarterly"],
            ["rebate rate increase filed", "quarterly rebate calculation", "rate adjustment approved",
             "Annual rate percent notice", "rebate calculation review"]),
}


def _hit(terms: list[str], verb: str) -> bool:
    vl = verb.lower()
    return any(re.search(_WORD % re.escape(t.lower()), vl) for t in terms if t.strip())


def _run_part_b() -> dict:
    train_txt = " ".join(v for tr, _ in _FIELDS.values() for v in tr)
    doc = Document(format="TXT", pages=[Page(number=1, text=train_txt + " Total 900")])
    priors = [{"name": n, "strategy": "local", "retrieve": []} for n in _FIELDS]
    priors.append({"name": "prior_only", "strategy": "local", "retrieve": ["total"]})
    corrections = [{"field": n, "verbatim": t, "doc_idx": 0}
                   for n, (tr, _) in _FIELDS.items() for t in tr]
    traces = [{"field": n, "verbatim": tr[0], "doc_idx": 0} for n, (tr, _) in _FIELDS.items()]
    traces.append({"field": "prior_only", "verbatim": "Total 900", "doc_idx": 0})
    out, rep = compile_from_corrections(traces, corrections, specs=priors, docs=[doc])
    by_name = {s["name"]: s for s in out}
    tot = base = post = 0
    for n, (_, held) in _FIELDS.items():
        before = next(p.get("retrieve", []) for p in priors if p["name"] == n)
        after = by_name[n].get("retrieve", []) + by_name[n].get("anchors", [])
        for h in held:
            tot += 1
            base += _hit(before, h)
            post += _hit(after, h)
    fg = 0
    for s in out:
        for t in (s.get("retrieve", []) + s.get("anchors", []) + s.get("headings", [])):
            if not re.search(_WORD % re.escape(t.lower()), doc.pages[0].text.lower()):
                fg += 1
    lift = (post - base) / max(tot, 1)
    return {"tot": tot, "base": base, "post": post, "lift": lift,
            "regressions": rep["regressions"], "measured": rep["regressions_measured"],
            "rejected": rep["rejected_anchors"], "fg": fg}


# ---------------------------------------------------------------------------
# Part C: long-recall mechanisms (definition chains + paragraph continuation)
# ---------------------------------------------------------------------------

_CHAINS = [
    ("Covered Service", "Metering Service", "Uptime Warranty"),
    ("Licensed Product", "Deployment Kit", "Support Plan"),
    ("Insured Event", "Claim Notice", "Adjuster Review"),
    ("Vested Award", "Payout Schedule", "Clawback Rule"),
    ("Permitted User", "Access Token", "Audit Trail"),
    ("Eligible Expense", "Receipt Record", "Reimbursement Cap"),
    ("Qualified Bidder", "Tender Offer", "Settlement Date"),
    ("Notified Party", "Cure Period", "Termination Notice"),
]


def _chain_doc(a: str, b: str, c: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text="\n".join([
        "Section 1. Definitions.",
        f'"{a}" means the {b} described in Section 2.',
        "Section 2. Middle.",
        f'"{b}" means handling under the {c}.',
        "Section 3. Tail.",
        f'"{c}" means ninety-nine percent uptime per month.',
    ]))])


def _run_part_c() -> dict:
    def_tot = def_hit = 0
    par_tot = par_hit = 0
    fg = 0
    for a, b, c in _CHAINS:
        doc = _chain_doc(a, b, c)
        g = build_graph(doc)
        res = pull_cross_definition_context(g, ["1"], [f'"{a}" means the {b}'],
                                            max_chars=3500, extra_turns=2)
        def_tot += 3
        def_hit += sum(1 for d in (a, b, c) if d in (res["definitions"] or []))
        for _, _, text in res["entries"]:
            sentence = str(text).split("] ", 1)[-1]
            if sentence not in doc.pages[0].text:
                fg += 1
    for i in range(8):
        paras = [f"Clause {i} part {k} " + ("operative sentence here. " * 14) for k in range(3)]
        doc = Document(format="TXT", pages=[Page(number=1, text="\n\n".join(paras))])
        flag = [MapBlock(block_id="B1", page_number=1, text=paras[1].strip(),
                          node_id=None, span_hash="h")]
        out = expand_paragraph_window(doc, flag, radius=1)
        par_tot += 2
        want = {paras[0].strip(), paras[2].strip()}
        got = {d.split("] ", 1)[1] for d in out}
        par_hit += len(want & got)
        for d in out:
            if d.split("] ", 1)[1] not in doc.pages[0].text:
                fg += 1
    tot = def_tot + par_tot
    hit = def_hit + par_hit
    return {"tot": tot, "hit": hit, "recall": hit / max(tot, 1), "fg": fg}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_suite() -> dict:
    print("LEG30_SUITE (Leg 30, $0):")
    t0 = time.perf_counter()
    a = _run_part_a()
    print(f"  Part A restatement pack (n={a['n']}): alias_f1={a['f1']:.4f} "
          f"(tp={a['tp']} fp={a['fp']} fn={a['fn']}) drift={a['drift_hit']}/{a['drift_tot']} "
          f"restated={a['rest_hit']}/{a['rest_tot']} proof={a['proof_ok']}/{a['n']} fg={a['fg']}")
    b = _run_part_b()
    print(f"  Part B compile lift (n={b['tot']}): base={b['base']}/{b['tot']} post={b['post']}/{b['tot']} "
          f"lift=+{b['lift']:.3f} regressions={b['regressions']} rejected={b['rejected']} fg={b['fg']}")
    c = _run_part_c()
    print(f"  Part C long recall (n={c['tot']}): recall={c['hit']}/{c['tot']} "
          f"({c['recall']:.4f}) fg={c['fg']}")
    gates = {
        "alias_f1": a["f1"] >= 0.90,
        "drift_catch": a["drift_tot"] == 3 and a["drift_hit"] == 3,
        "restated": a["rest_tot"] == 4 and a["rest_hit"] == 4,
        "proof": a["proof_ok"] == a["n"],
        "lift": b["lift"] >= 0.15,
        "no_regress": b["measured"] and b["regressions"] == 0,
        "long_recall": c["recall"] >= 0.82,
        "zero_fg": (a["fg"] + b["fg"] + c["fg"]) == 0,
    }
    ok = all(gates.values())
    print(f"GATES: {'PASS' if ok else 'FAIL'} " + " ".join(f"{k}={'1' if v else '0'}" for k, v in gates.items())
          + f" wall={time.perf_counter() - t0:.1f}s")
    return {"a": a, "b": b, "c": c, "gates": gates, "ok": ok}


def main() -> int:
    res = run_suite()
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
