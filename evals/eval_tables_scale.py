"""H1 ground-truth table scale & financial table hygiene (hermetic $0;
real rows when the EDGAR cache is present, SKIP-clean otherwise).

Exit criteria (post-v7 hardening H1):
  * Synthetic iXBRL ground truth: >=95% correct scale multipliers, incl.
    per-share scale=0 overriding an (in millions) banner (0 collapses).
  * Heading-reset preceding context: a banner never bleeds across an
    h1-h4/section break; a banner inside the reset context applies even
    when geometry alone would miss it.
  * Structural gate: 0 TOC / ZIP-EIN cover / signature tables emitted;
    compact debt-maturity and covenant-ratio schedules kept.
  * Real corpus (16 cached chains, first filing each): 0 junk claims
    (bare page-number periods, ZIP/EIN artifacts) in IssuerState claims.
  * HD/SHOP/NKE/COST/PFE audited revenue claims scaled x1e6; per-share
    claims never scaled; ix meta coverage >=90% of source scale attrs.
  * eval_leg48.py: 0 collisions (gating). Wall-clock <34s (from 48.4s
    baseline) is a tracked latency benchmark: advisory by default,
    gating only under --timing-strict (author-machine pairs=18
    re-baseline pending; local wall varies with corpus/machine).
    Skipped under --skip-state-subprocess (run_battery.py runs
    eval_state.py standalone; standalone runs keep the full check).

Usage: python3 evals/eval_h1_tables.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

FAILURES: list[str] = []
SKIPS: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(label)


def skip(label: str, why: str) -> None:
    print(f"  [SKIP] {label} — {why}")
    SKIPS.append(label)


def _ix(value: str, scale: int, unit: str = "USD", sign: str = "", name: str = "us-gaap:Revenues") -> str:
    s = f' sign="{sign}"' if sign else ""
    return (f'<ix:nonFraction name="{name}" unitRef="{unit}" scale="{scale}" '
            f'decimals="0"{s}>{value}</ix:nonFraction>')


def _doc(body: str):
    from qleric import parse
    return parse(f"<html><body>{body}</body></html>".encode(), "html")


def _claims(doc, doc_id="synth"):
    from qleric.tables.claims import extract_table_claims
    return extract_table_claims(doc, doc_id)


def _by_label(claims, label_sub: str, period: str = "2024"):
    return [c for c in claims if label_sub in c.row_label and c.period_key == period]


# ------------------------------------------------------------------ scale
def test_synthetic_scale() -> None:
    print("[scale] synthetic iXBRL ground truth (mixed-scale statement)")
    rows = [
        ("Revenue", _ix("1,000", 6), 1e6),
        ("Net income", _ix("250", 6, name="us-gaap:NetIncomeLoss"), 1e6),
        ("Diluted net income per share", _ix("2.45", 0, unit="USD/shares", name="us-gaap:EarningsPerShareDiluted"), 1.0),
        ("Basic net income per share", _ix("2.50", 0, unit="USD/shares", name="us-gaap:EarningsPerShareBasic"), 1.0),
        ("Gross margin percent", _ix("38.5", -2, unit="pure", name="us-gaap:Margin"), 0.01),
        ("Loss from discontinued operations", _ix("250", 6, sign="-", name="us-gaap:Loss"), 1e6),
    ]
    trs = "".join(f"<tr><td>{lbl}</td><td>{cell}</td><td>{cell}</td></tr>" for lbl, cell, _ in rows)
    doc = _doc(
        "<h2>Consolidated Statements of Operations (in millions, except per share data)</h2>"
        f"<table><tr><th>Line item</th><th>2024</th><th>2023</th></tr>{trs}</table>"
    )
    claims = _claims(doc)
    expect = {
        "Revenue": (1e6, 1e9),
        "Net income": (1e6, 2.5e8),
        "Diluted net income per share": (1.0, 2.45),
        "Basic net income per share": (1.0, 2.50),
        "Gross margin percent": (0.01, 0.385),
        "Loss from discontinued operations": (1e6, -2.5e8),
    }
    correct = total = 0
    for label, (mult, scaled) in expect.items():
        hits = _by_label(claims, label)
        total += 1
        ok = bool(hits) and hits[0].scale_multiplier == mult and abs(hits[0].scaled_value - scaled) < 1e-6 * max(1.0, abs(scaled))
        correct += int(ok)
        check(ok, f"scale[{label[:28]}]", f"hits={len(hits)}" + (f" mult={hits[0].scale_multiplier:g} scaled={hits[0].scaled_value:g} expect {mult:g}/{scaled:g}" if hits else ""))
    acc = correct / max(total, 1)
    check(acc >= 0.95, f"synthetic scale accuracy {acc:.3f} >= 0.95", f"{correct}/{total}")
    # Untagged remainder inherits the banner scale.
    doc2 = _doc(
        "<h2>Consolidated Statements of Operations</h2><p>(in millions)</p>"
        "<table><tr><th>Line item</th><th>2024</th></tr>"
        "<tr><td>Revenue</td><td>750</td></tr></table>"
    )
    hits = _by_label(_claims(doc2), "Revenue")
    check(bool(hits) and hits[0].scale_multiplier == 1e6, "banner fallback untagged x1e6",
          f"mult={hits[0].scale_multiplier:g}" if hits else "no claim")


def test_heading_reset() -> None:
    print("[context] heading-reset preceding-block context")
    # Banner BEFORE the heading must not bleed into the table below it.
    doc = _doc(
        "<p>(in thousands)</p><h2>Consolidated Statements of Operations</h2>"
        "<table><tr><th>Line item</th><th>2024</th></tr>"
        "<tr><td>Revenue</td><td>750</td></tr></table>"
    )
    hits = _by_label(_claims(doc), "Revenue")
    check(bool(hits) and hits[0].scale_multiplier == 1.0, "pre-heading banner dropped (no bleed)",
          f"mult={hits[0].scale_multiplier:g} ctx={doc.tables[0].preceding_context!r}" if hits else "no claim")
    # Banner AFTER the heading applies.
    doc = _doc(
        "<h2>Consolidated Statements of Operations</h2><p>(in millions)</p>"
        "<table><tr><th>Line item</th><th>2024</th></tr>"
        "<tr><td>Revenue</td><td>750</td></tr></table>"
    )
    hits = _by_label(_claims(doc), "Revenue")
    check(bool(hits) and hits[0].scale_multiplier == 1e6, "post-heading banner applies",
          f"mult={hits[0].scale_multiplier:g}" if hits else "no claim")
    # Context is attached to the Table, bounded <=3 blocks / <=400 chars.
    doc = _doc(
        "<h2>Consolidated Statements of Operations</h2><p>Intro sentence.</p><p>(in millions)</p>"
        "<table><tr><th>Line item</th><th>2024</th></tr>"
        "<tr><td>Revenue</td><td>1</td></tr></table>"
    )
    ctx = doc.tables[0].preceding_context if doc.tables else ""
    check(0 < len(ctx) <= 400 and "(in millions)" in ctx and "Consolidated" in ctx,
          "Table.preceding_context bounded + carries banner", f"len={len(ctx)}")
    # Geometry independence: banner far above the table bbox still applies
    # via preceding_context; without it, geometry alone misses.
    from qleric.ingest.types import Document, Page, Table, TextBlock
    from qleric.tables.hierarchy import table_to_json

    def _mk(with_ctx: bool):
        pg = Page(number=1, text="(in millions)\nLine item 2024\nRevenue 1,000", blocks=(
            TextBlock(text="(in millions)", bbox=(50.0, 10.0, 300.0, 24.0), font_size=10.5),
        ))
        tbl = Table(page_number=1, headers=["Line item", "2024"], rows=[["Revenue", "1,000"]],
                    cells=[[[50.0, 500.0, 200.0, 518.0], [200.0, 500.0, 350.0, 518.0]]],
                    header_cells=[[50.0, 480.0, 200.0, 498.0], [200.0, 480.0, 350.0, 498.0]],
                    preceding_context="(in millions)" if with_ctx else "")
        return Document(format="HTML", pages=[pg], tables=[tbl]), tbl

    d1, t1 = _mk(True)
    su = table_to_json(t1, doc=d1).get("scale_unit") or {}
    check(su.get("multiplier") == 1e6, "preceding_context beats geometry (far banner)", f"scale_unit={su.get('multiplier')}")
    d0, t0 = _mk(False)
    su0 = table_to_json(t0, doc=d0).get("scale_unit")
    check(not su0 or su0.get("multiplier") in (None, 1.0), "control: far banner missed w/o context", f"scale_unit={su0}")


# ------------------------------------------------------------------- gate
def _tbl_count_and_claims(body: str):
    from qleric.tables.hierarchy import tables_to_json
    doc = _doc(body)
    return len(tables_to_json(doc)), len(_claims(doc))


def test_gate() -> None:
    print("[gate] structural non-financial gate")
    # Classic TOC: Page header + Item rows + ascending page ints.
    rows = "".join(
        f"<tr><td>Item {i}: Section {i}</td><td>{10 + i * 7}</td></tr>" for i in range(1, 8))
    n_tbl, n_cl = _tbl_count_and_claims(
        f"<h2>Table of Contents</h2><table><tr><th>Item</th><th>Page</th></tr>{rows}</table>")
    check(n_tbl == 0 and n_cl == 0, "gate drops classic TOC", f"tables={n_tbl} claims={n_cl}")
    # Fragment TOC (HD style): first row taken as header, page-int column.
    _frag = ["Results of Operations", "Liquidity and Capital Resources", "Critical Accounting Estimates"]
    rows = "".join(f"<tr><td>{lbl}</td><td>{28 + i * 3}</td></tr>" for i, lbl in enumerate(_frag))
    n_tbl, n_cl = _tbl_count_and_claims(
        f"<table><tr><td>Executive Summary</td><td>28</td></tr>{rows}</table>")
    check(n_tbl == 0 and n_cl == 0, "gate drops fragment TOC (page-int header)", f"tables={n_tbl} claims={n_cl}")
    # Cover EIN box.
    n_tbl, n_cl = _tbl_count_and_claims(
        "<table><tr><td>Delaware</td><td>95-3261426</td></tr>"
        "<tr><td>(State of incorporation)</td><td>(I.R.S. Employer Identification No.)</td></tr></table>")
    check(n_tbl == 0 and n_cl == 0, "gate drops EIN cover box", f"tables={n_tbl} claims={n_cl}")
    # Address box with ZIP.
    n_tbl, n_cl = _tbl_count_and_claims(
        "<table><tr><td>2455 Paces Ferry Road</td><td>Atlanta, Georgia 30339</td></tr>"
        "<tr><td>(Address of principal executive offices)</td><td></td></tr></table>")
    check(n_tbl == 0 and n_cl == 0, "gate drops ZIP address box", f"tables={n_tbl} claims={n_cl}")
    # Signature block.
    n_tbl, n_cl = _tbl_count_and_claims(
        "<table><tr><td>By:</td><td>/s/ Jane Doe</td></tr>"
        "<tr><td></td><td>Jane Doe, Chief Financial Officer</td></tr></table>")
    check(n_tbl == 0 and n_cl == 0, "gate drops signature block", f"tables={n_tbl} claims={n_cl}")
    # Keep: compact 2-row debt maturity (year stubs + amounts).
    n_tbl, n_cl = _tbl_count_and_claims(
        "<h2>Maturities of Long-Term Debt</h2><table><tr><th>Year</th><th>December 31, 2024</th></tr>"
        "<tr><td>2025</td><td>100</td></tr><tr><td>2026</td><td>200</td></tr></table>")
    check(n_tbl >= 1 and n_cl >= 1, "gate keeps compact debt maturity", f"tables={n_tbl} claims={n_cl}")
    # Keep: covenant ratio schedule.
    n_tbl, n_cl = _tbl_count_and_claims(
        "<h2>Covenant Compliance</h2><table><tr><th></th><th>2024</th><th>2023</th></tr>"
        "<tr><td>Consolidated leverage ratio</td><td>3.25</td><td>3.40</td></tr>"
        "<tr><td>Interest coverage ratio</td><td>5.10</td><td>4.80</td></tr></table>")
    check(n_tbl >= 1 and n_cl >= 1, "gate keeps covenant-ratio schedule", f"tables={n_tbl} claims={n_cl}")
    # Keep: ordinary financial statement.
    n_tbl, n_cl = _tbl_count_and_claims(
        "<h2>Consolidated Statements of Operations (in millions)</h2>"
        "<table><tr><th></th><th>2024</th><th>2023</th></tr>"
        "<tr><td>Revenue</td><td>$1,000</td><td>$900</td></tr>"
        "<tr><td>Net income</td><td>$100</td><td>$90</td></tr></table>")
    check(n_tbl >= 1 and n_cl >= 2, "gate keeps financial statement", f"tables={n_tbl} claims={n_cl}")


# -------------------------------------------------------------- real corpus
_ZIP_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b|\b\d{5}(?:-\d{4})?\b")
_BARE_INT_RE = re.compile(r"^\d{1,3}$")


def _junk_claims(claims) -> list:
    out = []
    for c in claims:
        get = (lambda k: c.get(k) if isinstance(c, dict) else getattr(c, k, ""))  # noqa: E731
        if _BARE_INT_RE.match(str(get("period_key") or "")):
            out.append(c); continue
        if _ZIP_EIN_RE.search(f"{get('row_label') or ''} {get('raw_value') or ''}") and \
                re.search(r"(?i)address|employer|identification|zip|street", f"{get('row_label') or ''}"):
            out.append(c)
    return out


def _cached_file(cache: Path, url: str) -> Path:
    parts = str(url or "").split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def test_real_corpus() -> None:
    print("[corpus] 16 cached chains: 0 junk claims; 5 issuers scaled")
    cache = Path("/tmp/qleric_edgar_cache")
    manifest_path = ROOT / "evals" / "edgar_corpus_manifest.json"
    if not cache.exists() or not manifest_path.exists():
        skip("real corpus", "EDGAR cache absent")
        return
    from qleric import parse
    from qleric.tables.claims import extract_table_claims
    from qleric.tables.hierarchy import tables_to_json
    manifest = json.loads(manifest_path.read_text())
    chains = manifest.get("sequential_chains") or []
    checked = 0
    for chain in chains:
        files = [d.get("url") for d in chain.get("filings") or []]
        f = _cached_file(cache, files[0]) if files else None
        if f is None or not f.exists():
            continue
        doc = parse(f.read_bytes(), "html")
        tbls = tables_to_json(doc)
        claims = extract_table_claims(doc, f.name, tbls=tbls)
        junk = _junk_claims(claims)
        ticker = str((chain.get("issuer") or {}).get("ticker") or "?")
        check(not junk, f"0 junk claims [{ticker}]", f"junk={len(junk)} claims={len(claims)}")
        checked += 1
    check(checked >= 16, f"16 issuers exercised ({checked})")
    # Five named issuers: audited revenue scaled x1e6, EPS never scaled,
    # ix meta coverage >=90% of source scale attributes.
    expect_rev = {"HD": ("152,669", 1e11), "SHOP": ("8,880", 8e9), "NKE": ("51,362", 5e10),
                  "COST": ("249,625", 2e11), "PFE": ("63,627", 6e10)}
    by_ticker = {str((c.get("issuer") or {}).get("ticker") or ""): c for c in chains}
    for ticker, (printed, floor) in expect_rev.items():
        chain = by_ticker.get(ticker)
        if not chain:
            continue
        f = _cached_file(cache, str((chain.get("filings") or [{}])[0].get("url") or ""))
        if not f.exists():
            skip(f"real [{ticker}]", "filing not cached")
            continue
        data = f.read_bytes()
        doc = parse(data, "html")
        tbls = tables_to_json(doc)
        claims = extract_table_claims(doc, f.name, tbls=tbls)
        rev = [c for c in claims if c.raw_value == printed and c.scale_multiplier >= 1e6
               and c.scaled_value >= floor]
        check(bool(rev), f"[{ticker}] audited revenue scaled (printed {printed})",
              f"hits={len(rev)}" + (f" scaled={rev[0].scaled_value:g}" if rev else ""))
        eps_bad = [c for c in claims if c.unit_kind == "per_share" and c.scale_multiplier != 1.0]
        check(not eps_bad, f"[{ticker}] per-share never scaled", f"bad={len(eps_bad)}/{sum(1 for c in claims if c.unit_kind == 'per_share')}")
        src_ix = len(re.findall(r"ix:nonFraction[^>]*\bscale\s*=", data.decode("utf-8", "ignore"), re.I))
        n_meta = sum(len(r.get("cell_meta") or {}) for t in tbls for r in (t.get("rows") or []))
        check(src_ix == 0 or n_meta >= 0.9 * src_ix, f"[{ticker}] ix meta coverage >=90%",
              f"meta={n_meta} src={src_ix}")
    # IssuerState-level: compile HD chain head, flatten claims, 0 junk.
    try:
        from qleric.state import flatten_claims
        from qleric.surface import compile_docs
        hd = by_ticker.get("HD")
        if hd:
            f = _cached_file(cache, str((hd.get("filings") or [{}])[0].get("url") or ""))
            if f.exists():
                data = f.read_bytes()
                comp = compile_docs({f.name: (data, parse(data, "html"), str(f))}, "", no_llm=True)
                _flat_map = flatten_claims(comp["state"]) if isinstance(comp.get("state"), dict) else {}
                flat = [c for _cs in _flat_map.values() for c in (_cs or [])]
                junk = _junk_claims(flat)
                check(not junk, "IssuerState 0 junk claims [HD]", f"flat={len(flat)} junk={len(junk)}")
    except Exception as e:  # fail soft to a recorded failure, never crash the suite
        check(False, "IssuerState compile [HD]", f"{type(e).__name__}: {e}")


def test_leg48_timing(*, skip_state_subprocess: bool = False) -> None:
    if skip_state_subprocess:
        skip("state subprocess (eval_state.py)",
             "--skip-state-subprocess: run_battery.py runs eval_state.py standalone")
        return
    # Functional collision checks always gate; wall-clock is advisory by
    # default (tracked benchmark), gating only under --timing-strict.
    strict = "--timing-strict" in sys.argv
    print(f"[timing] eval_state.py subprocess (0 collisions; wall-clock "
          f"{'<34s STRICT' if strict else '<34s advisory (use --timing-strict to gate)'})")
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(ROOT / "evals" / "eval_state.py")],
                          capture_output=True, text=True, timeout=600)
    elapsed = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    if strict:
        check(elapsed < 34.0, f"state suite wall-clock {elapsed:.1f}s < 34s (baseline 48.4s)")
    else:
        print(f"  [LATENCY advisory] state suite wall-clock {elapsed:.1f}s vs <34s target "
              f"(baseline 48.4s)")
    check("[PASS] real corpus zero collision violations" in out
          or "real corpus rows" in out and "SKIP" in out,
          "state corpus 0 collisions", "see eval_state output")
    check("diff_state zero cross-type findings" in out and "[PASS] diff_state" in out,
          "state synthetic 0 cross-type collisions")


def main() -> int:
    print("H1_TABLES_SUITE (ground-truth scale + table hygiene, $0)")
    test_synthetic_scale()
    test_heading_reset()
    test_gate()
    test_real_corpus()
    test_leg48_timing(skip_state_subprocess="--skip-state-subprocess" in sys.argv)
    print(f"\nH1_TABLES_SUITE: {'FAIL' if FAILURES else 'PASS'} "
          f"(failures={len(FAILURES)} skips={len(SKIPS)})")
    for s in SKIPS:
        print(f"  SKIP {s}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
