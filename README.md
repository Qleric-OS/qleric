# qleric

**Neuro-symbolic financial & legal document analysis: Parse → Reconcile → Synthesize → Solve → Discover.**

qleric reads filings, credit agreements, and other dense documents the deterministic way first: structured code extracts tables, values, and dates with exact verbatim grounding; a compiler then turns operative prose into executable rule programs; a solver answers counterfactuals (tipping points, capacity, temporal cliffs, sweeps) at $0. A small model is used only where compilation needs it, fails closed without credentials, and every number it touches is re-grounded against the raw document. A zero-query discovery layer scans whole filing bundles for silent numeric drift, formula/definition changes, internal table↔prose breaks, and covenant-capacity shifts — no question required.

## Install

```bash
pip install -e .          # core: pymupdf + rapidfuzz (PDF/DOCX/HTML, tables, keyless $0 lanes)
pip install -e ".[cli]"   # + python-dotenv for .env credential loading
pip install -e ".[ocr]"   # + rapidocr/onnxruntime for scanned pages
pip install -e ".[all]"   # everything
python3 -m qleric --smoke # import spine + one parse/IR pass; exit 0/1
```

Requires Python ≥ 3.10. No API key is needed for parse, tables, reconcile, discover, program-mode synth, or any solve operation.

## CLI

```bash
qleric ir filing.htm [--markdown] [-o ir.json]        # DocumentIR JSON or grounded Markdown ([p.N @ bbox] citations)
qleric tables filing.htm [-o tables.json]              # stitched hierarchical tables with footnotes + bboxes
qleric reconcile 10k.htm 10ka.htm                      # restated-table reconciliation across ordered filings ($0)
qleric discover 10k.htm 10ka.htm [--top-k 25]          # zero-query discovery over a same-issuer bundle ($0)
qleric synth agreement.pdf amendment.pdf --query "..." # compile a rule program (--dossier-only = $0; --program FILE compiles raw JSON at $0; otherwise proposer loop, spend-capped, fails closed without credentials)
qleric solve program.json --op tipping --target leverage_ratio   # simulate|tipping|capacity|cliffs|sweep at $0
qleric mcp                                             # MCP stdio server (same shared core as the CLI)
```

## Python

```python
import qleric

data = open("filing.htm", "rb").read()
doc = qleric.parse(data, "html")            # PDF/DOCX/HTML/TXT/image
tables = qleric.tables_to_json(doc)         # stitched tables, printed-precision intervals, bboxes

report = qleric.discover_docs([doc])        # zero-query ranked findings at $0 (drift + formulas + internal breaks)
for f in report["findings"][:10]:
    print(f["kind"], f["title"], f["impact_usd"], f["score"])

# Multi-filing: covenant capacity delta across amendments (deterministic, $0)
diff = qleric.diff_covenant_capacity(doc_a, doc_b)
print(diff["direction"], diff["delta_usd"])  # e.g. LOOSENED +125,000,000.0
```

Public API is lazy-loaded from `qleric/__init__.py`: Parse (`parse`, `to_ir`, `tables_to_json`), Reconcile (`reconcile_tables`, `scan_comparative_drift`, `diff_reconciliation_formulas`, `diff_defined_terms`, `locate_covenant_deltas`, `diff_covenant_capacity`), Synthesize (`compile_from_docs`, `compile_rule_program`, `evaluate_program`), Solve (`simulate_program`, `solve_tipping_point`, `solve_max_capacity`, `find_temporal_cliffs`, `sensitivity_sweep`), Discover (`rank_findings`, `discover_internal_breaks`, `confirm_ambiguous_findings`), plus the shared CLI/MCP core (`discover_docs`, `synth_docs`, `solve_program`).

## MCP tools

`qleric mcp` serves: `read_pages`, `find_quote`, `parse_ir`, `extract_tables`, `build_dependency_graph`, `reconcile_corpus_tables`, `discover`, `synth`, `solve` — designed to be driven by external agents over stdio JSON-RPC. CLI and MCP parity is covered in `tests/test_leg47_surface.py`.

## How it works

1. **Parse** — documents become a typed IR; tables are stitched across pages with hierarchical headers, footnote identity, printed-precision (half-ULP) intervals, and bboxes.
2. **Reconcile** — claims are aligned across filings (restatements, amendments, renamed rows, segment scopes); comparisons fire only when printed-precision intervals are disjoint, so rounding re-presentations (`$412.8M` vs `412,847` thousands) never read as contradictions.
3. **Synthesize** — operative clauses compile into verified rule programs (`program.py`); unchanged clauses share one compiled AST across amendments so diffs stay symmetric.
4. **Solve** — exact counterfactuals on compiled state at $0: breach tipping points, stackable capacity, waiver snap-back cliffs, scenario sweeps.
5. **Discover** — with no query at all, bundles are scanned for silent drift, Non-GAAP formula/definition shifts, internal breaks, and covenant-capacity deltas, then precision-ranked with suppression of cosmetic/rounding noise.

Every numeric claim carries its verbatim span, page, and position; unverifiable claims fail closed (`UNVERIFIABLE` / suppressed) rather than being guessed. Costs are reported per call; the deterministic lanes cost $0.

## Evidence

- Capability ladder (non-gated thermometer, L0–L5): `.agents/task-rubric.md`
- Leg-47 public discovery audit (36 issuers / 115 SEC filings): `artifacts/v6_edgar_discoveries/DISCOVERY_REPORT.md` — on the definitive post-guards scan (prose lane excluded from ranking) mechanical precision 0.96 (24/25), **agent-analyst precision 0.16** (4/25 verified: ADBE FY2023/FY2024 other-non-cash comparative revisions + EQT/TALO covenant-capacity amendments with deduped basket derivations): the residual gap is pairing identity (cross-table row collisions, incomplete child blocks), published verbatim with zero cherry-picking. The analyst layer is agent adjudication encoded in `evals/eval_v6_discovery.py`, not independent human annotation.
- Standing suites: `evals/run_battery.py`, `evals/eval_leg44.py` (silent-drift discovery), `evals/eval_leg45.py`, `evals/eval_leg46.py`, `evals/eval_v6_discovery.py` (this audit, replayable via `--write-report`).
- EDGAR corpus is SHA-256-pinned and reproducible offline: `python3 evals/fetch_edgar_corpus.py --verify-only`

## Repository layout

```
qleric/
  ingest/         parse: PDF/DOCX/HTML/image -> Document
  ir.py           DocumentIR + grounded Markdown renderers
  tables/         stitch, hierarchy, claims, reconcile/drift, breaks, formulas
  corpus/         dependency graph, closure, operative resolution
  temporal/       validity, defined-term diffs, covenant locator + capacity diff
  synth/          dossier building for compilation
  program.py      rule-program compiler + evaluator
  solve/          simulate, tipping points, capacity, cliffs, sweeps, stacking
  discover.py     zero-query ranking: suppression + materiality + dedupe
  surface.py      shared CLI/MCP core (discover_docs / synth_docs / solve_program)
  cli.py, mcp.py  qleric command + MCP stdio server
evals/            leg suites + EDGAR fetch/verify + scan runner
tests/            pytest suites incl. structural ceilings (test_resolve_lock.py)
artifacts/        published reports (v6 discovery audit, arena results)
```

## License

MIT — see `LICENSE`.
