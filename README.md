# qleric

**Turn dense SEC filings and credit agreements into a local, queryable financial model — compiled once, queried in milliseconds for `$0`.**

Most AI document tools re-read raw PDFs and HTML filings on every turn. That works for simple lookups, but breaks down across multi-turn credit and financial work: numbers drift between tables, nested sublimits get double-counted, amendments get misread, and re-sending filings every turn burns time and tokens.

`qleric` separates reading from calculating:

- **Compile once, ask infinitely:** Parse 10-Ks, 10-Qs, 10-K/As, credit agreements, and bond indentures once into a compact, SHA-256-pinned local state file (`IssuerState`) with a `$0` structural document index. Every follow-up runs locally with zero re-parsing and zero LLM calls.
- **Surgical context instead of giant prompts:** Rather than stuffing 60,000+ characters of raw filings into every prompt, `qleric` packs only the exact operative sections, linked definitions, amendments, and financial table rows needed for a question (`<= 6,000` characters, `$0`, ~25 ms) and compiles clauses lazily on demand.
- **Exact math where raw models slip:** Nested sublimits, coupled pro-forma leverage ratios, multi-instrument debt stacks (credit facilities + senior notes + converts), cross-default/cross-acceleration cascades, voting/consent thresholds, minimal surgical amendments, waiver cliffs, and ambiguous clause ranges are solved deterministically in code (~2 ms, `$0`).
- **Plug into any AI assistant:** Runs as a CLI, Python library, or MCP server (`qleric mcp`) — giving any general-purpose model the precision, state tracking, and speed of a dedicated vertical finance platform without locking into one.

---

## Measured Results

Every number below is reproducible offline or via `--live` against SHA-256-pinned SEC EDGAR filings. Zero LLM-as-judge grading; every failure on both arms is published verbatim.

### 1. Multi-Turn Analyst Benchmark (20 SEC Companies × 5 Turns)

Five-turn sessions over 20 distinct public companies (baseline compliance → new 10-Q/8-K event propagation → breach tipping point → optimal structuring path → post-waiver cliff + ambiguous clause spread). Full breakdown and every verbatim failure: [`artifacts/agent_arena/ARENA_REPORT.md`](artifacts/agent_arena/ARENA_REPORT.md) | [`REPLAY.md`](REPLAY.md).

| Metric | Raw `gpt-6.2-sol` | `gpt-6.2-sol` + `qleric mcp` | `gpt-6-luna` (small) + `qleric mcp` |
|---|---:|---:|---:|
| **Accuracy (100 graded turns)** | 83.0% (83/100) | **100.0%** (100/100) | **100.0%** (100/100) |
| **Hard turns (Turns 3–5)** | 91.7% (55/60) | **100.0%** (60/60) | **100.0%** (60/60) |
| **Total API cost (20 five-turn sessions)** | `$1.3246` | **`$0.0743`** (`17.8×` cheaper) | **`$0.0031`** (`430×` cheaper) |
| **Local calculation time (Turns 2–5)** | — | **`2.3 ms` median** (`$0`/query) | **`2.3 ms` median** (`$0`/query) |
| **Ungrounded fabrications** | — | **`0`** | **`0`** |

Because `qleric` owns the state and calculations locally, even a small, low-cost model (`gpt-6-luna`) hits 100/100 accuracy at **`$0.00015` per five-turn session**.

### 2. Cold-Start Credit Agreements (22 Real SEC Exhibit 10.1 Filings)

Compiling full credit agreements from raw HTML into verified covenant models (`python3 evals/eval_coldstart.py --live`):

- **Flagship 6 LBO agreements (112–177p — `SAIA`, `KR`, `NI`, `LYB`, `J.Jill`, `Vertiv`):** **6 / 6** compiled (`20 / 21` = **`95.2%`** covenant articles converged in `<= 3` repair rounds)
- **Expanded 22-agreement corpus (ABL, Term Loan B, unitranche, IG revolvers, LBOs):** **21 / 22** compiled (`72 / 81` = `88.9%` articles converged; `100%` prompt-cache reuse across shards and repairs)
- **Sublimit double-counts / fabrications:** **`0`** / **`0`**
- **Cost:** **`$0.0042` median per agreement** (`$0.09` total across all 22 agreements)

### 3. Multi-Instrument Debt Stack Benchmark (13 Hard Credit Tasks)

Hard single-shot credit tasks anchored to real multi-document SEC debt stacks (`TALO`, `EQT`, `MKSI`, `LYB` — bank facilities + high-yield / investment-grade / convertible indentures): binding capacity bottlenecks across instruments, J.Crew-style drop-downs, sacred-right voting thresholds, cross-default vs. cross-acceleration cure timelines, A&R definition shifts, and minimal verified amendment synthesis. Full results: [`artifacts/v8_stack/V8_STACK_REPORT.md`](artifacts/v8_stack/V8_STACK_REPORT.md) | Cold-start indenture report: [`artifacts/v8_coldstart/V8_COLDSTART_REPORT.md`](artifacts/v8_coldstart/V8_COLDSTART_REPORT.md).

| Metric | Raw `gpt-6.2-sol` | `gpt-6.2-sol` + `qleric mcp` | `gpt-6-luna` (small) + `qleric mcp` |
|---|---:|---:|---:|
| **Accuracy (13 hard tasks)** | 61.5% (8/13) | 69.2% (9/13) | **92.3%** (12/13) |
| **Total API cost (all 13 tasks)** | `$0.0706` | `$0.0216` (`3.3×` cheaper) | **`$0.0019`** (`38×` cheaper) |
| **Local calculation time** | — | **`2.2 ms` median** (`$0`/query) | **`2.2 ms` median** (`$0`/query) |
| **Ungrounded plan fabrications** | — | **`0`** | **`0`** |

Zero-fallback planner execution (omissions fail honestly); deterministic `$0` replay passes **13/13** at **`0.66 ms` median**.

### 4. Raw-HTML End-to-End Benchmark (Unseen Multi-Document SEC Stacks, Zero Pre-Authored Rules)

End-to-end credit analysis starting strictly from pinned raw SEC HTML filings (credit agreements + senior/convertible indentures + amendments + 10-K/10-Q — zero pre-authored rules), comparing **Raw Flagship at 64,000 chars** against **`qleric mcp` with `<= 6,000`-char surgical context (`10.8×` smaller)**. Full breakdown (validation + frozen blind run published verbatim): [`artifacts/v10_context/V10_CONTEXT_REPORT.md`](artifacts/v10_context/V10_CONTEXT_REPORT.md).

| Split (Pinned Raw SEC HTML) | Raw `gpt-6.2-sol` (64k chars) | `gpt-6.2-sol` + `qleric mcp` (`<= 6k`) | `gpt-6-luna` (small) + `qleric mcp` (`<= 6k`) |
|---|---:|---:|---:|
| **Validation (12 tasks — `NXST`, `ETN`, `MCHP`, `HGV`)** | 41.7% (5/12) | **83.3%** (10/12) | 50.0% (6/12) · `$0.0032`/task |
| **Frozen Blind (6 unseen tasks — `NCLH`, `HLT`)** | 50.0% (3/6) | **83.3%** (5/6) | **66.7%** (4/6) · `$0.0025`/task |
| **Max filing context per query** | 64,000 chars | **`<= 5,926` chars** (`10.8×` smaller) | **`<= 5,926` chars** (`10.8×` smaller) |
| **Abstention traps (missing/reserved covenants)** | 100% | **100%** | **100%** |

Even on completely unseen SEC stacks with `qleric` frozen beforehand, a small model (`gpt-6-luna`) backed by `qleric`'s `<= 6k` context packer beats the flagship model at 64k chars by **+16.7 points** at **`3.8×` lower cost**.

---

## Install

```bash
pip install -e .          # core: PDF/DOCX/HTML parsing, tables, keyless $0 engine
pip install -e ".[cli]"   # + python-dotenv for .env API key loading
python3 -m qleric --smoke # quick sanity check (exit 0/1)
```

Requires Python ≥ 3.10. No API key is needed for `--no-llm` compilation, table/amendment diffing, live event propagation, or any local solver call.

---

## Quickstart

### CLI & MCP (`compile` → `diff` → `stress`)

The CLI and `qleric mcp` call the exact same core and return identical JSON:

```bash
# 1. Compile filings once into a local state file
qleric compile 10k.htm credit_agreement.htm [-o state.json]

# 2. Diff & propagate a new filing (10-Q, 10-K/A, or 8-K amendment)
qleric diff state.json q1_10q.htm [-o next_state.json]

# 3. Run counterfactuals locally at $0 in milliseconds
qleric stress state.json --op simulate
qleric stress state.json --op tipping --target ebitda
qleric stress state.json --op path        # max legal capacity + verified step sequence
qleric stress state.json --op spread      # dollar range across ambiguous clauses
qleric stress state.json --op cliffs      # waiver expiration snap-backs
qleric stress state.json --op stack       # binding cap & cascade across multiple instruments
qleric stress state.json --op consent     # required lender/bondholder voting threshold
qleric stress state.json --op amend       # minimal verified edit set to unlock a transaction

# Run as an MCP server for Claude / Cursor / Codex / custom agents
qleric mcp

# Watch a dataroom folder (or SEC CIK) incrementally with atomic state & transition cards
python3 -m qleric.watch --once --dataroom ./filings --issuer-id ADBE
```

### Python

```python
import qleric

# 1. Compile initial filing + covenant rules once ($0 keyless)
d0 = qleric.parse(open("fy24_10k.htm", "rb").read(), "html")
state = qleric.compile_docs({"fy24": d0}, issuer_id="ADBE", program=rules, no_llm=True)["state"]

# 2. Propagate a new 10-Q or 8-K amendment -> compliance flip + exact headroom shift
d1 = qleric.parse(open("q1_10q.htm", "rb").read(), "html")
card = qleric.propagate_filing(state, {"q1": d1}, target_field="cash_and_cash_equivalents", no_llm=True)
print(card["any_breach_flip"], card["program_transitions"][0]["headroom_delta"])

# 3. Ask follow-up structuring & sensitivity questions locally at $0
path = qleric.stress_state(card["state"], op="path")
spread = qleric.stress_state(card["state"], op="spread")
```

---

## Verification

```bash
python3 -m pytest -q                              # 867 unit tests + structural locks
python3 evals/fetch_edgar_corpus.py --verify-only # verify SHA-256 pins on cached SEC filings
python3 evals/run_battery.py                      # 14 deterministic $0 evaluation suites (~50s)
```

See [`evals/README.md`](evals/README.md) for the full suite index.

## Layout

```
qleric/
  ingest/         PDF, DOCX, HTML (incl. iXBRL scale metadata), TXT parsing
  tables/         cross-page table stitching, hierarchy, IFRS/EU decimals, claims, reconciliation
  identity.py     statement-type classification & canonical financial metrics
  corpus/         cross-reference graph & operative section resolution
  diff/           defined-term diffs, redlines, patch amendments, live event propagation
  synth/          $0 doc index & <=6k context packer, sharded & lazy compiler, solver-in-the-loop verification
  program.py      covenant rule compiler, evaluator & trace validator
  program_ir.py   growers, nested sublimits, pro-forma ratios, entity scopes, LTM binding
  solve/          simulation, tipping points, stacking, paths, spread, debt stacks, consent, amendments
  state.py        persistent SHA-256-pinned IssuerState (compact schema 7.1)
  watch.py        incremental dataroom / SEC EDGAR watcher, quarantine & transition cards
  surface.py      shared CLI / MCP execution layer
  cli.py, mcp.py  CLI entrypoint & stdio JSON-RPC MCP server
evals/            14 standing $0 regression suites + live benchmarks + EDGAR manifest
tests/            unit tests organized by subsystem
artifacts/        published benchmark reports & replay instructions
```

## License

MIT — see [`LICENSE`](LICENSE).
