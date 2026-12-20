# qleric

**Deterministic finance & legal solver for AI agents (one MCP/CLI tool: `solve`).**

General AI agents already read plain text well with bash and grep. They break down on three specific jobs: reconciling multi-table debt footnotes, computing covenant math without mental-math errors, and refusing to guess when a section is `[Reserved]` or depends on bespoke terms missing from the filing.

`qleric` focuses strictly on those jobs behind one verb — **`solve`**:

- **Reconciled debt schedules (`$0`):** Parses 10-K/10-Q debt footnotes into tranches, maturity walls, and explicit secured/unsecured splits with automatic tie-out checks and zero invented exchange rates.
- **Deterministic covenant math (`~2 ms`):** Compiles covenants lazily on demand and solves leverage/coverage headroom, basket stacking, tipping points, consent/sacred-right gates, and multi-instrument stacks in code — failing closed when required contract inputs are unbound or `[Reserved]`.
- **Filing-to-filing diffs (`$0`):** Compares `10-K → 10-Q → 8-K` filings to report exact financial deltas, tranche changes, and covenant flips.
- **`$0` fast path for lookups:** Read-only clause and schedule questions skip LLM compilation completely and return cited text + compact debt summaries directly.

---

## Measured Results (Unseen SEC Filings)

Controlled 4-arm evaluation across **24 tasks on 10 brand-new, unseen Fortune 500 issuers** (`WYNN`, `LVS`, `ORLY`, `CAR`, `EXPE`, `DVA`, `THC`, `UHS`, `BKR`, `HAL`) with `qleric` frozen beforehand, zero pre-authored rules, and identical `gpt-6-luna` agent loops (6-turn cap, 12k tool output clip). Full report & raw JSON: [`artifacts/v2_blind/REPORT.md`](artifacts/v2_blind/REPORT.md).

| Arm | Pooled Accuracy (`n = 24`) | Latest Blind Set (`n = 12`) | Abstention Traps | Fabrications | Latest `p50` Wall | Latest `$/task` |
|---|---:|---:|---:|---:|---:|---:|
| Raw `bash` (shell only) | 50.0% (12/24) | 66.7% (8/12) | 5 / 7 | 0 | 9.8 s | `$0.00154` |
| `qleric v1.4.0` (10 MCP tools) | 54.2% (13/24) | 58.3% (7/12) | 4 / 7 | 0 | 9.1 s | `$0.00186` |
| `bash` + `qleric solve` CLI | 70.8% (17/24) | 83.3% (10/12) | 4 / 7 | 0 | 7.5 s | **`$0.00121`** |
| **`qleric v2.0.0` (1 MCP tool: `solve`)** | **87.5% (21/24)** | **100.0% (12/12)** | **7 / 7 (100%)** | **0** | **5.5 s** | `$0.00161` |

- **Symbolic solver engagement:** `1.9 ms` median solve time on compiled tasks (`0` fabrications).
- **Cold Note 10 debt reconciliation (`$0`, unseen 10-Ks):** **7 / 10 (70%)** exact/carrying tie-out, **10 / 10** compact state `<= 8 KB`, **0** silent FX or secured-status guesses.

---

## Install

```bash
pip install -e .          # core: HTML/PDF/DOCX parsing, tables, $0 solver & MCP server
pip install -e ".[cli]"   # + python-dotenv for .env API key loading
python3 -m qleric --smoke # quick sanity check
```

Requires Python ≥ 3.10. No API key is needed for `--no-llm` lookups, debt schedules, diffs, or solving over pre-compiled state.

---

## Usage

### MCP Server (Recommended)

Run `qleric mcp` (stdio JSON-RPC, MCP `2025-06-18` / `2025-03-26` / `2024-11-05`) in Claude Code, Cursor, Codex, or any MCP host. It exposes **one tool (`solve`)** plus read-only session Resources (`capital-structure`, `programs`, `sections`, `state`), caches parsed filings across follow-up turns (`~73 ms` follow-ups vs `1.1 s` cold), and confines file access to allowed roots (`--root`, `QLERIC_ALLOWED_ROOTS`, MCP `roots/list`, or `cwd`).

```bash
# Claude Code one-liner (once published to PyPI) or local install:
claude mcp add qleric -- qleric mcp --root /path/to/filings

# Start directly:
qleric mcp --root /path/to/filings   # optional: --cache-dir, --no-cache, --max-file-mb 50
```

### CLI

```bash
# Reconciled debt schedule + grounded clause lookup ($0)
qleric solve 10k.htm indenture.htm -q "What is the maturity wall and Section 9.02 consent threshold?" --no-llm

# Quantitative covenant solve (lazy-compiles only when math is required)
qleric solve 10k.htm credit_agreement.htm -q "Calculate remaining debt headroom at $2.6B EBITDA"

# Compare two filings (10-K -> 10-Q or 8-K amendment)
qleric solve fy25_10k.htm --compare q1_10q.htm --no-llm

# Optional department view
qleric solve 10k.htm indenture.htm -q "..." --lens finance   # or --lens legal
```

---

## Verification

```bash
python3 -m pytest -q          # 1,027 unit tests + trust/protocol & structural locks
python3 evals/run_battery.py  # 14 deterministic $0 regression suites (~60s)
```

## License

MIT — see [`LICENSE`](LICENSE).
