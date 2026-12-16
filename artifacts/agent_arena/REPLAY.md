# Replaying the Multi-Turn Agent Benchmark

All 20 datarooms are backed by SHA-256-pinned SEC EDGAR filings verified by `evals/edgar_corpus_manifest.json`.

## 1. Verify Cached EDGAR Corpus (Offline)

```bash
python3 evals/fetch_edgar_corpus.py --verify-only
```

## 2. Deterministic `$0` MCP Replay (100 Turns, Keyless)

```bash
python3 evals/eval_arena.py
```

## 3. Live Head-to-Head Benchmark (Raw Model vs Model + `qleric mcp`)

```bash
python3 evals/eval_arena.py --live --model gpt-6.2-sol --write-report
```

## 4. Full Standing Regression Battery (12 `$0` Suites)

```bash
python3 evals/run_battery.py
```
