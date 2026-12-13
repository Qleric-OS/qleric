# REPLAY — V5 Frontier Arena (Leg 43.3)

## 1. Fetch + verify the pinned corpus ($0 after first fetch)

```bash
python3 evals/fetch_edgar_corpus.py              # fetch + SHA-256 verify every pinned filing
python3 evals/fetch_edgar_corpus.py --verify-only  # offline re-hash; expect failures=0
```

Docs are resolved ONLY via `corpus_fragment.json` `cache_filename` + sha256 (`/tmp/qleric_edgar_cache` or `$QLERIC_EDGAR_CACHE`). The harness never globs the cache.

## 2. Hermetic replay ($0, offline) — regrade archived raw responses

```bash
python3 evals/eval_v5_arena.py            # self-tests + replay-verify of arena_manifest.json
python3 evals/eval_v5_arena.py --replay   # regrade + regenerate ARENA_RESULTS.md from the manifest
python3 -m pytest tests/test_leg43_arena.py -q
```

Replay recomputes every arm-task verdict (scale-aware parser, GOLD `tolerance_rel`, fabrication definition) from the archived `raw_response_verbatim` and fails closed (`false_green > 0`) if any archived verdict disagrees.

## 3. Live rerun (priced; refuses placeholder gold / unpriced model / over-cap spend)

```bash
python3 evals/eval_v5_arena.py --live --max-spend 25   # USD cap; estimate printed in manifest before spend
```

Frontier model: `$ARENA_FRONTIER_MODEL` or `gpt-6.2-sol` (repo big tier, priced in `qleric.costs.PRICES`); RAG uses the same model over retrieved chunks (k=10, 3000 chars, overlap 300, BM25-lite). qleric synthesis uses the small tier (`MODEL`, default gpt-6-luna) at ≤$0.05/compile call. Keys via `.env` (`API_KEY`/`OPENAI_API_KEY`).

## 4. Notes on archived rawness

- Frontier/RAG `raw_response_verbatim` = full model JSON output re-serialized (`qleric.lm.chat` parses/strips fences; numeric content exact). Prompts archived verbatim + sha256 per arm-task in `arena_manifest.json`.
- Corpus pp: EDGAR fragment `pp_equivalent = words/500` on `qleric.parse` texts (fragment sha256 in manifest header) — arena never recomputes pp.
