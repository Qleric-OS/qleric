# REPLAY — Leg 47.4 audit, exact reproduction

## 1. Fetch pinned raw filings (idempotent, SHA-verified)

```bash
python3 evals/fetch_edgar_corpus.py --manifest evals/edgar_corpus_manifest.json --cache-dir /tmp/qleric_edgar_cache
python3 evals/fetch_edgar_corpus.py --verify-only --manifest evals/edgar_corpus_manifest.json --cache-dir /tmp/qleric_edgar_cache
```
`QLERIC_EDGAR_CACHE` overrides the cache dir. Every accession audited below is resolved through manifest pins, supplemented by findings-stamped pins in `discoveries.json` for 47.1-expansion filings not yet in the repo manifest (manifest pin wins on conflict); SHA-256 of cached bytes must match the pin or the finding is UNVERIFIABLE.

## 2. (Re)generate the discovery scan input (only if `discoveries.json` is absent)

```bash
python3 evals/eval_v6_discovery.py --write-report   # interim fallback scan, clearly labelled in-file
```
Canonical 47.2 input when present: `artifacts/v6_edgar_discoveries/discoveries.json` (schema in `evals/scan_v6_discovery.py`). The interim fallback uses the same $0 lanes (drift / breaks / formulas / defined_terms / covenant_locator) over the pinned manifest.

## 3. Audit top-25 and republish report

```bash
python3 evals/eval_v6_discovery.py --write-report
```
Writes `DISCOVERY_REPORT.md`, `REPLAY.md`, `audit_results.json`, `capability_snapshot.json` under `artifacts/v6_edgar_discoveries/`. Audited set: top 25 of `top_findings` in `discoveries.json` (source: 47.2 discoveries.json).

## 4. Verify integrity (no writes)

```bash
python3 evals/eval_v6_discovery.py
```
Re-audits from raw bytes and asserts the published report contains every audited accession, every TP verbatim span, and every FP verbatim record; hermetic verifier checks run first.

## 5. Audited accessions

- `0001783879-26-000023`
- `0001783879-26-000029`
- `0001628280-25-033777`
- `0001628280-26-003870`
- `0000796343-25-000004`
- `0000796343-26-000003`
- `0001786352-22-000017`
- `0001786352-23-000037`
- `0000813672-21-000009`
- `0000813672-21-000021`
- `0001111711-23-000041`
- `0001783879-26-000062`
- `0001628280-25-016792`
- `0001104659-24-004320`
- `0001104659-24-081501`
- `0001193125-24-271535`
- `0001193125-25-174507`
