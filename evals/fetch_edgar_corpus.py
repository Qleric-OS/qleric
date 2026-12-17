"""Deterministic fetch + SHA-256 verification for the pinned EDGAR corpus.

Reads ``evals/edgar_corpus_manifest.json`` and downloads every genuine public
SEC filing (10-K/10-K/A pairs + Credit Agreement packages + sequential
10-K/10-K/A/10-Q chains + v8 multi-instrument debt stacks, Leg 47.1 +
v9 blind held-out stacks, Slice 4) in
sorted-URL order with a fixed User-Agent and ``Accept-Encoding: identity``
(no gzip, so bytes are reproducible), verifying the SHA-256 against the
manifest. Zero proprietary files; SEC fair-access limits respected.

SEC Archives HTML carries a rotating-hash bot-mitigation ``<script>`` tag
injected immediately before ``</body>`` (the token path changes between
fetch windows, so raw-byte hashes are not reproducible across fetches).
``normalize_edgar_bytes`` strips that single injected tag before hashing
and before caching; manifest ``sha256``/``bytes`` describe the normalized
bytes, so fetch and ``--verify-only`` agree regardless of which fetch
window produced the cached file.

Usage:
  python3 evals/fetch_edgar_corpus.py [--manifest PATH] [--cache-dir DIR]
                                      [--verify-only]
``--verify-only`` re-hashes already-cached bytes without network access and
fails closed on any missing/mismatched file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

USER_AGENT = "qleric-eval research@example.com"
RETRIES = 3

# The one tag SEC injects into Archives HTML (all 161 cached corpus files
# carry exactly one, immediately before </body>): its src token rotates
# per fetch window, so it is stripped before hashing/caching.
_INJECTED_SCRIPT = re.compile(
    rb'<script type="text/javascript"\s+src="/[^"]*"></script>(?=</body>)',
    re.IGNORECASE)


def normalize_edgar_bytes(raw: bytes) -> bytes:
    """Strip SEC's injected bot-mitigation script tag (see module docstring).

    Idempotent: already-normalized bytes and non-HTML filings pass through
    unchanged. Genuine filing content is never matched — the pattern
    requires the tag to sit immediately before ``</body>``.
    """
    return _INJECTED_SCRIPT.sub(b"", raw)


def _manifest_docs(manifest: dict) -> dict[str, str]:
    """url -> sha256 for every filing in the manifest (deduplicated).

    The same URL may legitimately appear in several sections (e.g. a
    10-K/10-K/A pair extended by a sequential chain); its SHA-256 must
    agree everywhere or the manifest is rejected rather than silently
    re-pinned to whichever section was visited last.
    """
    docs: dict[str, str] = {}

    def _add(f: dict) -> None:
        url, sha = f["url"], f["sha256"]
        if url in docs and docs[url] != sha:
            raise ValueError(f"conflicting sha256 for {url}: {docs[url]} != {sha}")
        docs[url] = sha

    for pair in manifest.get("restatement_pairs") or []:
        for side in ("original", "amended"):
            _add(pair[side])
    for pkg in manifest.get("credit_packages") or []:
        for d in pkg["documents"]:
            _add(d)
    for chain in manifest.get("sequential_chains") or []:
        for d in chain["filings"]:
            _add(d)
    for stack in manifest.get("debt_stacks") or []:
        for d in stack["documents"]:
            _add(d)
    for stack in manifest.get("blind_heldout_stacks") or []:
        for d in stack["documents"]:
            _add(d)
    return docs


def _cache_path(cache_dir: Path, url: str) -> Path:
    parts = url.split("/Archives/edgar/data/", 1)[-1].split("/")
    # parts: [<cik>, <accession-nodash>, <primary-document>]
    return cache_dir / "_".join(parts[-2:])


def _fetch(url: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception as e:  # noqa: BLE001 - retried deterministically below
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed after {RETRIES} attempts: {url}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(
        Path(__file__).resolve().parent / "edgar_corpus_manifest.json"))
    ap.add_argument("--cache-dir", default="/tmp/qleric_edgar_cache")
    ap.add_argument("--verify-only", action="store_true",
                    help="hash cached files only; never touch the network")
    args = ap.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    docs = _manifest_docs(manifest)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for url in sorted(docs):
        want = docs[url]
        path = _cache_path(cache_dir, url)
        if args.verify_only:
            if not path.exists():
                print(f"MISSING {url}")
                failures += 1
                continue
            raw = normalize_edgar_bytes(path.read_bytes())
        elif path.exists() and hashlib.sha256(
                normalize_edgar_bytes(path.read_bytes())).hexdigest() == want:
            print(f"CACHED-OK {path.name}")
            continue
        else:
            raw = normalize_edgar_bytes(_fetch(url))
            path.write_bytes(raw)
            time.sleep(0.11)  # SEC fair access: well under 10 req/s
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            print(f"MISMATCH {url} got={got} want={want}")
            failures += 1
        else:
            print(f"OK {path.name} sha256={got[:16]}... bytes={len(raw)}")
    print(f"checked={len(docs)} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
