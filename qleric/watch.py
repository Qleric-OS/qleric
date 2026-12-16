"""Thin incremental filing watcher (Slice E3).

Stdlib-only wrapper around the public ``qleric`` APIs (``parse``,
``compile_docs`` / ``diff_state``, ``load_state``, ``verify_state_pins``).
No core, CLI, or MCP behaviour changes: this module only orchestrates
those APIs plus the filesystem, and compensates five known gaps:

* G1 atomicity -- state is written to ``<name>.tmp.<pid>``, fsynced,
  the previous state preserved as ``state.prev.json``, then
  ``os.replace``d and the directory fsynced (see
  :func:`atomic_write_state`).
* G2 empty SHA pins -- every document is always passed to
  compile/diff as a ``(bytes, Document, archive_path)`` triple, so
  filing records always carry a real SHA-256 pin, and pins are
  re-verified with :func:`verify_state_pins` before anything is saved.
* G3 idempotency -- accepted bytes live in a content-addressed
  ``archive/<sha256>.<ext>`` store and a per-root ledger records
  ``(issuer_id, new_sha, prior_sha)`` transitions.  Keying on the
  pair (plus issuer) instead of the new SHA alone means the same
  omnibus filing can be applied to a second facility/issuer whose
  prior head differs, while a replay against the same issuer is
  skipped.
* G4 fail-closed quarantine -- ``NoTextLayer``, ``EncryptedPDF``,
  any ``"no-text-layer"`` entry in a document's ``reading_order``
  (the mixed-scan trap: text pages mask scanned pages), a
  ``doc_id`` SHA collision, a ledger/state divergence, or an
  ``ok=False`` compile/diff quarantines the bytes under
  ``quarantine/<sha256>.<ext>`` with a JSON sidecar instead of
  ingesting them.  When enabled and installed, an external
  ``ocrmypdf --deskew --skip-text`` pre-pass is attempted first for
  no-text-layer PDFs only.
* G5 reporting / polling -- each accepted transition may emit a
  per-issuer State Transition Card (JSON + Markdown) under
  ``cards/``; :func:`watch_lock` provides an ``fcntl.flock``
  non-blocking ``--once`` dataroom scan, and an optional SEC EDGAR
  fetcher (``submissions/CIK{cik:010d}.json`` -> 8-K Exhibit 10.x)
  feeds the same pipeline.

Run as ``python -m qleric.watch --once --dataroom DIR [--root DIR]
[--issuer-id ID] [--cik N] [--ocr] [--no-cards]``.  Importing this
module imports no qleric tier (all qleric imports are lazy), so the
watcher itself stays stdlib-only at import time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:  # POSIX only; elsewhere the lock degrades to a no-op (documented).
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "WatchConfig", "WatcherConfig", "FilingWatcher", "Watcher",
    "WatchResult", "ScanResult", "IngestResult", "Candidate",
    "WatchError", "WatchLocked",
    "atomic_write_bytes", "atomic_write_json", "atomic_write_state",
    "save_state_atomic", "sha256_bytes", "EMPTY_SHA256", "head_sha",
    "filing_sha_by_doc", "verify_state_pins",
    "content_addressed_path", "archive_bytes", "archive_document",
    "load_ledger", "write_ledger", "save_ledger", "ledger_key",
    "ledger_contains", "ledger_record",
    "reading_order_of", "doc_quarantine_reason",
    "quarantine_reason_for_doc", "quarantine_reason_for_error",
    "ocrmypdf_prepass", "maybe_ocr_prepass",
    "build_transition_card", "render_transition_card_markdown",
    "write_transition_card", "emit_state_transition_card",
    "discover_dataroom_files", "scan_dataroom_files",
    "watch_lock", "watch_once", "run_once", "scan_once",
    "EdgarDocument", "EdgarExhibitRef", "DEFAULT_USER_AGENT",
    "submissions_url", "filing_index_url", "edgar_archive_url",
    "archive_url", "fetch_submissions", "recent_filing_rows",
    "exhibit10_number", "parse_filing_index", "fetch_filing_index",
    "fetch_8k_exhibit10", "fetch_edgar_exhibit10",
    "fetch_edgar_8k_exhibit10", "main",
]

DEFAULT_USER_AGENT = "qleric-watch research@example.com"
DEFAULT_EXTENSIONS = ("pdf", "html", "htm", "xhtml", "docx", "txt")
_EXCLUDED_DIRS = frozenset({"archive", "quarantine", "cards", "__pycache__"})


class WatchError(RuntimeError):
    """Watcher configuration or on-disk ledger/state is unusable."""


class WatchLocked(WatchError):
    """Another watcher instance already holds the flock."""


class _Quarantine(Exception):
    """Internal: this candidate must be quarantined, with ``reason``."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def _normalize_ext(ext: str) -> str:
    return str(ext or "").strip().lower().lstrip(".")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(bytes(data or b"")).hexdigest()


EMPTY_SHA256 = sha256_bytes(b"")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# G1: atomic writes
# ---------------------------------------------------------------------------

def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:  # some platforms/filesystems cannot fsync a directory
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(data: bytes, path: str | Path, *,
                       prev_path: str | Path | None = None) -> Path:
    """Write ``data`` to ``path`` atomically (tmp.<pid> + fsync + replace).

    When ``prev_path`` is given and ``path`` already exists, the current
    destination bytes are first preserved at ``prev_path`` (also
    atomically).  The parent directory is fsynced afterwards.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(bytes(data))
            f.flush()
            os.fsync(f.fileno())
        if prev_path is not None and dest.exists():
            atomic_write_bytes(dest.read_bytes(), prev_path)
        os.replace(tmp, dest)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    _fsync_dir(dest.parent)
    return dest


def atomic_write_json(obj: Any, path: str | Path) -> Path:
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    return atomic_write_bytes(text.encode("utf-8"), path)


def atomic_write_state(state: Any, path: str | Path) -> str:
    """Save an ``IssuerState``/state dict atomically, keeping the previous
    revision at ``<stem>.prev<suffix>`` (``state.prev.json`` by default)."""
    from .state import dumps_state  # public state API (lazy: no import drag)

    dest = Path(path)
    prev = dest.with_name(f"{dest.stem}.prev{dest.suffix}")
    atomic_write_bytes(dumps_state(state).encode("utf-8"), dest, prev_path=prev)
    return str(dest)


def save_state_atomic(state: Any, path: str | Path) -> str:
    return atomic_write_state(state, path)


# ---------------------------------------------------------------------------
# G2: SHA pins + state helpers (public qleric.state APIs, lazy)
# ---------------------------------------------------------------------------

def verify_state_pins(state: Any, base_dir: str | Path | None = None) -> dict[str, Any]:
    """Re-export of the public ``qleric.state.verify_state_pins``."""
    from .state import verify_state_pins as _verify

    return _verify(state, base_dir=str(base_dir) if base_dir is not None else None)


def _filings_of(state: Any) -> list[Mapping[str, Any]]:
    if isinstance(state, Mapping):
        filings = state.get("filings") or []
    else:
        filings = getattr(state, "filings", None) or []
    return [f for f in filings if isinstance(f, Mapping)]


def head_sha(state: Any) -> str:
    """SHA pin of the last filing in ``state`` (empty-hash when none)."""
    filings = _filings_of(state)
    if not filings:
        return EMPTY_SHA256
    return str(filings[-1].get("sha256") or EMPTY_SHA256)


def filing_sha_by_doc(state: Any, doc_id: str) -> str | None:
    for rec in _filings_of(state):
        if str(rec.get("doc_id") or "") == str(doc_id):
            return str(rec.get("sha256") or "")
    return None


def _state_shas(state: Any) -> set[str]:
    return {str(r.get("sha256") or "") for r in _filings_of(state)
            if str(r.get("sha256") or "")}


# ---------------------------------------------------------------------------
# G3: content-addressed archive + idempotency ledger
# ---------------------------------------------------------------------------

def content_addressed_path(sha: str, ext: str, archive_dir: str | Path) -> Path:
    return Path(archive_dir) / f"{sha}.{_normalize_ext(ext) or 'bin'}"


def archive_bytes(data: bytes, ext: str, archive_dir: str | Path) -> Path:
    """Store ``data`` at ``<archive_dir>/<sha256>.<ext>`` (idempotent).

    An existing file whose hash already matches is left untouched;
    a mismatched file (corruption under a content address) is rewritten.
    """
    data = bytes(data or b"")
    dest = content_addressed_path(sha256_bytes(data), ext, archive_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            if _sha256_file(dest) == dest.name.split(".", 1)[0]:
                return dest
        except OSError:
            pass
    return atomic_write_bytes(data, dest)


archive_document = archive_bytes


def ledger_key(issuer_id: str, new_sha: str, prior_sha: str) -> tuple[str, str, str]:
    """Idempotency key for one transition: ``(issuer_id, new_sha, prior_sha)``.

    ``prior_sha`` is the issuer state's head filing SHA before the
    transition.  Including it (and the issuer) is what lets the same
    omnibus filing apply to a second facility while an exact replay
    against the same issuer is recognised.
    """
    return (str(issuer_id), str(new_sha), str(prior_sha))


def load_ledger(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "entries": []}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise WatchError(f"corrupt idempotency ledger {p}: {e}") from e
    if not isinstance(data, Mapping) or not isinstance(data.get("entries"), list):
        raise WatchError(f"corrupt idempotency ledger {p}: expected {{entries: [...]}}")
    entries = []
    for e in data["entries"]:
        if not isinstance(e, Mapping):
            raise WatchError(f"corrupt idempotency ledger {p}: entry is not an object")
        entries.append(dict(e))
    return {"version": 1, "entries": entries}


def write_ledger(ledger: Mapping[str, Any], path: str | Path) -> Path:
    entries = [dict(e) for e in (ledger.get("entries") or [])
               if isinstance(e, Mapping)]
    return atomic_write_json({"version": 1, "entries": entries}, path)


save_ledger = write_ledger


def ledger_contains(ledger: Mapping[str, Any], issuer_id: str, new_sha: str,
                    prior_sha: str | None = None) -> bool:
    """True when ``ledger`` already applied ``new_sha`` for this issuer.

    Matches on the pinned ``new_sha`` or on ``orig_sha256`` (the source
    SHA before an OCR pre-pass).  With ``prior_sha`` given, only the
    exact ``(issuer_id, new_sha, prior_sha)`` transition matches.
    """
    for e in ledger.get("entries") or []:
        if not isinstance(e, Mapping):
            continue
        if str(e.get("issuer_id") or "") != str(issuer_id):
            continue
        if str(e.get("new_sha") or "") != str(new_sha) \
                and str(e.get("orig_sha256") or "") != str(new_sha):
            continue
        if prior_sha is not None and str(e.get("prior_sha") or "") != str(prior_sha):
            continue
        return True
    return False


def ledger_record(ledger: dict[str, Any], *, issuer_id: str, doc_id: str,
                  new_sha: str, prior_sha: str, prior_doc_sha: str = "",
                  orig_sha256: str | None = None, ocr_applied: bool = False,
                  archived_path: str = "", op: str = "") -> dict[str, Any]:
    """Append one transition (idempotent on the exact ledger key)."""
    entries = ledger.setdefault("entries", [])
    for e in entries:
        if isinstance(e, Mapping) \
                and ledger_key(str(e.get("issuer_id") or ""),
                               str(e.get("new_sha") or ""),
                               str(e.get("prior_sha") or "")) \
                == ledger_key(issuer_id, new_sha, prior_sha) \
                and str(e.get("doc_id") or "") == str(doc_id):
            return dict(e)
    entry = {
        "seq": len(entries),
        "issuer_id": str(issuer_id),
        "doc_id": str(doc_id),
        "new_sha": str(new_sha),
        "prior_sha": str(prior_sha),
        "prior_doc_sha": str(prior_doc_sha or ""),
        "orig_sha256": str(orig_sha256 or new_sha),
        "ocr_applied": bool(ocr_applied),
        "archived_path": str(archived_path or ""),
        "op": str(op or ""),
    }
    entries.append(entry)
    return entry


# ---------------------------------------------------------------------------
# G4: quarantine classification
# ---------------------------------------------------------------------------

def reading_order_of(doc: Any) -> list[str]:
    """Per-page reading-order labels from ``doc.meta["ingest"]`` (defensive)."""
    meta = doc.get("meta", doc) if isinstance(doc, Mapping) else getattr(doc, "meta", None)
    if isinstance(meta, Mapping):
        ing = meta.get("ingest")
        if isinstance(ing, Mapping) and ing.get("reading_order") is not None:
            return [str(x) for x in ing["reading_order"]]
        ro = getattr(ing, "reading_order", None)
        if ro is not None:
            return [str(x) for x in ro]
        if meta.get("reading_order") is not None:
            return [str(x) for x in meta["reading_order"]]
    ro = getattr(meta, "reading_order", None)
    return [str(x) for x in ro] if ro is not None else []


def doc_quarantine_reason(doc: Any) -> str | None:
    """``"no-text-layer"`` when any page was read as having no text layer."""
    if any("no-text-layer" in ro for ro in reading_order_of(doc)):
        return "no-text-layer"
    return None


quarantine_reason_for_doc = doc_quarantine_reason


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def quarantine_reason_for_error(exc: Any) -> str:
    """Stable quarantine reason token for a parse/ingest exception."""
    try:
        from .ingest.errors import EncryptedPDF, IngestError, LowQualityScan, NoTextLayer
    except Exception:  # pragma: no cover - ingest errors always importable
        return _snake(type(exc).__name__)
    if isinstance(exc, EncryptedPDF):
        return "encrypted_pdf"
    if isinstance(exc, NoTextLayer):
        return "no-text-layer"
    if isinstance(exc, LowQualityScan):
        return "low_quality_scan"
    if isinstance(exc, IngestError):
        return _snake(type(exc).__name__)
    if isinstance(exc, ValueError) and "unsupport" in str(exc).lower():
        return "unsupported_extension"
    return _snake(type(exc).__name__)


def ocrmypdf_prepass(data: bytes, *, enabled: bool = True,
                     executable: str = "ocrmypdf",
                     runner: Callable[[list[str]], Any] | None = None,
                     which: Callable[[str], str | None] | None = None) -> bytes | None:
    """Optional ``ocrmypdf --deskew --skip-text`` pre-pass over PDF ``data``.

    Returns the rewritten bytes, or ``None`` when disabled, the tool is
    not installed (``which`` finds nothing), the runner fails, or it
    produces no output.  ``--skip-text`` preserves any existing text
    layer and OCRs only the pages that lack one.  ``runner(argv)``
    replaces the subprocess call (used by tests / custom launchers); it
    must create the output file at ``argv[-1]`` and may return an exit
    code.  When a ``runner`` is injected the binary is assumed present.
    """
    if not enabled or not data:
        return None
    if runner is None:
        resolved = (which or shutil.which)(executable)
        if not resolved:
            return None
        argv0 = resolved
    else:
        argv0 = executable
    try:
        with tempfile.TemporaryDirectory(prefix="qleric-ocr-") as td:
            src, dst = Path(td) / "in.pdf", Path(td) / "out.pdf"
            src.write_bytes(bytes(data))
            argv = [argv0, "--deskew", "--skip-text", str(src), str(dst)]
            if runner is None:
                subprocess.run(argv, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                rc = runner(argv)
                if isinstance(rc, int) and rc != 0:
                    return None
            if not dst.exists():
                return None
            return dst.read_bytes() or None
    except Exception:
        return None


maybe_ocr_prepass = ocrmypdf_prepass


def _parse_bytes(data: bytes, ext: str) -> Any:
    """Parse via the public ``qleric.parse`` (txt is synthesized locally)."""
    ext = _normalize_ext(ext)
    if ext == "txt":
        from .ingest.types import Document, Page

        return Document(
            format="TXT",
            pages=[Page(number=1, text=bytes(data).decode("utf-8", errors="replace"))],
            meta={"ingest": {"reading_order": ["legacy"]}},
        )
    from qleric import parse  # public API

    return parse(bytes(data), ext)


# ---------------------------------------------------------------------------
# G5a: State Transition Cards
# ---------------------------------------------------------------------------

def _md_cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def build_transition_card(*, issuer_id: str, op: str, doc_ids: Sequence[str],
                          filings: Sequence[Mapping[str, Any]],
                          prior_sha: str, head_sha_after: str,
                          findings: Sequence[Mapping[str, Any]] | None = None,
                          bridge_deltas: Sequence[Mapping[str, Any]] | None = None,
                          program_id: str | None = None,
                          pin_verification: Mapping[str, Any] | None = None,
                          seq: int | None = None,
                          statement_counts: Mapping[str, Any] | None = None) -> dict[str, Any]:
    filings = [dict(f) for f in filings or []]
    findings = [dict(f) for f in findings or []]
    bridges = [dict(b) for b in bridge_deltas or []]
    return {
        "card_type": "state_transition",
        "issuer_id": str(issuer_id),
        "seq": int(seq) if seq is not None else None,
        "op": str(op or ""),
        "doc_ids": [str(d) for d in doc_ids or []],
        "prior_sha": str(prior_sha),
        "head_sha_before": str(prior_sha),
        "new_sha": str(filings[-1].get("sha256") or head_sha_after) if filings
                   else str(head_sha_after),
        "head_sha_after": str(head_sha_after),
        "filings": filings,
        "findings": findings,
        "bridge_deltas": bridges,
        "counts": {"filings": len(filings), "findings": len(findings),
                   "bridge_deltas": len(bridges)},
        "program_id": program_id,
        "statement_counts": dict(statement_counts) if statement_counts else None,
        "pin_verification": dict(pin_verification) if pin_verification else None,
        "ok": True,
    }


def render_transition_card_markdown(card: Mapping[str, Any]) -> str:
    lines = [
        f"# State Transition Card — {_md_cell(card.get('issuer_id') or '')}",
        "",
        f"- seq: `{card.get('seq')}`",
        f"- op: `{_md_cell(card.get('op') or '')}`",
        f"- prior_sha: `{_md_cell(card.get('prior_sha') or '')}`",
        f"- new_sha: `{_md_cell(card.get('new_sha') or '')}`",
        f"- head_sha_after: `{_md_cell(card.get('head_sha_after') or '')}`",
        f"- program_id: `{_md_cell(card.get('program_id') or '')}`",
        "",
        "## Filings",
        "",
        "| doc_id | sha256 | prior_doc_sha | archive |",
        "|---|---|---|---|",
    ]
    for f in card.get("filings") or []:
        lines.append(
            f"| {_md_cell(f.get('doc_id'))} | {_md_cell(f.get('sha256'))} | "
            f"{_md_cell(f.get('prior_doc_sha') or '')} | "
            f"{_md_cell(f.get('archived_path') or f.get('path') or '')} |")
    if not card.get("filings"):
        lines.append("|  |  |  |  |")
    lines += ["", "## Findings", ""]
    findings = card.get("findings") or []
    if findings:
        lines += ["| kind | statement_type | row_key | period_key | old_value | new_value | delta |",
                  "|---|---|---|---|---|---|---|"]
        for f in findings:
            lines.append(
                f"| {_md_cell(f.get('kind'))} | {_md_cell(f.get('statement_type'))} | "
                f"{_md_cell(f.get('row_key'))} | {_md_cell(f.get('period_key'))} | "
                f"{_md_cell(f.get('old_value'))} | {_md_cell(f.get('new_value'))} | "
                f"{_md_cell(f.get('delta'))} |")
    else:
        lines.append("No findings.")
    lines += ["", "## Bridge deltas", ""]
    bridges = card.get("bridge_deltas") or []
    if bridges:
        lines += ["| headline_key | old_value | new_value | delta |", "|---|---|---|---|"]
        for b in bridges:
            lines.append(
                f"| {_md_cell(b.get('headline_key'))} | {_md_cell(b.get('old_value'))} | "
                f"{_md_cell(b.get('new_value'))} | {_md_cell(b.get('delta'))} |")
    else:
        lines.append("No bridge deltas.")
    pv = card.get("pin_verification") or {}
    lines += ["", "## Pin verification", "",
              f"- ok: `{pv.get('ok')}`", f"- checked: `{pv.get('checked')}`", ""]
    return "\n".join(lines)


def _issuer_slug(issuer_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(issuer_id or "")).strip("-") or "issuer"


def write_transition_card(card: Mapping[str, Any], cards_dir: str | Path, *,
                          formats: Sequence[str] = ("json", "markdown")) -> list[Path]:
    """Write ``card`` as JSON and/or Markdown under ``cards_dir`` (atomic)."""
    out = Path(cards_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq = card.get("seq")
    seq_i = int(seq) if isinstance(seq, int) else 0
    head = str(card.get("head_sha_after") or card.get("new_sha") or EMPTY_SHA256)
    base = f"{_issuer_slug(str(card.get('issuer_id') or ''))}-{seq_i:06d}-{head[:12]}"
    paths: list[Path] = []
    fmt = {str(f).lower() for f in formats}
    if fmt - {"json", "markdown"}:
        raise ValueError(f"unsupported card formats: {sorted(fmt - {'json', 'markdown'})}")
    if "json" in fmt:
        paths.append(atomic_write_json(dict(card), out / f"{base}.json"))
    if "markdown" in fmt:
        paths.append(atomic_write_bytes(
            render_transition_card_markdown(card).encode("utf-8"), out / f"{base}.md"))
    return paths


emit_state_transition_card = write_transition_card


# ---------------------------------------------------------------------------
# G5b: flock --once
# ---------------------------------------------------------------------------

@contextmanager
def watch_lock(lock_path: str | Path) -> Iterable[bool]:
    """Hold an exclusive non-blocking flock; yields ``True`` if acquired.

    Contention yields ``False`` (the ``flock -n`` / ``--once``
    contract) instead of raising, so callers can report-and-exit.
    """
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    acquired = True
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            acquired = False
    try:
        yield acquired
    finally:
        if acquired and fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


# ---------------------------------------------------------------------------
# Configuration, candidates, results
# ---------------------------------------------------------------------------

@dataclass
class WatchConfig:
    """Per-issuer watcher configuration.

    ``root`` is the managed home (``state.json``, ``archive/``,
    ``quarantine/``, ``cards/``, ``ledger.json``, lock file).
    ``dataroom`` defaults to ``<root>/dataroom``.  Several issuers may
    share one root (distinct ``state_name`` / ``issuer_id``); they then
    share the archive, cards, and ledger, which is exactly the
    omnibus multi-facility case the G3 ledger keying supports.
    """

    issuer_id: str = ""
    root: Path = Path(".qleric-watch")
    dataroom: Path | None = None
    state_name: str = "state.json"
    cik: int | None = None
    user_agent: str = DEFAULT_USER_AGENT
    emit_cards: bool = True
    card_formats: tuple[str, ...] = ("json", "markdown")
    ocr_enabled: bool = False
    ocrmypdf_executable: str = "ocrmypdf"
    ocrmypdf_runner: Callable[[list[str]], Any] | None = None
    no_llm: bool = True
    query: str = ""
    program: Any = None
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    allow_doc_id_replacement: bool = False
    edgar_enabled: bool = False
    edgar_forms: tuple[str, ...] = ("8-K", "8-K/A")
    edgar_limit: int = 5
    opener: Callable[[str, dict[str, str]], bytes] | None = None
    interval_s: float = 60.0

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if self.dataroom is not None:
            self.dataroom = Path(self.dataroom)
        self.state_name = str(self.state_name or "state.json")
        if Path(self.state_name).name != self.state_name or not self.state_name.endswith(".json"):
            raise ValueError("state_name must be a plain *.json file name")
        exts = tuple(dict.fromkeys(
            e for e in (_normalize_ext(x) for x in self.extensions or ()) if e))
        if not exts:
            raise ValueError("extensions must not be empty")
        self.extensions = exts
        fmts = tuple(dict.fromkeys(str(f).lower() for f in self.card_formats or ()))
        if fmts and set(fmts) - {"json", "markdown"}:
            raise ValueError(f"unsupported card_formats: {fmts}")
        self.card_formats = fmts
        if self.cik is not None:
            self.cik = int(self.cik)
            if self.cik <= 0:
                raise ValueError("cik must be positive")
        self.edgar_limit = int(self.edgar_limit)
        if self.edgar_limit < 0:
            raise ValueError("edgar_limit must be >= 0")
        self.edgar_forms = tuple(dict.fromkeys(
            str(f).strip().upper() for f in self.edgar_forms or () if str(f).strip()))

    @property
    def resolved_dataroom(self) -> Path:
        return self.dataroom if self.dataroom is not None else self.root / "dataroom"

    @property
    def state_path(self) -> Path:
        return self.root / self.state_name

    @property
    def prev_state_path(self) -> Path:
        p = Path(self.state_name)
        return self.root / f"{p.stem}.prev{p.suffix}"

    @property
    def archive_dir(self) -> Path:
        return self.root / "archive"

    @property
    def quarantine_dir(self) -> Path:
        return self.root / "quarantine"

    @property
    def cards_dir(self) -> Path:
        return self.root / "cards"

    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger.json"

    @property
    def lock_path(self) -> Path:
        return self.root / ".watch.lock"


WatcherConfig = WatchConfig


@dataclass
class Candidate:
    """One source document awaiting (or undergoing) ingest."""

    doc_id: str
    data: bytes
    ext: str
    source: str = ""
    doc: Any = None
    used_data: bytes = b""
    pinned_sha: str = ""
    ocr_applied: bool = False
    archived_path: str = ""

    def __post_init__(self) -> None:
        self.doc_id = str(self.doc_id)
        self.data = bytes(self.data or b"")
        self.ext = _normalize_ext(self.ext)

    @property
    def sha256(self) -> str:
        return sha256_bytes(self.data)


@dataclass
class WatchResult:
    ok: bool = False
    issuer_id: str = ""
    state_path: str = ""
    locked: bool = False
    recovered_from_prev: bool = False
    applied: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    bridge_deltas: list[dict[str, Any]] = field(default_factory=list)
    card_paths: list[str] = field(default_factory=list)
    pin_verification: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def doc_ids(self) -> list[str]:
        return [str(a.get("doc_id") or "") for a in self.applied]

    def finalize(self) -> "WatchResult":
        self.ok = not self.errors and not self.quarantined and not self.locked
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "issuer_id": self.issuer_id,
            "state_path": self.state_path, "locked": self.locked,
            "recovered_from_prev": self.recovered_from_prev,
            "applied": self.applied, "skipped": self.skipped,
            "quarantined": self.quarantined, "findings": self.findings,
            "bridge_deltas": self.bridge_deltas,
            "card_paths": self.card_paths,
            "pin_verification": self.pin_verification,
            "errors": self.errors, "warnings": self.warnings,
        }


ScanResult = WatchResult
IngestResult = WatchResult


def discover_dataroom_files(dataroom: str | Path,
                            extensions: Sequence[str] = DEFAULT_EXTENSIONS) -> list[Path]:
    """All scannable files under ``dataroom``, sorted by relative path.

    Hidden entries, the watcher's own ``archive``/``quarantine``/
    ``cards``/``state*`` outputs, and unsupported extensions are excluded.
    """
    root = Path(dataroom)
    if not root.exists():
        raise FileNotFoundError(f"dataroom not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"dataroom is not a directory: {root}")
    exts = {_normalize_ext(e) for e in extensions}
    out: list[Path] = []
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix()):
        rel = p.relative_to(root)
        if any(part.startswith(".") or part.lower() in _EXCLUDED_DIRS
               for part in rel.parts):
            continue
        if not p.is_file() or _normalize_ext(p.suffix) not in exts:
            continue
        if p.name in {"ledger.json", "state.json", "state.prev.json"}:
            continue
        out.append(p)
    return out


scan_dataroom_files = discover_dataroom_files


# ---------------------------------------------------------------------------
# G5c: SEC EDGAR submissions / 8-K Exhibit 10.x fetcher
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EdgarExhibitRef:
    cik: int
    accession: str
    filename: str
    exhibit: str
    doc_id: str
    url: str
    ext: str


@dataclass(frozen=True)
class EdgarDocument:
    doc_id: str
    data: bytes
    ext: str
    url: str
    accession: str
    filename: str
    exhibit: str = ""
    filing_date: str = ""
    form: str = ""


def _cik_int(cik: int) -> int:
    cik_i = int(cik)
    if cik_i <= 0:
        raise ValueError("cik must be positive")
    return cik_i


def _accession_nodash(accession: str) -> str:
    acc = str(accession or "").replace("-", "")
    if not acc.isalnum():
        raise ValueError(f"invalid accession number: {accession!r}")
    return acc


def submissions_url(cik: int) -> str:
    return f"https://data.sec.gov/submissions/CIK{_cik_int(cik):010d}.json"


def filing_index_url(cik: int, accession: str) -> str:
    return (f"https://www.sec.gov/Archives/edgar/data/{_cik_int(cik)}"
            f"/{_accession_nodash(accession)}/index.json")


def edgar_archive_url(cik: int, accession: str, filename: str) -> str:
    name = urllib.parse.quote(str(filename or "").lstrip("/"), safe="/-_.")
    return (f"https://www.sec.gov/Archives/edgar/data/{_cik_int(cik)}"
            f"/{_accession_nodash(accession)}/{name}")


archive_url = edgar_archive_url


def _fetch_bytes(url: str, opener: Callable[[str, dict[str, str]], bytes] | None,
                 user_agent: str) -> bytes:
    headers = {"User-Agent": str(user_agent or DEFAULT_USER_AGENT),
               "Accept-Encoding": "identity"}
    if opener is not None:
        return bytes(opener(url, dict(headers)))
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # SEC fair-access polite fetch
        return resp.read()


def fetch_submissions(cik: int, *, opener: Callable[[str, dict[str, str]], bytes] | None = None,
                      user_agent: str = DEFAULT_USER_AGENT) -> dict[str, Any]:
    raw = _fetch_bytes(submissions_url(cik), opener, user_agent)
    data = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError("EDGAR submissions payload is not a JSON object")
    return data


def recent_filing_rows(submissions: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Columnar ``filings.recent`` arrays zipped into row dicts (newest first)."""
    filings = submissions.get("filings") if isinstance(submissions, Mapping) else None
    recent = filings.get("recent") if isinstance(filings, Mapping) else None
    if not isinstance(recent, Mapping):
        return []
    cols = {k: v for k, v in recent.items() if isinstance(v, list)}
    if not cols:
        return []
    n = min(len(v) for v in cols.values())
    return [{k: v[i] for k, v in cols.items()} for i in range(n)]


_EX10_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])ex(?:hibit)?[-_]?10(?:[.\-_](\d+)|(\d+))?(?=$|[^0-9a-z])")


def exhibit10_number(value: str) -> str | None:
    """Exhibit number (``"10.1"``) encoded in a filename/item type, else None."""
    m = _EX10_RE.search(str(value or ""))
    if not m:
        return None
    suffix = m.group(1) or m.group(2)
    return f"10.{suffix}" if suffix else "10"


def parse_filing_index(data: Any, cik: int, accession: str) -> list[EdgarExhibitRef]:
    """Exhibit 10.x entries of an EDGAR ``index.json`` directory listing."""
    if isinstance(data, (bytes, bytearray)):
        payload = json.loads(bytes(data).decode("utf-8", errors="replace"))
    elif isinstance(data, str):
        payload = json.loads(data)
    else:
        payload = data
    directory = payload.get("directory") if isinstance(payload, Mapping) else None
    items = directory.get("item") if isinstance(directory, Mapping) else \
        (payload.get("item") if isinstance(payload, Mapping) else [])
    refs: list[EdgarExhibitRef] = []
    for item in items or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        exhibit = exhibit10_number(name) or exhibit10_number(str(item.get("type") or ""))
        if not name or exhibit is None:
            continue
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name).stem).strip("-")
        refs.append(EdgarExhibitRef(
            cik=_cik_int(cik), accession=str(accession), filename=name,
            exhibit=exhibit,
            doc_id=f"{_accession_nodash(accession)}-{stem}",
            url=edgar_archive_url(cik, accession, name),
            ext=_normalize_ext(Path(name).suffix) or "bin"))
    return refs


def fetch_filing_index(cik: int, accession: str, *,
                       opener: Callable[[str, dict[str, str]], bytes] | None = None,
                       user_agent: str = DEFAULT_USER_AGENT) -> list[EdgarExhibitRef]:
    raw = _fetch_bytes(filing_index_url(cik, accession), opener, user_agent)
    return parse_filing_index(raw, cik, accession)


def fetch_8k_exhibit10(cik: int, accession: str, *,
                       opener: Callable[[str, dict[str, str]], bytes] | None = None,
                       user_agent: str = DEFAULT_USER_AGENT,
                       filing_date: str = "", form: str = "") -> list[EdgarDocument]:
    """Download every Exhibit 10.x file of one EDGAR filing."""
    docs: list[EdgarDocument] = []
    for ref in fetch_filing_index(cik, accession, opener=opener, user_agent=user_agent):
        docs.append(EdgarDocument(
            doc_id=ref.doc_id,
            data=_fetch_bytes(ref.url, opener, user_agent),
            ext=ref.ext, url=ref.url, accession=ref.accession,
            filename=ref.filename, exhibit=ref.exhibit,
            filing_date=str(filing_date or ""), form=str(form or "")))
    return docs


def fetch_edgar_exhibit10(cik: int, *,
                          opener: Callable[[str, dict[str, str]], bytes] | None = None,
                          user_agent: str = DEFAULT_USER_AGENT,
                          forms: Sequence[str] = ("8-K", "8-K/A"),
                          limit: int = 5, since: str = "") -> list[EdgarDocument]:
    """Exhibit 10.x documents from the newest matching 8-K filings of ``cik``.

    Reads ``submissions/CIK{cik:010d}.json``, filters ``filings.recent``
    to ``forms`` filed on/after ``since`` (ISO date, optional), inspects
    at most ``limit`` filings, and downloads their Exhibit 10.x files.
    """
    wanted = {str(f).strip().upper() for f in forms or ()}
    rows = [r for r in recent_filing_rows(fetch_submissions(
        cik, opener=opener, user_agent=user_agent))
        if str(r.get("form") or "").strip().upper() in wanted
        and (not since or str(r.get("filingDate") or "") >= str(since))]
    docs: list[EdgarDocument] = []
    for row in rows[:int(limit) if int(limit) > 0 else 0]:
        acc = str(row.get("accessionNumber") or "")
        if not acc:
            continue
        docs.extend(fetch_8k_exhibit10(
            cik, acc, opener=opener, user_agent=user_agent,
            filing_date=str(row.get("filingDate") or ""),
            form=str(row.get("form") or "")))
    return docs


fetch_edgar_8k_exhibit10 = fetch_edgar_exhibit10


# ---------------------------------------------------------------------------
# The watcher
# ---------------------------------------------------------------------------

class FilingWatcher:
    """Incremental per-issuer watcher over a dataroom (and optionally EDGAR).

    Accepts a :class:`WatchConfig`, a plain ``dict`` of config fields,
    a root path, or keyword fields: ``FilingWatcher(root, dataroom)``,
    ``FilingWatcher(WatchConfig(...))``, ``FilingWatcher(**fields)``.
    """

    def __init__(self, config: Any = None, *args: Any, **kw: Any):
        if args:
            if len(args) > 1 or "dataroom" in kw:
                raise TypeError("FilingWatcher takes at most root and dataroom positionals")
            kw["dataroom"] = args[0]
        if isinstance(config, (str, Path)):
            if "root" in kw:
                raise TypeError("root given both positionally and by keyword")
            kw["root"] = config
            config = None
        if isinstance(config, Mapping):
            config = WatchConfig(**dict(config))
        if config is None:
            config = WatchConfig(**kw)
        elif kw:
            config = replace(config, **kw)
        if not isinstance(config, WatchConfig):
            raise TypeError(f"expected WatchConfig/dict/path, got {type(config).__name__}")
        self.config = config
        self.root = config.root
        self.state_path = config.state_path

    # -- identity / paths ---------------------------------------------------
    @property
    def issuer_id(self) -> str:
        cfg = self.config
        if cfg.issuer_id:
            return str(cfg.issuer_id)
        if cfg.cik is not None:
            return f"cik-{cfg.cik}"
        if cfg.dataroom is not None:
            return cfg.dataroom.name or "default"
        name = cfg.root.resolve().name if str(cfg.root) not in (".", "") else ""
        return name if name and not name.startswith(".") else "default"

    @property
    def dataroom(self) -> Path:
        return self.config.resolved_dataroom

    # -- state loading --------------------------------------------------------
    def _load_state(self) -> tuple[Any, bool, bool]:
        """``(state, existed, recovered_from_prev)``; fails closed when corrupt."""
        from .state import load_state, new_state

        cfg = self.config
        if cfg.state_path.exists():
            try:
                return load_state(str(cfg.state_path)), True, False
            except Exception as main_err:
                if cfg.prev_state_path.exists():
                    return load_state(str(cfg.prev_state_path)), True, True
                raise WatchError(
                    f"corrupt state {cfg.state_path} and no usable prev: {main_err}"
                ) from main_err
        if cfg.prev_state_path.exists():
            return load_state(str(cfg.prev_state_path)), True, True
        return new_state(self.issuer_id), False, False

    # -- quarantine ------------------------------------------------------------
    def _quarantine(self, result: WatchResult, cand: Candidate, reason: str,
                    detail: str = "") -> dict[str, Any]:
        qpath = archive_bytes(cand.data, cand.ext, self.config.quarantine_dir)
        sha = cand.sha256
        atomic_write_json({
            "doc_id": cand.doc_id, "sha256": sha, "ext": cand.ext,
            "reason": reason, "detail": str(detail or ""), "source": cand.source,
        }, self.config.quarantine_dir / f"{sha}.json")
        entry = {"doc_id": cand.doc_id, "sha256": sha, "reason": reason,
                 "detail": str(detail or ""), "quarantine_path": str(qpath)}
        result.quarantined.append(entry)
        return entry

    def _quarantine_all(self, result: WatchResult, cands: Sequence[Candidate],
                        reason: str, detail: str = "") -> None:
        for cand in cands:
            self._quarantine(result, cand, reason, detail)

    # -- parsing (with OCR rescue) ----------------------------------------------
    def _try_ocr(self, data: bytes) -> bytes | None:
        return ocrmypdf_prepass(
            data, enabled=True, executable=self.config.ocrmypdf_executable,
            runner=self.config.ocrmypdf_runner)

    def _parse_with_rescue(self, cand: Candidate) -> tuple[Any, bytes, bool]:
        """Parse one candidate; raise ``_Quarantine`` on any fail-closed trigger."""
        cfg = self.config

        def rescue(orig_exc: Exception) -> tuple[Any, bytes, bool] | None:
            orig_reason = orig_exc.reason if isinstance(orig_exc, _Quarantine) \
                else quarantine_reason_for_error(orig_exc)
            if orig_reason != "no-text-layer":
                return None  # e.g. encrypted PDFs are never OCR-rescued
            if not (cfg.ocr_enabled and cand.ext == "pdf"):
                return None
            ocr = self._try_ocr(cand.data)
            if ocr is None:
                return None
            try:
                doc = _parse_bytes(ocr, "pdf")
            except Exception as e2:
                raise _Quarantine(orig_reason,
                                  f"{orig_exc}; ocrmypdf retry failed: {e2}") from e2
            if doc_quarantine_reason(doc) is not None:
                raise _Quarantine("no-text-layer",
                                  f"reading_order still no-text-layer after ocrmypdf: "
                                  f"{reading_order_of(doc)}")
            return doc, ocr, True

        def cand_reason(exc: Exception) -> str:
            return quarantine_reason_for_error(exc)

        try:
            doc = _parse_bytes(cand.data, cand.ext)
        except Exception as e:
            rescued = rescue(e)
            if rescued is not None:
                return rescued
            raise _Quarantine(cand_reason(e), str(e)) from e
        if doc_quarantine_reason(doc) is not None:
            detail = f"reading_order contains no-text-layer: {reading_order_of(doc)}"
            rescued = rescue(_Quarantine("no-text-layer", detail))
            if rescued is not None:
                return rescued
            raise _Quarantine("no-text-layer", detail)
        return doc, cand.data, False

    # -- core pipeline (lock must be held) ---------------------------------------
    def _process_locked(self, candidates: Sequence[Candidate],
                        result: WatchResult) -> WatchResult:
        cfg = self.config
        cfg.root.mkdir(parents=True, exist_ok=True)
        cfg.quarantine_dir.mkdir(parents=True, exist_ok=True)
        try:
            ledger = load_ledger(cfg.ledger_path)
        except (WatchError, OSError) as e:
            result.errors.append(str(e))
            return result.finalize()
        try:
            state, existed, recovered = self._load_state()
        except (WatchError, OSError, ValueError) as e:
            result.errors.append(str(e))
            return result.finalize()
        result.recovered_from_prev = recovered
        if recovered:
            result.warnings.append("state recovered from prev revision")
        prior_head = head_sha(state)
        if _filings_of(state):
            result.pin_verification = verify_state_pins(state, base_dir=cfg.root)
            if not result.pin_verification.get("ok"):
                result.errors.append(
                    f"existing pin verification failed: {result.pin_verification}")
                return result.finalize()

        # Batch doc_id collision: one doc_id, several distinct contents.
        by_doc: dict[str, list[Candidate]] = {}
        for cand in candidates:
            by_doc.setdefault(cand.doc_id, []).append(cand)
        collided = {did for did, grp in by_doc.items()
                    if len({c.sha256 for c in grp}) > 1}
        working: list[Candidate] = []
        for cand in candidates:
            if cand.doc_id in collided:
                shas = sorted({c.sha256 for c in by_doc[cand.doc_id]})
                self._quarantine(
                    result, cand, "doc_id_sha_collision",
                    f"batch doc_id {cand.doc_id!r} maps to multiple sha256: {shas}")
            else:
                working.append(cand)

        state_shas = _state_shas(state)
        prepared: list[Candidate] = []
        prior_doc_by_id: dict[str, str] = {}
        for cand in working:
            sha = cand.sha256
            prior_doc_sha = filing_sha_by_doc(state, cand.doc_id) or ""
            prior_doc_by_id[cand.doc_id] = prior_doc_sha
            if sha in state_shas:
                result.skipped.append({"doc_id": cand.doc_id, "sha256": sha,
                                       "reason": "already_applied"})
                continue
            # OCR rescue pins the rewritten bytes, so a re-scan of the
            # original source SHA is recognised via the ledger's
            # orig_sha256 -> new_sha mapping (and the pin is in state).
            ledger_pinned = next(
                (str(e.get("new_sha") or "") for e in ledger.get("entries") or []
                 if isinstance(e, Mapping)
                 and str(e.get("issuer_id") or "") == self.issuer_id
                 and sha in (str(e.get("new_sha") or ""), str(e.get("orig_sha256") or ""))
                 and str(e.get("new_sha") or "") in state_shas),
                "")
            if ledger_pinned:
                result.skipped.append({"doc_id": cand.doc_id, "sha256": sha,
                                       "reason": "already_applied"})
                continue
            if prior_doc_sha and prior_doc_sha != sha \
                    and not cfg.allow_doc_id_replacement:
                self._quarantine(
                    result, cand, "doc_id_sha_collision",
                    f"doc_id {cand.doc_id!r} already pinned to {prior_doc_sha}, "
                    f"refusing silent replacement with {sha}")
                continue
            if ledger_contains(ledger, self.issuer_id, sha, prior_head):
                self._quarantine(
                    result, cand, "ledger_state_divergence",
                    f"ledger already applied ({self.issuer_id}, {sha}, {prior_head}) "
                    "but state does not contain it")
                continue
            if ledger_contains(ledger, self.issuer_id, sha):
                self._quarantine(
                    result, cand, "ledger_state_divergence",
                    f"ledger already applied sha {sha} for {self.issuer_id} "
                    "but state does not contain it")
                continue
            try:
                cand.doc, cand.used_data, cand.ocr_applied = \
                    self._parse_with_rescue(cand)
            except _Quarantine as q:
                self._quarantine(result, cand, q.reason, q.detail)
                continue
            cand.pinned_sha = sha256_bytes(cand.used_data)
            if cand.pinned_sha in state_shas:
                result.skipped.append({"doc_id": cand.doc_id,
                                       "sha256": cand.pinned_sha,
                                       "reason": "already_applied"})
                continue
            arch = archive_bytes(cand.used_data, cand.ext, cfg.archive_dir)
            cand.archived_path = os.path.relpath(arch, cfg.root)
            if cand.ocr_applied:
                archive_bytes(cand.data, cand.ext, cfg.archive_dir)  # source provenance
            prepared.append(cand)

        if not prepared:
            return result.finalize()

        docs_map = {c.doc_id: (c.used_data, c.doc, c.archived_path) for c in prepared}
        try:
            from .surface import compile_docs, diff_state

            if existed:
                applied = diff_state(state, docs_map, query=cfg.query,
                                     no_llm=cfg.no_llm, program=cfg.program)
            else:
                applied = compile_docs(docs_map, cfg.query, issuer_id=self.issuer_id,
                                       program=cfg.program, no_llm=cfg.no_llm)
        except Exception as e:  # fail closed: nothing is persisted
            result.errors.append(f"{type(e).__name__}: {e}")
            self._quarantine_all(result, prepared, "apply_failed", str(e))
            return result.finalize()
        if not applied.get("ok"):
            errs = [str(x) for x in applied.get("errors") or []]
            result.errors.extend(errs or [f"{applied.get('op') or 'apply'} failed"])
            self._quarantine_all(result, prepared, "apply_failed",
                                 "; ".join(result.errors))
            return result.finalize()

        new_state_dict = applied.get("state")
        if not isinstance(new_state_dict, Mapping):
            result.errors.append("apply result carries no state")
            self._quarantine_all(result, prepared, "apply_failed",
                                 "apply result carries no state")
            return result.finalize()
        new_state_dict = dict(new_state_dict)
        filings_by_doc = {str(r.get("doc_id") or ""): r
                          for r in _filings_of(new_state_dict)}
        bad_pin = ""
        for cand in prepared:
            rec = filings_by_doc.get(cand.doc_id) or {}
            if not rec.get("sha256") or str(rec.get("sha256")) != cand.pinned_sha:
                bad_pin = (f"filing {cand.doc_id!r} pin {rec.get('sha256')!r} "
                           f"!= content sha {cand.pinned_sha}")
                break
            if cand.ocr_applied:
                rec["orig_sha256"] = cand.sha256
                rec["ocr_applied"] = True
        if bad_pin:
            result.errors.append(bad_pin)
            self._quarantine_all(result, prepared, "pin_verification_failed", bad_pin)
            return result.finalize()
        result.pin_verification = verify_state_pins(new_state_dict, base_dir=cfg.root)
        if not result.pin_verification.get("ok"):
            detail = f"pin verification failed: {result.pin_verification}"
            result.errors.append(detail)
            self._quarantine_all(result, prepared, "pin_verification_failed", detail)
            return result.finalize()
        try:
            atomic_write_state(new_state_dict, cfg.state_path)
        except OSError as e:
            result.errors.append(f"state write failed: {e}")
            self._quarantine_all(result, prepared, "state_write_failed", str(e))
            return result.finalize()

        # State is committed from here on; ledger/card failures surface as
        # errors on an otherwise-applied result (never silently dropped).
        result.findings = [dict(f) for f in applied.get("findings") or []]
        result.bridge_deltas = [dict(b) for b in applied.get("bridge_deltas") or []]
        for cand in prepared:
            entry = {
                "doc_id": cand.doc_id, "sha256": cand.pinned_sha,
                "prior_sha": prior_head,
                "prior_doc_sha": prior_doc_by_id.get(cand.doc_id, ""),
                "archived_path": cand.archived_path,
            }
            if cand.ocr_applied:
                entry["orig_sha256"] = cand.sha256
                entry["ocr_applied"] = True
            result.applied.append(entry)
            ledger_record(
                ledger, issuer_id=self.issuer_id, doc_id=cand.doc_id,
                new_sha=cand.pinned_sha, prior_sha=prior_head,
                prior_doc_sha=prior_doc_by_id.get(cand.doc_id, ""),
                orig_sha256=cand.sha256, ocr_applied=cand.ocr_applied,
                archived_path=cand.archived_path,
                op=str(applied.get("op") or ""))
        try:
            write_ledger(ledger, cfg.ledger_path)
        except OSError as e:
            result.errors.append(f"ledger write failed (state already saved): {e}")
        if cfg.emit_cards and cfg.card_formats:
            history = new_state_dict.get("history") or []
            seq = None
            if history and isinstance(history[-1], Mapping):
                raw = history[-1].get("seq")
                seq = int(raw) if isinstance(raw, int) else len(history) - 1
            card = build_transition_card(
                issuer_id=self.issuer_id, op=str(applied.get("op") or ""),
                doc_ids=[c.doc_id for c in prepared], filings=result.applied,
                prior_sha=prior_head, head_sha_after=head_sha(new_state_dict),
                findings=result.findings, bridge_deltas=result.bridge_deltas,
                program_id=applied.get("program_id"),
                pin_verification=result.pin_verification, seq=seq,
                statement_counts=applied.get("statement_counts"))
            try:
                result.card_paths.extend(
                    str(p) for p in write_transition_card(
                        card, cfg.cards_dir, formats=cfg.card_formats))
            except OSError as e:
                result.errors.append(f"transition card write failed: {e}")
        return result.finalize()

    # -- public entry points (each takes the flock) -------------------------------
    def scan_once(self, *, include_edgar: bool | None = None) -> WatchResult:
        """One dataroom pass (plus EDGAR when configured or requested)."""
        cfg = self.config
        result = WatchResult(issuer_id=self.issuer_id, state_path=str(cfg.state_path))
        with watch_lock(cfg.lock_path) as acquired:
            if not acquired:
                result.locked = True
                result.errors.append("watcher lock already held by another instance")
                return result.finalize()
            candidates: list[Candidate] = []
            try:
                paths = discover_dataroom_files(cfg.resolved_dataroom, cfg.extensions)
            except OSError as e:
                result.errors.append(f"dataroom scan failed: {e}")
                return result.finalize()
            for path in paths:
                rel = path.relative_to(cfg.resolved_dataroom)
                doc_id = rel.with_suffix("").as_posix()
                try:
                    data = path.read_bytes()
                except OSError as e:
                    result.quarantined.append({
                        "doc_id": doc_id, "sha256": "", "reason": "read_error",
                        "detail": str(e), "quarantine_path": ""})
                    continue
                candidates.append(Candidate(
                    doc_id, data, _normalize_ext(path.suffix), source=str(path)))
            use_edgar = cfg.edgar_enabled if include_edgar is None else include_edgar
            if use_edgar:
                if cfg.cik is None:
                    result.errors.append("EDGAR requested but no cik configured")
                    return result.finalize()
                try:
                    docs = self._edgar_documents()
                except Exception as e:
                    result.errors.append(
                        f"edgar fetch failed: {type(e).__name__}: {e}")
                    return result.finalize()
                candidates.extend(
                    Candidate(d.doc_id, d.data, d.ext, source=d.url) for d in docs)
            return self._process_locked(candidates, result)

    def run_once(self, **kw: Any) -> WatchResult:
        return self.scan_once(**kw)

    def ingest_bytes(self, doc_id: str, data: bytes, ext: str) -> WatchResult:
        result = WatchResult(issuer_id=self.issuer_id, state_path=str(self.config.state_path))
        with watch_lock(self.config.lock_path) as acquired:
            if not acquired:
                result.locked = True
                result.errors.append("watcher lock already held by another instance")
                return result.finalize()
            return self._process_locked(
                [Candidate(str(doc_id), bytes(data), ext, source="bytes")], result)

    def ingest_file(self, path: str | Path, doc_id: str | None = None) -> WatchResult:
        p = Path(path)
        result = WatchResult(issuer_id=self.issuer_id, state_path=str(self.config.state_path))
        try:
            data = p.read_bytes()
        except OSError as e:
            result.quarantined.append({
                "doc_id": str(doc_id or p.stem), "sha256": "",
                "reason": "read_error", "detail": str(e), "quarantine_path": ""})
            return result.finalize()
        return self.ingest_bytes(str(doc_id or p.stem), data, _normalize_ext(p.suffix))

    process_file = ingest_file
    add_file = ingest_file

    def _edgar_documents(self, opener: Any = None) -> list[EdgarDocument]:
        cfg = self.config
        if cfg.cik is None:
            raise WatchError("EDGAR fetch requires a cik")
        return fetch_edgar_exhibit10(
            cfg.cik, opener=opener or cfg.opener, user_agent=cfg.user_agent,
            forms=cfg.edgar_forms, limit=cfg.edgar_limit)

    def ingest_edgar(self, opener: Any = None) -> WatchResult:
        """Fetch 8-K Exhibit 10.x documents for the configured CIK and ingest them."""
        result = WatchResult(issuer_id=self.issuer_id, state_path=str(self.config.state_path))
        with watch_lock(self.config.lock_path) as acquired:
            if not acquired:
                result.locked = True
                result.errors.append("watcher lock already held by another instance")
                return result.finalize()
            try:
                docs = self._edgar_documents(opener=opener)
            except Exception as e:
                result.errors.append(f"edgar fetch failed: {type(e).__name__}: {e}")
                return result.finalize()
            return self._process_locked(
                [Candidate(d.doc_id, d.data, d.ext, source=d.url) for d in docs], result)

    fetch_and_ingest_edgar = ingest_edgar

    def poll(self, max_polls: int | None = 1, *,
             interval_s: float | None = None) -> list[WatchResult]:
        """Repeated :meth:`scan_once` passes (``max_polls=None`` loops forever)."""
        delay = self.config.interval_s if interval_s is None else interval_s
        results: list[WatchResult] = []
        while max_polls is None or len(results) < max_polls:
            results.append(self.scan_once())
            if max_polls is not None and len(results) >= max_polls:
                break
            time.sleep(delay)
        return results

    watch_forever = poll


Watcher = FilingWatcher


def watch_once(config: Any = None, **kw: Any) -> WatchResult:
    """One-shot convenience: build a watcher and run a single scan."""
    return FilingWatcher(config, **kw).scan_once()


run_once = watch_once
scan_once = watch_once


# ---------------------------------------------------------------------------
# CLI: python -m qleric.watch --once ...
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="qleric.watch",
        description="incremental filing watcher: scan a dataroom once under "
                    "flock, compile/diff new filings into per-issuer state")
    ap.add_argument("--once", action="store_true",
                    help="single flock-guarded pass (default when --interval is unset)")
    ap.add_argument("--interval", type=float, default=None,
                    help="poll every N seconds instead of one pass (ignored with --once)")
    ap.add_argument("--dataroom", help="input directory to scan (default: <root>/dataroom)")
    ap.add_argument("--root", help="watcher home: state/archive/cards/ledger "
                                   "(default: <dataroom>/.qleric-watch)")
    ap.add_argument("--issuer-id", default="", help="issuer id (default: cik-<cik> or dataroom name)")
    ap.add_argument("--cik", type=int, default=None, help="SEC CIK; enables the EDGAR 8-K Exhibit 10.x fetcher")
    ap.add_argument("--user-agent", default=DEFAULT_USER_AGENT,
                    help="User-Agent for EDGAR (SEC fair access: name + email)")
    ap.add_argument("--no-cards", action="store_true", help="suppress State Transition Cards")
    ap.add_argument("--ocr", action="store_true",
                    help="allow ocrmypdf --deskew --skip-text rescue when installed")
    ap.add_argument("--llm", action="store_true",
                    help="allow LLM tiers (default: keyless determinism, no_llm)")
    ap.add_argument("--query", default="", help="synthesis query passed to compile/diff")
    args = ap.parse_args(argv)

    dataroom = Path(args.dataroom) if args.dataroom else None
    if args.root:
        root = Path(args.root)
    elif dataroom is not None:
        root = dataroom / ".qleric-watch"
    else:
        root = Path(".qleric-watch")
    cfg = WatchConfig(
        issuer_id=args.issuer_id, root=root, dataroom=dataroom, cik=args.cik,
        user_agent=args.user_agent, emit_cards=not args.no_cards,
        ocr_enabled=args.ocr, no_llm=not args.llm, query=args.query,
        edgar_enabled=args.cik is not None,
        interval_s=args.interval if args.interval is not None else 60.0)
    watcher = FilingWatcher(cfg)
    if args.interval is not None and not args.once:
        try:
            while True:
                res = watcher.scan_once()
                print(json.dumps(res.to_dict(), indent=2, sort_keys=True), flush=True)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
    res = watcher.scan_once()
    print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
