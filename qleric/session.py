"""In-process LRU session cache for ``qleric mcp``.

Keeps caching, SHA-256 invalidation, immutable probe cloning, and
failed-compile tombstones outside ``qleric/surface.py`` (LOC lock):
  - Parsed ``Document``s (max 64) and ``SessionEntry`` objects (max 16)
    keyed by corpus SHA-256, with automatic superset-session reuse.
  - Immutable probes: ``solve_docs`` clones ``IssuerState`` once internally;
    only verified ``RuleProgram``s, ``compiled_scopes``, and failed-compile
    tombstones merge back.
  - Wire compaction: omits repeated ``capital_structure_summary`` on cached
    follow-up turns (unless debt/finance details are asked) and drops null
    keys (``diff``, ``solution``, ``solver_op``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .documents import parse
from .state import IssuerState, load_state, loads_state
from .trust import PathPolicy

DEFAULT_MAX_SESSIONS = 16
DEFAULT_MAX_DOCS = 64

_SEC_REF_RE = re.compile(r"\b(?:section|sec\.?|article)\s+(\d+(?:\.\d+)*)\b", re.I)
_WORD_RE = re.compile(r"[a-z0-9]{4,}", re.I)
_STOP = frozenset({
    "what", "when", "where", "which", "with", "from", "that", "this", "these",
    "those", "their", "there", "about", "under", "into", "over", "does", "have",
    "based", "provided", "filing", "filings", "exact", "compute", "calculate",
    "show", "give", "list", "please", "could", "would", "should", "using",
})
_CS_RE = re.compile(
    r"\b(?:capital\s+structure|tranch|maturit|debt\s+schedule|total\s+(?:long[- ]term\s+)?debt|note\s+10|senior\s+notes|borrowings|obligations)\b",
    re.I,
)


@dataclass
class SessionEntry:
    """In-memory cached corpus state + compile tombstones."""

    corpus_key: str
    doc_specs: tuple[tuple[str, str, str], ...]  # (doc_id, realpath, sha256)
    state: IssuerState
    tombstones: dict[str, dict[str, Any]] = field(default_factory=dict)
    cs_sent: bool = False


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _scope_key(
    question: str,
    section_ids: Sequence[str] | None,
    terms: Sequence[str] | None,
    lens: str | None,
) -> str:
    secs = sorted({str(s).strip().lower() for s in (section_ids or ()) if str(s).strip()})
    if not secs and question:
        secs = sorted({m.group(1).lower() for m in _SEC_REF_RE.finditer(question)})
    tm = sorted({str(t).strip().lower() for t in (terms or ()) if str(t).strip()})[:6]
    if secs:
        key_obj: dict[str, Any] = {"secs": secs, "terms": tm, "lens": str(lens or "").lower()}
    else:
        toks = sorted({
            w.lower() for w in _WORD_RE.findall(question or "")
            if w.lower() not in _STOP
        })[:5]
        key_obj = {"toks": toks, "terms": tm, "lens": str(lens or "").lower()}
    return hashlib.sha256(_canonical_bytes(key_obj)).hexdigest()[:16]


def _has_explicit_solve_args(args: Mapping[str, Any]) -> bool:
    for k in (
        "op", "proposed_changes", "changes", "target_amount", "target",
        "items", "facts", "overrides", "deltas", "item_overrides",
        "item_deltas", "program",
    ):
        if args.get(k) is not None:
            return True
    return False


def _state_arg(v: Any, policy: PathPolicy | None) -> Any:
    if v is None:
        return None
    if isinstance(v, (IssuerState, dict)):
        return v
    if isinstance(v, str) and v:
        stripped = v.strip()
        if stripped.startswith("{"):
            return loads_state(stripped)
        rp = policy.check_file(v, kind="state") if policy is not None else v
        return load_state(rp)
    raise ValueError("state must be an IssuerState object, JSON string, or state.json path")


class SessionStore:
    """Tier-1 in-process LRU cache for ``qleric mcp``."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_docs: int = DEFAULT_MAX_DOCS,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.max_docs = max(1, int(max_docs))
        self._sha_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
        self._doc_cache: OrderedDict[tuple[str, int, int, str, bool], tuple[bytes, Any, str]] = OrderedDict()
        self._sessions: OrderedDict[str, SessionEntry] = OrderedDict()

    def _stat_sha(self, realpath: str) -> str:
        st = os.stat(realpath)
        skey = (realpath, int(st.st_mtime_ns), int(st.st_size))
        sha = self._sha_cache.get(skey)
        if sha is not None:
            self._sha_cache.move_to_end(skey)
            return sha
        with open(realpath, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        self._sha_cache[skey] = sha
        if len(self._sha_cache) > 256:
            self._sha_cache.popitem(last=False)
        return sha

    def load_doc(
        self,
        path: str,
        extension: str | None = None,
        *,
        detect_strikethroughs: bool = False,
    ) -> tuple[bytes, Any, str]:
        """Parse and stat-cache a local document, returning ``(bytes, Document, sha256)``."""
        rp = os.path.realpath(path)
        ext = (extension or (rp.rsplit(".", 1)[-1] if "." in rp else "")).lower()
        st = os.stat(rp)
        ckey = (rp, int(st.st_mtime_ns), int(st.st_size), ext, bool(detect_strikethroughs))
        hit = self._doc_cache.get(ckey)
        if hit is not None:
            self._doc_cache.move_to_end(ckey)
            return hit
        with open(rp, "rb") as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
        self._sha_cache[(rp, int(st.st_mtime_ns), int(st.st_size))] = sha
        if ext == "txt":
            from .ingest.types import Document, Page

            doc = Document(format="TXT", pages=[Page(number=1, text=data.decode("utf-8", errors="replace"))])
        else:
            doc = parse(data, ext, detect_strikethroughs=detect_strikethroughs)
        val = (data, doc, sha)
        self._doc_cache[ckey] = val
        while len(self._doc_cache) > self.max_docs:
            self._doc_cache.popitem(last=False)
        return val

    def _find_superset_session(self, specs: tuple[tuple[str, str, str], ...]) -> SessionEntry | None:
        need = {(rp, sha) for _did, rp, sha in specs}
        for ck, cand in reversed(list(self._sessions.items())):
            have = {(rp, sha) for _did, rp, sha in cand.doc_specs}
            if need.issubset(have) and self._specs_valid(cand):
                self._sessions.move_to_end(ck)
                return cand
        return None

    def _put_session(self, entry: SessionEntry) -> None:
        self._sessions[entry.corpus_key] = entry
        self._sessions.move_to_end(entry.corpus_key)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def _specs_valid(self, entry: SessionEntry) -> bool:
        for _did, rp, expected_sha in entry.doc_specs:
            try:
                if self._stat_sha(rp) != expected_sha:
                    return False
            except OSError:
                return False
        return True

    def _load_doc_batch(
        self,
        paths: Sequence[str] | None,
        doc_ids: Sequence[str] | None,
        policy: PathPolicy | None,
    ) -> tuple[dict[str, tuple[bytes, Any, str]] | None, tuple[tuple[str, str, str], ...]]:
        if not paths:
            return None, ()
        checked = policy.check_files(paths, kind="filing") if policy is not None else [os.path.realpath(p) for p in paths]
        ids = list(doc_ids) if doc_ids else [os.path.basename(p) for p in paths]
        if len(ids) != len(checked):
            raise ValueError(f"doc_ids length {len(ids)} != paths {len(checked)}")
        docs: dict[str, tuple[bytes, Any, str]] = {}
        specs: list[tuple[str, str, str]] = []
        for did, rp in zip(ids, checked):
            data, doc, sha = self.load_doc(rp)
            docs[did] = (data, doc, rp)
            specs.append((did, rp, sha))
        return docs, tuple(specs)

    def run_solve(
        self,
        args: Mapping[str, Any],
        *,
        policy: PathPolicy | None = None,
        include_cache_meta: bool = False,
    ) -> dict[str, Any]:
        """Execute ``solve`` with automatic RAM caching, immutable probes, and compile tombstones."""
        from .surface import _lean_solve_payload, compile_docs, solve_docs

        raw_paths = list(args.get("paths") or [])
        st_in = _state_arg(args.get("state"), policy)
        cmp_docs, _ = self._load_doc_batch(
            list(args.get("compare_paths") or []), args.get("compare_doc_ids"), policy,
        )

        docs: dict[str, tuple[bytes, Any, str]] | None = None
        entry: SessionEntry | None = None
        state_hit = False

        if raw_paths:
            docs, specs = self._load_doc_batch(raw_paths, args.get("doc_ids"), policy)
            corpus_key = hashlib.sha256(
                _canonical_bytes([(did, sha) for did, _rp, sha in specs])
            ).hexdigest()
            cached = self._sessions.get(corpus_key)
            if cached is not None and self._specs_valid(cached):
                entry = cached
                self._sessions.move_to_end(corpus_key)
                state_hit = True
            else:
                sup = self._find_superset_session(specs)
                if sup is not None:
                    entry = sup
                    state_hit = True
                elif st_in is None:
                    comp = compile_docs(
                        docs, "", issuer_id=str(args.get("issuer_id") or ""),
                        no_llm=True, as_of=args.get("as_of"),
                    )
                    entry = SessionEntry(corpus_key, specs, IssuerState.from_dict(comp["state"]), {})
                    self._put_session(entry)

        question = str(args.get("question") or "")
        explicit_solve = _has_explicit_solve_args(args)
        skey = _scope_key(question, args.get("section_ids"), args.get("terms"), args.get("lens"))
        raw_no_llm = args.get("no_llm")
        req_no_llm = bool(raw_no_llm) if raw_no_llm is not None else (not explicit_solve)
        tombstone_hit = False
        program_hit = bool(entry is not None and entry.state.programs)

        effective_no_llm = req_no_llm
        if entry is not None and not req_no_llm and not program_hit and skey in entry.tombstones and args.get("program") is None:
            effective_no_llm = True
            tombstone_hit = True

        # Immutable probe: solve_docs clones IssuerState once internally.
        work_state = st_in if st_in is not None else (entry.state if entry is not None else None)
        changes = args.get("proposed_changes") if args.get("proposed_changes") is not None else args.get("changes")
        req_max_chars = args.get("max_chars")
        eff_max_chars = int(req_max_chars) if req_max_chars else (4500 if (state_hit and include_cache_meta) else 6000)

        result = solve_docs(
            docs,
            question,
            state=work_state,
            compare_docs=cmp_docs,
            issuer_id=str(args.get("issuer_id") or ""),
            facts=args.get("facts"),
            op=args.get("op"),
            items=args.get("items"),
            overrides=args.get("overrides"),
            deltas=args.get("deltas"),
            lo=args.get("lo"),
            hi=args.get("hi"),
            grid=args.get("grid"),
            proposed_changes=changes,
            target_amount=args.get("target_amount"),
            min_headroom=float(args.get("min_headroom") or 0.0),
            protected_invariants=args.get("protected_invariants"),
            target=args.get("target"),
            section_ids=args.get("section_ids"),
            terms=args.get("terms"),
            assumptions=args.get("assumptions"),
            include_spread=bool(args.get("include_spread")),
            stacking_order=args.get("stacking_order"),
            objective_scope=args.get("objective_scope"),
            objective_tier=args.get("objective_tier"),
            valid_as_of=args.get("valid_as_of"),
            as_of=args.get("as_of"),
            filed_as_of=args.get("filed_as_of"),
            program=args.get("program"),
            program_id=args.get("program_id"),
            program_ids=args.get("program_ids"),
            lens=args.get("lens"),
            no_llm=effective_no_llm,
            max_chars=eff_max_chars,
        )

        # Safe merge-back: ONLY verified programs, compiled_scopes, or compile tombstones.
        if entry is not None and st_in is None and cmp_docs is None:
            res_st = result.get("state") if isinstance(result.get("state"), Mapping) else {}
            res_progs = res_st.get("programs") if isinstance(res_st.get("programs"), Mapping) else {}
            if res_progs and len(res_progs) > len(entry.state.programs):
                for pid, prog in res_progs.items():
                    if pid not in entry.state.programs:
                        entry.state.programs[pid] = prog
                res_scopes = ((res_st.get("doc_index") or {}).get("compiled_scopes") or {})
                if isinstance(res_scopes, Mapping) and res_scopes:
                    entry.state.doc_index.setdefault("compiled_scopes", {}).update(dict(res_scopes))
                entry.tombstones.pop(skey, None)
            elif (
                not effective_no_llm
                and not entry.state.programs
                and question.strip()
                and (float(result.get("cost_usd") or 0.0) > 0.0 or not result.get("ok", True))
            ):
                entry.tombstones[skey] = {
                    "status": "COMPILE_FAILED",
                    "diagnostics": list(result.get("errors") or [])[:3],
                    "ts": round(time.time(), 3),
                }
                if not explicit_solve and not result.get("ok", True) and (
                    result.get("evidence") or result.get("capital_structure_summary")
                ):
                    result["ok"] = True
                    result["compile_note"] = "no_program_compiled_using_grounded_evidence"

        out = result if args.get("include_state") else _lean_solve_payload(result)
        if entry is not None and include_cache_meta:
            for nk in ("diff", "solution", "solver_op"):
                if out.get(nk) is None:
                    out.pop(nk, None)
            wants_cs = (str(args.get("lens") or "").lower() == "finance") or bool(_CS_RE.search(question))
            if state_hit and entry.cs_sent and not wants_cs and out.get("capital_structure_summary"):
                out.pop("capital_structure_summary", None)
            elif out.get("capital_structure_summary"):
                entry.cs_sent = True
            ev = out.get("evidence")
            if state_hit and isinstance(ev, Mapping) and ev.get("text"):
                out["evidence"] = {k: ev[k] for k in ("mode", "char_len", "text") if k in ev}
            out["cache"] = {
                "state_hit": state_hit,
                "program_hit": program_hit,
                "tombstone_hit": tombstone_hit,
            }
        return out
