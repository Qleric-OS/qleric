"""2-tier content-addressed session & disk cache for ``qleric mcp``.

Keeps all caching, SHA-256 invalidation, immutable probe cloning, and
failed-compile tombstones outside ``qleric/surface.py`` (LOC lock):
  - Tier 1 (in-process LRU): parsed ``Document``s (max 64) and ``SessionEntry``
    objects (max 16) keyed by corpus SHA-256 -> opaque ``session_id`` (``qs_...``).
  - Tier 2 (optional disk cache): atomic ``tmp + os.replace`` JSON under
    ``~/.cache/qleric/v2`` (50 MB LRU cap, SHA-256 verified on read).
  - Immutable probes: every ``solve`` executes on ``entry.state.clone()``; only
    verified ``RuleProgram``s, ``compiled_scopes``, and failed-compile tombstones
    merge back.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .documents import parse
from .state import IssuerState, load_state, loads_state
from .trust import PathPolicy

CACHE_SCHEMA_REV = "v2.1-s7.1"
DEFAULT_MAX_SESSIONS = 16
DEFAULT_MAX_DOCS = 64
DEFAULT_DISK_CAP_BYTES = 50 * 1024 * 1024
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "qleric", "v2")

_SEC_REF_RE = re.compile(r"\b(?:section|sec\.?|article)\s+(\d+(?:\.\d+)*)\b", re.I)
_WORD_RE = re.compile(r"[a-z0-9]{4,}", re.I)
_STOP = frozenset({
    "what", "when", "where", "which", "with", "from", "that", "this", "these",
    "those", "their", "there", "about", "under", "into", "over", "does", "have",
    "based", "provided", "filing", "filings", "exact", "compute", "calculate",
    "show", "give", "list", "please", "could", "would", "should", "using",
})

ProgressFn = Callable[[str, int, int, str], None]


_CS_RE = re.compile(
    r"\b(?:capital\s+structure|tranch|maturit|debt\s+schedule|total\s+(?:long[- ]term\s+)?debt|note\s+10|senior\s+notes|borrowings|obligations)\b",
    re.I,
)


@dataclass
class SessionEntry:
    """In-memory cached corpus state + compile tombstones."""

    session_id: str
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
    """2-tier LRU + atomic disk cache for ``solve`` and MCP Resources."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_docs: int = DEFAULT_MAX_DOCS,
        cache_dir: str | None = DEFAULT_CACHE_DIR,
        disk_cap_bytes: int = DEFAULT_DISK_CAP_BYTES,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.max_docs = max(1, int(max_docs))
        self.cache_dir = os.path.expanduser(cache_dir) if cache_dir else None
        self.disk_cap_bytes = max(65536, int(disk_cap_bytes))
        self._sha_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
        self._doc_cache: OrderedDict[tuple[str, int, int, str, bool], tuple[bytes, Any, str]] = OrderedDict()
        self._sessions: OrderedDict[str, SessionEntry] = OrderedDict()  # corpus_key -> SessionEntry
        self._by_id: dict[str, str] = {}  # session_id -> corpus_key

    def _stat_sha(self, realpath: str) -> tuple[int, int, str]:
        st = os.stat(realpath)
        skey = (realpath, int(st.st_mtime_ns), int(st.st_size))
        sha = self._sha_cache.get(skey)
        if sha is not None:
            self._sha_cache.move_to_end(skey)
            return int(st.st_mtime_ns), int(st.st_size), sha
        with open(realpath, "rb") as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
        self._sha_cache[skey] = sha
        if len(self._sha_cache) > 256:
            self._sha_cache.popitem(last=False)
        return int(st.st_mtime_ns), int(st.st_size), sha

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

    def _disk_path(self, corpus_key: str) -> str | None:
        if not self.cache_dir:
            return None
        return os.path.join(self.cache_dir, f"{corpus_key}.json")

    def _disk_load(self, corpus_key: str) -> tuple[IssuerState, dict[str, dict[str, Any]]] | None:
        dp = self._disk_path(corpus_key)
        if not dp or not os.path.isfile(dp):
            return None
        try:
            with open(dp, "r", encoding="utf-8") as f:
                env = json.load(f)
            if not isinstance(env, dict) or env.get("schema_rev") != CACHE_SCHEMA_REV:
                raise ValueError("schema_rev mismatch")
            if env.get("corpus_key") != corpus_key:
                raise ValueError("corpus_key mismatch")
            body = {"state": env.get("state"), "tombstones": env.get("tombstones") or {}}
            if hashlib.sha256(_canonical_bytes(body)).hexdigest() != env.get("payload_sha256"):
                raise ValueError("payload sha mismatch")
            st = IssuerState.from_dict(body["state"])
            tomb = dict(body["tombstones"])
            try:
                os.utime(dp, None)
            except OSError:
                pass
            return st, tomb
        except Exception:
            try:
                os.unlink(dp)
            except OSError:
                pass
            return None

    def _disk_save(self, entry: SessionEntry) -> None:
        dp = self._disk_path(entry.corpus_key)
        if not dp or not self.cache_dir:
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            body = {"state": entry.state.to_dict(copy=False), "tombstones": entry.tombstones}
            env = {
                "schema_rev": CACHE_SCHEMA_REV,
                "corpus_key": entry.corpus_key,
                "session_id": entry.session_id,
                "payload_sha256": hashlib.sha256(_canonical_bytes(body)).hexdigest(),
                "state": body["state"],
                "tombstones": body["tombstones"],
            }
            tmp = os.path.join(self.cache_dir, f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(env, f, separators=(",", ":"))
            os.replace(tmp, dp)
            self._enforce_disk_cap()
        except OSError:
            pass

    def _enforce_disk_cap(self) -> None:
        if not self.cache_dir or not os.path.isdir(self.cache_dir):
            return
        files: list[tuple[float, int, str]] = []
        total = 0
        for name in os.listdir(self.cache_dir):
            if not name.endswith(".json") or name.startswith("."):
                continue
            fp = os.path.join(self.cache_dir, name)
            try:
                st = os.stat(fp)
                files.append((st.st_mtime, st.st_size, fp))
                total += st.st_size
            except OSError:
                continue
        if total <= self.disk_cap_bytes:
            return
        files.sort(key=lambda x: x[0])
        for _mt, sz, fp in files:
            if total <= self.disk_cap_bytes:
                break
            try:
                os.unlink(fp)
                total -= sz
            except OSError:
                pass

    def _find_superset_session(self, specs: tuple[tuple[str, str, str], ...]) -> SessionEntry | None:
        """Reuse a valid active session whose doc_specs are a superset of ``specs`` (same SHAs)."""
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
        self._by_id[entry.session_id] = entry.corpus_key
        while len(self._sessions) > self.max_sessions:
            old_k, old_e = self._sessions.popitem(last=False)
            if self._by_id.get(old_e.session_id) == old_k:
                self._by_id.pop(old_e.session_id, None)

    def _specs_valid(self, entry: SessionEntry) -> bool:
        for _did, rp, expected_sha in entry.doc_specs:
            try:
                _mt, _sz, cur_sha = self._stat_sha(rp)
            except OSError:
                return False
            if cur_sha != expected_sha:
                return False
        return True

    def get_session(self, session_id: str) -> SessionEntry | None:
        ck = self._by_id.get(session_id)
        if not ck:
            return None
        entry = self._sessions.get(ck)
        if entry is None:
            return None
        if not self._specs_valid(entry):
            self._sessions.pop(ck, None)
            self._by_id.pop(session_id, None)
            return None
        self._sessions.move_to_end(ck)
        return entry

    def list_sessions(self) -> list[SessionEntry]:
        live: list[SessionEntry] = []
        for entry in list(self._sessions.values()):
            if self._specs_valid(entry):
                live.append(entry)
        return live

    def read_resource(self, uri: str) -> tuple[str, str]:
        """Serve ``qleric://session/{session_id}/{capital-structure|programs|sections|state}``."""
        prefix = "qleric://session/"
        if not isinstance(uri, str) or not uri.startswith(prefix):
            raise ValueError(f"unsupported resource URI: {uri}")
        rest = uri[len(prefix):].split("/")
        if len(rest) != 2:
            raise ValueError(f"invalid session resource URI: {uri}")
        sid, view = rest
        entry = self.get_session(sid)
        if entry is None:
            raise KeyError(f"session not found or invalidated: {sid}")
        if view == "capital-structure":
            payload: Any = entry.state.capital_structure or {}
        elif view == "programs":
            payload = entry.state.programs or {}
        elif view == "sections":
            idx = entry.state.doc_index or {}
            payload = {
                "docs": {
                    did: [
                        {"section_id": s.get("section_id"), "title": s.get("title"),
                         "page": s.get("page_number")}
                        for s in (meta.get("sections") or []) if isinstance(s, Mapping)
                    ]
                    for did, meta in (idx.get("docs") or {}).items()
                    if isinstance(meta, Mapping)
                },
                "compiled_scopes": idx.get("compiled_scopes") or {},
            }
        elif view == "state":
            payload = entry.state.to_dict(copy=False)
        else:
            raise ValueError(f"unknown resource view '{view}'; expected capital-structure|programs|sections|state")
        return "application/json", json.dumps(payload, default=str)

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
        progress_cb: ProgressFn | None = None,
        include_session_meta: bool = True,
    ) -> dict[str, Any]:
        """Execute ``solve`` with 2-tier caching, immutable probes, and compile tombstones."""
        from .surface import _lean_solve_payload, compile_docs, solve_docs

        def _prog(stage: str, step: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(stage, step, 5, msg)

        raw_paths = list(args.get("paths") or [])
        session_id_in = str(args.get("session_id") or "").strip()
        st_in = _state_arg(args.get("state"), policy)
        cmp_docs, _ = self._load_doc_batch(list(args.get("compare_paths") or []), args.get("compare_doc_ids"), policy)

        docs: dict[str, tuple[bytes, Any, str]] | None = None
        entry: SessionEntry | None = None
        state_hit = False
        disk_hit = False

        if raw_paths:
            docs, specs = self._load_doc_batch(raw_paths, args.get("doc_ids"), policy)
            _prog("parse", 1, f"Loaded {len(specs)} document(s)")
            corpus_key = hashlib.sha256(
                _canonical_bytes([(did, sha) for did, _rp, sha in specs])
            ).hexdigest()
            sid = f"qs_{corpus_key[:12]}"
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
                else:
                    disk = self._disk_load(corpus_key)
                    if disk is not None:
                        st_d, tomb_d = disk
                        entry = SessionEntry(sid, corpus_key, specs, st_d, tomb_d)
                        self._put_session(entry)
                        state_hit = True
                        disk_hit = True
                    elif st_in is None:
                        comp = compile_docs(
                            docs, "", issuer_id=str(args.get("issuer_id") or ""),
                            no_llm=True, as_of=args.get("as_of"),
                        )
                        st_new = IssuerState.from_dict(comp["state"])
                        entry = SessionEntry(sid, corpus_key, specs, st_new, {})
                        self._put_session(entry)
                        self._disk_save(entry)
        elif session_id_in:
            entry = self.get_session(session_id_in)
            if entry is None:
                return {
                    "ok": False,
                    "error_code": "SESSION_NOT_FOUND",
                    "error": f"unknown or invalidated session_id: {session_id_in}",
                    "hint": "Pass paths=[...] to establish a fresh session (a modified file automatically invalidates prior session IDs).",
                }
            docs = {}
            for did, rp, _sha in entry.doc_specs:
                if policy is not None:
                    policy.check_file(rp, kind="filing")
                data, doc, _ = self.load_doc(rp)
                docs[did] = (data, doc, rp)
            state_hit = True
            _prog("parse", 1, f"Reused session {entry.session_id}")

        _prog("note10", 2, "Capital structure ready")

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

        # Immutable probe: solve_docs clones IssuerState once internally (avoid double deepcopy).
        work_state = st_in if st_in is not None else (entry.state if entry is not None else None)
        changes = args.get("proposed_changes") if args.get("proposed_changes") is not None else args.get("changes")
        req_max_chars = args.get("max_chars")
        eff_max_chars = int(req_max_chars) if req_max_chars else (4500 if (state_hit and include_session_meta) else 6000)

        _prog("pack", 3, "Packing grounded evidence")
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
        _prog("solve", 4, f"Mode={result.get('mode')}")

        # Safe merge-back into cached session: ONLY verified programs, compiled_scopes, or compile tombstones.
        if entry is not None and st_in is None and cmp_docs is None:
            res_st = result.get("state") if isinstance(result.get("state"), Mapping) else {}
            res_progs = res_st.get("programs") if isinstance(res_st.get("programs"), Mapping) else {}
            dirty = False
            if res_progs and len(res_progs) > len(entry.state.programs):
                for pid, prog in res_progs.items():
                    if pid not in entry.state.programs:
                        entry.state.programs[pid] = prog
                        dirty = True
                res_scopes = ((res_st.get("doc_index") or {}).get("compiled_scopes") or {})
                if isinstance(res_scopes, Mapping) and res_scopes:
                    entry.state.doc_index.setdefault("compiled_scopes", {}).update(dict(res_scopes))
                    dirty = True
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
                dirty = True
                # Slice 0 finding: speculative compile failure must not flip grounded $0 evidence to ok=False.
                if not explicit_solve and not result.get("ok", True) and (
                    result.get("evidence") or result.get("capital_structure_summary")
                ):
                    result["ok"] = True
                    result["compile_note"] = "no_program_compiled_using_grounded_evidence"
            if dirty:
                self._disk_save(entry)

        out = result if args.get("include_state") else _lean_solve_payload(result)
        if entry is not None and include_session_meta:
            # Avoid repeating multi-KB capital_structure_summary on cached follow-up turns
            # unless caller explicitly asks for finance lens or debt-schedule details.
            wants_cs = (str(args.get("lens") or "").lower() == "finance") or bool(_CS_RE.search(question))
            if state_hit and entry.cs_sent and not wants_cs and out.get("capital_structure_summary"):
                out["capital_structure_summary"] = {
                    "cached_resource": f"qleric://session/{entry.session_id}/capital-structure",
                }
            elif out.get("capital_structure_summary"):
                entry.cs_sent = True
            # Trim verbose evidence metadata arrays already rendered in evidence.text on cached turns.
            ev = out.get("evidence")
            if state_hit and isinstance(ev, Mapping) and ev.get("text"):
                out["evidence"] = {
                    k: ev[k] for k in ("mode", "char_len", "text") if k in ev
                }
            out["session_id"] = entry.session_id
            out["cache"] = {
                "state_hit": state_hit,
                "disk_hit": disk_hit,
                "program_hit": program_hit,
                "tombstone_hit": tombstone_hit,
            }
        _prog("done", 5, "Complete")
        return out
