"""Persistent ``IssuerState`` (Leg 48.1): the v7 compile output.

One versioned, SHA-pinned, JSON-portable container for everything a
compile produced — filings, typed statements, reconciliation bridges,
compiled rule programs, legal-branch assumptions, grounded facts, and
the diff history ledger — so later operations (``diff`` / ``stress``)
run with zero raw-file re-parsing and zero LLM calls.

Deterministic serialization: :func:`dumps_state` renders with sorted
keys, 2-space indent, and a trailing newline, so a save -> load -> save
round-trip is bit-identical. Pins are SHA-256 over the exact source
bytes; :func:`verify_state_pins` re-hashes any filing whose path still
resolves and reports mismatches/missing files fail-closed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = [
    "SCHEMA_VERSION", "StateError", "IssuerState", "new_state",
    "sha256_bytes", "sha256_file", "filing_record",
    "dumps_state", "loads_state", "save_state", "load_state",
    "verify_state_pins", "record_history", "upsert_filing",
    "statements_from_claims", "flatten_claims",
]

SCHEMA_VERSION = "7.0"
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class StateError(ValueError):
    """Raised when a serialized state fails schema validation (fail-closed)."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(bytes(data or b"")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class IssuerState:
    """Versioned persistent state for one issuer (schema ``7.0``).

    ``filings`` is the ordered SHA-pinned source ledger;
    ``statements`` maps ``doc_id`` to typed table records
    (``statement_type`` + grounded claim dicts); ``programs`` maps
    ``program_id`` to compiled ``RuleProgram`` dicts;
    ``assumptions`` is the legal-branch registry;
    ``facts`` holds grounded solver bindings; ``history`` is the
    append-only diff ledger (``seq``-stamped, caller data verbatim).
    """

    issuer_id: str = ""
    schema_version: str = SCHEMA_VERSION
    filings: list[dict[str, Any]] = field(default_factory=list)
    statements: dict[str, Any] = field(default_factory=dict)
    reconciliation_bridges: list[dict[str, Any]] = field(default_factory=list)
    programs: dict[str, Any] = field(default_factory=dict)
    assumptions: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "issuer_id": self.issuer_id,
            "filings": copy.deepcopy(self.filings),
            "statements": copy.deepcopy(self.statements),
            "reconciliation_bridges": copy.deepcopy(self.reconciliation_bridges),
            "programs": copy.deepcopy(self.programs),
            "assumptions": copy.deepcopy(self.assumptions),
            "facts": copy.deepcopy(self.facts),
            "history": copy.deepcopy(self.history),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IssuerState":
        if not isinstance(data, Mapping):
            raise StateError(f"state must be a JSON object, got {type(data).__name__}")
        version = str(data.get("schema_version") or "")
        if not version.startswith("7."):
            raise StateError(f"unsupported state schema_version {version!r} (expected '7.x')")
        filings = data.get("filings") or []
        bridges = data.get("reconciliation_bridges") or []
        history = data.get("history") or []
        statements = data.get("statements") or {}
        programs = data.get("programs") or {}
        assumptions = data.get("assumptions") or {}
        facts = data.get("facts") or {}
        for name, val, want in (
                ("filings", filings, list), ("reconciliation_bridges", bridges, list),
                ("history", history, list), ("statements", statements, dict),
                ("programs", programs, dict), ("assumptions", assumptions, dict),
                ("facts", facts, dict)):
            if not isinstance(val, want):
                raise StateError(f"state field {name!r} must be a {want.__name__}")
        return cls(
            issuer_id=str(data.get("issuer_id") or ""),
            schema_version=version,
            filings=copy.deepcopy(list(filings)),
            statements=copy.deepcopy(dict(statements)),
            reconciliation_bridges=copy.deepcopy(list(bridges)),
            programs=copy.deepcopy(dict(programs)),
            assumptions=copy.deepcopy(dict(assumptions)),
            facts=copy.deepcopy(dict(facts)),
            history=copy.deepcopy(list(history)),
        )

    def clone(self) -> "IssuerState":
        """Deep copy in one pass (no to_dict/from_dict double deepcopy).

        Every mutable field is deep-copied exactly once; identity/schema
        strings are immutable and shared. Caller's state stays unmutated
        when the clone is edited (diff_state semantics)."""
        return IssuerState(
            issuer_id=self.issuer_id,
            schema_version=self.schema_version,
            filings=copy.deepcopy(self.filings),
            statements=copy.deepcopy(self.statements),
            reconciliation_bridges=copy.deepcopy(self.reconciliation_bridges),
            programs=copy.deepcopy(self.programs),
            assumptions=copy.deepcopy(self.assumptions),
            facts=copy.deepcopy(self.facts),
            history=copy.deepcopy(self.history),
        )


def new_state(issuer_id: str = "") -> IssuerState:
    return IssuerState(issuer_id=str(issuer_id or ""))


def _coerce(state: Any) -> IssuerState:
    if isinstance(state, IssuerState):
        return state
    if isinstance(state, Mapping):
        return IssuerState.from_dict(state)
    raise StateError(f"expected IssuerState or state dict, got {type(state).__name__}")


def dumps_state(state: Any) -> str:
    """Deterministic JSON rendering (sorted keys; round-trip stable)."""
    return json.dumps(_coerce(state).to_dict(), sort_keys=True, indent=2,
                      ensure_ascii=False) + "\n"


def loads_state(text: str) -> IssuerState:
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as e:
        raise StateError(f"invalid state JSON: {e}") from e
    return IssuerState.from_dict(data)


def save_state(state: Any, path: str) -> str:
    text = dumps_state(state)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def load_state(path: str) -> IssuerState:
    with open(path, encoding="utf-8") as f:
        return loads_state(f.read())


def filing_record(doc_id: str, data: bytes | None = None, *,
                  path: str | None = None, fmt: str = "",
                  filed_as_of: str = "") -> dict[str, Any]:
    """One SHA-pinned filing ledger entry (bytes win over path hashing)."""
    sha = ""
    if data is not None:
        sha = sha256_bytes(data)
    elif path and os.path.exists(path):
        sha = sha256_file(path)
    return {
        "doc_id": str(doc_id),
        "path": str(path or ""),
        "format": str(fmt or ""),
        "filed_as_of": str(filed_as_of or ""),
        "sha256": sha,
        "bytes": (len(data) if data is not None else None),
    }


def upsert_filing(state: IssuerState, record: Mapping[str, Any]) -> None:
    """Insert/replace a filing by ``doc_id`` (order = first-seen order)."""
    did = str(record.get("doc_id") or "")
    if not did:
        raise StateError("filing record requires a doc_id")
    for i, existing in enumerate(state.filings):
        if str(existing.get("doc_id") or "") == did:
            state.filings[i] = copy.deepcopy(dict(record))
            return
    state.filings.append(copy.deepcopy(dict(record)))


def verify_state_pins(state: Any, base_dir: str | None = None) -> dict[str, Any]:
    """Re-hash resolvable filing paths against their SHA-256 pins.

    Returns ``{ok, checked, mismatches, missing, invalid}``. A filing
    with no path (in-memory compile) is checked for pin shape only;
    a path that no longer resolves is reported ``missing``, never
    silently passed.
    """
    st = _coerce(state)
    checked = 0
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    invalid: list[str] = []
    for rec in st.filings:
        did = str(rec.get("doc_id") or "")
        pin = str(rec.get("sha256") or "")
        if pin and not _SHA_RE.match(pin):
            invalid.append(did)
            continue
        path = str(rec.get("path") or "")
        if not path:
            continue
        resolved = path if os.path.isabs(path) else os.path.join(base_dir or ".", path)
        if not os.path.exists(resolved):
            missing.append(did)
            continue
        checked += 1
        actual = sha256_file(resolved)
        if pin and actual != pin:
            mismatches.append({"doc_id": did, "expected": pin, "actual": actual})
    return {"ok": not (mismatches or missing or invalid), "checked": checked,
            "mismatches": mismatches, "missing": missing, "invalid": invalid}


def record_history(state: IssuerState, op: str, **detail: Any) -> dict[str, Any]:
    """Append one sequenced ledger entry (seq = position; no wall clock)."""
    entry: dict[str, Any] = {"seq": len(state.history), "op": str(op)}
    entry.update(copy.deepcopy(detail))
    state.history.append(entry)
    return entry


def statements_from_claims(doc_id: str,
                           claims: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group grounded claim dicts into typed table records for one doc.

    Tables sort by ``(statement_type, scope_id, title)`` and claims by
    ``(row_key, period_key, col_qualifier, page)`` so serialization is
    deterministic regardless of extraction order.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for claim in claims or ():
        c = copy.deepcopy(dict(claim))
        stype = str(c.get("statement_type") or "other")
        scope = str(c.get("scope_id") or "")
        title = str(c.get("table_title") or "")
        groups.setdefault((stype, scope, title), []).append(c)
    tables: list[dict[str, Any]] = []
    for (stype, scope, title), members in sorted(groups.items()):
        members.sort(key=lambda c: (str(c.get("row_key") or ""), str(c.get("period_key") or ""),
                                    str(c.get("col_qualifier") or ""),
                                    int(c.get("page_number") or 0), str(c.get("col_header") or "")))
        tables.append({
            "table_id": f"{doc_id}#{stype}#{scope or 'notitle'}",
            "doc_id": str(doc_id),
            "statement_type": stype,
            "scope_id": scope,
            "title": title,
            "claims": members,
        })
    return tables


def flatten_claims(state: Any) -> dict[str, list[dict[str, Any]]]:
    """``{doc_id: [claim, ...]}`` view over ``state.statements``."""
    st = _coerce(state)
    out: dict[str, list[dict[str, Any]]] = {}
    for did, tables in (st.statements or {}).items():
        claims: list[dict[str, Any]] = []
        if isinstance(tables, Mapping):
            table_list = list(tables.get("tables") or [])
        elif isinstance(tables, list):
            table_list = tables
        else:
            table_list = []
        for tbl in table_list:
            if isinstance(tbl, Mapping):
                claims.extend(copy.deepcopy(list(tbl.get("claims") or [])))
        out[str(did)] = claims
    return out
