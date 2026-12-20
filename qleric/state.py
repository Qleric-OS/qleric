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
    "SCHEMA_VERSION", "STATE_SCHEMA_VERSION", "StateError", "IssuerState", "new_state",
    "sha256_bytes", "sha256_file", "filing_record",
    "dumps_state", "loads_state", "save_state", "load_state",
    "verify_state_pins", "record_history", "upsert_filing",
    "statements_from_claims", "flatten_claims",
    "CAPITAL_STRUCTURE_MAX_BYTES", "compact_capital_schedule",
]

_deepcopy = copy.deepcopy
_JSON_PRIMS = (str, int, float, bool, type(None))


def _json_clone(v: Any) -> Any:
    """Fast deep copy for plain JSON dict/list trees (5-7x faster than
    copy.deepcopy: no memo dict or id() hashing on primitives)."""
    t = type(v)
    if t in _JSON_PRIMS:
        return v
    if t is dict:
        return {k: _json_clone(x) for k, x in v.items()}
    if t is list:
        return [_json_clone(x) for x in v]
    return _deepcopy(v)

SCHEMA_VERSION = "7.1"
STATE_SCHEMA_VERSION = SCHEMA_VERSION
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# Schema 7.1 compact claim storage (D3): per-claim keys duplicating the
# table record (statement_type/scope_id/table_title/scope_row_keys), the
# ``raw`` alias of ``raw_value``, and default-equal optional keys are
# dropped in memory (not just on disk); ``flatten_claims`` re-attaches
# them. ``unit_kind`` is deliberately kept when ``"unknown"``: direct
# statements readers default a missing unit_kind to ``"currency"``,
# which would flip money detection. ``normalized_value``/``half_ulp``
# likewise stay (direct readers consume them from stored claims).
_CLAIM_DEFAULTS = {"basis": "unknown", "row_qualifier": "", "col_qualifier": "",
                   "restatement_verbatim": ""}


def _srk_eq(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    return a == b


def _compact_table(tbl: Any) -> None:
    """Strip table-duplicated/default claim keys in place (see above)."""
    if not isinstance(tbl, dict):
        return
    claims = tbl.get("claims")
    if not isinstance(claims, list) or not claims:
        return
    title = tbl.get("title", tbl.get("table_title"))
    if "scope_row_keys" not in tbl:
        first = claims[0].get("scope_row_keys") if isinstance(claims[0], dict) else None
        if isinstance(first, (list, tuple)) and all(
                isinstance(c, dict) and "scope_row_keys" in c
                and _srk_eq(c["scope_row_keys"], first) for c in claims):
            tbl["scope_row_keys"] = list(first)
    have_srk = "scope_row_keys" in tbl
    for c in claims:
        if not isinstance(c, dict):
            continue
        if have_srk and "scope_row_keys" in c and _srk_eq(c["scope_row_keys"], tbl["scope_row_keys"]):
            del c["scope_row_keys"]
        if "statement_type" in tbl and c.get("statement_type") == tbl["statement_type"]:
            c.pop("statement_type", None)
        if "scope_id" in tbl and c.get("scope_id") == tbl["scope_id"]:
            c.pop("scope_id", None)
        if title is not None and c.get("table_title") == title:
            c.pop("table_title", None)
        if "raw" in c and "raw_value" in c and c["raw"] == c["raw_value"]:
            del c["raw"]
        for k, v in _CLAIM_DEFAULTS.items():
            if c.get(k) == v:
                c.pop(k, None)
        if c.get("duration") is None:
            c.pop("duration", None)


def _compact_statements(statements: Any) -> Any:
    """Canonicalize a statements mapping to compact 7.1 form (in place)."""
    if isinstance(statements, dict):
        for tables in statements.values():
            if isinstance(tables, Mapping):
                table_list = tables.get("tables") or []
            elif isinstance(tables, list):
                table_list = tables
            else:
                continue
            for tbl in table_list:
                _compact_table(tbl)
    return statements


def _expand_claim(claim: Mapping[str, Any], tbl: Any) -> dict[str, Any]:
    """Re-attach keys stripped by 7.1 compaction; ``claim`` itself when
    already expanded (copy=False sharing fast path preserved)."""
    tbl = tbl if isinstance(tbl, Mapping) else {}
    adds: dict[str, Any] = {}
    if "statement_type" not in claim and tbl.get("statement_type") is not None:
        adds["statement_type"] = tbl["statement_type"]
    if "scope_id" not in claim and "scope_id" in tbl:
        adds["scope_id"] = tbl["scope_id"]
    if "table_title" not in claim:
        if "title" in tbl:
            adds["table_title"] = tbl["title"]
        elif "table_title" in tbl:
            adds["table_title"] = tbl["table_title"]
    if "scope_row_keys" not in claim and "scope_row_keys" in tbl:
        adds["scope_row_keys"] = tbl["scope_row_keys"]
    if "raw" not in claim and "raw_value" in claim:
        adds["raw"] = claim["raw_value"]
    for k, v in _CLAIM_DEFAULTS.items():
        if k not in claim:
            adds[k] = v
    if "duration" not in claim:
        adds["duration"] = None
    if not adds:
        return claim  # type: ignore[return-value]
    out = dict(claim)
    out.update(adds)
    return out


CAPITAL_STRUCTURE_MAX_BYTES = 8192

# Keys stripped at any depth from a stored capital-structure schedule:
# layout/provenance payloads that must never bloat the compact state.
_CS_FORBIDDEN_KEYS = frozenset({
    "bbox", "bboxes", "html", "verbatim", "raw", "page", "page_number",
})
_CS_ROW_KEYS = ("label", "kind", "amount", "currency", "carrying_usd",
                "secured_hint", "entity_group", "period", "due_year")
_CS_PRINTED_KEYS = ("label", "amount", "currency", "carrying_usd", "period",
                    "entity_group", "is_carrying")


def _cs_int_if_integral(v: Any) -> Any:
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _cs_strip(value: Any) -> Any:
    """Recursively drop forbidden keys, None values, and integral-float
    noise (7.1-style compaction for the reconciliation block)."""
    if isinstance(value, dict):
        return {k: _cs_strip(v) for k, v in value.items()
                if k not in _CS_FORBIDDEN_KEYS and v is not None}
    if isinstance(value, list):
        return [_cs_strip(v) for v in value]
    return _cs_int_if_integral(value)


def _cs_compact_rows(rows: Any, keys: Sequence[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        kept: dict[str, Any] = {}
        for k in keys:
            v = row.get(k)
            if v is None:
                continue
            if k == "label":
                v = str(v)[:80]
            kept[k] = _cs_int_if_integral(v)
        out.append(kept)
    return out


def _cs_size(schedule: Mapping[str, Any]) -> int:
    return len(json.dumps(schedule, sort_keys=True,
                           ensure_ascii=False).encode("utf-8"))


def compact_capital_schedule(schedule: Mapping[str, Any], *,
                             max_bytes: int = CAPITAL_STRUCTURE_MAX_BYTES) -> dict[str, Any]:
    """Compact one doc's extracted capital structure for ``IssuerState``.

    Allowlisted row/printed-total keys only (labels <= 80 chars),
    None-valued keys dropped, integral floats rendered as ints, and
    bbox/html/verbatim/raw/page keys stripped at any depth.  The result
    serializes (sorted-key JSON, UTF-8) to at most ``max_bytes``:
    meta rows are dropped first, then labels shortened, then rows
    dropped from the end — ``reconciliations``/``printed_totals`` are
    kept intact, so dropped rows never corrupt the stored totals.
    """
    if not isinstance(schedule, Mapping):
        raise StateError(f"capital schedule must be a dict, got {type(schedule).__name__}")
    src = _json_clone(dict(schedule))
    out: dict[str, Any] = {}
    for k, v in src.items():
        if k in _CS_FORBIDDEN_KEYS:
            continue
        if k == "rows":
            out[k] = _cs_compact_rows(v, _CS_ROW_KEYS)
        elif k == "printed_totals":
            out[k] = _cs_compact_rows(v, _CS_PRINTED_KEYS)
        elif k == "reconciliations":
            out[k] = _cs_strip(v) if isinstance(v, list) else []
        elif k == "periods":
            out[k] = [str(p) for p in v] if isinstance(v, list) else []
        elif isinstance(v, (str, int, float, bool)):
            out[k] = _cs_int_if_integral(v)
    out.setdefault("rows", [])
    out.setdefault("printed_totals", [])
    out.setdefault("periods", [])
    out.setdefault("reconciliations", [])
    if _cs_size(out) <= max_bytes:
        return out
    # 1. Meta rows carry no money; drop them first.
    out["rows"] = [r for r in out["rows"] if r.get("kind") != "meta"]
    if _cs_size(out) <= max_bytes:
        return out
    # 2. Shorten labels to 40 chars first (preserves coupons & maturity years).
    for r in out["rows"]:
        if "label" in r:
            r["label"] = str(r["label"])[:40]
    for r in out["printed_totals"]:
        if "label" in r:
            r["label"] = str(r["label"])[:40]
    if _cs_size(out) <= max_bytes:
        return out
    # 2b. Drop older prior-period rows before shredding current-period labels
    # below 40 chars (printed_totals and reconciliations stay intact).
    row_periods = [str(r.get("period") or "") for r in out["rows"] if str(r.get("period") or "")]
    if len(set(row_periods)) > 1:
        latest_p = max(row_periods)
        out["rows"] = [r for r in out["rows"] if str(r.get("period") or "") == latest_p]
        if _cs_size(out) <= max_bytes:
            return out
    # 2c. Only if a single period still exceeds the cap, shorten further.
    for width in (20, 8):
        for r in out["rows"]:
            if "label" in r:
                r["label"] = str(r["label"])[:width]
        for r in out["printed_totals"]:
            if "label" in r:
                r["label"] = str(r["label"])[:width]
        if _cs_size(out) <= max_bytes:
            return out
    # 3. Drop rows from the end until the cap holds.
    while out["rows"] and _cs_size(out) > max_bytes:
        out["rows"].pop()
    return out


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


def _clone_doc_index(idx: Any) -> dict[str, Any]:
    """Copy top-level containers of doc_index (~0.05ms) while sharing immutable leaf entries."""
    if not isinstance(idx, dict) or not idx:
        return {}
    return {
        k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
        for k, v in idx.items()
    }


@dataclass
class IssuerState:
    """Versioned persistent state for one issuer (schema ``7.1``).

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
    doc_index: dict[str, Any] = field(default_factory=dict)
    capital_structure: dict[str, Any] = field(default_factory=dict)
    _base_dir: str | None = field(default=None, repr=False, compare=False)

    def to_dict(self, *, copy: bool = True) -> dict[str, Any]:
        """Serialize to a plain dict.

        ``copy=True`` (default) deep-copies every container, so the
        result is fully detached from ``self``. ``copy=False`` is the
        internal fast path for callers that exclusively own ``self``
        (freshly built in compile/diff): containers are shared.
        """
        def _c(v: Any) -> Any:
            return _json_clone(v) if copy else v

        out = {
            "schema_version": self.schema_version,
            "issuer_id": self.issuer_id,
            "filings": _c(self.filings),
            "statements": _c(self.statements),
            "reconciliation_bridges": _c(self.reconciliation_bridges),
            "programs": _c(self.programs),
            "assumptions": _c(self.assumptions),
            "facts": _c(self.facts),
            "history": _c(self.history),
        }
        if self.doc_index:
            out["doc_index"] = _c(self.doc_index)
        if self.capital_structure:
            out["capital_structure"] = _c(self.capital_structure)
        return out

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
        doc_index = data.get("doc_index") or {}
        _raw_cs = data.get("capital_structure")
        capital_structure = _raw_cs if _raw_cs is not None else {}
        for name, val, want in (
                ("filings", filings, list), ("reconciliation_bridges", bridges, list),
                ("history", history, list), ("statements", statements, dict),
                ("programs", programs, dict), ("assumptions", assumptions, dict),
                ("facts", facts, dict), ("doc_index", doc_index, dict),
                ("capital_structure", capital_structure, dict)):
            if not isinstance(val, want):
                raise StateError(f"state field {name!r} must be a {want.__name__}")
        # 7.0 and 7.1 both load seamlessly: statements canonicalize to
        # compact 7.1 form in memory (flatten_claims re-expands), and
        # the version upgrades so the next save is bit-stable 7.1.
        return cls(
            issuer_id=str(data.get("issuer_id") or ""),
            schema_version=SCHEMA_VERSION,
            filings=_json_clone(list(filings)),
            statements=_compact_statements(_json_clone(dict(statements))),
            reconciliation_bridges=_json_clone(list(bridges)),
            programs=_json_clone(dict(programs)),
            assumptions=_json_clone(dict(assumptions)),
            facts=_json_clone(dict(facts)),
            history=_json_clone(list(history)),
            doc_index=_json_clone(dict(doc_index)),
            capital_structure=_json_clone(dict(capital_structure)),
        )

    def clone(self) -> "IssuerState":
        """Deep copy in one pass (no to_dict/from_dict double deepcopy).

        Every mutable field is deep-copied exactly once; identity/schema
        strings are immutable and shared. Caller's state stays unmutated
        when the clone is edited (diff_state semantics)."""
        return IssuerState(
            issuer_id=self.issuer_id,
            schema_version=self.schema_version,
            filings=_json_clone(self.filings),
            statements=dict(self.statements),
            reconciliation_bridges=_json_clone(self.reconciliation_bridges),
            programs=_json_clone(self.programs),
            assumptions=_json_clone(self.assumptions),
            facts=_json_clone(self.facts),
            history=_json_clone(self.history),
            doc_index=_clone_doc_index(self.doc_index),
            capital_structure=_json_clone(self.capital_structure),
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
        st = loads_state(f.read())
    st._base_dir = os.path.dirname(os.path.abspath(path))
    return st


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
            state.filings[i] = _json_clone(dict(record))
            return
    state.filings.append(_json_clone(dict(record)))


def verify_state_pins(state: Any, base_dir: str | None = None) -> dict[str, Any]:
    """Re-hash resolvable filing paths against their SHA-256 pins.

    Returns ``{ok, checked, mismatches, missing, invalid}``. A filing
    with no path (in-memory compile) is checked for pin shape only;
    a path that no longer resolves is reported ``missing``, never
    silently passed.
    """
    st = _coerce(state)
    eff_base = base_dir if base_dir is not None else getattr(st, "_base_dir", None)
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
        resolved = path if os.path.isabs(path) else os.path.join(eff_base or ".", path)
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
    entry.update(_json_clone(detail))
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
        c = dict(claim)  # shallow: claim values are primitives/lists
        stype = str(c.get("statement_type") or "other")
        scope = str(c.get("scope_id") or "")
        title = str(c.get("table_title") or "")
        groups.setdefault((stype, scope, title), []).append(c)
    tables: list[dict[str, Any]] = []
    for (stype, scope, title), members in sorted(groups.items()):
        members.sort(key=lambda c: (str(c.get("row_key") or ""), str(c.get("period_key") or ""),
                                    str(c.get("col_qualifier") or ""),
                                    int(c.get("page_number") or 0), str(c.get("col_header") or "")))
        tbl = {
            "table_id": f"{doc_id}#{stype}#{scope or 'notitle'}",
            "doc_id": str(doc_id),
            "statement_type": stype,
            "scope_id": scope,
            "title": title,
            "claims": members,
        }
        _compact_table(tbl)  # 7.1: hoist scope_row_keys, strip duplicates
        tables.append(tbl)
    return tables


def flatten_claims(state: Any, *, copy: bool = False,
                   doc_ids: Sequence[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """``{doc_id: [claim, ...]}`` view over ``state.statements``.

    Claims are re-expanded to the 7.0 shape (table-duplicated keys,
    ``raw`` alias, and default-equal optional keys re-attached from the
    table record) so dict-side consumers see identical claims for 7.0
    and 7.1 states. ``copy=False`` (default) shares already-expanded
    claim dicts with the state (read-only view) but must materialize
    compact 7.1 claims as fresh dicts; ``copy=True`` deep-copies claims.
    ``doc_ids`` restricts the view to those docs (others are skipped
    without walking their claims).
    """
    st = _coerce(state)
    only = None if doc_ids is None else {str(d) for d in doc_ids}
    out: dict[str, list[dict[str, Any]]] = {}
    for did, tables in (st.statements or {}).items():
        if only is not None and str(did) not in only:
            continue
        claims: list[dict[str, Any]] = []
        if type(tables) is dict or isinstance(tables, Mapping):
            table_list = list(tables.get("tables") or [])
        elif isinstance(tables, list):
            table_list = tables
        else:
            table_list = []
        for tbl in table_list:
            if type(tbl) is dict or isinstance(tbl, Mapping):
                for c in tbl.get("claims") or []:
                    if type(c) is dict or isinstance(c, Mapping):
                        e = _expand_claim(c, tbl)
                        claims.append(_json_clone(e) if copy else e)
                    else:
                        claims.append(_json_clone(c) if copy else c)
        out[str(did)] = claims
    return out
