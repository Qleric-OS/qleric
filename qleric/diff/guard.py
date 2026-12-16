"""Guard module: fail-closed grounding & symmetry gate (split from solve)."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence
from ..algebra import _typed_value
from ..program import RuleProgram, _doc_map, compile_rule_program, evaluate_program, validate_program_trace
from ..solve.common import _NUMERIC_KINDS, _check_commensurate, _typed_of_record


GUARD_VERSION = "1.0"
UNRESOLVED_CLAUSE_DIFF = "UNRESOLVED_CLAUSE_DIFF"

_GUARD_VERDICT_RANK = {"deleted": 4, "added": 3, "mutated": 2, "unchanged": 1}
_GUARD_KIND_ALIASES = {
    "modified": "mutated", "mutated": "mutated", "changed": "mutated",
    "updated": "mutated", "added": "added", "new": "added", "created": "added",
    "deleted": "deleted", "removed": "deleted",
    "unchanged": "unchanged", "cosmetic": "unchanged", "noop": "unchanged",
    "no-op": "unchanged", "none": "unchanged",
}
_GUARD_ID_KEYS = ("basket_id", "component_id", "section_id", "id")
_GUARD_KIND_KEYS = ("kind", "verdict", "status", "change")
_GUARD_OLD_KEYS = ("old_verbatim", "verbatim_old", "old_text", "before_text",
                   "previous_verbatim")
_GUARD_NEW_KEYS = ("new_verbatim", "verbatim_new", "new_text", "after_text",
                   "current_verbatim")
_GUARD_STRUCK_OLD_KEYS = ("struck_old_verbatim", "redline_old_verbatim",
                          "old_struck_verbatim")
_GUARD_INSERTED_NEW_KEYS = ("inserted_new_verbatim", "redline_new_verbatim",
                            "new_inserted_verbatim")
_GUARD_TEXT_FIELDS = ("prompt", "user", "input", "text", "content", "system",
                      "messages", "call_text", "clause_text")
_GUARD_CHUNK_MIN = 12
_GUARD_NUM_TOKEN_RE = re.compile(
    r"\$?\s*\d[\d,]*(?:\.\d+)?\s*(?:%|(?i:thousand|million|billion|trillion)"
    r"|[MBK](?![A-Za-z]))?")
_GUARD_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _guard_reason(code: str, side: str, detail: str) -> dict[str, Any]:
    return {"code": code, "side": side, "detail": str(detail)[:300]}


def _guard_norm_text(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def _guard_unwrap(side: Any, facts_kw: Any, items_kw: Any) -> dict[str, Any]:
    """Normalize one side to {program, facts, items, status, hist, envelope}."""
    out: dict[str, Any] = {"program": None, "facts": {}, "items": [],
                           "status": None, "hist": None, "envelope": False,
                           "tables_reconciliation": None, "derived_specs": None}
    program: Any = None
    facts: Any = {}
    items: Any = []
    if isinstance(side, RuleProgram):
        program = side
    elif hasattr(side, "program") and hasattr(side, "status") \
            and hasattr(side, "facts"):
        program = getattr(side, "program", None)
        facts = getattr(side, "facts", None) or {}
        items = getattr(side, "items", None) or []
        out["status"] = getattr(side, "status", None)
        out["hist"] = getattr(side, "diagnostics_history", None)
        out["envelope"] = True
        out["tables_reconciliation"] = getattr(
            side, "tables_reconciliation", None)
        out["derived_specs"] = getattr(side, "derived_specs", None)
    elif isinstance(side, Mapping):
        keys = set(side)
        if "program" in side and not ({"program_id", "base_rule"} & keys):
            program = side.get("program")
            facts = side.get("facts") or {}
            items = side.get("items") or []
            out["status"] = side.get("status")
            out["hist"] = side.get("diagnostics_history")
            out["envelope"] = True
            out["tables_reconciliation"] = side.get("tables_reconciliation")
            out["derived_specs"] = side.get("derived_specs")
        else:
            program = side
    elif isinstance(side, (tuple, list)) and side:
        program = side[0]
        if len(side) > 1 and isinstance(side[1], Mapping):
            facts = side[1]
        if len(side) > 2:
            items = side[2]
    else:
        program = side
    if facts_kw is not None:
        facts = facts_kw
    if items_kw is not None:
        items = items_kw
    if isinstance(facts, Mapping) and "value" not in facts \
            and isinstance(facts.get("fields"), Mapping) \
            and set(facts) <= {"fields", "items", "tables_reconciliation", "item_expr"}:
        facts = facts["fields"]
    out["program"] = program
    out["facts"] = dict(facts) if isinstance(facts, Mapping) else {}
    if isinstance(items, Mapping) and ("amount" in items or "value" in items):
        items = [items]
    out["items"] = list(items) if isinstance(items, (list, tuple)) else []
    return out


def _guard_doc_map(docs: Any) -> dict[str, Any]:
    if docs is None:
        return {}
    try:
        return _doc_map(docs) or {}
    except Exception:
        return {}


def _guard_is_struck(doc: Any, verbatim: str) -> bool:
    try:
        from ..struck import _span_is_struck
    except Exception:
        return False
    try:
        return bool(_span_is_struck(doc, str(verbatim)))
    except Exception:
        return False


def _guard_locate_ok(verbatim: Any, doc_id: Any, doc_map: Mapping[str, Any]) -> bool:
    """Exact, unstuck locate of a claimed verbatim in the side docs."""
    text = str(verbatim or "")
    if not text.strip() or not doc_map:
        return False
    try:
        from ..grounding import locate
    except Exception:
        return False
    if doc_id:
        doc = doc_map.get(str(doc_id))
        if doc is None:
            return False
        candidates = [doc]
    else:
        candidates = list(doc_map.values())
    for doc in candidates:
        pages = getattr(doc, "pages", None) or []
        if not pages:
            continue
        try:
            hit = locate(text, pages, exact=True)
        except Exception:
            hit = None
        if hit and not _guard_is_struck(doc, text):
            return True
    return False


def _guard_text_match(a: Any, b: Any) -> bool:
    """Normalized equality or containment (shorter side >= 4 chars)."""
    na, nb = _guard_norm_text(a), _guard_norm_text(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, lng = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(short) >= 4 and short in lng


def _guard_ingest_struck_entries(doc: Any) -> list[dict[str, Any]]:
    """Shape-valid struck entries from an ingest-produced doc only.

    Provenance: meta["ingest"] mapping must be present (both HTML and
    PDF ingest emit it); caller-hand-built meta cannot self-attest.
    """
    meta = getattr(doc, "meta", None)
    ingest = meta.get("ingest") if isinstance(meta, Mapping) else None
    # Plausible prov shape, not mere key presence: ingest producers emit
    # format HTML/PDF plus Provenance.as_dict (parser str, version 1).
    if getattr(doc, "format", None) not in ("HTML", "PDF") \
            or not isinstance(ingest, Mapping) \
            or not isinstance(ingest.get("parser"), str) \
            or not ingest.get("parser") \
            or ingest.get("version") != 1 \
            or isinstance(ingest.get("version"), bool):
        return []
    spans = meta.get("struck_spans")
    if not isinstance(spans, (list, tuple)):
        return []
    try:
        from ..struck import _struck_span_substantive
    except Exception:  # pragma: no cover - struck is stdlib-only
        def _struck_span_substantive(text: str) -> bool:
            s = text or ""
            return any(c.isdigit() for c in s) or sum(c.isalnum() for c in s) >= 4
    out: list[dict[str, Any]] = []
    for entry in spans:
        if not isinstance(entry, Mapping):
            continue
        pno = entry.get("page_number")
        if isinstance(pno, bool) or not isinstance(pno, int) or pno <= 0:
            continue
        bb = entry.get("bbox")
        if bb is not None and not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        cov = entry.get("coverage")
        if cov is not None and (isinstance(cov, bool)
                                or not isinstance(cov, (int, float))
                                or not (0 < float(cov) <= 1.0)):
            continue
        if isinstance(entry.get("text"), str) and entry["text"].strip():
            text = entry["text"]
            if not any(c.isalnum() for c in text):
                continue  # punctuation-only fragments never attest a redline
            if bb is None and not _struck_span_substantive(text):
                continue  # bbox=None ","/"or" fragments must not validate
            out.append(entry)
    return out


def _guard_redline_pair_valid(struck_old: Any, inserted_new: Any,
                              doc_map: Mapping[str, Any]) -> bool:
    """Redline pair provenance in the after docs: the struck-old text
    matches an ingest meta struck span and locates in that doc, and
    the inserted-new text locates unstruck in the same doc. Spans may
    be bare amounts; inserted may share its string with a struck run
    elsewhere only when an unstruck exact occurrence exists."""
    s_text, i_text = str(struck_old or ""), str(inserted_new or "")
    if not s_text.strip() or not i_text.strip() or not doc_map:
        return False
    try:
        from ..grounding import locate
    except Exception:
        return False
    for doc_id, doc in doc_map.items():
        entries = _guard_ingest_struck_entries(doc)
        if not entries:
            continue
        pages = getattr(doc, "pages", None) or []
        if not pages:
            continue
        try:
            if not locate(s_text, pages, exact=True):
                continue
        except Exception:
            continue
        if not any(_guard_text_match(s_text, e.get("text")) for e in entries):
            continue
        single = {str(doc_id): doc}
        if _guard_locate_ok(i_text, str(doc_id), single):
            return True
        try:
            hit = locate(i_text, pages, exact=True)
        except Exception:
            hit = None
        if hit and not any(_guard_text_match(i_text, e.get("text"))
                           for e in entries):
            return True
    return False


def _guard_dates_in_text(text: Any) -> set[str]:
    raw = str(text or "")
    found = set(_GUARD_ISO_DATE_RE.findall(raw))
    try:
        from ..temporal import _scan_dates

        for entry in _scan_dates(raw) or ():
            if entry and isinstance(entry[0], str):
                found.add(entry[0])
    except Exception:
        pass
    return found


def _guard_numbers_in_text(text: Any) -> list[float]:
    out: list[float] = []
    for m in _GUARD_NUM_TOKEN_RE.finditer(str(text or "")):
        token = m.group(0).strip()
        if not any(ch.isdigit() for ch in token):
            continue
        try:
            typed = _typed_value(token)
        except Exception:
            continue
        val = typed.get("num", typed.get("value")) \
            if isinstance(typed, Mapping) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out.append(float(val))
    return out


def _guard_parity_ok(rec: Mapping[str, Any], verbatim: str) -> bool | None:
    """Numeric/date parity of a bound value against its raw verbatim.

    Comparison is scale-normalized with half-ULP printed-precision
    tolerance; grounding itself is checked on the raw text by caller.
    Returns None when parity does not apply (table rows, non-numeric
    claims, no numbers in the span).
    """
    if rec.get("row_key") is not None:
        return None
    value = rec.get("value")
    if isinstance(value, str) and _GUARD_ISO_DATE_RE.fullmatch(value.strip()):
        return value.strip() in _guard_dates_in_text(verbatim)
    claim_num: float | None = None
    claim_tol = 0.0
    try:
        from ..normalize.canonical import _l4_claim_value

        claim_num, claim_tol = _l4_claim_value(value)
    except Exception:
        claim_num = None
    if claim_num is None:
        return None
    nums = _guard_numbers_in_text(verbatim)
    if not nums:
        return None
    return any(abs(claim_num - n) <= claim_tol
               or abs(claim_num - n) <= max(1e-9, abs(claim_num) * 1e-9)
               for n in nums)


def _guard_components(prog: RuleProgram) -> dict[tuple[str, str], dict[str, Any]]:
    comps: dict[tuple[str, str], dict[str, Any]] = {}
    for b in prog.baskets:
        comps[("basket", str(b.basket_id))] = b.to_dict()
    for c in prog.conditions:
        comps[("condition", str(c.condition_id))] = c.to_dict()
    for w in prog.temporal_windows:
        comps[("window", str(w.window_id))] = w.to_dict()
    for _depth, exc in prog.iter_exceptions():
        defn = exc.to_dict()
        defn["exceptions"] = [str(e.exception_id) for e in exc.exceptions]
        comps[("exception", str(exc.exception_id))] = defn
    return comps


def _guard_bare_id(raw: Any) -> str:
    text = str(raw or "")
    m = re.match(r"^(?:basket|condition|exception|window):(.+)$", text)
    return m.group(1) if m else text


def _guard_first_str(rec: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _guard_locator_collect(locator: Any, reasons: list[dict[str, Any]]):
    """Collect (entries, records, partition_raw, cosmetic_raw); None if malformed."""
    if isinstance(locator, Mapping):
        for key in ("dropped_ungrounded", "false_grounds"):
            val = locator.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    f"locator reports {key}={val}; pair is not certifiable"))
    records: list[Any] = []
    entries: list[tuple[list[str], str]] = []
    partition_raw: set[str] = set()
    cosmetic_raw: set[str] = set()

    def _add_partition(part: Mapping[str, Any]) -> None:
        for key, verdict in (("modified", "mutated"), ("mutated", "mutated"),
                             ("added", "added"), ("deleted", "deleted"),
                             ("unchanged", "unchanged"), ("cosmetic", "unchanged")):
            vals = part.get(key)
            if isinstance(vals, (list, tuple)):
                for v in vals:
                    if isinstance(v, str) and v.strip():
                        entries.append(([v.strip()], verdict))
                        partition_raw.add(v.strip())
                        if key == "cosmetic":
                            cosmetic_raw.add(_guard_bare_id(v.strip().split("#")[-1])
                                             if "#" not in v.strip()
                                             else v.strip())

    if isinstance(locator, Mapping):
        if isinstance(locator.get("partition"), Mapping):
            _add_partition(locator["partition"])
        elif any(k in locator for k in ("modified", "mutated", "added", "deleted",
                                        "unchanged", "cosmetic")) \
                and "deltas" not in locator:
            _add_partition(locator)
        if isinstance(locator.get("deltas"), (list, tuple)):
            records.extend(locator["deltas"])
        if isinstance(locator.get("records"), (list, tuple)):
            records.extend(locator["records"])
        if isinstance(locator.get("unchanged_section_ids"), (list, tuple)):
            for v in locator["unchanged_section_ids"]:
                if isinstance(v, str) and v.strip():
                    entries.append(([v.strip()], "unchanged"))
                    partition_raw.add(v.strip())
        if isinstance(locator.get("unchanged_sections"), (list, tuple)):
            for e in locator["unchanged_sections"]:
                if isinstance(e, Mapping):
                    sec = e.get("section_id") or e.get("id")
                    if isinstance(sec, str) and sec.strip():
                        doc = e.get("doc_id")
                        full = f"{doc}#{sec}" if doc else sec
                        entries.append(([full], "unchanged"))
                elif isinstance(e, str) and e.strip():
                    entries.append(([e.strip()], "unchanged"))
        if any(k in locator for k in _GUARD_ID_KEYS) and "deltas" not in locator \
                and "partition" not in locator:
            records.append(locator)
    elif isinstance(locator, (list, tuple)):
        records.extend(locator)
    else:
        reasons.append(_guard_reason(
            "PARTITION_MISMATCH", "diff",
            f"locator must be a mapping or a record list, got {type(locator).__name__}"))
        return None
    return entries, records, partition_raw, cosmetic_raw


def _guard_parse_locator(locator: Any, all_bare: set[str],
                         section_components: Any, enforce_resolution: bool,
                         reasons: list[dict[str, Any]]) -> tuple[
        dict[str, str], set[str], list[str], list[str]]:
    """Resolve locator verdicts to program component ids.

    Returns (verdicts by bare id, cosmetic ids, allowed texts, forbidden
    texts). Malformed records and unmapped ids append PARTITION_MISMATCH
    reasons (unmapped only when enforce_resolution)."""
    verdicts: dict[str, str] = {}
    cosmetic_raw: set[str] = set()
    allowed: list[str] = []
    forbidden: list[str] = []
    _guard_groups: dict[str, dict[str, bool]] = {}
    _guard_pending_text: list[tuple[str, str, str, str]] = []
    pair_raw: list[tuple[list[str], str, str]] = []
    _collected = _guard_locator_collect(locator, reasons)
    if _collected is None:
        return verdicts, cosmetic_raw, allowed, forbidden, []
    entries, records, partition_raw, cosmetic_raw = _collected

    for rec in records:
        if not isinstance(rec, Mapping):
            reasons.append(_guard_reason(
                "PARTITION_MISMATCH", "diff", "locator record is not an object"))
            continue
        raw_id = _guard_first_str(rec, _GUARD_ID_KEYS)
        if raw_id is None:
            reasons.append(_guard_reason(
                "PARTITION_MISMATCH", "diff", "locator record carries no id"))
            continue
        kind_raw = None
        for key in _GUARD_KIND_KEYS:
            if rec.get(key) is not None:
                kind_raw = rec.get(key)
                break
        verdict = _GUARD_KIND_ALIASES.get(str(kind_raw).strip().lower()) \
            if isinstance(kind_raw, str) else None
        if verdict is None:
            reasons.append(_guard_reason(
                "PARTITION_MISMATCH", "diff",
                f"locator record {raw_id!r} kind {kind_raw!r} missing or unknown"))
            continue
        old_text = _guard_first_str(rec, _GUARD_OLD_KEYS)
        new_text = _guard_first_str(rec, _GUARD_NEW_KEYS)
        # Canonical lineage id wins: partition_id is the initial/birth
        # doc#section, while doc_id/section_id on a delta are new-side.
        # When present it is the ONLY join candidate (exact lineage
        # match); new-side recomputations must not rescue a bad lineage.
        # Deltas are per-hop: several records can share one partition_id.
        # Text presence is judged per lineage group below, never 1:1.
        partition_id = rec.get("partition_id")
        group_key = partition_id.strip() \
            if isinstance(partition_id, str) and partition_id.strip() else raw_id
        group = _guard_groups.setdefault(
            group_key, {"has_old": False, "has_new": False})
        group["has_old"] = group["has_old"] or old_text is not None
        group["has_new"] = group["has_new"] or new_text is not None
        missing_text = None
        if verdict == "mutated" and (old_text is None or new_text is None):
            missing_text = "old/new verbatim"
        elif verdict == "added" and new_text is None:
            missing_text = "new verbatim"
        elif verdict == "deleted" and old_text is None:
            missing_text = "old verbatim"
        if missing_text is not None:
            _guard_pending_text.append((group_key, verdict, raw_id, missing_text))
        sec = raw_id.split("#")[-1]
        if isinstance(partition_id, str) and partition_id.strip():
            candidates = [partition_id.strip()]
            partition_raw.add(partition_id.strip())
        else:
            candidates = [raw_id]
            for dkey, skey in (("old_doc_id", "old_section_id"),
                               ("new_doc_id", "new_section_id")):
                doc = rec.get(dkey)
                ssec = rec.get(skey)
                if isinstance(doc, str) and doc.strip() \
                        and isinstance(ssec, str) and ssec.strip():
                    candidates.append(f"{doc.strip()}#{ssec.strip()}")
            for dkey in ("old_doc_id", "new_doc_id", "doc_id"):
                doc = rec.get(dkey)
                if isinstance(doc, str) and doc.strip():
                    candidates.append(f"{doc.strip()}#{sec}")
            candidates.append(sec)
        entries.append((candidates, verdict))
        if verdict == "mutated":
            if old_text:
                allowed.append(old_text)
            if new_text:
                allowed.append(new_text)
        elif verdict == "added" and new_text:
            allowed.append(new_text)
        elif verdict == "deleted" and old_text:
            forbidden.append(old_text)
        nd_list = rec.get("numeric_deltas")
        if isinstance(nd_list, (list, tuple)):
            for nd in nd_list:
                if not isinstance(nd, Mapping):
                    continue
                nd_old = _guard_first_str(nd, _GUARD_OLD_KEYS)
                nd_new = _guard_first_str(nd, _GUARD_NEW_KEYS)
                if verdict in ("mutated", "added") and nd_new:
                    allowed.append(nd_new)
                if verdict == "mutated" and nd_old:
                    allowed.append(nd_old)
                if verdict == "deleted" and nd_old:
                    forbidden.append(nd_old)
        if verdict == "mutated":
            pair_old = _guard_first_str(rec, _GUARD_STRUCK_OLD_KEYS)
            pair_new = _guard_first_str(rec, _GUARD_INSERTED_NEW_KEYS)
            if not (pair_old and pair_new) \
                    and isinstance(nd_list, (list, tuple)):
                for nd in nd_list:
                    if isinstance(nd, Mapping) \
                            and str(nd.get("provenance") or "") == "redline":
                        pair_old = pair_old or _guard_first_str(
                            nd, (*_GUARD_STRUCK_OLD_KEYS, *_GUARD_OLD_KEYS))
                        pair_new = pair_new or _guard_first_str(
                            nd, (*_GUARD_INSERTED_NEW_KEYS, *_GUARD_NEW_KEYS))
                        if pair_old and pair_new:
                            break
            if pair_old and pair_new:
                pair_raw.append((list(candidates), pair_old, pair_new))
        if verdict == "unchanged":
            cosmetic_raw.add(sec)

    _text_failed_groups: set[str] = set()
    for group_key, verdict, raw_id, missing_text in _guard_pending_text:
        grp = _guard_groups.get(group_key) or {"has_old": False, "has_new": False}
        satisfied = (grp["has_old"] and grp["has_new"]) if verdict == "mutated" \
            else grp["has_new"] if verdict == "added" else grp["has_old"]
        if satisfied or group_key in _text_failed_groups:
            continue
        _text_failed_groups.add(group_key)
        reasons.append(_guard_reason(
            "PARTITION_MISMATCH", "diff",
            f"locator {verdict} lineage {group_key!r} lacks {missing_text} "
            f"(record {raw_id!r})"))

    if isinstance(locator, Mapping) \
            and isinstance(locator.get("partition"), Mapping):
        dropped_raw = {str(x) for x in (locator.get("dropped_section_ids") or ())
                       if isinstance(x, str)}
        checked_raw = locator.get("checked_section_ids")
        if isinstance(checked_raw, (list, tuple)):
            checked_set = {str(x) for x in checked_raw if isinstance(x, str)}
            if checked_set != (partition_raw | dropped_raw) \
                    or (partition_raw & dropped_raw):
                reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    "locator accounting violated: checked_section_ids != "
                    "partition union dropped_section_ids (disjoint)"))
        du_val = locator.get("dropped_ungrounded")
        ud_val = locator.get("ungrounded_dropped")
        if isinstance(du_val, (int, float)) and isinstance(ud_val, (int, float)) \
                and not isinstance(du_val, bool) and not isinstance(ud_val, bool) \
                and du_val != ud_val:
            reasons.append(_guard_reason(
                "PARTITION_MISMATCH", "diff",
                f"locator dropped_ungrounded={du_val} != "
                f"ungrounded_dropped={ud_val}"))

    smap: Mapping[str, Any] = section_components if isinstance(
        section_components, Mapping) else {}

    def _resolve(candidates: Sequence[str]) -> list[str]:
        for cand in candidates:
            sec = cand.split("#")[-1]
            for key in (cand, sec):
                mapped = smap.get(key)
                if isinstance(mapped, (list, tuple)):
                    return [_guard_bare_id(x) for x in mapped
                            if isinstance(x, str) and x.strip()]
                if isinstance(mapped, str) and mapped.strip():
                    return [_guard_bare_id(mapped)]
                if isinstance(mapped, Mapping):
                    return [_guard_bare_id(str(x)) for x in mapped]
        for cand in candidates:
            bare = _guard_bare_id(cand)
            sec = bare.split("#")[-1]
            if bare in all_bare:
                return [bare]
            if sec in all_bare:
                return [sec]
        return []

    for candidates, verdict in entries:
        targets = _resolve(candidates)
        if not targets:
            if enforce_resolution:
                reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    f"locator id {candidates[0]!r} maps to no program component"))
            continue
        for bare in targets:
            prev = verdicts.get(bare)
            if prev is None or _GUARD_VERDICT_RANK[verdict] > _GUARD_VERDICT_RANK[prev]:
                verdicts[bare] = verdict
    cosmetic = {b for b in cosmetic_raw
                if verdicts.get(_guard_bare_id(b)) == "unchanged"
                or verdicts.get(b) == "unchanged"}
    redline_pairs: list[dict[str, Any]] = []
    for pcands, pair_old, pair_new in pair_raw:
        comps = set(_resolve(pcands))
        if comps:
            redline_pairs.append({"components": comps,
                                  "struck_old": pair_old,
                                  "inserted_new": pair_new})
    return verdicts, cosmetic, allowed, forbidden, redline_pairs


def _guard_field_refs_ordered(node: Any) -> list[str]:
    """Field refs in first-seen order (shared walker for guard+capacity)."""
    out: list[str] = []

    def _walk(v: Any) -> None:
        if isinstance(v, Mapping):
            ref = v.get("field")
            if isinstance(ref, str) and ref.strip() and ref.strip() not in out:
                out.append(ref.strip())
            for val in v.values():
                _walk(val)
        elif isinstance(v, (list, tuple)):
            for val in v:
                _walk(val)

    _walk(node)
    return out


def _guard_collect_field_refs(node: Any, out: set[str]) -> None:
    out.update(_guard_field_refs_ordered(node))


def _guard_eval(prog: RuleProgram, facts: Mapping[str, Any], items: Any,
                docs_obj: Any, valid_as_of: Any, filed_as_of: Any,
                derived_specs: Any, tables_reconciliation: Any,
                item_expr: Any, temporal_rules: Any) -> dict[str, Any]:
    trace = evaluate_program(
        prog, dict(facts), items=list(items) if items else None,
        docs=docs_obj, valid_as_of=valid_as_of, filed_as_of=filed_as_of,
        derived_specs=derived_specs,
        tables_reconciliation=tables_reconciliation,
        item_expr=item_expr, temporal_rules=temporal_rules)
    return trace.to_dict()


def _guard_side_compile(label, unwrapped, report, reasons):
    """Envelope-status + compile phase; (program, components) or (None, {})."""
    if unwrapped.get("envelope"):
        status = unwrapped.get("status")
        if status is not None and status != "COMPILED":
            reasons.append(_guard_reason(
                "COMPILE_NOT_CLEAN", label,
                f"synthesis status {status!r} is not COMPILED"))
        hist = unwrapped.get("hist")
        if isinstance(hist, (list, tuple)) and hist and hist[-1]:
            reasons.append(_guard_reason(
                "COMPILE_NOT_CLEAN", label,
                "last synthesis round carries diagnostics"))
    program_raw = unwrapped.get("program")
    if program_raw is None:
        reasons.append(_guard_reason(
            "COMPILE_NOT_CLEAN", label, "program is missing"))
        return None, {}
    try:
        prog = compile_rule_program(program_raw)
    except Exception as exc:
        reasons.append(_guard_reason(
            "COMPILE_NOT_CLEAN", label, f"program does not compile: {exc}"))
        return None, {}
    report["program_id"] = prog.program_id
    report["compile_ok"] = not any(
        r["code"] == "COMPILE_NOT_CLEAN" for r in reasons)
    comps = _guard_components(prog)
    report["basket_ids"] = sorted(i for (k, i) in comps if k == "basket")
    report["condition_ids"] = sorted(i for (k, i) in comps if k == "condition")
    report["exception_ids"] = sorted(i for (k, i) in comps if k == "exception")
    report["window_ids"] = sorted(i for (k, i) in comps if k == "window")
    if not prog.baskets and not prog.exceptions:
        reasons.append(_guard_reason(
            "VACUOUS_PROGRAM", label, "program declares no baskets or exceptions"))
    elif not prog.baskets and not prog.conditions:
        reasons.append(_guard_reason(
            "VACUOUS_PROGRAM", label,
            "program declares no baskets or conditions; capacity undefined"))

    return prog, comps


def _guard_side_grounding(label, prog, facts, items, doc_map, report,
                          union_ok_names, union_map,
                          redline_ok_names, redline_map, reasons):
    """Fact/item/basket/window verbatim grounding loops.

    Returns (ungrounded, caller_asserted, union_grounded, redline_grounded)."""
    ungrounded = 0
    caller_asserted = 0
    union_grounded: list[str] = []
    redline_grounded: list[str] = []
    for name, rec in facts.items():
        if not isinstance(rec, Mapping) or "value" not in rec:
            caller_asserted += 1
            continue
        verb = rec.get("verbatim")
        derived = bool(rec.get("derived")) \
            or isinstance(rec.get("derivation"), Mapping)
        if derived and not (isinstance(verb, str) and verb.strip()):
            continue
        if not (isinstance(verb, str) and verb.strip()):
            reasons.append(_guard_reason(
                "UNGROUNDED_VERBATIM", label,
                f"fact {name!r} carries no verbatim"))
            ungrounded += 1
            continue
        if rec.get("grounded") is False:
            reasons.append(_guard_reason(
                "UNGROUNDED_VERBATIM", label,
                f"fact {name!r} is marked ungrounded"))
            ungrounded += 1
            continue
        if doc_map and not _guard_locate_ok(verb, rec.get("doc_id"), doc_map):
            # Attested inherited facts may ground in the union corpus
            # (after docs else before docs); counted when only the
            # before side grounds them. Eligibility (attestation +
            # unchanged referencing components) decided by the caller.
            if str(name) in union_ok_names and union_map \
                    and _guard_locate_ok(verb, rec.get("doc_id"), union_map):
                union_grounded.append(str(name))
            elif str(name) in redline_ok_names and redline_map:
                # Pair provenance (ingest struck span + inserted sibling)
                # was validated by the caller; fact-to-pair match too.
                redline_grounded.append(str(name))
            else:
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"fact {name!r} verbatim does not locate exact in side docs"))
                ungrounded += 1
                continue
        elif not doc_map and ((union_map and str(name) in union_ok_names)
                              or (redline_map and str(name) in redline_ok_names)):
            if str(name) in redline_ok_names and redline_map \
                    and str(name) not in union_ok_names:
                redline_grounded.append(str(name))
            elif union_map and _guard_locate_ok(verb, rec.get("doc_id"), union_map):
                union_grounded.append(str(name))
            else:
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"fact {name!r} verbatim does not locate exact in side docs"))
                ungrounded += 1
                continue
        if _guard_parity_ok(rec, verb) is False:
            reasons.append(_guard_reason(
                "UNGROUNDED_VERBATIM", label,
                f"fact {name!r} value does not appear in its verbatim"))
            ungrounded += 1
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        verb = item.get("verbatim")
        if isinstance(verb, str) and verb.strip() and doc_map:
            iid = str(item.get("item_id") or item.get("id") or idx)
            if not _guard_locate_ok(verb, item.get("doc_id"), doc_map):
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"item {iid!r} verbatim does not locate exact in side docs"))
                ungrounded += 1
    for b in prog.baskets:
        if b.per_item_cap is not None and b.aggregate_cap is None:
            report["unbounded_baskets"].append(str(b.basket_id))
            lbl = b.label or ""
            if not lbl.strip():
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"uncapped basket {b.basket_id!r} carries no presence label"))
                ungrounded += 1
            elif doc_map and not _guard_locate_ok(lbl, None, doc_map):
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"uncapped basket {b.basket_id!r} label does not locate exact"))
                ungrounded += 1
    for w in prog.temporal_windows:
        field = w.field if isinstance(w.field, Mapping) else {}
        wverb = field.get("verbatim")
        if isinstance(wverb, str) and wverb.strip():
            if doc_map and not _guard_locate_ok(wverb, field.get("doc_id"), doc_map):
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"window {w.window_id!r} verbatim does not locate exact"))
                ungrounded += 1
                continue
            dates = _guard_dates_in_text(wverb)
            spec_dates = {d for d in (w.valid_from, w.valid_to, w.as_of,
                                      w.filed_as_of) if d}
            if dates and not dates <= spec_dates:
                reasons.append(_guard_reason(
                    "UNGROUNDED_VERBATIM", label,
                    f"window {w.window_id!r} verbatim dates "
                    f"{sorted(dates - spec_dates)} match no spec date"))
                ungrounded += 1
    return ungrounded, caller_asserted, union_grounded, redline_grounded


def _guard_side_checks(label: str, unwrapped: Mapping[str, Any], docs_obj: Any,
                       witness: Any, *, valid_as_of: Any, filed_as_of: Any,
                       require_witness: bool, derived_specs: Any,
                       tables_reconciliation: Any, item_expr: Any,
                       temporal_rules: Any,
                       union_doc_map: Any = None,
                       union_eligible: Any = None,
                       redline_doc_map: Any = None,
                       redline_eligible: Any = None) -> tuple[
        dict[str, Any], list[dict[str, Any]], Any, dict[tuple[str, str], dict[str, Any]]]:
    report: dict[str, Any] = {
        "program_id": None, "compile_ok": False, "grounded": False,
        "witness_verified": False, "witness_mode": "none",
        "envelope_status": unwrapped.get("status"),
        "basket_ids": [], "condition_ids": [], "exception_ids": [],
        "window_ids": [], "fact_names": [], "caller_asserted_facts": 0,
        "ungrounded_count": 0, "unbounded_baskets": [],
        "evaluated_verdict": None, "evaluated_outcome": None,
        "union_grounded_facts": [], "union_grounded_count": 0,
        "redline_grounded_before_facts": [],
        "redline_grounded_before_count": 0,
    }
    reasons: list[dict[str, Any]] = []
    facts: dict[str, Any] = dict(unwrapped.get("facts") or {})
    items: list[Any] = list(unwrapped.get("items") or [])
    report["fact_names"] = sorted(str(k) for k in facts)
    prog, comps = _guard_side_compile(label, unwrapped, report, reasons)
    if prog is None:
        return report, reasons, None, {}
    doc_map = _guard_doc_map(docs_obj)
    union_ok_names = union_eligible if isinstance(union_eligible, (set, frozenset)) \
        else set()
    union_map = union_doc_map if isinstance(union_doc_map, Mapping) else {}
    redline_ok_names = redline_eligible \
        if isinstance(redline_eligible, (set, frozenset)) else set()
    redline_map = redline_doc_map if isinstance(redline_doc_map, Mapping) else {}
    ungrounded, caller_asserted, union_grounded, redline_grounded = \
        _guard_side_grounding(label, prog, facts, items, doc_map, report,
                              union_ok_names, union_map,
                              redline_ok_names, redline_map, reasons)
    report["union_grounded_facts"] = sorted(union_grounded)
    report["union_grounded_count"] = len(union_grounded)
    report["redline_grounded_before_facts"] = sorted(redline_grounded)
    report["redline_grounded_before_count"] = len(redline_grounded)
    report["caller_asserted_facts"] = caller_asserted
    report["ungrounded_count"] = ungrounded
    report["grounded"] = ungrounded == 0

    # Witness verification through a fresh evaluate_program run.
    solve_dict: Any = None
    wit_items: list[Any] | None = None
    explicit = False
    mode = "none"
    if isinstance(witness, Mapping) and ("witness_items" in witness or "witness" in witness):
        solve_dict = witness
        wit_items = list(witness.get("witness_items") or witness.get("witness") or [])
        explicit = True
        mode = "solve_witness"
    elif isinstance(witness, (list, tuple)):
        wit_items = list(witness)
        explicit = True
        mode = "explicit_witness"
    elif witness is not None:
        reasons.append(_guard_reason(
            "WITNESS_UNVERIFIED", label,
            "witness must be a solve result mapping or an item list"))
        wit_items = []
        explicit = True
        mode = "explicit_witness"
    else:
        wit_items = list(items)
        mode = "items" if wit_items else "none"
    report["witness_mode"] = mode

    # Redline-grounded before facts are guard-located in after docs;
    # evaluate prescan on before docs would flag them ungrounded.
    eval_docs = None if (label == "before" and redline_grounded) else docs_obj
    # Envelope fallback: solver context surfaced by synthesis wins only
    # when the caller supplied none (explicit caller values prevail).
    side_derived = derived_specs if derived_specs is not None \
        else unwrapped.get("derived_specs")
    side_tables = tables_reconciliation \
        if tables_reconciliation is not None \
        else unwrapped.get("tables_reconciliation")

    def _eval_items(eval_items: Any) -> tuple[dict[str, Any] | None, str | None]:
        try:
            payload = _guard_eval(prog, facts, eval_items, eval_docs, valid_as_of,
                                  filed_as_of, side_derived,
                                  side_tables, item_expr, temporal_rules)
        except Exception as exc:
            return None, str(exc)[:200]
        report["evaluated_verdict"] = payload.get("verdict")
        report["evaluated_outcome"] = payload.get("outcome")
        return payload, None

    def _filtered_errors(payload: Mapping[str, Any], eval_items: Any) -> list[Any]:
        wit_baskets = {str(it.get("basket_id")) for it in (eval_items or [])
                       if isinstance(it, Mapping) and it.get("basket_id")}
        return [e for e in (payload.get("errors") or [])
                if not (isinstance(e, Mapping)
                        and str(e.get("code")) == "MISSING_ITEMS"
                        and str(e.get("node_id")) not in wit_baskets)]

    evaluated_zero = False
    if solve_dict is not None:
        notes = solve_dict.get("notes") or []
        truncated = any("truncat" in str(n).lower() for n in notes)
        if truncated:
            reasons.append(_guard_reason(
                "SOLVE_UNVERIFIED", label,
                "solve search truncated; capacity claim is a lower bound"))
        solve_status = str(solve_dict.get("status") or "")
        if (solve_dict.get("ok") is False or solve_status == "NEEDS_REVIEW"
                or str(solve_dict.get("capacity_status") or "") == "NEEDS_REVIEW") \
                and not truncated:
            if solve_status == "NO_ALLOW_PATH":
                evaluated_zero = True
            elif label == "before" and redline_grounded:
                pass  # defer to guard eval below (docs-free prescan)
            else:
                reasons.append(_guard_reason(
                    "SOLVE_UNVERIFIED", label,
                    f"solve status {solve_status!r} is not verified"))
    if evaluated_zero:
        payload, err = _eval_items([])
        if payload is None:
            reasons.append(_guard_reason(
                "SOLVE_UNVERIFIED", label, f"zero-capacity eval raised: {err}"))
        else:
            problems: list[str] = []
            if _filtered_errors(payload, []):
                problems.append("zero-capacity eval carries errors")
            if payload.get("breached_any"):
                problems.append("zero-capacity eval breaches a basket")
            if any(str(b.get("status")) == "needs_review"
                   for b in (payload.get("baskets") or []) if isinstance(b, Mapping)):
                problems.append("zero-capacity eval leaves a basket needs_review")
            if problems:
                reasons.append(_guard_reason(
                    "SOLVE_UNVERIFIED", label, "; ".join(problems)))
            else:
                report["witness_verified"] = True
                report["witness_mode"] = "evaluated_zero"
    elif explicit:
        payload, err = _eval_items(wit_items)
        if payload is None:
            reasons.append(_guard_reason(
                "WITNESS_UNVERIFIED", label,
                f"witness evaluation raised: {err}"))
        else:
            problems = []
            filtered = _filtered_errors(payload, wit_items)
            if filtered:
                codes = sorted({str(e.get("code")) for e in filtered
                                if isinstance(e, Mapping)})
                problems.append(f"witness trace errors {codes}")
            if str(payload.get("verdict")) != "COMPLIANT_CERTIFIED":
                problems.append(f"witness verdict {payload.get('verdict')!r}")
            if str(payload.get("outcome")) != "ALLOW":
                problems.append(f"witness outcome {payload.get('outcome')!r}")
            if payload.get("breached_any"):
                problems.append("witness breaches a basket")
            wit_baskets = {str(it.get("basket_id")) for it in (wit_items or [])
                           if isinstance(it, Mapping) and it.get("basket_id")}
            for b in payload.get("baskets") or ():
                if isinstance(b, Mapping) and str(b.get("basket_id")) in wit_baskets \
                        and str(b.get("status")) == "needs_review":
                    problems.append(
                        f"witness basket {b.get('basket_id')!r} needs_review")
            trace_errors = validate_program_trace(
                payload if isinstance(payload, Mapping) else {})
            if trace_errors:
                problems.append(f"trace invalid: {trace_errors[:2]}")
            eval_date = valid_as_of if isinstance(valid_as_of, str) \
                and _GUARD_ISO_DATE_RE.fullmatch(valid_as_of.strip()) else None
            if eval_date:
                for it in wit_items or ():
                    if not isinstance(it, Mapping):
                        continue
                    basket = prog.basket_by_id(str(it.get("basket_id") or ""))
                    win_id = getattr(basket, "temporal_window_id", None) if basket else None
                    if not win_id:
                        continue
                    win = prog.window_by_id(str(win_id))
                    if win is None:
                        continue
                    day = eval_date.strip()
                    if (win.valid_from and day < win.valid_from) \
                            or (win.valid_to and day > win.valid_to):
                        problems.append(
                            f"witness basket {basket.basket_id!r} window "
                            f"{win.window_id!r} inactive at {day}")
                        break
            if problems:
                # A solve-derived claim that fails re-verification is a
                # solve problem; a caller-supplied list is a witness problem.
                code = "SOLVE_UNVERIFIED" if solve_dict is not None \
                    else "WITNESS_UNVERIFIED"
                reasons.append(_guard_reason(code, label, "; ".join(problems)))
            else:
                report["witness_verified"] = True
    elif mode == "items":
        payload, err = _eval_items(wit_items)
        if payload is None:
            reasons.append(_guard_reason(
                "WITNESS_UNVERIFIED", label,
                f"item evaluation raised: {err}"))
        else:
            filtered = _filtered_errors(payload, wit_items)
            non_missing = [e for e in filtered
                           if str((e or {}).get("code")) != "MISSING_ITEMS"]
            trace_errors = validate_program_trace(
                payload if isinstance(payload, Mapping) else {})
            if non_missing or (filtered and str(payload.get("verdict")) == "NEEDS_REVIEW") \
                    or trace_errors:
                reasons.append(_guard_reason(
                    "WITNESS_UNVERIFIED", label,
                    "side items do not evaluate cleanly"))
            else:
                report["witness_verified"] = True
    else:
        if require_witness:
            reasons.append(_guard_reason(
                "WITNESS_UNVERIFIED", label,
                "no witness or side items supplied for verification"))
    return report, reasons, prog, comps


def _guard_input_texts(entry: Any) -> list[str] | None:
    if isinstance(entry, str):
        return [entry]
    if isinstance(entry, Mapping):
        out: list[str] = []
        for key in _GUARD_TEXT_FIELDS:
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                out.append(val)
            elif key == "messages" and isinstance(val, (list, tuple)):
                for msg in val:
                    if isinstance(msg, Mapping):
                        for mk in ("content", "text"):
                            if isinstance(msg.get(mk), str) and msg[mk].strip():
                                out.append(msg[mk])
                    elif isinstance(msg, str) and msg.strip():
                        out.append(msg)
        return out or None
    if isinstance(entry, (list, tuple)):
        out = []
        for sub in entry:
            texts = _guard_input_texts(sub)
            if texts:
                out.extend(texts)
        return out or None
    return None


def _guard_union_eligibility(prog_a0, comps_b0, comps_a0, all_bare0,
                             verdicts, attested_inherited_facts,
                             unw_a, docs_b_obj, diff_reasons):
    """Attested inherited-fact union-grounding eligibility (after side)."""
    union_eligible: set[str] = set()
    union_doc_map: dict[str, Any] = {}
    attested_names = {str(x) for x in (attested_inherited_facts or ())
                      if isinstance(x, str)}
    if attested_names and prog_a0 is not None:
        facts_a_map = unw_a.get("facts") or {}
        referencing: dict[str, set[str]] = {}
        for bspec in prog_a0.baskets:
            fnames: set[str] = set()
            _guard_collect_field_refs(bspec.per_item_cap, fnames)
            _guard_collect_field_refs(bspec.aggregate_cap, fnames)
            for fname in fnames:
                referencing.setdefault(fname, set()).add(str(bspec.basket_id))
        for cspec in prog_a0.conditions:
            fnames = set()
            _guard_collect_field_refs(cspec.expr, fnames)
            for fname in fnames:
                referencing.setdefault(fname, set()).add(str(cspec.condition_id))
        identical_map: dict[str, bool] = {}
        for bare0 in all_bare0:
            ent_b0 = {k: v for (k, i), v in comps_b0.items() if i == bare0}
            ent_a0 = {k: v for (k, i), v in comps_a0.items() if i == bare0}
            identical_map[bare0] = bool(ent_b0) and ent_b0 == ent_a0
        for fname in sorted(attested_names & set(facts_a_map)):
            comp_refs = referencing.get(fname) or set()
            if not comp_refs:
                continue
            bad = sorted(c for c in comp_refs
                         if verdicts.get(c) in ("mutated", "added", "deleted"))
            if bad:
                diff_reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "after",
                    f"attested inherited fact {fname!r} references "
                    f"locator-{verdicts[bad[0]]} component {bad[0]!r}; "
                    "attestation/locator mismatch"))
                continue
            if all(verdicts.get(c) == "unchanged"
                   or (c not in verdicts and identical_map.get(c, False))
                   for c in comp_refs):
                union_eligible.add(fname)
        if union_eligible:
            union_doc_map = _guard_doc_map(docs_b_obj)
    return union_eligible, union_doc_map


def _guard_redline_eligibility(redline_pairs, prog_b0, unw_b,
                               verdicts, docs_a_obj):
    """Redline-pair eligibility for before-side facts."""
    redline_eligible: set[str] = set()
    redline_doc_map: dict[str, Any] = {}
    if redline_pairs and prog_b0 is not None:
        docs_a_map0 = _guard_doc_map(docs_a_obj)
        valid_pairs = [p for p in redline_pairs
                       if _guard_redline_pair_valid(
                           p.get("struck_old"), p.get("inserted_new"),
                           docs_a_map0)]
        if valid_pairs:
            refs_b: dict[str, set[str]] = {}
            for bspec in prog_b0.baskets:
                fnames = set()
                _guard_collect_field_refs(bspec.per_item_cap, fnames)
                _guard_collect_field_refs(bspec.aggregate_cap, fnames)
                for fname in fnames:
                    refs_b.setdefault(fname, set()).add(str(bspec.basket_id))
            for cspec in prog_b0.conditions:
                fnames = set()
                _guard_collect_field_refs(cspec.expr, fnames)
                for fname in fnames:
                    refs_b.setdefault(fname, set()).add(str(cspec.condition_id))
            facts_b_map0 = unw_b.get("facts") or {}
            for fname, comp_refs in refs_b.items():
                rec_b0 = facts_b_map0.get(fname)
                if not isinstance(rec_b0, Mapping):
                    continue
                verb_b0 = rec_b0.get("verbatim")
                if not (isinstance(verb_b0, str) and verb_b0.strip()):
                    continue
                for pair in valid_pairs:
                    inter = comp_refs & set(pair.get("components") or ())
                    if not inter:
                        continue
                    if not any(verdicts.get(c) == "mutated" for c in inter):
                        continue
                    if _guard_text_match(verb_b0, pair.get("struck_old")):
                        redline_eligible.add(fname)
                        break
            if redline_eligible:
                redline_doc_map = docs_a_map0
    return redline_eligible, redline_doc_map


def _guard_symmetry_checks(comps_b, comps_a, all_bare, verdicts,
                           unw_b, unw_a, diff_reasons):
    """Locator-verdict symmetry + unchanged-basket kind drift; returns changed."""
    changed: list[str] = []
    facts_b = dict(unw_b.get("facts") or {})
    facts_a = dict(unw_a.get("facts") or {})
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for bare in sorted(all_bare):
        ent_b = {k: v for (k, i), v in comps_b.items() if i == bare}
        ent_a = {k: v for (k, i), v in comps_a.items() if i == bare}
        same = ent_b == ent_a
        if ent_b and ent_a and not same:
            changed.append(bare)
        verdict = verdicts.get(bare)
        if verdict == "unchanged":
            if not ent_b or not ent_a:
                diff_reasons.append(_guard_reason(
                    "ASYMMETRIC_COMPILATION", "diff",
                    f"unchanged component {bare!r} missing on one side"))
            elif not same:
                diff_reasons.append(_guard_reason(
                    "ASYMMETRIC_COMPILATION", "diff",
                    f"unchanged component {bare!r} definitions differ"))
        elif verdict == "mutated":
            if not ent_b or not ent_a:
                diff_reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    f"locator-modified component {bare!r} missing on one side"))
        elif verdict == "added":
            if ent_b or not ent_a:
                diff_reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    f"locator-added component {bare!r} is not after-only"))
        elif verdict == "deleted":
            if ent_a or not ent_b:
                diff_reasons.append(_guard_reason(
                    "PARTITION_MISMATCH", "diff",
                    f"locator-deleted component {bare!r} is not before-only"))
        else:
            if ent_b and ent_a:
                if not same:
                    diff_reasons.append(_guard_reason(
                        "ASYMMETRIC_COMPILATION", "diff",
                        f"component {bare!r} differs with no locator verdict"))
            elif ent_b or ent_a:
                side = "before" if ent_b else "after"
                diff_reasons.append(_guard_reason(
                    "ASYMMETRIC_COMPILATION", "diff",
                    f"component {bare!r} present only in {side} "
                    "with no locator verdict"))
    # Kind/currency/unit drift on caps of unchanged baskets.
    facts_b = dict(unw_b.get("facts") or {})
    facts_a = dict(unw_a.get("facts") or {})
    for bare in sorted(all_bare):
        if verdicts.get(bare) != "unchanged":
            continue
        def_b = comps_b.get(("basket", bare))
        def_a = comps_a.get(("basket", bare))
        if def_b is None or def_a is None:
            continue
        names: set[str] = set()
        for defn in (def_b, def_a):
            _guard_collect_field_refs(defn.get("per_item_cap"), names)
            _guard_collect_field_refs(defn.get("aggregate_cap"), names)
        for name in sorted(names):
            rec_b = facts_b.get(name)
            rec_a = facts_a.get(name)
            if rec_b is None or rec_a is None:
                continue
            wrap_b = rec_b if isinstance(rec_b, Mapping) else {"value": rec_b}
            wrap_a = rec_a if isinstance(rec_a, Mapping) else {"value": rec_a}
            try:
                type_b = _typed_of_record(wrap_b)
                type_a = _typed_of_record(wrap_a)
            except Exception:
                continue
            drift = False
            if type_b.get("kind") in _NUMERIC_KINDS \
                    and type_a.get("kind") in _NUMERIC_KINDS:
                try:
                    _check_commensurate(type_b, type_a, f"fact {name!r}")
                    _check_commensurate(type_a, type_b, f"fact {name!r}")
                except Exception:
                    drift = True
            elif type_b.get("kind") and type_a.get("kind") \
                    and type_b.get("kind") != type_a.get("kind"):
                drift = True
            if drift:
                diff_reasons.append(_guard_reason(
                    "FACT_KIND_DRIFT", "diff",
                    f"unchanged basket {bare!r} cap fact {name!r} kind/"
                    "currency/unit drift between sides"))
    return changed


def _guard_cost_audit(proposer_inputs, call_log, mutated_texts,
                      unchanged_texts, derived_allowed, derived_forbidden):
    """$0 cost audit over proposer call inputs."""
    # $0 cost audit over proposer call inputs.
    cost_audit = {"audited": False, "calls": 0, "leaks": 0, "unverifiable": 0}
    cost_reasons: list[dict[str, Any]] = []
    inputs = proposer_inputs if proposer_inputs is not None else call_log
    if inputs is not None:
        cost_audit["audited"] = True
        allowed_src = mutated_texts if mutated_texts is not None else derived_allowed
        forbidden_src = unchanged_texts if unchanged_texts is not None \
            else derived_forbidden
        allowed_chunks = [_guard_norm_text(t) for t in (allowed_src or [])
                          if len(_guard_norm_text(t)) >= _GUARD_CHUNK_MIN]
        forbidden_chunks = [_guard_norm_text(t) for t in (forbidden_src or [])
                            if len(_guard_norm_text(t)) >= _GUARD_CHUNK_MIN]
        entries = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        for entry in entries:
            texts = _guard_input_texts(entry)
            if texts is None:
                cost_audit["unverifiable"] += 1
                continue
            cost_audit["calls"] += 1
            leaked = False
            for text in texts:
                tn = _guard_norm_text(text)
                if len(tn) < _GUARD_CHUNK_MIN:
                    continue
                if any(fc in tn for fc in forbidden_chunks):
                    leaked = True
                    break
                if not any(ac in tn or tn in ac for ac in allowed_chunks):
                    leaked = True
                    break
            if leaked:
                cost_audit["leaks"] += 1
                cost_reasons.append(_guard_reason(
                    "COST_LEAK", "cost",
                    "proposer input carries unchanged text or no mutated "
                    f"text: {str(texts[0] if texts else '')[:120]!r}"))
    return cost_audit, cost_reasons


def guard_program_diff(before: Any, after: Any, *, locator: Any = None,
                       section_components: Any = None,
                       facts_before: Any = None, facts_after: Any = None,
                       items_before: Any = None, items_after: Any = None,
                       docs: Any = None, docs_before: Any = None,
                       docs_after: Any = None,
                       witness_before: Any = None, witness_after: Any = None,
                       proposer_inputs: Any = None, call_log: Any = None,
                       mutated_texts: Any = None, unchanged_texts: Any = None,
                       attested_inherited_facts: Any = None,
                       valid_as_of: Any = None, filed_as_of: Any = None,
                       require_witness: bool = True,
                       derived_specs: Any = None,
                       tables_reconciliation: Any = None,
                       item_expr: Any = None,
                       temporal_rules: Any = None) -> dict[str, Any]:
    """Fail-closed grounding & symmetry gate for a before/after pair.

    ``before``/``after`` each accept a SynthesizedProgram (or its
    ``to_dict()`` envelope), a RuleProgram, a raw program dict, or a
    ``(program, facts[, items])`` tuple; explicit facts/items kwargs
    override envelope values. ``locator`` is required: the canonical
    mapping with ``partition``/``deltas``/``unchanged_section_ids`` (or a
    bare partition mapping, or a delta record list). Ids are section
    ids (``doc#sec``); ``section_components`` maps a section key to the
    program component ids compiled from it (identity by bare id is the
    fallback). ``witness_before``/``witness_after`` accept
    solve_max_capacity result mappings (their witness_items are
    re-verified) or explicit item lists; with neither, side items are
    evaluated and clean evaluation is required. ``docs_before`` /
    ``docs_after`` (or shared ``docs``) ground verbatims per side.
    ``valid_as_of``/``filed_as_of`` are shared by both sides.
    ``proposer_inputs`` (alias ``call_log``) with ``mutated_texts`` /
    ``unchanged_texts`` enables the $0 cost audit: every textual call
    input must carry mutated clause text and no unchanged clause text.
    ``attested_inherited_facts`` names facts_after entries the caller
    attests were inherited unchanged from the before side; only those
    facts, and only when every referencing component (basket caps and
    conditions in the after program) carries an unchanged locator
    verdict (or no verdict with identical definition), may ground in
    the union corpus (after docs else before docs). Union-grounded
    facts are listed in the after report and mirrored top-level.
    Before-side facts may alternatively ground via a locator redline
    pair (``struck_old_verbatim`` + ``inserted_new_verbatim`` on a
    modified delta): the struck-old text must match an ingest-produced
    struck span in the after docs and the inserted sibling must locate
    unstruck there; relied-on facts are listed in the before report
    and mirrored top-level as ``redline_grounded_before_facts``.

    Returns {ok, status VERIFIED|UNRESOLVED_CLAUSE_DIFF, code, reasons,
    before, after, partition, cost_audit, capacity_before/after and
    delta_usd/delta_pct (always None here), cost_usd 0.0}. Reason codes:
    LOCATOR_REQUIRED, PARTITION_MISMATCH, ASYMMETRIC_COMPILATION,
    COMPILE_NOT_CLEAN, VACUOUS_PROGRAM, UNGROUNDED_VERBATIM,
    FACT_KIND_DRIFT, WITNESS_UNVERIFIED, SOLVE_UNVERIFIED, COST_LEAK.
    """
    eval_opts = {"valid_as_of": valid_as_of, "filed_as_of": filed_as_of,
                 "require_witness": bool(require_witness),
                 "derived_specs": derived_specs,
                 "tables_reconciliation": tables_reconciliation,
                 "item_expr": item_expr, "temporal_rules": temporal_rules}
    unw_b = _guard_unwrap(before, facts_before, items_before)
    unw_a = _guard_unwrap(after, facts_after, items_after)
    docs_b_obj = docs_before if docs_before is not None else docs
    docs_a_obj = docs_after if docs_after is not None else docs

    def _precompile(unw: Mapping[str, Any]) -> tuple[Any, dict[tuple[str, str], Any]]:
        raw_prog = unw.get("program")
        if raw_prog is None:
            return None, {}
        try:
            compiled0 = compile_rule_program(raw_prog)
        except Exception:
            return None, {}
        return compiled0, _guard_components(compiled0)

    prog_b0, comps_b0 = _precompile(unw_b)
    prog_a0, comps_a0 = _precompile(unw_a)
    both0 = prog_b0 is not None and prog_a0 is not None
    all_bare0 = {i for (_k, i) in comps_b0} | {i for (_k, i) in comps_a0}
    diff_reasons: list[dict[str, Any]] = []
    verdicts: dict[str, str] = {}
    cosmetic_ids: set[str] = set()
    derived_allowed: list[str] = []
    derived_forbidden: list[str] = []
    redline_pairs: list[dict[str, Any]] = []
    if locator is None:
        diff_reasons.append(_guard_reason(
            "LOCATOR_REQUIRED", "diff",
            "locator verdicts are required; inferred partitions are refused"))
    else:
        verdicts, cosmetic_ids, derived_allowed, derived_forbidden, \
            redline_pairs = _guard_parse_locator(
                locator, all_bare0, section_components, both0, diff_reasons)
    # Union-grounding eligibility for attested inherited facts (after
    # side only): attested name + every referencing component unchanged
    # (or verdict-less with identical definition). A referencing
    # component with a mutated/added/deleted verdict rejects outright.
    union_eligible, union_doc_map = _guard_union_eligibility(
        prog_a0, comps_b0, comps_a0, all_bare0, verdicts,
        attested_inherited_facts, unw_a, docs_b_obj, diff_reasons)
    # Redline eligibility (before side only): valid pair (ingest struck
    # span for struck-old + inserted sibling unstruck in same after
    # doc) + fact field-refed by a component the pair resolves to with
    # mutated verdict + fact verbatim matches struck-old text.
    redline_eligible, redline_doc_map = _guard_redline_eligibility(
        redline_pairs, prog_b0, unw_b, verdicts, docs_a_obj)
    rep_b, rea_b, prog_b, comps_b = _guard_side_checks(
        "before", unw_b, docs_b_obj, witness_before,
        redline_doc_map=redline_doc_map, redline_eligible=redline_eligible,
        **eval_opts)
    rep_a, rea_a, prog_a, comps_a = _guard_side_checks(
        "after", unw_a, docs_a_obj, witness_after,
        union_doc_map=union_doc_map, union_eligible=union_eligible,
        **eval_opts)
    both_compiled = prog_b is not None and prog_a is not None
    all_bare = {i for (_k, i) in comps_b} | {i for (_k, i) in comps_a}
    changed = _guard_symmetry_checks(
        comps_b, comps_a, all_bare, verdicts, unw_b, unw_a, diff_reasons) \
        if both_compiled and locator is not None else []
    cost_audit, cost_reasons = _guard_cost_audit(
        proposer_inputs, call_log, mutated_texts, unchanged_texts,
        derived_allowed, derived_forbidden)
    reasons = rea_b + rea_a + diff_reasons + cost_reasons
    ok = not reasons
    partition = {
        "unchanged": sorted(b for b, v in verdicts.items() if v == "unchanged"),
        "mutated": sorted(b for b, v in verdicts.items() if v == "mutated"),
        "added": sorted(b for b, v in verdicts.items() if v == "added"),
        "deleted": sorted(b for b, v in verdicts.items() if v == "deleted"),
        "cosmetic": sorted(cosmetic_ids),
        "changed": sorted(changed),
    }
    return {
        "ok": ok,
        "status": "VERIFIED" if ok else UNRESOLVED_CLAUSE_DIFF,
        "plain_status": "ok" if ok else ("compile_failed" if reasons and reasons[0].get("code") in ("COMPILE_NOT_CLEAN", "ASYMMETRIC_COMPILATION") else "ungrounded"),
        "code": "OK" if ok else reasons[0]["code"],
        "reasons": reasons,
        "before": rep_b,
        "after": rep_a,
        "partition": partition,
        "union_grounded_facts": list(rep_a.get("union_grounded_facts") or []),
        "redline_grounded_before_facts": list(
            rep_b.get("redline_grounded_before_facts") or []),
        "cost_audit": cost_audit,
        "capacity_before": None,
        "capacity_after": None,
        "delta_usd": None,
        "delta_pct": None,
        "cost_usd": 0.0,
        "guard_version": GUARD_VERSION,
    }
# ---------------------------------------------------------------------------
