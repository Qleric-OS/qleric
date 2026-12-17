"""Redline text renderer (v8 Slice 3): verified edits -> before/after text.

$0 structured template by default: each solver-verified edit becomes a
surgical delete/insert instruction grounded in the edit's verbatim text
(enriched from the source program when the edit carries none). An
opt-in ``llm_fn`` may rephrase the template internally; its output is
reported separately and fidelity-checked against the verified numeric
values, never substituted for them. With ``verify=True`` and a document
pair, the rendered pair also round-trips through the diff layer.
"""
from __future__ import annotations

from typing import Any, Mapping

__all__ = ["render_redline", "render_amendment_redline", "synthesize_redline"]


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return ("%f" % value).rstrip("0").rstrip(".")
    return str(value)


def _value_variants(value: Any) -> list[str]:
    out: list[str] = []
    for cand in (_fmt_value(value), str(value),
                 f"{int(value):,}" if isinstance(value, float) and value == int(value) and abs(value) < 1e15 else ""):
        if cand and cand not in out:
            out.append(cand)
    return out


def _lookup_entry(source: Any) -> dict[str, str]:
    if isinstance(source, Mapping):
        return {"section_id": str(source.get("section_id") or ""),
                "verbatim": str(source.get("verbatim") or ""),
                "label": str(source.get("label") or "")}
    return {"section_id": str(getattr(source, "section_id", "") or ""),
            "verbatim": str(getattr(source, "verbatim", "") or ""),
            "label": str(getattr(source, "label", "") or "")}


def _program_lookup(programs: Any) -> dict[str, dict[str, dict[str, str]]]:
    """``{program_id: {target_id: {section_id, verbatim, label}}}`` (duck-typed)."""
    if not isinstance(programs, Mapping):
        return {}
    out: dict[str, dict[str, dict[str, str]]] = {}
    for pid, raw in programs.items():
        slot: dict[str, dict[str, str]] = {}
        if isinstance(raw, Mapping):
            groups = ((raw.get("assumptions") or [], "assumption_id"),
                      (raw.get("baskets") or [], "basket_id"),
                      (raw.get("temporal_windows") or [], "window_id"))
            for entries, id_key in groups:
                for entry in entries or []:
                    if isinstance(entry, Mapping) and entry.get(id_key):
                        slot.setdefault(str(entry[id_key]), _lookup_entry(entry))
        else:
            for spec in getattr(raw, "assumptions", ()) or ():
                slot.setdefault(str(spec.assumption_id), _lookup_entry(spec))
            for spec in getattr(raw, "baskets", ()) or ():
                slot.setdefault(str(spec.basket_id), _lookup_entry(spec))
            for spec in getattr(raw, "temporal_windows", ()) or ():
                slot.setdefault(str(spec.window_id), _lookup_entry(spec))
        out[str(pid)] = slot
    return out


def _redline_for(edit: Mapping[str, Any], lookup: Mapping[str, Any]) -> dict[str, Any]:
    pid = str(edit.get("program_id") or "")
    target_id = str(edit.get("target_id") or edit.get("basket_id")
                    or edit.get("window_id") or edit.get("assumption_id") or "")
    grounded = {}
    if isinstance(lookup, Mapping):
        grounded = lookup.get(pid, {}).get(target_id, {}) or {}
    verbatim = str(edit.get("verbatim") or grounded.get("verbatim") or "")
    section_id = str(edit.get("section_id") or grounded.get("section_id") or "")
    label = str(edit.get("label") or grounded.get("label") or target_id)
    old_value, new_value = edit.get("old_value"), edit.get("new_value")
    before = verbatim or f"{label}: {_fmt_value(old_value)}"
    after = before
    for variant in _value_variants(old_value):
        if variant and variant in before:
            after = before.replace(variant, _fmt_value(new_value), 1)
            break
    else:
        if verbatim:
            after = f"{verbatim} [as amended: {label} {_fmt_value(new_value)}]"
        else:
            after = f"{label}: {_fmt_value(new_value)}"
    if edit.get("kind") == "window_extend":
        instruction = f'replace date "{_fmt_value(old_value)}" with "{_fmt_value(new_value)}"'
    elif edit.get("kind") == "assumption_confirm":
        instruction = f'confirm branch: replace "{_fmt_value(old_value)}" with "{_fmt_value(new_value)}"'
    elif edit.get("kind") == "ratio_relaxation":
        instruction = f'replace threshold "{_fmt_value(old_value)}" with "{_fmt_value(new_value)}"'
    else:
        instruction = f'delete "{_fmt_value(old_value)}" and insert "{_fmt_value(new_value)}"'
    prefix = f"[{pid}] {target_id}" if pid else target_id
    if section_id:
        prefix += f" (section {section_id})"
    return {"program_id": pid, "kind": edit.get("kind"), "target_id": target_id,
            "basket_id": edit.get("basket_id"), "window_id": edit.get("window_id"),
            "assumption_id": edit.get("assumption_id"), "field": edit.get("field"),
            "section_id": section_id, "verbatim": verbatim, "label": label,
            "old_value": old_value, "new_value": new_value,
            "before": before, "after": after,
            "text": f"{prefix}: {instruction}", "instruction": instruction}


def _delta_count(result: Any) -> int:
    if not isinstance(result, Mapping):
        return 0
    for key in ("mutations", "deltas", "findings"):
        if isinstance(result.get(key), list):
            return len(result[key])
    partition = result.get("partition")
    if isinstance(partition, Mapping):
        return sum(len(v) for v in partition.values() if isinstance(v, list))
    return 0


def _diff_roundtrip(old_docs: Any, new_docs: Any) -> dict[str, Any]:
    """Optional text-to-math check via the diff layer (informational)."""
    try:
        from ..diff import diff_defined_terms, locate_covenant_deltas

        terms = diff_defined_terms(old_docs, new_docs)
        deltas = locate_covenant_deltas(old_docs, new_docs)
        return {"ok": True, "terms_delta_count": _delta_count(terms),
                "covenant_delta_count": _delta_count(deltas)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _fidelity(redlines: list[dict[str, Any]], llm_text: str | None) -> dict[str, Any]:
    checks = []
    for line in redlines:
        new_in_after = any(v in line["after"] for v in _value_variants(line["new_value"]) if v)
        old_grounded = any(v in line["before"] for v in _value_variants(line["old_value"]) if v)
        checks.append({"program_id": line["program_id"], "target_id": line["target_id"],
                       "new_value_in_after": bool(new_in_after), "old_value_grounded": bool(old_grounded)})
    out: dict[str, Any] = {"ok": all(c["new_value_in_after"] for c in checks), "checks": checks}
    if llm_text is not None:
        out["llm_values_preserved"] = all(
            any(v in llm_text for v in _value_variants(line["new_value"]) if v) for line in redlines)
    return out


def render_redline(plan_or_edits: Any, *, programs: Any = None, verify: bool = False,
                   old_docs: Any = None, new_docs: Any = None, llm_fn: Any = None) -> dict[str, Any]:
    """Render solver-verified edits as surgical before/after redline text."""
    if isinstance(plan_or_edits, Mapping):
        edits = plan_or_edits.get("edits") or []
        verified = bool(plan_or_edits.get("verified", True))
        if "verified" in plan_or_edits and not verified:
            return {"ok": False, "verified": False, "redlines": [], "text": "", "llm_text": None,
                    "edit_count": 0,
                    "errors": ["amendment plan is not verified; refusing to render redline"],
                    "fidelity": {"ok": False, "checks": []}}
    elif isinstance(plan_or_edits, (list, tuple)):
        edits, verified = list(plan_or_edits), True
    else:
        return {"ok": False, "verified": False, "redlines": [], "text": "", "llm_text": None,
                "edit_count": 0,
                "errors": [f"expected a plan mapping or edit list, got {type(plan_or_edits).__name__}"],
                "fidelity": {"ok": False, "checks": []}}
    lookup = _program_lookup(programs)
    redlines = [_redline_for(e, lookup) for e in edits if isinstance(e, Mapping)]
    text = "\n\n".join(line["text"] for line in redlines)
    llm_text: str | None = None
    llm_error: str | None = None
    if callable(llm_fn):
        try:
            llm_text = str(llm_fn(text))
        except Exception as exc:
            llm_error = f"{type(exc).__name__}: {exc}"
    fidelity = _fidelity(redlines, llm_text)
    if verify and (old_docs is not None or new_docs is not None):
        fidelity["diff_roundtrip"] = _diff_roundtrip(old_docs, new_docs)
    out: dict[str, Any] = {"ok": True, "verified": verified, "redlines": redlines,
                           "text": text, "llm_text": llm_text, "edit_count": len(redlines),
                           "fidelity": fidelity}
    if llm_error:
        out["llm_error"] = llm_error
    return out


render_amendment_redline = render_redline
synthesize_redline = render_redline
