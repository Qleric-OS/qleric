"""Leg 37.2: zero-dependency offline HTML/SVG audit viewer.

``export_audit_html`` renders a ``qleric-proof/v1`` bundle (or a partition /
audit report object) as one standalone ``.html`` artifact: inline CSS only,
no scripts, no network references, every dynamic string HTML/SVG-escaped.
Green covers VERIFIED claims, crop_sha256 thumbnails and derivation ASTs;
amber covers ruled-out witnesses and heal repair diffs; red covers holes,
failed mutation classes, residual audit items and invariant conflicts.
Dedicated Leg 40.3 sections (native ``<details>``, still script-free) render
the ``program_trace`` formula AST, the restated-vs-original table diff, and
the external-claim firewall audit table when those blocks are present.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

__all__ = ["VIEWER_VERSION", "export_audit_html", "write_audit_html"]

VIEWER_VERSION = "qleric-proof/v1"

_CSS = (
    "body{font-family:system-ui,sans-serif;margin:2rem;color:#202124;background:#fff}"
    "h1{font-size:1.4rem}h2{font-size:1.1rem}h3{font-size:1rem;margin:.2rem 0}"
    ".card{border:1px solid #dadce0;border-left:8px solid #80868b;border-radius:6px;"
    "padding:.6rem 1rem;margin:.6rem 0;background:#fff}"
    ".green{border-left-color:#137333;background:#e6f4ea}"
    ".amber{border-left-color:#b06000;background:#fef7e0}"
    ".red{border-left-color:#a50e0e;background:#fce8e6}"
    ".badge{display:inline-block;padding:.1rem .5rem;border-radius:4px;font-weight:700}"
    ".badge.green{background:#137333;color:#fff}.badge.amber{background:#b06000;color:#fff}"
    ".badge.red{background:#a50e0e;color:#fff}"
    "dl{display:grid;grid-template-columns:max-content 1fr;gap:.1rem .8rem;margin:.4rem 0}"
    "dt{font-weight:600}dd{margin:0;word-break:break-word}"
    "blockquote{margin:.4rem 0;padding:.4rem .8rem;border-left:4px solid #80868b;background:#f8f9fa}"
    "pre{white-space:pre-wrap;word-break:break-word;background:#f8f9fa;padding:.5rem;overflow:auto}"
    "table{border-collapse:collapse;margin:.4rem 0}td,th{border:1px solid #dadce0;padding:.2rem .5rem}"
    ".diff{font-family:ui-monospace,monospace}.muted{color:#5f6368}"
    "tr.red td{background:#fce8e6}tr.amber td{background:#fef7e0}"
    "details{margin:.3rem 0}summary{cursor:pointer;font-weight:600}"
)

_MAX_ITEMS = 200
_TEXT_CAP = 2000
_KV_KEYS = (
    "value", "decision", "verdict", "classification", "status", "reason",
    "doc_id", "kind", "unit_id", "unit_kind", "page_number", "page_end",
    "title", "grounded", "confidence", "before_value", "after_value",
    "before_literal", "after_literal", "residual", "new_residual", "tol",
    "threat_class", "injected", "recovered", "rate", "threshold", "rule",
    "op", "message", "healed", "currency", "unit",
)
_DIGEST_KEYS = (
    "doc_sha256", "corpus_sha256", "partition_sha256", "mutation_run_sha256",
    "live_partition_sha256", "partition_sha256", "witness_id", "bundle_sha256",
    "trace_sha256", "reconciliation_sha256", "firewall_sha256",
)
_GREEN_DECISIONS = frozenset(
    {"VERIFIED", "VERIFIED_FAST", "ABSTAIN_CERTIFIED", "CERTIFIED_WITH_REPAIR",
     "ABSENT_CERTIFIED", "ABSENT_ELIGIBLE"})

# Top-level blocks rendered by dedicated Leg 40.3 sections; excluded from
# generic bucket cards below so nothing renders twice.
_SPECIAL_TOP_KEYS = frozenset({"program_trace", "table_reconciliation", "firewall_verdicts"})


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _esc(value: Any, cap: int = _TEXT_CAP) -> str:
    text = _fmt(value)
    if len(text) > cap:
        text = text[:cap] + "..."
    return escape(text, quote=True)


def _canon(item: Any) -> str:
    try:
        return json.dumps(item, ensure_ascii=False, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return repr(item)


def _as_data(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, Mapping):
            return data
    if isinstance(obj, (list, tuple)):
        return {"items": list(obj)}
    data: dict[str, Any] = {}
    for key in ("decision", "verdict", "status", "fields", "claims", "units",
                "witnesses", "holes", "repair_trace", "invariant_violations",
                "external_gaps", "classes", "strata", "sampled_units",
                "residual_queue", "blind_spot_gap", "blind_spot_warning",
                "violation_rate", "upper_bound_95", "residual_total"):
        if hasattr(obj, key):
            data[key] = getattr(obj, key)
    if data:
        return data
    raise TypeError(
        "export_audit_html expects a proof bundle mapping or a report object "
        f"with to_dict(); got {type(obj).__name__}")


def _walk(node: Any, ctx: str, depth: int,
          items: list[tuple[str, Mapping[str, Any]]],
          dicts: list[Mapping[str, Any]]) -> None:
    if depth > 5:
        return
    if isinstance(node, Mapping):
        dicts.append(node)
        for key, value in node.items():
            name = str(key)
            if name in _SPECIAL_TOP_KEYS and depth == 0:
                _walk(value, name, depth + 1, [], dicts)
            elif name == "fields" and isinstance(value, Mapping):
                for field_name, record in value.items():
                    if isinstance(record, Mapping):
                        items.append((f"fields.{field_name}", record))
                        _walk(record, "fields", depth + 1, items, dicts)
            elif isinstance(value, (list, tuple)):
                for entry in value:
                    if isinstance(entry, Mapping):
                        items.append((name, entry))
                    _walk(entry, name, depth + 1, items, dicts)
            elif isinstance(value, Mapping):
                _walk(value, name, depth + 1, items, dicts)
    elif isinstance(node, (list, tuple)):
        for entry in node:
            if isinstance(entry, Mapping):
                items.append((ctx, entry))
            _walk(entry, ctx, depth + 1, items, dicts)


def _bucket(ctx: str, item: Mapping[str, Any]) -> str | None:
    classification = str(item.get("classification") or "")
    if ctx == "needles":
        return None
    if classification == "UNCERTIFIED_HOLE" or ctx in {"holes", "unverified_holes"}:
        return "red"
    if ctx in {"witnesses", "exclusion_witnesses"} or classification == "RULED_OUT_WITNESS":
        return "amber"
    if ctx == "operative_units":
        return "green"
    if ctx == "repair_trace":
        return "amber"
    if classification == "RESIDUAL_BOUNDARY":
        return "red"
    if ctx in {"sampled_units", "planned_units", "residual_queue"}:
        return "red"
    if ctx in {"invariant_violations", "external_gaps", "leakage"}:
        return "red"
    if "rule" in item and "message" in item:
        return "red"
    if "threat_class" in item:
        return "red" if str(item.get("status") or "") == "FAIL" else "green"
    if ctx in {"chain", "superseded", "override_edges"}:
        return "amber"
    if item.get("conflict"):
        return "red"
    decision = str(item.get("decision") or item.get("verdict") or "")
    if decision:
        if decision in _GREEN_DECISIONS or decision.startswith("VERIFIED"):
            return "green"
        if decision == "NEEDS_REVIEW" or decision.startswith("REJECTED"):
            return "red"
    if classification == "OPERATIVE_POSITIVE":
        return "green"
    if ctx.startswith("fields."):
        if item.get("grounded") is False:
            return "red"
        if item.get("grounded"):
            return "green"
    if item.get("crop_sha256") or item.get("derivation") or item.get("derived"):
        return "green"
    if item.get("blind_spot_warning") is True:
        return "red"
    return None


def _proof_label(reason: str) -> str:
    upper = reason.upper()
    if "SUPERSED" in upper or "OVERRIDE" in upper:
        return "supersession proof"
    if "STRUCK" in upper:
        return "strikethrough proof"
    if "THRESHOLD" in upper:
        return "threshold proof"
    if "WAIVER" in upper:
        return "waiver proof"
    return "exclusion proof"


_RASTER_DATA_URI_PREFIXES = (
    "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")
_RASTER_BODY_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


def _is_raster_data_uri(candidate: Any) -> bool:
    """True only for raster base64 data URIs (SVG/HTML data URIs rejected)."""
    if not isinstance(candidate, str):
        return False
    for prefix in _RASTER_DATA_URI_PREFIXES:
        if candidate.startswith(prefix):
            body = re.sub(r"\s+", "", candidate[len(prefix):])
            return bool(body) and bool(_RASTER_BODY_RE.match(body))
    return False


def _crop_html(item: Mapping[str, Any]) -> str:
    sha = str(item.get("crop_sha256") or "")
    data_uri = ""
    for key in ("crop_data_uri", "thumbnail_data_uri", "image_data_uri", "data_uri"):
        candidate = item.get(key)
        if _is_raster_data_uri(candidate):
            data_uri = candidate
            break
    if data_uri:
        visual = (
            f'<img alt="crop crop_sha256 {_esc(sha, 80)}" src="{_esc(data_uri, 2_000_000)}">')
    else:
        bbox = item.get("crop_bbox") or item.get("bbox") or []
        label = f"crop_sha256 {sha[:16]}" if sha else "crop"
        detail = ""
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            detail = f" bbox {_esc(list(bbox))}"
        visual = (
            '<svg width="180" height="100" role="img" aria-label="crop thumbnail">'
            '<rect x="2" y="2" width="176" height="96" fill="#e6f4ea" stroke="#137333"/>'
            f'<text x="10" y="52" font-size="12">{_esc(label + detail, 200)}</text></svg>')
    return f"<figure>{visual}<figcaption>crop_sha256: {_esc(sha)}</figcaption></figure>"


def _derivation_html(deriv: Mapping[str, Any]) -> str:
    parts = ['<div class="derivation"><h4>algebra derivation AST</h4>']
    pairs = [(k, deriv.get(k)) for k in ("op", "value", "unit", "currency", "kind")
             if deriv.get(k) not in (None, "")]
    if pairs:
        parts.append(_kv_html(pairs))
    steps = deriv.get("steps")
    if isinstance(steps, (list, tuple)) and steps:
        shown = [s for s in steps[:8] if isinstance(s, Mapping)]
        boxes = []
        for i, step in enumerate(shown):
            label = f"{step.get('op') or ''}={_fmt(step.get('output') or step.get('value') or '')}"
            x = 6 + i * 110
            boxes.append(
                f'<rect x="{x}" y="14" width="100" height="44" fill="#e6f4ea" stroke="#137333"/>'
                f'<text x="{x + 6}" y="40" font-size="11">{_esc(label, 60)}</text>')
            if i:
                boxes.append(
                    f'<text x="{x - 12}" y="40" font-size="12">-&gt;</text>')
        width = 6 + max(1, len(shown)) * 110
        parts.append(
            f'<svg width="{width}" height="72" role="img" aria-label="derivation steps">'
            + "".join(boxes) + "</svg>")
    parts.append(f"<pre>{_esc(deriv, 4000)}</pre></div>")
    return "".join(parts)


def _kv_html(pairs: list[tuple[str, Any]]) -> str:
    rows = "".join(
        f"<dt>{_esc(key)}</dt><dd>{_esc(value, 600)}</dd>" for key, value in pairs)
    return f"<dl>{rows}</dl>"


def _item_heading(bucket: str, ctx: str, item: Mapping[str, Any]) -> str:
    if ctx.startswith("fields."):
        return ctx[len("fields."):]
    if "threat_class" in item:
        return f"mutation class {item.get('threat_class')}"
    if bucket == "amber":
        if ctx == "repair_trace":
            return f"heal repair diff - {item.get('field_or_cell') or ''}".strip(" -")
        return f"RULED_OUT_WITNESS - {_proof_label(str(item.get('reason') or ''))}"
    if bucket == "red":
        if "rule" in item and "message" in item:
            return "invariant conflict"
        classification = str(item.get("classification") or "")
        if classification == "UNCERTIFIED_HOLE" or ctx in {"holes", "unverified_holes"}:
            return f"UNCERTIFIED_HOLE - {item.get('reason') or 'missing/unreadable page'}"
        if classification == "RESIDUAL_BOUNDARY" or ctx in {
                "sampled_units", "planned_units", "residual_queue"}:
            return "residual audit item"
        return "conflict"
    decision = item.get("decision") or item.get("verdict") or item.get("classification")
    return str(decision or "VERIFIED")


def _item_html(bucket: str, ctx: str, item: Mapping[str, Any]) -> str:
    parts = [f'<article class="card {bucket}"><h3>{_esc(_item_heading(bucket, ctx, item))}</h3>']
    pairs = [(k, item[k]) for k in _KV_KEYS if item.get(k) not in (None, "")]
    if pairs:
        parts.append(_kv_html(pairs))
    for key in ("verbatim", "verbatim_caption", "span", "quote", "text"):
        if item.get(key):
            parts.append(f"<blockquote>{_esc(item[key])}</blockquote>")
            break
    if item.get("crop_sha256"):
        parts.append(_crop_html(item))
    deriv = item.get("derivation") or item.get("derived")
    if isinstance(deriv, Mapping) and deriv:
        parts.append(_derivation_html(deriv))
    if "before_value" in item or "after_value" in item or ctx == "repair_trace":
        sha = str(item.get("crop_sha256") or "")[:12]
        mid = f" -> crop {sha} -> " if sha else " -> "
        parts.append(
            f'<p class="diff">{_esc(item.get("before_value"))}{mid}'
            f'{_esc(item.get("after_value"))}</p>')
    for key in ("chain", "superseded", "override_edges"):
        if item.get(key):
            parts.append(f"<h4>{_esc(key)}</h4><pre>{_esc(item[key], 1200)}</pre>")
    evidence = item.get("evidence")
    if isinstance(evidence, Mapping) and evidence:
        parts.append(
            f"<details><summary>evidence</summary><pre>{_esc(evidence, 2000)}</pre></details>")
    if len(parts) == 1:
        parts.append(f"<pre>{_esc(item, 1200)}</pre>")
    parts.append("</article>")
    return "".join(parts)


def _first_value(dicts: list[Mapping[str, Any]], keys: tuple[str, ...]) -> Any:
    for key in keys:
        for d in dicts:
            if d.get(key) not in (None, "", [], {}):
                return d.get(key)
    return None


def _find_dict(dicts: list[Mapping[str, Any]], keys: tuple[str, ...]) -> Mapping[str, Any] | None:
    for d in dicts:
        if any(k in d for k in keys):
            return d
    return None


def _blind_warning(dicts: list[Mapping[str, Any]]) -> bool:
    for d in dicts:
        if d.get("blind_spot_warning") is True:
            return True
        gap = d.get("blind_spot_gap")
        if isinstance(gap, Mapping) and gap:
            try:
                if max(float(v) for v in gap.values()) > 0.20:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _summary_html(data: Mapping[str, Any], dicts: list[Mapping[str, Any]],
                  counts: dict[str, int]) -> str:
    parts = ["<header><h1>qleric-proof/v1 audit</h1>"]
    decision = _first_value(dicts, ("decision", "verdict", "status"))
    if decision:
        text = str(decision)
        bucket = "green" if text in _GREEN_DECISIONS or text.startswith("VERIFIED") else "red"
        parts.append(f'<span class="badge {bucket}">{_esc(text)}</span>')
    version = _first_value(dicts, ("proof_version", "version"))
    if version:
        parts.append(f' <span class="muted">proof_version: {_esc(version)}</span>')
    parts.append(
        f"<p>green: {counts['green']} &middot; amber: {counts['amber']} "
        f"&middot; red: {counts['red']}</p>")
    digests = []
    for key in _DIGEST_KEYS:
        value = _first_value(dicts, (key,))
        if value:
            digests.append((key, value))
    seen_digests: set[str] = set()
    rows = []
    for key, value in digests:
        marker = f"{key}={value}"
        if marker not in seen_digests:
            seen_digests.add(marker)
            rows.append((key, value))
    if rows:
        parts.append(_kv_html(rows))
    statement = _first_value(dicts, ("statement",))
    if statement:
        parts.append("<h2>predicate</h2>")
        parts.append(f"<blockquote>{_esc(statement)}</blockquote>")
    reliability = _find_dict(dicts, ("violation_rate", "expected_violation_rate"))
    if reliability is not None and "violation_rate" in reliability:
        parts.append(_kv_html([
            ("F1 violation_rate", reliability.get("violation_rate")),
            ("F1 expected_violation_rate", reliability.get("expected_violation_rate")),
            ("F1 reliable", reliability.get("reliable")),
            ("F1 n", reliability.get("n")),
        ]))
    residual = _find_dict(dicts, ("upper_bound_95", "unseen_miss_upper_count"))
    if residual is not None:
        parts.append("<h2>residual audit bound</h2>")
        parts.append(_kv_html([(k, residual.get(k)) for k in (
            "residual_total", "audited_total", "hits_total", "upper_bound_95",
            "upper_bound_95_raw", "unseen_miss_upper_count",
            "unseen_miss_upper_count_raw", "epsilon_human", "confidence")
            if residual.get(k) not in (None, "")]))
        strata = residual.get("strata")
        if isinstance(strata, (list, tuple)) and strata:
            rows_html = "".join(
                "<tr>" + "".join(
                    f"<td>{_esc(s.get(k))}</td>"
                    for k in ("stratum", "population", "sampled", "hits", "cp_upper_95", "census"))
                + "</tr>"
                for s in strata if isinstance(s, Mapping))
            parts.append(
                "<table><tr><th>stratum</th><th>population</th><th>sampled</th>"
                f"<th>hits</th><th>cp_upper_95</th><th>census</th></tr>{rows_html}</table>")
    parts.append("</header>")
    return "".join(parts)


def _find_special(data: Mapping[str, Any], dicts: list[Mapping[str, Any]],
                  top_key: str, sha_key: str) -> Mapping[str, Any] | None:
    value = data.get(top_key)
    if isinstance(value, Mapping):
        return value
    if isinstance(data.get(sha_key), str):
        return data
    return _find_dict(dicts, (sha_key,))


def _fmt_amount(value: Any, unit_kind: str = "") -> str:
    """Signed plain amount text (never magnitude-only, never $M-scaled)."""
    if value is None or isinstance(value, bool):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)[:40]
    if num != num or num in (float("inf"), float("-inf")):
        return str(num)
    sign = "-" if num < 0 else ""
    mag = abs(num)
    body = f"{mag:,.0f}" if mag == int(mag) else f"{mag:,.2f}".rstrip("0").rstrip(".")
    suffix = "/share" if unit_kind == "per_share" else (
        "%" if unit_kind in ("percent", "pct") else "")
    return f"{sign}{body}{suffix}"


def _ast_html(node: Any, depth: int = 0) -> str:
    """Collapsible formula-AST rendering (native <details>, no scripts)."""
    if depth > 6:
        return '<span class="muted">…</span>'
    if isinstance(node, Mapping):
        if "op" in node:
            args = list(node.get("args") or [])
            parts = [f"<details><summary>{_esc(node.get('op'), 120)}</summary>"]
            for arg in args[:12]:
                parts.append(_ast_html(arg, depth + 1)
                             if isinstance(arg, (Mapping, list, tuple))
                             else f"<span>{_esc(arg, 200)}</span>")
            if len(args) > 12:
                parts.append(f'<span class="muted">+{len(args) - 12} more args</span>')
            parts.append("</details>")
            return "".join(parts)
        if set(node) == {"field"}:
            return f"<span>field:{_esc(node.get('field'), 200)}</span>"
        if set(node) == {"const"}:
            return f"<span>const:{_esc(node.get('const'), 200)}</span>"
        parts = ["<dl>"]
        for key, val in list(node.items())[:12]:
            if isinstance(val, Mapping) and "op" in val:
                cell = _ast_html(val, depth + 1)
            else:
                cell = _esc(val, 400)
            parts.append(f"<dt>{_esc(key)}</dt><dd>{cell}</dd>")
        parts.append("</dl>")
        return "".join(parts)
    if isinstance(node, (list, tuple)):
        return "".join(
            _ast_html(item, depth + 1) if isinstance(item, (Mapping, list, tuple))
            else f"<span>{_esc(item, 200)}</span>"
            for item in list(node)[:12])
    return f"<span>{_esc(node, 200)}</span>"


def _program_trace_html(trace: Mapping[str, Any]) -> str:
    verdict = str(trace.get("verdict") or "")
    bucket = "green" if verdict == "COMPLIANT_CERTIFIED" else (
        "red" if verdict == "BREACHED" else "amber")
    parts = [
        '<section><h2>RuleProgram trace (collapsible formula AST)</h2>',
        f'<p><span class="badge {bucket}">{_esc(verdict or "—")}</span> '
        f'outcome: {_esc(trace.get("outcome"))} &middot; '
        f'program: {_esc(trace.get("program_id"))} &middot; '
        f'trace_sha256: {_esc(str(trace.get("trace_sha256") or "")[:16])}…</p>',
    ]
    conditions = [c for c in (trace.get("conditions") or []) if isinstance(c, Mapping)]
    for cond in conditions[:_MAX_ITEMS]:
        label = (f"condition {cond.get('condition_id') or ''} "
                 f"status={cond.get('status') or ''} value={cond.get('value')}")
        inner = ""
        expr = cond.get("expr")
        if expr is not None:
            inner += _ast_html(expr) if isinstance(expr, (Mapping, list, tuple)) \
                else f"<span>{_esc(expr, 300)}</span>"
        temporal = cond.get("temporal")
        if isinstance(temporal, Mapping) and temporal:
            inner += _kv_html([(k, temporal.get(k)) for k in
                               ("window_id", "valid_from", "valid_to", "reason")
                               if temporal.get(k) not in (None, "")])
        parts.append(f"<details><summary>{_esc(label, 300)}</summary>{inner}</details>")
    if len(conditions) > _MAX_ITEMS:
        parts.append(f'<p class="muted">+{len(conditions) - _MAX_ITEMS} more conditions.</p>')
    branches = [b for b in (trace.get("branches") or []) if isinstance(b, Mapping)]
    branch_ids = {str(b.get("node_id")) for b in branches if b.get("node_id")}
    children: dict[str, list[Mapping[str, Any]]] = {}
    roots: list[Mapping[str, Any]] = []
    for branch in branches:
        pid = branch.get("parent_id")
        if pid and str(pid) in branch_ids:
            children.setdefault(str(pid), []).append(branch)
        else:
            roots.append(branch)
    counter = [0]

    def _branch_html(branch: Mapping[str, Any]) -> str:
        counter[0] += 1
        if counter[0] > _MAX_ITEMS:
            return ""
        label = (f"{branch.get('node_id') or ''} {branch.get('kind') or ''} "
                 f"{branch.get('status') or ''} effect={branch.get('effect') or ''}")
        body = _kv_html([(k, branch.get(k)) for k in
                         ("reason", "basket_id", "outcome_effect", "outcome_basket_id")
                         if branch.get(k) not in (None, "")])
        if branch.get("conditions"):
            body += f"<p>conditions: {_esc(branch.get('conditions'), 300)}</p>"
        body += "".join(_branch_html(child)
                        for child in children.get(str(branch.get("node_id")), []))
        return f"<details><summary>{_esc(label, 300)}</summary>{body}</details>"

    parts.append("".join(_branch_html(root) for root in roots))
    baskets = [b for b in (trace.get("baskets") or []) if isinstance(b, Mapping)]
    for basket in baskets[:_MAX_ITEMS]:
        label = (f"basket {basket.get('basket_id') or ''} "
                 f"status={basket.get('status') or ''} breached={basket.get('breached')}")
        inner = _kv_html([(k, basket.get(k)) for k in ("cycle_mode", "breached")
                          if basket.get(k) not in (None, "")])
        agg = basket.get("aggregate")
        if isinstance(agg, Mapping):
            inner += "<h4>aggregate</h4>"
            inner += _kv_html([(k, agg.get(k)) for k in ("total", "breached")
                               if agg.get(k) not in (None, "")])
            cap = agg.get("cap")
            if isinstance(cap, Mapping) and isinstance(cap.get("expr"), (Mapping, list)):
                inner += "<h4>cap expr</h4>" + _ast_html(cap["expr"])
        if basket.get("per_item") is not None:
            inner += f"<pre>{_esc(basket.get('per_item'), 1200)}</pre>"
        parts.append(f"<details><summary>{_esc(label, 300)}</summary>{inner}</details>")
    leaves = [leaf for leaf in (trace.get("leaves") or []) if isinstance(leaf, Mapping)]
    if leaves:
        rows = "".join(
            "<tr>" + "".join(f"<td>{_esc(leaf.get(k), 200)}</td>" for k in
                             ("ref", "kind", "raw_value", "parsed", "unit",
                              "doc_id", "page_number"))
            + f"<td>{_esc(leaf.get('verbatim'), 160)}</td></tr>"
            for leaf in leaves[:_MAX_ITEMS])
        parts.append(
            "<h3>leaves</h3><table><tr><th>ref</th><th>kind</th><th>raw</th>"
            f"<th>parsed</th><th>unit</th><th>doc</th><th>page</th><th>verbatim</th></tr>{rows}</table>")
        if len(leaves) > _MAX_ITEMS:
            parts.append(f'<p class="muted">+{len(leaves) - _MAX_ITEMS} more leaves.</p>')
    if trace.get("errors"):
        parts.append(
            '<article class="card red"><h3>program errors</h3>'
            f"<pre>{_esc(trace.get('errors'), 2000)}</pre></article>")
    parts.append("</section>")
    return "".join(parts)


def _table_reconciliation_html(block: Mapping[str, Any]) -> str:
    decision = str(block.get("decision") or "")
    bucket = "green" if decision == "VERIFIED" else "red"
    parts = [
        '<section><h2>Table reconciliation — restated vs original</h2>',
        f'<p><span class="badge {bucket}">{_esc(decision or "—")}</span> '
        f'restated: {_esc(block.get("restated_count"))} &middot; '
        f'unchanged: {_esc(block.get("unchanged_count"))} &middot; '
        f'drift: {_esc(block.get("drift_count"))} &middot; '
        f'baseline mismatch: {_esc(block.get("baseline_mismatch_count"))} &middot; '
        f'aligned: {_esc(block.get("aligned_count"))} &middot; '
        f'reconciliation_sha256: {_esc(str(block.get("reconciliation_sha256") or "")[:16])}…</p>',
        '<p class="muted">Amounts are signed scaled filing units (never $M-abbreviated). '
        'Earliest chain claim → latest claim provenance per row; conflicts show both '
        'alternatives without picking a winner.</p>',
    ]
    items = [it for it in (block.get("items") or []) if isinstance(it, Mapping)]
    rows: list[str] = []
    for item in items[:_MAX_ITEMS]:
        status = str(item.get("status") or "")
        conflict = status in ("UNMOTIVATED_DRIFT", "PRIOR_BASELINE_MISMATCH")
        chain = [c for c in (item.get("chain") or []) if isinstance(c, Mapping)]
        first = chain[0] if chain else {}
        basis = item.get("basis") or first.get("basis") or "—"
        unit_kind = str(item.get("unit_kind") or first.get("unit_kind") or "")
        if basis == "unknown":
            basis = "—"
        if unit_kind == "unknown":
            unit_kind = ""
        if conflict:
            alts = [a for a in (item.get("alternatives") or []) if isinstance(a, Mapping)]
            orig_cell = " ‖ ".join(
                f"{_fmt_amount(a.get('scaled_value'), unit_kind)} "
                f"({a.get('doc_id') or '—'} · {a.get('role') or '—'})" for a in alts) or "—"
            rest_cell = "CONFLICT — no winner"
            delta_cell = "—"
        else:
            superseded = item.get("superseded") or []
            orig_val = first.get("scaled_value") if first else (
                superseded[0] if superseded else None)
            orig_cell = _fmt_amount(orig_val, unit_kind)
            rest_cell = _fmt_amount(item.get("value"), unit_kind)
            delta_cell = _fmt_amount(item.get("delta"), unit_kind)
        prov = (f"{first.get('doc_id') or '—'} ({first.get('role') or '—'}) → "
                f"{item.get('doc_id') or '—'} ({item.get('role') or '—'})")
        alias_keys = item.get("alias_row_keys") or []
        if alias_keys:
            prov += f" · aliased: {', '.join(str(k) for k in alias_keys)}"
        row_class = ' class="red"' if conflict else ""
        status_bucket = "red" if conflict else "green"
        cells = [
            _esc(item.get("row_key"), 200), _esc(item.get("period_key"), 120),
            _esc(basis, 80), _esc(unit_kind or "amount", 80),
            _esc(orig_cell, 300), _esc(rest_cell, 300), _esc(delta_cell, 200),
            f'<span class="badge {status_bucket}">{_esc(status or "—")}</span>',
            _esc(prov, 300),
        ]
        rows.append(f"<tr{row_class}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    parts.append(
        "<table><tr><th>row_key</th><th>period</th><th>basis</th><th>unit</th>"
        "<th>original (earliest chain)</th><th>restated (latest)</th><th>delta</th>"
        f"<th>status</th><th>provenance</th></tr>{''.join(rows)}</table>")
    if len(items) > _MAX_ITEMS:
        parts.append(f'<p class="muted">+{len(items) - _MAX_ITEMS} more items.</p>')
    if not items:
        parts.append('<p class="muted">No reconciliation items.</p>')
    parts.append("</section>")
    return "".join(parts)


def _firewall_verdicts_html(block: Mapping[str, Any]) -> str:
    code = str(block.get("code") or "")
    bucket = "green" if block.get("ok") else "red"
    parts = [
        '<section><h2>External-claim firewall audit</h2>',
        f'<p><span class="badge {bucket}">{_esc(code or "—")}</span> '
        f'firewall_sha256: {_esc(str(block.get("firewall_sha256") or "")[:16])}…</p>',
    ]
    summary = block.get("summary")
    if isinstance(summary, Mapping) and summary:
        parts.append(_kv_html([(k, summary.get(k)) for k in
                               ("total", "verified", "repaired", "absent_certified",
                                "rejected", "uncertified", "needs_review")
                               if summary.get(k) is not None]))
    results = [r for r in (block.get("results") or []) if isinstance(r, Mapping)]
    green_verdicts = {"VERIFIED", "CERTIFIED_WITH_REPAIR", "ABSENT_CERTIFIED"}

    def _pick(row: Mapping[str, Any], key: str) -> Any:
        if row.get(key) not in (None, ""):
            return row.get(key)
        ev = row.get("evidence")
        return ev.get(key) if isinstance(ev, Mapping) else None

    rows: list[str] = []
    for row in results[:_MAX_ITEMS]:
        verdict = str(row.get("verdict") or "")
        row_bucket = "green" if verdict in green_verdicts else "red"
        ulp = _pick(row, "ulp_tol")
        if ulp in (None, ""):
            ulp = _pick(row, "ulp_tolerance")
        explicit_match = _pick(row, "match_kind")
        if explicit_match:
            match_cell = str(explicit_match)
        elif ulp not in (None, ""):
            match_cell = "rounding ≤½ULP"
        elif verdict == "CERTIFIED_WITH_REPAIR" or _pick(row, "repair"):
            match_cell = "repaired"
        elif verdict in green_verdicts:
            match_cell = "exact"
        else:
            match_cell = "—"
        ev_text = _canon(row.get("evidence") or {})
        if "magnitude" in ev_text or "signed" in ev_text:
            if match_cell != "—":
                match_cell += " · signed-match"
        cells = [
            _esc(row.get("claim_id"), 120), _esc(row.get("field"), 160),
            f'<span class="badge {row_bucket}">{_esc(verdict or "—")}</span>',
            _esc(row.get("code"), 200), _esc(row.get("layer"), 40),
            _esc(match_cell, 120),
            _esc(_fmt_amount(_pick(row, "claimed_precision")) if isinstance(
                _pick(row, "claimed_precision"), (int, float)) else
                _pick(row, "claimed_precision"), 120),
            _esc(_fmt_amount(ulp) if isinstance(ulp, (int, float)) else ulp, 120),
            _esc(_fmt_amount(_pick(row, "latest_value"),
                             str(_pick(row, "unit_kind") or ""))
                 if isinstance(_pick(row, "latest_value"), (int, float)) else
                 _pick(row, "latest_value"), 200),
            _esc(_pick(row, "basis") or "—", 80),
            _esc(_pick(row, "unit_kind") or "—", 80),
            _esc(row.get("reason"), 300),
        ]
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    parts.append(
        "<table><tr><th>claim</th><th>field</th><th>verdict</th><th>code</th>"
        "<th>layer</th><th>match</th><th>claimed_precision</th><th>ulp_tolerance</th>"
        "<th>latest_value</th><th>basis</th><th>unit_kind</th><th>reason</th></tr>"
        f"{''.join(rows)}</table>")
    if len(results) > _MAX_ITEMS:
        parts.append(f'<p class="muted">+{len(results) - _MAX_ITEMS} more claims.</p>')
    if not results:
        parts.append('<p class="muted">No firewall claims.</p>')
    parts.append("</section>")
    return "".join(parts)

def export_audit_html(bundle: Any, out_path: Any = None, *, title: Any = None) -> str:
    """Render ``bundle`` as one standalone offline ``.html`` audit artifact.

    ``bundle`` may be a proof/certificate mapping, a partition result, or a
    report object exposing ``to_dict()``. The returned HTML has zero external
    references and no scripts; every dynamic value is escaped. When
    ``out_path`` is given the artifact is also written there (UTF-8).
    """
    data = _as_data(bundle)
    items: list[tuple[str, Mapping[str, Any]]] = []
    dicts: list[Mapping[str, Any]] = []
    _walk(data, "", 0, items, dicts)
    buckets: dict[str, list[tuple[str, Mapping[str, Any]]]] = {
        "green": [], "amber": [], "red": []}
    seen: set[Any] = set()
    for ctx, item in items:
        if ctx == "strata":
            continue
        unit_key = None
        if item.get("unit_id"):
            unit_key = ("unit", str(item.get("doc_id") or ""), str(item.get("kind") or ""),
                        str(item.get("unit_id")), item.get("page_number"))
        dedupe_key = unit_key if unit_key is not None else _canon(item)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        bucket = _bucket(ctx, item)
        if bucket is not None:
            buckets[bucket].append((ctx, item))
    blind = _blind_warning(dicts)
    extra_red = 0
    if blind and not any("blind_spot" in _canon(it) for _c, it in buckets["red"]):
        extra_red = 1
    counts = {name: len(rows) for name, rows in buckets.items()}
    counts["red"] += extra_red
    parts = [
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(title or 'qleric-proof/v1 audit', 200)}</title>"
        f"<style>{_CSS}</style></head><body>",
        _summary_html(data, dicts, counts),
    ]
    _trace = _find_special(data, dicts, "program_trace", "trace_sha256")
    if _trace is not None:
        parts.append(_program_trace_html(_trace))
    _trec = _find_special(data, dicts, "table_reconciliation", "reconciliation_sha256")
    if _trec is not None:
        parts.append(_table_reconciliation_html(_trec))
    _fw = _find_special(data, dicts, "firewall_verdicts", "firewall_sha256")
    if _fw is not None:
        parts.append(_firewall_verdicts_html(_fw))
    headings = {
        "green": "Green - VERIFIED claims, crops, derivations",
        "amber": "Amber - RULED_OUT_WITNESS near-misses and heal repair diffs",
        "red": "Red - UNCERTIFIED_HOLE, mutation failures, residual items, invariant conflicts",
    }
    for bucket in ("green", "amber", "red"):
        rows = buckets[bucket]
        parts.append(f'<section class="{bucket}"><h2>{_esc(headings[bucket])} ({len(rows) + (extra_red if bucket == "red" else 0)})</h2>')
        if bucket == "red" and blind and extra_red:
            parts.append(
                '<article class="card red"><h3>blind_spot_warning</h3>'
                "<p>F2: max blind_spot_gap exceeds 0.20.</p></article>")
        shown = rows[:_MAX_ITEMS]
        for ctx, item in shown:
            parts.append(_item_html(bucket, ctx, item))
        if not rows and not (bucket == "red" and extra_red):
            parts.append('<p class="muted">No items.</p>')
        elif len(rows) > len(shown):
            parts.append(f'<p class="muted">+{len(rows) - len(shown)} more items.</p>')
        parts.append("</section>")
    parts.append("</body></html>")
    rendered = "".join(parts)
    if out_path is not None:
        Path(out_path).write_text(rendered, encoding="utf-8")
    return rendered


def write_audit_html(bundle: Any, out_path: Any, *, title: Any = None) -> Path:
    """Render ``bundle`` and write the standalone artifact to ``out_path``."""
    path = Path(out_path)
    path.write_text(export_audit_html(bundle, title=title), encoding="utf-8")
    return path
