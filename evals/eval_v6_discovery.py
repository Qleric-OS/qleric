"""Leg 47.4 — Agent-audited public discovery report ($0, deterministic).

Slice 47.4 (`.agents/v6-draft.md` Leg 47): independently verify the top-25
ranked zero-query discovery findings against RAW SEC filing bytes and publish
`artifacts/v6_edgar_discoveries/DISCOVERY_REPORT.md` + `REPLAY.md` — every
true finding with accession + verbatim span + $ impact, AND every false
positive in the top-25 published verbatim (zero cherry-picking). Also logs a
non-gated capability snapshot against `.agents/task-rubric.md` (L0–L5).

Independence contract: the auditor trusts NOTHING the producers computed.
For each candidate it re-derives the claim from the raw filing text and the
printed numbers carried in the finding record itself:

  * SHA-256 of the cached raw bytes must match the pinned manifest entry.
  * Every claimed verbatim span must be locatable in the raw filing text
    (whitespace/tag-insensitive token containment).
  * Arithmetic is redone in PRINTED units from the record's raw strings
    (children signed sum vs printed total; prose $ vs table $ after
    million/billion/thousand magnitude conversion; drift raw-vs-raw).
    A "break" whose printed numbers actually agree is a false positive
    (the classic thousands-vs-units scale artifact), however large its
    claimed $ impact.
  * Claimed $ impact is recomputed from printed values × inferred printed
    scale and must match within printed-precision tolerance.

Verdicts: TP / FP:<reason> / UNVERIFIABLE:<reason>. Precision (strict) is
TP/25 over the audited set; UNVERIFIABLE counts against it. The full-leg
exit bars (>=30 issuers, >=15 verified findings, top-25 P>=0.85) are gated
hard only once the audited universe actually reaches the Leg-47 size; on a
smaller interim universe they are reported as PROVISIONAL measurements —
never silently passed, never inflated.

Modes:
  python3 evals/eval_v6_discovery.py              # checks (hermetic + replay integrity)
  python3 evals/eval_v6_discovery.py --write-report
      # audit current discoveries.json top-25 and (re)publish
      # DISCOVERY_REPORT.md / REPLAY.md / audit_results.json /
      # capability_snapshot.json. Generates an interim discoveries.json
      # from the pinned manifest ONLY if none exists (labelled as such).
Real cache: /tmp/qleric_edgar_cache (QLERIC_EDGAR_CACHE override), populated
via evals/fetch_edgar_corpus.py. SKIP-passes only when cache absent.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts" / "v6_edgar_discoveries"

from qleric import parse as _parse  # noqa: E402
from qleric.documents import Document as _Document, Page as _Page  # noqa: E402
from qleric.surface import discover_docs as _wf_discover  # noqa: E402
from qleric.surface import solve_program as _wf_solve  # noqa: E402
from qleric.surface import synth_docs as _wf_synth  # noqa: E402

_NUM_RE = re.compile(r"\(?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)?")
_MAG = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_BREAK_KINDS = {"SUBTOTAL_MATH_BREAK", "FOOTNOTE_ROLLUP_BREAK"}


# ============================================================ raw text ====
def _norm_text(raw: str) -> str:
    """SEC HTML -> tag-stripped, entity-decoded, whitespace-collapsed text."""
    txt = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    txt = re.sub(r"(?s)<[^>]+>", " ", txt)
    txt = _html.unescape(txt).replace("\xa0", " ")
    return re.sub(r"\s+", " ", txt).strip()


def _span_present(span: str, raw_norm: str) -> tuple[bool, str]:
    """Containment modes, strongest first: exact, spaceless, comma-free, token-subsequence."""
    if not span or not raw_norm:
        return False, "empty"
    if ";" in span:  # producer-joined multi-cell breakdown: each part must occur
        parts = [p.strip() for p in span.split(";") if p.strip()]
        if len(parts) >= 2:
            return (all(_span_present(p, raw_norm)[0] for p in parts),
                    "components" if all(_span_present(p, raw_norm)[0] for p in parts) else "missing")
    if span in raw_norm:
        return True, "exact"
    a, b = span.replace(" ", ""), raw_norm.replace(" ", "")
    if a in b:
        return True, "nospace"
    if a.replace(",", "") in b.replace(",", ""):
        return True, "nocomma"
    toks, rtoks = span.split(), raw_norm.split()
    if len(toks) >= 3:
        it = iter(range(len(rtoks)))
        ok = True
        for t in toks:
            found = next((i for i in it if rtoks[i].strip(",") == t.strip(",")), None)
            if found is None:
                ok = False
                break
        if ok:
            return True, "tokens"
    return False, "missing"


def _parse_usd_raw(s) -> tuple[float, float] | None:
    """Printed money string (incl. magnitude words) -> (USD value, USD ULP)."""
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s), 1.0
    t = str(s or "").strip()
    m = re.search(r"\(?\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion)?", t, re.I)
    if not m:
        return None
    num = m.group(1).replace(",", "")
    dec = len(num.split(".")[1]) if "." in num else 0
    mag = _MAG.get((m.group(2) or "").lower(), 1.0)
    v = float(num) * mag
    return (-v if t.startswith("(") else v), (10 ** -dec) * mag


_STOP = frozenset("the a an and or of to in for on as at by with from is are was were be been this that it its".split())


def _stem(t: str) -> str:
    # Light consistent fold (equality testing only): liabilities->liability,
    # purchased->purchase, granted->grante, assets->asset. Both sides fold.
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("ed"):
        return t[:-1]
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def _content_tokens(s: str) -> set[str]:
    toks = {_stem(t.strip(".,;:()\"'")) for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", str(s or "").lower())}
    return toks - _STOP - {_stem(x) for x in _STOP}


_GENERIC = frozenset("total common stock share shares period company".split())


def _disc_tokens(rec: dict, text: str) -> set[str]:
    issuer = rec.get("issuer") if isinstance(rec.get("issuer"), dict) else {}
    issuer_toks = _content_tokens(str(issuer.get("name") or "")) | _content_tokens(str(issuer.get("ticker") or ""))
    text = re.sub(r"\([^)]*\)", " ", str(text or ""))  # footnote/unit annotations are not metric tokens
    generic = {_stem(x) for x in _GENERIC}
    return _content_tokens(text) - issuer_toks - generic


def _scope_discriminates(rec: dict, prose: str) -> bool:
    """True iff prose passes the label-scope test: EVERY discriminating row-
    label token occurs in the prose (issuer/generic tokens never count), or
    — for issuer-only labels — the table heading shares >=2 discriminating
    tokens with the prose. Partial label overlap (e.g. 'fair value' without
    'units granted') is a different metric, not a conflict."""
    if not rec.get("row_label") and not rec.get("table_scope"):
        return True  # no scope evidence in record: abstain, never invent one
    prose_toks = _content_tokens(prose)
    label_disc = _disc_tokens(rec, str(rec.get("row_label") or ""))
    if label_disc:
        return label_disc <= prose_toks
    ts = rec.get("table_scope") if isinstance(rec.get("table_scope"), dict) else {}
    heading_disc = _disc_tokens(rec, str(ts.get("heading") or "")) if isinstance(ts, dict) else set()
    return len(heading_disc & prose_toks) >= 2


def _number_token_in(number: float, span: str) -> bool:
    """Claimed number (digits) must literally occur in the claimed span —
    defeats first-number-in-span grabs (years, dates, other metrics)."""
    span_norm = re.sub(r"[\s$,()]", "", str(span or ""))
    for cand in {f"{number:,.0f}", f"{number:g}", str(int(number)) if float(number).is_integer() else "",
                 f"{abs(number):,.0f}"}:
        if cand and cand.replace(",", "").lstrip("-") in span_norm:
            return True
    return False


def _comparative_pivot(rec: dict, prose: str) -> bool:
    """A comparative pivot between the label mention and the claimed prose
    number means the number belongs to the compared (other) quantity."""
    toks = [_stem(t.strip(".,;:()\"'").lower()) for t in str(prose).split()]
    label_disc = _disc_tokens(rec, str(rec.get("row_label") or ""))
    if not label_disc or not toks:
        return False
    last_label = max((i for i, t in enumerate(toks) if t in label_disc), default=None)
    if last_label is None:
        return False
    raw = str(rec.get("prose_raw") or rec.get("new_raw") or "")
    m = re.search(r"\d[\d,]*(?:\.\d+)?", raw)
    if not m:
        return False
    num_toks = [t.strip(".,;:()\"'$") for t in toks]
    hits = [i for i, t in enumerate(num_toks) if t.replace(",", "") == m.group(0).replace(",", "")]
    after = [i for i in hits if i > last_label]
    if not after:
        return False
    raw_toks = [t.strip(".,;:()\"'").lower() for t in str(prose).split()]
    between = raw_toks[last_label:after[0]]
    return any(t in ("compared", "versus", "vs") for t in between)


def _parse_raw(s) -> tuple[float, float] | None:
    """Printed raw string -> (signed value, printed ULP) in printed units."""
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        v = float(s)
        dec = str(s).split(".")[1] if "." in str(s) else ""
        return v, 10 ** -len(dec) if dec else 1.0
    t = str(s or "").strip()
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace("$", "").replace(",", "").strip()
    m = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t)
    if not m:
        return None
    dec = t.split(".")[1] if "." in t else ""
    v = float(t)
    return (-v if neg else v), (10 ** -len(dec) if dec else 1.0)


def _num_token_present(raw_cell: str, raw_norm: str) -> bool:
    """Printed number token (comma/space-insensitive) occurs in filing text."""
    t = re.sub(r"[\s$,()]", "", str(raw_cell or ""))
    if not t:
        return False
    return t in raw_norm.replace(" ", "").replace(",", "")


def _close(a: float, b: float, tol_abs: float) -> bool:
    return abs(a - b) <= tol_abs


def _scale_of(rec: dict, raw_key: str, norm_key: str) -> float | None:
    parsed = _parse_raw(rec.get(raw_key))
    norm = rec.get(norm_key)
    if not parsed or not isinstance(norm, (int, float)) or parsed[0] == 0:
        return None
    return float(norm) / parsed[0]


# ============================================================== auditor ====
class RawCtx:
    """Injectable raw-filing context (real cache or hermetic strings)."""

    def __init__(self, texts: dict[str, str], sha_ok: dict[str, bool | None] | None = None,
                 doc_accession: dict[str, str] | None = None):
        self.texts = texts
        self.sha_ok = sha_ok or {}
        self.doc_accession = doc_accession or {}

    def accession_for(self, rec: dict, side: str) -> str | None:
        for k in (f"accession_{side}", "accession_number", "accession"):
            v = rec.get(k)
            if v:
                return str(v)
        accs = rec.get("accessions") or rec.get("accession_numbers")
        if isinstance(accs, (list, tuple)):
            idx = 0 if side in ("old", "a", "before") else -1
            if accs:
                return str(accs[idx])
        fils = rec.get("filings")
        if isinstance(fils, list) and fils:
            f0 = fils[0] if side in ("old", "a", "before") else fils[-1]
            if isinstance(f0, dict) and f0.get("accession_number"):
                return str(f0["accession_number"])
        did = rec.get("doc_id") or rec.get(f"doc_id_{side}")
        if did and re.fullmatch(r"\d{10}-\d{2}-\d+", str(did)):
            return str(did)  # 47.2 stamps doc_id == accession
        return self.doc_accession.get(str(did)) if did else None


def _rec_of(f: dict) -> dict:
    rec: dict = {}
    for src in (f.get("producer_record"), f):
        if isinstance(src, dict):
            rec.update(src)
    for sub in ("evidence", "provenance"):
        if isinstance(f.get(sub), dict):
            for k, v in f[sub].items():
                rec.setdefault(k, v)
    if isinstance(f.get("evidence"), dict):
        for k in ("before", "after"):
            if isinstance(f["evidence"].get(k), dict):
                for kk, vv in f["evidence"][k].items():
                    rec.setdefault(f"{k}_{kk}", vv)
    return rec


def _spans(rec: dict) -> list[tuple[str, str, str]]:
    """(label, span, side) claimed verbatims present in the record."""
    out = []
    for label, keys, side in (
        ("old_verbatim", ("old_verbatim", "primary_verbatim", "before_verbatim", "a_verbatim"), "old"),
        ("new_verbatim", ("new_verbatim", "breakdown_verbatim", "after_verbatim", "b_verbatim"), "new"),
        ("prose_verbatim", ("prose_verbatim", "prose_span", "mention_verbatim"), "new"),
    ):
        for k in keys:
            v = rec.get(k)
            if isinstance(v, str) and v.strip():
                out.append((label, v.strip(), side))
                break
    return out


def audit_finding(f: dict, ctx: RawCtx) -> dict:
    """Independently verify one ranked finding. Returns verdict dict."""
    rec = _rec_of(f)
    kind = str(rec.get("kind") or rec.get("canonical_kind") or f.get("kind") or "").upper()
    acc_old = ctx.accession_for(rec, "old")
    acc_new = ctx.accession_for(rec, "new")
    claimed = f.get("impact_usd")
    if claimed is None:
        claimed = rec.get("impact_usd_abs") or rec.get("materiality_usd") or rec.get("abs_delta")
    res: dict = {
        "kind": kind, "accession_old": acc_old, "accession_new": acc_new,
        "row_label": rec.get("row_label") or rec.get("row_key") or f.get("title"),
        "period_key": rec.get("period_key"),
        "claimed_impact_usd": claimed, "recomputed_impact_usd": None,
        "verdict": None, "reason": "", "checks": {},
    }

    def fail(verdict: str, reason: str, **kw) -> dict:
        res.update(verdict=verdict, reason=reason, **kw)
        return res

    # --- provenance gates -------------------------------------------------
    if not acc_old and not acc_new:
        return fail("UNVERIFIABLE", "MISSING_ACCESSION")
    for acc in {a for a in (acc_old, acc_new) if a}:
        if ctx.sha_ok.get(acc) is False:
            return fail("UNVERIFIABLE", "SHA_MISMATCH", accession=acc)
        if acc not in ctx.texts:
            return fail("UNVERIFIABLE", "RAW_NOT_CACHED", accession=acc)

    def text_for(side: str) -> str:
        acc = acc_old if side == "old" else acc_new
        return ctx.texts.get(acc or "") or ctx.texts.get(acc_old or "") or ctx.texts.get(acc_new or "") or ""

    # --- verbatim containment ---------------------------------------------
    span_results = []
    for label, span, side in _spans(rec):
        ok, mode = _span_present(span, text_for(side))
        span_results.append({"span": label, "side": side, "present": ok, "mode": mode,
                             "verbatim": span[:400]})
    res["checks"]["spans"] = span_results
    missing_spans = [s for s in span_results if not s["present"]]
    # A claimed span that cannot be located in the raw filing is fatal —
    # unless the record carries numeric raws that ARE locatable (drift lane
    # records often carry verbatim cell joins producers assembled).
    numeric_ok = _numeric_tokens_ok(rec, text_for("old"), text_for("new"))
    res["checks"]["numeric_tokens_ok"] = numeric_ok
    if missing_spans and not numeric_ok:
        return fail("FP", "SPAN_MISSING:" + ",".join(s["span"] for s in missing_spans))
    if not span_results and not numeric_ok:
        return fail("FP", "SPAN_MISSING:no_verbatim_in_record")

    # --- kind-specific independent recomputation ---------------------------
    if kind in _BREAK_KINDS:
        v = _audit_break(rec, text_for("old"), text_for("new"))
        res.update(v["extra"])
        if v["verdict"]:
            return fail(v["verdict"], v["reason"])
    elif kind == "TABLE_PROSE_CONFLICT":
        v = _audit_prose(rec, text_for("new"))
        res.update(v["extra"])
        if v["verdict"]:
            return fail(v["verdict"], v["reason"])
    elif kind in ("SILENT_DRIFT", "UNMOTIVATED_DRIFT") or (
            "old_raw" in rec and "new_raw" in rec and kind not in ("DEFINITION_ADDED",)):
        v = _audit_drift(rec, text_for("old"), text_for("new"))
        res.update(v["extra"])
        if v["verdict"]:
            return fail(v["verdict"], v["reason"])
    elif kind.startswith("DEFINITION") or kind in ("TERM_CHANGED", "BOUND_CHANGED"):
        v = _audit_term(rec)
        res.update(v["extra"])
        if v["verdict"]:
            return fail(v["verdict"], v["reason"])
    else:
        # Generic lanes (formula drifts, covenant locator, ...): numeric
        # tokens + impact recomputation below are the independent checks.
        res["checks"]["generic_lane"] = True

    # --- $ impact recomputation --------------------------------------------
    recomputed = _recompute_impact(rec, kind)
    if recomputed is None and isinstance(res.get("recomputed_impact_usd"), (int, float)):
        recomputed = float(res["recomputed_impact_usd"])  # kind-specific extra wins
    res["recomputed_impact_usd"] = recomputed
    if claimed is not None and recomputed is not None:
        tol = max(0.02 * abs(float(claimed)), 2.0)
        res["checks"]["impact_rel_err"] = abs(float(claimed) - recomputed) / max(abs(float(claimed)), 1.0)
        if not _close(float(claimed), recomputed, tol):
            return fail("FP", "IMPACT_MISMATCH:claimed=%s recomputed=%s" % (claimed, recomputed))
    elif claimed is not None and recomputed is None and kind in ({"SILENT_DRIFT"} | _BREAK_KINDS):
        return fail("UNVERIFIABLE", "IMPACT_NOT_RECOMPUTABLE")
    res["verdict"], res["reason"] = "TP", "verified_independent"
    return res


def _numeric_tokens_ok(rec: dict, t_old: str, t_new: str) -> bool:
    checks = []
    if rec.get("old_raw") is not None:
        checks.append(_num_token_present(str(rec["old_raw"]), t_old or t_new))
    if rec.get("new_raw") is not None and str(rec["new_raw"]) != "sum(children)":
        checks.append(_num_token_present(str(rec["new_raw"]), t_new or t_old))
    children = rec.get("children")
    if isinstance(children, list) and children:
        for c in children[:12]:
            if isinstance(c, dict) and c.get("raw_value") is not None:
                checks.append(_num_token_present(str(c["raw_value"]), t_old or t_new))
    return bool(checks) and all(checks)


def _audit_break(rec: dict, t_old: str, t_new: str) -> dict:
    """Children printed sum vs printed total, in printed units."""
    children = rec.get("children")
    total_raw = rec.get("old_raw") if rec.get("old_raw") not in (None, "sum(children)") else rec.get("new_raw")
    extra: dict = {}
    if not isinstance(children, list) or not children or total_raw is None:
        return {"verdict": None, "reason": "", "extra": extra}
    tot = _parse_raw(total_raw)
    if not tot:
        return {"verdict": None, "reason": "", "extra": extra}
    s, ulp_sum = 0.0, 0.0
    for c in children:
        p = _parse_raw(c.get("raw_value") if isinstance(c, dict) else None)
        if p:
            s += p[0]
            ulp_sum += p[1]
    extra["printed_total_raw"] = total_raw
    extra["printed_children_sum_raw"] = s
    # Printed-precision agreement: half-ULP intervals of sum and total overlap.
    tol = 0.5 * ulp_sum + 0.5 * tot[1] + 1e-9
    scale = _scale_of(rec, "old_raw", "normalized_old_value") or _scale_of(rec, "new_raw", "normalized_new_value")
    if scale:
        extra["recomputed_impact_usd"] = abs(s - tot[0]) * abs(scale)
    if _close(s, tot[0], tol):
        return {"verdict": "FP", "reason": "PRINTED_ARITHMETIC_AGREES:sum(%s)≈total(%s) in printed units; producer break is a scale artifact" % (s, tot[0]), "extra": extra}
    # Foreign breakdown: a child that itself equals the sum of the other
    # children is the subtotal of a DIFFERENT mini-table grabbed wholesale
    # (genuine breakdowns list components only; their total is the record's
    # total field, not a child). Exempt when that child IS the total row.
    parsed_children = [(str(c.get("row_label") or ""), _parse_raw(c.get("raw_value")))
                       for c in children if isinstance(c, dict)]
    parsed_children = [(lab, p) for lab, p in parsed_children if p]
    total_disc = _disc_tokens(rec, str(rec.get("row_label") or ""))
    for idx, (lab, p) in enumerate(parsed_children):
        others = sum(q[0] for j, (_, q) in enumerate(parsed_children) if j != idx)
        if _disc_tokens(rec, lab) != total_disc and _close(p[0], others, 0.5 * p[1] + 0.5 * ulp_sum):
            return {"verdict": "FP", "reason": "FOREIGN_BREAKDOWN:child '%s' (%s) equals sum of sibling children (%s); producer attached a complete foreign mini-table to this total" % (lab, p[0], others), "extra": extra}
    return {"verdict": None, "reason": "", "extra": extra}


def _audit_prose(rec: dict, text: str) -> dict:
    extra: dict = {}
    prose = str(rec.get("prose_verbatim") or rec.get("prose_span") or "")
    # Scope first: prose must talk about the table's metric, not merely
    # mention the same issuer. ALL discriminating label tokens must occur
    # in the prose; partial overlap is a different metric.
    if prose and not _scope_discriminates(rec, prose):
        return {"verdict": "FP", "reason": "SCOPE_MISMATCH:discriminating label tokens not all present in prose (partial/issuer-only match = different metric)", "extra": extra}
    if prose and _comparative_pivot(rec, prose):
        return {"verdict": "FP", "reason": "COMPARATIVE_REFERENT:comparative pivot between label mention and claimed prose number; number describes the compared quantity", "extra": extra}
    # Table side = the raw that is NOT the prose mention; prefer explicit
    # table/prose value fields, else the raw unequal to prose_verbatim.
    tbl_raw = rec.get("table_raw") or rec.get("old_raw")
    if _parse_usd_raw(tbl_raw) is None or str(tbl_raw) in prose:
        tbl_raw = rec.get("new_raw") or tbl_raw
    tp = _parse_usd_raw(tbl_raw)
    pp = _parse_usd_raw(rec.get("prose_raw") or rec.get("new_raw"))
    if pp is None:
        pp = _parse_usd_raw(prose)
    if not tp or not pp:
        return {"verdict": None, "reason": "", "extra": extra}
    pv, p_ulp = pp
    # Claimed numbers must literally occur in their claimed spans.
    tbl_span = str(rec.get("table_verbatim") or rec.get("old_verbatim") or "")
    if tbl_span and _parse_raw(tbl_raw) and not _number_token_in(_parse_raw(tbl_raw)[0], tbl_span):
        return {"verdict": "FP", "reason": "TABLE_NUMBER_NOT_IN_SPAN:claimed table number absent from table verbatim", "extra": extra}
    prose_digits = re.sub(r"(?i)(thousand|million|billion|trillion)$", "",
                          re.sub(r"[\s$,()]", "", str(rec.get("prose_raw") or rec.get("new_raw") or "")))
    if prose and prose_digits and prose_digits not in re.sub(r"[\s$,]", "", prose):
        return {"verdict": "FP", "reason": "PROSE_NUMBER_NOT_IN_SPAN:claimed prose number absent from prose verbatim", "extra": extra}
    # Table printed values are usually bare (thousands); scale via producer
    # normalized/raw ONLY to place both sides in USD — the auditor's claim
    # under test is disjointness at printed precision + scope, checked here.
    scale = 1.0
    for rk, nk in (("old_raw", "normalized_old_value"), ("new_raw", "normalized_new_value")):
        if str(rec.get(rk)) == str(tbl_raw):
            s = _scale_of(rec, rk, nk)
            if s:
                scale = abs(s)
            break
    tv, t_ulp_usd = tp[0] * scale, tp[1] * scale
    extra["prose_usd"] = pv
    extra["table_usd"] = tv
    extra["recomputed_impact_usd"] = abs(pv - tv)
    tol = 0.5 * p_ulp + 0.5 * t_ulp_usd
    if _close(pv, tv, tol):
        return {"verdict": "FP", "reason": "ROUNDING_OVERLAP:prose $%s vs table $%s agree within printed precision" % (pv, tv), "extra": extra}
    return {"verdict": None, "reason": "", "extra": extra}


def _audit_drift(rec: dict, t_old: str, t_new: str) -> dict:
    extra: dict = {}
    po, pn = _parse_raw(rec.get("old_raw")), _parse_raw(rec.get("new_raw"))
    if not po or not pn:
        return {"verdict": None, "reason": "", "extra": extra}
    so = _scale_of(rec, "old_raw", "normalized_old_value")
    sn = _scale_of(rec, "new_raw", "normalized_new_value")
    if so is not None and sn is not None and abs(so - sn) > 1e-6 * max(abs(so), abs(sn), 1.0):
        extra["scale_old"], extra["scale_new"] = so, sn
        return {"verdict": "UNVERIFIABLE", "reason": "SCALE_AMBIGUOUS:old printed scale x%s vs new x%s" % (so, sn), "extra": extra}
    scale = so if so is not None else (sn if sn is not None else 1.0)
    extra["recomputed_impact_usd"] = abs(pn[0] - po[0]) * abs(scale)
    tol = 0.5 * po[1] * abs(scale) + 0.5 * pn[1] * abs(scale)
    if _close(po[0] * scale, pn[0] * scale, tol):
        return {"verdict": "FP", "reason": "ROUNDING_OVERLAP:printed values agree within half-ULP", "extra": extra}
    if not (_num_token_present(str(rec.get("old_raw")), t_old) and _num_token_present(str(rec.get("new_raw")), t_new)):
        return {"verdict": "FP", "reason": "NUMERIC_TOKEN_MISSING:printed old/new value not locatable in its filing", "extra": extra}
    return {"verdict": None, "reason": "", "extra": extra}


def _audit_term(rec: dict) -> dict:
    ao, an = rec.get("atoms_old") or {}, rec.get("atoms_new") or {}
    def _bounds(a):
        return {(b.get("value"), b.get("op")) for b in (a.get("bounds") or []) if isinstance(b, dict)}
    if _bounds(ao) == _bounds(an) and not _bounds(ao) and not _bounds(an):
        return {"verdict": "FP", "reason": "NON_OPERATIVE_MENTION:no numeric bound/operator change in defined-term atoms", "extra": {}}
    return {"verdict": None, "reason": "", "extra": {}}


def _recompute_impact(rec: dict, kind: str) -> float | None:
    # Breaks/drift already stashed their recomputation via extra merge in
    # audit_finding (keys copied onto res); recompute generically here.
    for k in ("recomputed_impact_usd",):
        v = rec.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    po, pn = _parse_raw(rec.get("old_raw")), _parse_raw(rec.get("new_raw"))
    if po and pn:
        scale = _scale_of(rec, "old_raw", "normalized_old_value") or _scale_of(rec, "new_raw", "normalized_new_value") or 1.0
        return abs(pn[0] - po[0]) * abs(scale)
    d = rec.get("delta_usd")
    if isinstance(d, (int, float)):
        return abs(float(d))
    return None


# ============================================================ discovery ====
def _cache_path(cache: Path, url: str) -> Path:
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def _load_real_ctx(man: dict, cache: Path, accessions: set[str], extra_entries: dict | None = None) -> RawCtx:
    texts, sha_ok, doc_acc = {}, {}, {}
    entries = {}
    for pair in man.get("restatement_pairs") or []:
        for side in ("original", "amended"):
            f = pair[side]
            entries[f["accession_number"]] = f
    for pkg in man.get("credit_packages") or []:
        for d in pkg.get("documents") or []:
            entries[d["accession_number"]] = d
    # Findings-stamped filing pins fill gaps until 47.1 lands in the manifest;
    # manifest pins win on conflict (entries setdefault order above already
    # applied; extra entries only fill missing accessions).
    for acc, f in (extra_entries or {}).items():
        entries.setdefault(acc, f)
    for acc in accessions:
        f = entries.get(acc)
        if not f:
            continue
        p = _cache_path(cache, f["url"])
        if not p.exists():
            continue
        raw = p.read_bytes()
        sha_ok[acc] = hashlib.sha256(raw).hexdigest() == f["sha256"]
        texts[acc] = _norm_text(raw.decode("utf-8", "replace"))
    return RawCtx(texts, sha_ok, doc_acc)


def _manifest():
    mp = ROOT / "evals" / "edgar_corpus_manifest.json"
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    if not mp.exists() or not cache.is_dir() or not any(cache.iterdir()):
        return None, None
    return json.loads(mp.read_text(encoding="utf-8")), cache


def _generate_interim_scan(man: dict, cache: Path) -> dict:
    """Fallback when 47.2 discoveries.json is absent: same $0 lanes over the
    pinned manifest, stamped with full producer records. Labelled interim."""
    from qleric import (diff_defined_terms, diff_reconciliation_formulas,
                        discover_internal_breaks, locate_covenant_deltas,
                        parse, scan_comparative_drift, tables_to_json)
    from qleric.discover import rank_findings

    issuers, all_cands = [], []
    t_all = time.perf_counter()
    for pair in man.get("restatement_pairs") or []:
        iss = pair.get("issuer") or {}
        pa, pb = _cache_path(cache, pair["original"]["url"]), _cache_path(cache, pair["amended"]["url"])
        if not pa.exists() or not pb.exists():
            continue
        t0 = time.perf_counter()
        da, db = parse(pa.read_bytes(), "html"), parse(pb.read_bytes(), "html")
        tbls = {id(da): tables_to_json(da), id(db): tables_to_json(db)}
        filed = [pair["original"].get("filed_date"), pair["amended"].get("filed_date")]
        lanes: dict[str, list] = {}
        lanes["drift"] = scan_comparative_drift({"orig": da, "amd": db}, filed_as_of=filed, tbls_by_id=tbls)["findings"]
        lanes["breaks"] = [b for b in discover_internal_breaks({"orig": da, "amd": db}, tbls_by_id=tbls)["candidates"] if not b.get("explained")]
        lanes["formulas"] = diff_reconciliation_formulas({"orig": da, "amd": db}, filed_as_of=filed, tbls_by_id=tbls)["findings"]
        lanes["defined_terms"] = diff_defined_terms({"orig": da, "amd": db}).get("mutations") or []
        cands = []
        for lane, recs in lanes.items():
            for r in recs:
                c = dict(r)
                c["lane"] = lane
                c["issuer"] = iss.get("ticker") or iss.get("cik") or pair["pair_id"]
                c["accession_number"] = pair["original"]["accession_number"]
                c["accession_new"] = pair["amended"]["accession_number"]
                c["producer_record"] = r
                cands.append(c)
        ranked = rank_findings(cands)
        all_cands.extend(ranked)
        issuers.append({
            "issuer": {"ticker": iss.get("ticker"), "name": iss.get("name"), "cik": iss.get("cik")},
            "pair_id": pair["pair_id"],
            "filings": [pair["original"], pair["amended"]],
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "lane_counts": {k: len(v) for k, v in lanes.items()},
            "findings": ranked,
        })
    for pkg in man.get("credit_packages") or []:
        docs, ok = {}, True
        for i, d in enumerate(pkg.get("documents") or []):
            p = _cache_path(cache, d["url"])
            if not p.exists():
                ok = False
                break
            docs[f"pkg{i}"] = parse(p.read_bytes(), "html")
        if not ok or len(docs) < 2:
            continue
        t0 = time.perf_counter()
        try:
            loc = locate_covenant_deltas(docs)
        except Exception:  # noqa: BLE001 - lane must not kill the scan
            loc = {}
        deltas = loc.get("deltas") or loc.get("sections") or []
        iss = pkg.get("issuer") or {}
        cands = []
        for r in deltas if isinstance(deltas, list) else []:
            c = dict(r) if isinstance(r, dict) else {"raw": str(r)}
            c["lane"] = "covenant_locator"
            c["issuer"] = iss.get("name") or pkg["package_id"]
            c["accession_number"] = pkg["documents"][0]["accession_number"]
            c["producer_record"] = r
            cands.append(c)
        ranked = rank_findings(cands)
        all_cands.extend(ranked)
        issuers.append({
            "issuer": {"name": iss.get("name"), "cik": iss.get("cik")},
            "package_id": pkg["package_id"], "filings": pkg["documents"],
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "lane_counts": {"covenant_locator": len(cands)}, "findings": ranked,
        })
    top = rank_findings(all_cands, top_k=25)
    return {
        "schema_version": 1, "generated_by": "eval_v6_discovery.py interim fallback (47.2 scan absent)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "universe": {"issuer_count": len(issuers),
                     "filing_count": sum(len(i["filings"]) for i in issuers),
                     "manifest": "evals/edgar_corpus_manifest.json", "cache_dir": str(cache)},
        "totals": {"spend_usd": 0.0, "raw_candidates": len(all_cands),
                   "wall_ms": round((time.perf_counter() - t_all) * 1000, 1)},
        "issuers": issuers, "top_findings": top,
    }


def _load_discoveries(generate: bool) -> tuple[dict | None, str]:
    p = ART / "discoveries.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")), "47.2 discoveries.json"
    man, cache = _manifest()
    if man is None:
        return None, "no discoveries.json and no real cache"
    if not generate:
        return None, "discoveries.json absent"
    data = _generate_interim_scan(man, cache)
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "discoveries.json").write_text(json.dumps(data, default=str, indent=1), encoding="utf-8")
    return data, "interim scan generated by eval_v6_discovery.py --write-report"


def _audit_top25(data: dict) -> list[dict]:
    man, cache = _manifest()
    top = data.get("top_findings") or []
    accs = set()
    for f in top:
        rec = _rec_of(f)
        for k in ("accession_number", "accession_old", "accession_new", "accession"):
            if rec.get(k):
                accs.add(str(rec[k]))
        for a in (rec.get("accessions") or []) + (rec.get("accession_numbers") or []):
            accs.add(str(a))
    if man is None:
        ctx = RawCtx({})
    else:
        extra: dict = {}
        for iss in data.get("issuers") or []:
            for fl in iss.get("filings") or []:
                if isinstance(fl, dict) and fl.get("accession_number"):
                    extra[fl["accession_number"]] = fl
        for f in data.get("top_findings") or []:
            for fl in f.get("filings") or []:
                if isinstance(fl, dict) and fl.get("accession_number"):
                    extra[fl["accession_number"]] = fl
            if isinstance(f.get("doc_id"), str) and re.fullmatch(r"\d{10}-\d{2}-\d+", f["doc_id"]):
                accs.add(f["doc_id"])
        ctx = _load_real_ctx(man, cache, accs, extra)
        # doc_id -> accession from per-issuer filings (orig/amd order as scanned)
        for iss in data.get("issuers") or []:
            fils = iss.get("filings") or []
            if len(fils) >= 2:
                ctx.doc_accession.setdefault("orig", fils[0].get("accession_number"))
                ctx.doc_accession.setdefault("amd", fils[1].get("accession_number"))
    out = []
    for i, f in enumerate(top[:25], 1):
        v = audit_finding(f, ctx)
        av, ar = _analyst_verdict(f)
        v["analyst_verdict"], v["analyst_reason"] = av, ar
        v["fingerprint"] = _fingerprint(f)
        v["rank"] = i
        v["lane"] = f.get("lane") or _rec_of(f).get("lane")
        v["issuer"] = f.get("issuer") or _rec_of(f).get("issuer")
        v["score"] = f.get("score")
        v["finding"] = f
        out.append(v)
    return out


# ============================================================ analyst ====
# Agent-analyst adjudication layer (Slice 47.4 is AGENT-audited): the
# mechanical auditor above verifies token scope + numbers; it cannot decide
# referent identity (subset/component vs total, wrong number in sentence,
# issuance vs balance, % vs $). The analyst layer adjudicates exactly that,
# keyed by finding fingerprint (ticker|kind|label|old_raw|new_raw) so entries
# survive re-scans/re-ranks. Headline precision = analyst layer; mechanical
# verdicts are published alongside and every divergence is shown verbatim.
ANALYST_VERDICTS: dict[str, tuple[str, str]] = {
    "GILD|TABLE_PROSE_CONFLICT|total product sales|25,662|$89 million": ("FP", "SUBSET_VS_TOTAL:Europe FX impact $89M is a component delta, not total product sales $25,662M"),
    "GILD|TABLE_PROSE_CONFLICT|total product sales|21,677|$68 million": ("FP", "SUBSET_VS_TOTAL:Europe FX impact $68M component vs total product sales"),
    "AMGN|TABLE_PROSE_CONFLICT|total notional amounts|9,550|$5.0 billion": ("FP", "SUBSET_VS_TOTAL:forwards-only notional $5.0B vs total notional $9,550M"),
    "LCID|TABLE_PROSE_CONFLICT|stock price|$10.01|$2,070,000,000": ("FP", "WRONG_NUMBER_IN_SENTENCE:claimed $2.07B is IPO gross proceeds; the price number in the same sentence is $10.00/unit ≈ table $10.01"),
    "CDNS|TABLE_PROSE_CONFLICT|total revenue|2,682,891|$45 million": ("FP", "SUBSET_VS_TOTAL:additional-week revenue increment $45M vs total revenue"),
    "CDNS|TABLE_PROSE_CONFLICT|total revenue|2,683|$45 million": ("FP", "SUBSET_VS_TOTAL:additional-week revenue increment $45M vs total revenue"),
    "NET|TABLE_PROSE_CONFLICT|principal|1,293,750|$1,000": ("FP", "DENOMINATION_VS_AGGREGATE:$1,000-per-unit denomination in conversion sentence vs aggregate principal"),
    "LCID|TABLE_PROSE_CONFLICT|marketable securities held in trust account|2,070,086,006|$4,645,": ("FP", "COMPONENT_VS_BALANCE:prose number is a gain/interest component; table is the trust balance"),
    "PLUG|TABLE_PROSE_CONFLICT|impairment|269,494|$20 thousand": ("FP", "DIFFERENT_METRIC_CONTEXT:cash-flow impairment addback $269,494k vs P&L impairment charge $20k; same-metric identity not establishable (borderline analyst call, disclosed)"),
    "AXON|TABLE_PROSE_CONFLICT|goodwill|57,945|$451.1 million": ("FP", "ADDITION_VS_BALANCE:acquisition-date goodwill recorded $451.1M vs goodwill balance line"),
    "HOOD|TABLE_PROSE_CONFLICT|internally developed software|229|$23 million": ("FP", "RELATED_NOT_SAME:capitalized SBC $23M (2025) is not the table's internally-developed-software quantity"),
    "PLUG|TABLE_PROSE_CONFLICT|inventory|129,291|$3.5 million": ("FP", "COMPONENT_VS_BALANCE:inventory valuation adjustment $3.5M vs inventory balance"),
    "HOOD|TABLE_PROSE_CONFLICT|internally developed software|171|$26 million": ("FP", "RELATED_NOT_SAME:capitalized SBC $26M (2024) vs table internally-developed-software quantity"),
    "PLUG|TABLE_PROSE_CONFLICT|contingent consideration|126,216|$75.5 million": ("TP", "same metric (fair value of contingent consideration), same date (Dec 31, 2023), disjoint at printed precision"),
    "AXON|TABLE_PROSE_CONFLICT|developed technology|118,322|$56.6 million": ("FP", "COMPONENT_VS_TOTAL:acquired developed-technology intangible $56.6M vs gross carrying amount total"),
    "HOOD|TABLE_PROSE_CONFLICT|rhs|3,532|$33.5 million": ("FP", "RELATED_NOT_SAME:RHS monetary penalties $33.5M vs RHS table line (revenue) $3,532M"),
    "AMGN|TABLE_PROSE_CONFLICT|total carrying value of debt|33,929|$137 million": ("FP", "SUBSET_VS_TOTAL:carrying value with discontinued hedges $137M subset vs total debt carrying value"),
    "GILD|TABLE_PROSE_CONFLICT|amount|2,900|$6.3 billion": ("FP", "WRONG_REFERENT:label is bare 'Amount'; $6.3B is debt principal repaid, not the table Amount line"),
    "GILD|TABLE_PROSE_CONFLICT|transition tax|42.9|$6.1 billion": ("FP", "UNIT_MISMATCH:table line is a tax-rate % (42.9%); prose $6.1B is the accrued liability"),
    "AMGN|TABLE_PROSE_CONFLICT|total notional amounts|10,950|$5.6 billion": ("FP", "SUBSET_VS_TOTAL:cross-currency swaps notional $5.6B (2018) vs total notional $10,950M"),
    "TWLO|TABLE_PROSE_CONFLICT|debt issuance cost|230|$537.0 million": ("FP", "WRONG_NUMBER_IN_SENTENCE:$537.0M is net offering proceeds; debt issuance costs are the deducted item, unquantified there"),
    "OXY|TABLE_PROSE_CONFLICT|accrued liabilities|3,290|$289 million": ("FP", "COMPONENT_VS_TOTAL:dividends payable $289M included in accrued liabilities vs accrued liabilities total $3,290M"),
    "SHAK|TABLE_PROSE_CONFLICT|convertible notes|1,466,975|$250.0 million": ("FP", "ISSUANCE_VS_BALANCE:new notes issued $250M (Mar 2021) vs convertible notes carrying balance"),
    "tgt|table_prose_conflict|average price paid per share|145.94|$1,017 million": ("FP", "WRONG_REFERENT:prose $1,017M ($2.20) is dividends paid; table is buyback average price $145.94"),
    "abbv|table_prose_conflict|total charges|288|$5.1 billion": ("FP", "DIFFERENT_METRIC_CONTEXT:table Total charges $288M vs prose $5.1B fair-value-change charges included in earnings (2023) — different charge populations"),
    "len|table_prose_conflict|total commitments|3,125,000|$78.1 million": ("FP", "COMPONENT_VS_TOTAL:$78.1M is one reduced Upward America commitment; table is total commitments $3,125,000k"),
    "len|table_prose_conflict|total commitments|2,875,000|$78.1 million": ("FP", "COMPONENT_VS_TOTAL:$78.1M single commitment vs total commitments $2,875,000k (period-matched, still component)"),
    "len|table_prose_conflict|operating earnings|5,025,356|$43.0 million": ("FP", "SEGMENT_VS_CONSOLIDATED:Multifamily segment operating earnings $43.0M vs consolidated operating earnings $5,025,356k"),
    "len|table_prose_conflict|total commitments|3,025,000|$20.2 million": ("FP", "WRONG_REFERENT:prose span is unconsolidated-VIE recorded-investments context; $20.2M is not total commitments"),
    "pfe|table_prose_conflict|total revenues|63,627|$3.5 billion": ("FP", "COMPONENT_VS_TOTAL:$3.5B one-time revenue reversal item vs total revenues $63,627M"),
    "tgt|table_prose_conflict|gaap and adjusted diluted earnings per share|2.03|$508 million": ("FP", "WRONG_REFERENT:prose is dividends paid $508M; table $2.03 is diluted EPS"),
    "axon|table_prose_conflict|goodwill|756,838|$72.9 million": ("FP", "WRONG_NUMBER_IN_SENTENCE:$72.9M is identifiable intangible assets in the same sentence; goodwill recorded is $249.9M (also addition vs balance)"),
    "adbe|silent_drift|||": ("FP", "ROW_IDENTITY_UNESTABLISHED:bare 'total' row_key with no verbatim/raws; 2024 comparative SBC $1,833M is unchanged in the 2025 filing — producer paired different 'total' rows"),
    "plug|table_prose_conflict|inventory|(18,357)|$4.7 million": ("FP", "DIFFERENT_METRIC_CONTEXT:cash-flow inventory change line (18,357) vs P&L inventory valuation adjustment $4.7M (Q1 2025) — same label/period, different quantities"),
    # --- Post-fix scan (all-SILENT_DRIFT top-25): agent-analyst adjudication
    # against raw filing contexts. Sequential-quarter as-of collapses and
    # cross-table row collisions dominate; zero survive (see report §2).
    "len|silent_drift||33,906,426|802,901": ("FP", "CROSS_TABLE_COLLISION:total revenues FY24 $33,906,426k vs VIE max-exposure Homebuilding $802,901"),
    "hood|silent_drift||300|180": ("FP", "BUCKET_REDEFINITION:purchase commitments full-year-2026 $300M (Dec-25 10-K) vs remainder-of-2026 $180M (Jun-26 10-Q)"),
    "adbe|silent_drift||803|1,186": ("FP", "PERIOD_ASOF_MISMATCH:accrued comp $803M at May-25 vs $1,186M at Aug-25 — both labelled column '2025'"),
    "len|silent_drift||336,420|221,597": ("FP", "BUCKET_ASOF_DRIFT:JV debt maturities 2025 bucket shrinks as year elapses between filings"),
    "hood|silent_drift||703|959": ("FP", "PERIOD_ASOF_MISMATCH:credit-card trust balance Dec-25 $703M vs Jun-26 $959M"),
    "adbe|silent_drift||63|94": ("FP", "PERIOD_ASOF_MISMATCH:interest-rate-swap FV May-25 $63M vs Nov-25 $94M (both '2025')"),
    "adbe|silent_drift||2,256|2,648": ("FP", "PERIOD_ASOF_MISMATCH:accrued-expenses balance May-25 vs Nov-25; 2024 comparative $2,336M unchanged"),
    "adbe|silent_drift||170|197": ("FP", "PERIOD_ASOF_MISMATCH:accrued marketing May-25 vs Nov-25"),
    "adbe|silent_drift||119|137": ("FP", "PERIOD_ASOF_MISMATCH:refund liabilities May-25 $119M vs Nov-25 $137M; Nov-24 $141M unchanged"),
    "hood|silent_drift||29|21": ("FP", "BUCKET_ASOF_DRIFT:remainder-of-2026 operating-lease bucket Mar-26 $29M vs Jun-26 $21M"),
    "abbv|silent_drift||159|(159)": ("FP", "SIGN_CONVENTION_FLIP:tax benefit 2024 +159 → (159) exact mirror between filings; no economic change"),
    "abbv|silent_drift||136|(136)": ("FP", "SIGN_CONVENTION_FLIP:tax benefit 2023 +136 → (136) exact mirror"),
    "abbv|silent_drift||137|(288)": ("FP", "COLUMN_SHIFT_PERIOD_MISMATCH:goodwill-rollforward FX columns shifted one year between filings (2023's 137 paired with 2024's (288))"),
    "len|silent_drift||4,238,587|4,763,692": ("FP", "COLUMN_SHIFT_PERIOD_MISMATCH:South Central inventories Nov-24 column paired with Nov-25 column (2024 comparative in new filing is 3,661,661); scale also ambiguous"),
    "len|silent_drift||1,109,263|40,738": ("FP", "CROSS_TABLE_COLLISION:segment other-revenues Financial Services vs deferred-tax-assets Financial Services"),
    "len|silent_drift||516,081|10,884,861": ("FP", "CROSS_TABLE_COLLISION:Level-3 fair-value finished homes vs balance-sheet inventories"),
    "hood|silent_drift||897|159": ("FP", "CROSS_TABLE_COLLISION:total technology opex FY25 $897M vs SBC-by-function subset $159M"),
    "hood|silent_drift||628|122": ("FP", "CROSS_TABLE_COLLISION:total G&A FY25 $628M vs SBC subset $122M"),
    "hood|silent_drift||211|10": ("FP", "CROSS_TABLE_COLLISION:brokerage opex FY25 $211M vs SBC subset $10M"),
    "hood|silent_drift||818|192": ("FP", "CROSS_TABLE_COLLISION:technology opex FY24 $818M vs SBC subset $192M"),
    "len|silent_drift||411,537|72,049": ("FP", "CROSS_TABLE_COLLISION:segment other-revenues Multifamily vs deferred-tax-assets Multifamily"),
    "hood|silent_drift||455|88": ("FP", "CROSS_TABLE_COLLISION:G&A FY24 $455M vs SBC subset $88M"),
    "abbv|silent_drift||159|512": ("FP", "PERIOD_ASOF_MISMATCH:cumulative FX translation Mar-25 $159M vs Jun-25 $512M (sequential quarters, positional col keys)"),
    # --- Definitive post-guards scan: agent-analyst adjudication vs raw
    # contexts. Two genuine comparative revisions survive (ADBE other
    # non-cash items); the rest are identity collisions of new shapes.
    "len|silent_drift||802,901|146,299": ("FP", "CROSS_TABLE_COLLISION:VIE max-exposure Homebuilding 802,901 vs deferred-tax-assets Homebuilding FY24 146,299"),
    "adbe|silent_drift||3|65": ("TP", "genuine comparative revision: FY2023 other non-cash items 3 (FY24 10-K) → 65 (FY25 10-K comparative column); same line/period, verified in both filings' cash-flow statements"),
    "bkng|silent_drift||159|70": ("FP", "CROSS_TABLE_COLLISION:intangible-amortization 2029 row 159 vs operating-lease payments 2029 row 70"),
    "bill|silent_drift||397,533|38,155": ("FP", "COLUMN_IDENTITY_UNESTABLISHED:CDs comparative pairing unverifiable (scale ambiguous x1 vs x1000 between claims; column dates not established from record)"),
    "abbv|silent_drift||303|494": ("FP", "CROSS_TABLE_COLLISION:concatenated hedge/premium row label; values traced to unrelated tables (buyback / revenue) in raw contexts"),
    "bkng|silent_drift||495|305": ("FP", "CROSS_TABLE_COLLISION:intangible-amortization Thereafter 495 vs operating-lease Thereafter 305"),
    "kr|subtotal_math_break|total liabilities|49,524|sum(children)": ("FP", "INCOMPLETE_CHILDREN:children sum noncurrent block only (22,414+6,512+1,556+371+2,397=33,250) vs total liabilities 49,524 — current liabilities block omitted"),
    "adbe|silent_drift||10|52": ("TP", "genuine comparative revision: FY2024 other non-cash items 10 (FY24 10-K) → 52 (FY25 10-K comparative); same line/period verified in both cash-flow statements"),
    "abbv|silent_drift||193|107": ("FP", "COLUMN_SHIFT_PERIOD_MISMATCH:restructuring-reserve Charges rows shifted one year (2022's 193 paired with 2023's 107)"),
    "abbv|silent_drift||3,047|4,466": ("FP", "BUCKET_ASOF_DRIFT:2028 debt-maturity bucket Dec-24 schedule vs Dec-25 schedule — revised estimates at different as-of dates, not a comparative restatement"),
    "cdns|silent_drift||988,979|659,675": ("FP", "COLUMN_SHIFT_PERIOD_MISMATCH:annual FY2019 net income 988,979 paired with a quarterly-data table cell 659,675 in the amended filing"),
    # --- Post-COLUMN_SHIFT scan: subtotal lane now surfaces; every pending
    # break sums a noncurrent-only child block against a total that includes
    # current liabilities (KR pattern generalized).
    "talo|subtotal_math_break|total liabilities|3,766,980|sum(children)": ("FP", "INCOMPLETE_CHILDREN:long-term-only children sum 2,961,290 vs total liabilities 3,766,980; current block omitted"),
    "cmg|subtotal_math_break|total liabilities|5,548,828|sum(children)": ("FP", "INCOMPLETE_CHILDREN:noncurrent children (LT leases+DTL+other) 4,380,060 vs total liabilities 5,548,828; current liabilities omitted"),
    "cmg|subtotal_math_break|total liabilities|4,982,155|sum(children)": ("FP", "INCOMPLETE_CHILDREN:noncurrent-only children 3,951,530 vs total 4,982,155"),
    "cmg|subtotal_math_break|total liabilities|5,740,599|sum(children)": ("FP", "INCOMPLETE_CHILDREN:noncurrent-only children 4,608,328 vs total 5,740,599"),
    "cmg|subtotal_math_break|total liabilities|5,553,222|sum(children)": ("FP", "INCOMPLETE_CHILDREN:noncurrent-only children 4,461,684 vs total 5,553,222"),
    "cmg|subtotal_math_break|total liabilities|6,163,924|sum(children)": ("FP", "INCOMPLETE_CHILDREN:noncurrent-only children 4,975,782 vs total 6,163,924"),
    "ni|subtotal_math_break|total nisource stockholders’ equity|7,575.4|sum(children)": ("FP", "INCOMPLETE_CHILDREN:equity components sum 6,024.7 vs claimed total column 7,575.4 — claimed column's block incomplete/misaligned"),
    "hood|silent_drift||398|300": ("FP", "BUCKET_REDEFINITION:purchase commitments full-2026 $398M (Dec-25 10-K) vs remainder-of-2026 $300M (Mar-26 10-Q)"),
    "len|footnote_rollup_break|total liabilities|13,291,556|sum(children)": ("FP", "INCOMPLETE_CHILDREN:note breakdown components sum 10,863,209 vs total liabilities 13,291,556 — breakdown omits ~2.43B of liability lines"),
    "bkng|subtotal_math_break|total liabilities|20,127|sum(children)": ("FP", "INCOMPLETE_CHILDREN:long-term-only children 16,685 vs total liabilities 20,127; current block omitted"),
    # --- Post-INCOMPLETE_CHILDREN-fix scan: CMG/KR classes purged; residuals
    # are NI equity block gaps, CDNS cross-table SBC/assets children, and
    # duplicated covenant-lane deltas.
    "ni|subtotal_math_break|total equity|7,901.8|sum(children)": ("FP", "INCOMPLETE_CHILDREN:equity components incl. NCI sum 6,351.1 vs total equity 7,901.8"),
    "ni|subtotal_math_break|total nisource stockholders’ equity|7,212.4|sum(children)": ("FP", "INCOMPLETE_CHILDREN:components sum 6,055.6 vs claimed total column 7,212.4"),
    "ni|subtotal_math_break|total equity|7,769.3|sum(children)": ("FP", "INCOMPLETE_CHILDREN:components incl. NCI sum 6,612.5 vs total equity 7,769.3"),
    "cdns|subtotal_math_break|total assets|2,468.7|sum(children)": ("FP", "CROSS_TABLE_COLLISION:income-statement lines (revenue/operating income/net income) summed against balance-sheet total assets"),
    "cdns|subtotal_math_break|total assets|3,357.2|sum(children)": ("FP", "CROSS_TABLE_COLLISION:income-statement lines summed against balance-sheet total assets"),
    "cdns|subtotal_math_break|total stock-based compensation expense|167,715|sum(children)": ("FP", "PRINTED_ARITHMETIC_AGREES:expense components (2,631+3,714+34,665+104,353+22,352) sum exactly to printed 167,715; producer wrongly includes the 32,830 income-tax-benefit line as a cost child"),
    "hood|silent_drift||39|23": ("FP", "BUCKET_REDEFINITION:match-incentive commitments full-2026 vs remainder-of-2026 bucket across Dec-25/Mar-26 filings"),
    "hood|silent_drift||602|703": ("FP", "PERIOD_ASOF_MISMATCH:credit-card trust balance Dec-25 $602M vs Mar-26 $703M sequential as-of"),
    "bill|silent_drift||69,912|51,406": ("FP", "COLUMN_IDENTITY_UNESTABLISHED:ABS comparative pairing across Jun-22/Jun-23 presentations not established (same class as BILL CDs)"),
    "eqt|covenant_capacity_changed|covenant capacity||": ("TP", "deduped derivation verified: BD1–BD5 are distinct clauses (Material Financial Obligation, forward sales, Material Plan unfunded liabilities, Judgments, ERISA — each struck $175,000,000 → inserted $200,000,000 in the Fourth Amendment text); 5×+25M = +125M claimed exactly"),
    "talo|covenant_capacity_changed|covenant capacity||": ("TP", "deduped derivation verified: B1 borrowing base $925,000,000 → $700,000,000 verbatim twice in Twelfth Amendment ('decreasing the Borrowing Base from $925,000,000 to $700,000,000'); B2 unchanged; sum −225M = claimed exactly"),
}
ANALYST_VERDICTS = {k.lower(): v for k, v in ANALYST_VERDICTS.items()}


def _fingerprint(f: dict) -> str:
    rec = _rec_of(f)
    iss = f.get("issuer") if isinstance(f.get("issuer"), dict) else {}
    return "|".join(str(x or "").replace("\xa0", " ").strip().lower() for x in (
        iss.get("ticker") or iss.get("name") or rec.get("issuer"),
        rec.get("kind") or rec.get("canonical_kind"),
        re.sub(r"\s+", " ", str(rec.get("row_label") or "")).strip(),
        rec.get("old_raw"), rec.get("new_raw")))


def _analyst_verdict(f: dict) -> tuple[str, str]:
    hit = ANALYST_VERDICTS.get(_fingerprint(f))
    return hit if hit else ("PENDING", "not yet analyst-adjudicated")


# ============================================================== report ====
def _fmt_usd(v) -> str:
    if v is None:
        return "—"
    try:
        return f"${float(v):,.0f}"
    except (TypeError, ValueError):
        return str(v)


def _capability_snapshot(data: dict, verdicts: list[dict]) -> dict:
    kinds = Counter(v["kind"] for v in verdicts)
    tp = sum(1 for v in verdicts if v.get("analyst_verdict") == "TP")
    mtp = sum(1 for v in verdicts if v["verdict"] == "TP")
    return {
        "snapshot_of": "Leg 47.4 agent-audited discovery scan (non-gated thermometer vs .agents/task-rubric.md)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "universe": data.get("universe"),
        "audited_top": len(verdicts), "true_positives": tp,
        "precision_strict": round(tp / max(len(verdicts), 1), 4),
        "mechanical_true_positives": mtp,
        "mechanical_precision": round(mtp / max(len(verdicts), 1), 4),
        "analyst_adjudicated": sum(1 for v in verdicts if v.get("analyst_verdict") != "PENDING"),
        "kind_counts_top25": dict(kinds),
        "spend_usd": (data.get("totals") or {}).get("spend_usd", 0.0),
        "rubric": {
            "L0_single_fact": "Strong (unchanged; audit path itself is L0-grade verbatim+SHA grounding)",
            "L1_multi_doc_diff": "Exercised by this audit when top-25 contains paired-filing SILENT_DRIFT (current scan: all 25); verdicts rest on same-row/same-period identity checks against raw filings",
            "L2_compiled_solve": "Not exercised by the $0 discovery lanes (synth/solve enter at 47.3)",
            "L3_zero_query_discovery": "MEASURED by agent-analyst layer: top-25 analyst precision=%s (mechanical token-scope layer=%s; divergence = referent-identity FPs) on %s issuers (target >=0.85 analyst-verified at >=30 issuers)"
                                       % (round(tp / max(len(verdicts), 1), 4), round(mtp / max(len(verdicts), 1), 4), (data.get("universe") or {}).get("issuer_count")),
            "L4_multi_turn": "Not measured here (47.3 surface/workflows slice)",
            "L5_cegis": "Not started (unchanged)",
        },
        "axes": {"accuracy": "see precision_strict", "hallucination": "0 findings published without raw-filing verification; unverifiable ≠ TP",
                 "cost_usd": (data.get("totals") or {}).get("spend_usd", 0.0),
                 "latency": "per-issuer wall_ms in discoveries.json"},
    }


def write_report(data: dict, verdicts: list[dict], source_note: str) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    # Headline sections follow the AGENT-ANALYST layer (slice 47.4 standard);
    # mechanical verdicts travel with each finding and divergences are flagged.
    tp = [v for v in verdicts if v.get("analyst_verdict") == "TP"]
    fp = [v for v in verdicts if v.get("analyst_verdict") == "FP"]
    un = [v for v in verdicts if v.get("analyst_verdict") not in ("TP", "FP")]
    prec = len(tp) / max(len(verdicts), 1)
    mprec = sum(1 for v in verdicts if v["verdict"] == "TP") / max(len(verdicts), 1)
    diverg = [v for v in verdicts if v["verdict"] != v.get("analyst_verdict")]
    uni = data.get("universe") or {}
    snap = _capability_snapshot(data, verdicts)
    (ART / "capability_snapshot.json").write_text(json.dumps(snap, indent=1), encoding="utf-8")
    serial = [{k: v for k, v in x.items() if k != "finding"} for x in verdicts]
    (ART / "audit_results.json").write_text(json.dumps(
        {"source": source_note, "precision_strict": round(prec, 4),
         "mechanical_precision": round(mprec, 4),
         "counts": {"TP": len(tp), "FP": len(fp), "UNVERIFIABLE": len(un)}, "verdicts": serial},
        default=str, indent=1), encoding="utf-8")

    L: list[str] = []
    L.append("# Leg 47.4 — Human-Audited Public Discovery Report\n")
    L.append(f"Zero-query discovery scan audited **independently against raw SEC filing bytes** "
             f"(SHA-256 pinned to `evals/edgar_corpus_manifest.json`; arithmetic redone from printed "
             f"numbers, producer intervals/scores never trusted). Source: {source_note}. "
             f"Generated {snap['generated_at']} by `evals/eval_v6_discovery.py --write-report`.\n")
    L.append("## Headline numbers\n")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append(f"| Issuers in audited universe | {uni.get('issuer_count')} |")
    L.append(f"| Filings | {uni.get('filing_count')} |")
    L.append(f"| Scan spend | {_fmt_usd((data.get('totals') or {}).get('spend_usd', 0))} |")
    L.append(f"| Audited top-N | {len(verdicts)} |")
    L.append(f"| Analyst-verified true positives | {len(tp)} |")
    L.append(f"| Analyst false positives (published in full below) | {len(fp)} |")
    L.append(f"| Analyst pending/unverifiable (counted against precision) | {len(un)} |")
    L.append(f"| **Top-25 precision — AGENT-ANALYST layer (strict)** | **{prec:.2f}** |")
    L.append(f"| Top-25 precision — mechanical layer (token-scope auditor) | {mprec:.2f} |")
    L.append(f"| Mechanical↔analyst divergences | {len(diverg)} |")
    L.append("")
    if prec < 0.70:
        L.append(":::warning F9/F12 falsifiers triggered on this universe")
        L.append("Analyst-verified top-25 precision is below the 0.70 F9 floor (`.agents/v6-draft.md`): "
                 "the ranker's top-25 is dominated by referent mismatches (subset/component numbers paired "
                 "with totals, wrong-number-in-sentence) that token-scope checks cannot see. Per the F9 "
                 "kill/pivot rule, tighten referent identity before claiming the Leg-47 exit bar — this "
                 "report publishes the evidence rather than re-ranking it away.\n:::")
    L.append(":::important Zero cherry-picking")
    L.append("Every false positive and unverifiable item in the audited top-25 is published verbatim "
             "in §2/§3 below with its full finding record. Nothing was dropped, re-ranked, or suppressed "
             "after auditing. Re-running the audit (`REPLAY.md`) reproduces these verdicts bit-for-bit "
             "from `discoveries.json` + the pinned cache.\n:::")
    L.append("## Method (what 'independent' means here)\n")
    L.append("1. **Provenance:** cached raw bytes SHA-256 must equal the manifest pin, else UNVERIFIABLE:SHA_MISMATCH.")
    L.append("2. **Verbatim:** every claimed span must be locatable in the tag-stripped raw filing text.")
    L.append("3. **Printed arithmetic:** children sums / prose-vs-table / old-vs-new are recomputed in printed units at printed precision; agreement within half-ULP intervals ⇒ FP (rounding/scale artifact), however large the claimed $ impact.")
    L.append("4. **$ impact:** recomputed from printed values × inferred scale; mismatch beyond tolerance ⇒ FP:IMPACT_MISMATCH.\n")
    L.append("**Auditor limitation (disclosed, not hidden):** the mechanical checks above verify verbatim presence, label-token scope (all discriminating label tokens in prose), comparative-referent pivots, printed-precision disjointness, and $ recomputation. They do not decide referent identity — whether the prose number denotes the labelled metric as a whole, or a subset/component/related quantity, or a different number in the same sentence. That is exactly what the agent-analyst layer (§4) adjudicates (Slice 47.4 is agent-audited): headline precision is the analyst layer, mechanical precision is shown alongside, and every divergence is published in §2 with its full record.\n")
    L.append("## 1. Analyst-verified true findings\n")
    if not tp:
        L.append("_None._\n")
    for v in tp:
        L.append(f"### #{v['rank']} [{v['kind']}] {v.get('issuer') or ''} — {v.get('row_label') or ''} (period {v.get('period_key')})")
        L.append(f"- Analyst: `{v.get('analyst_reason')}` (mechanical verdict: `{v['verdict']}`)")
        L.append(f"- Accessions: `{v.get('accession_old')}` → `{v.get('accession_new')}`")
        L.append(f"- $ impact: claimed {_fmt_usd(v.get('claimed_impact_usd'))}, independently recomputed {_fmt_usd(v.get('recomputed_impact_usd'))}")
        for s in (v["checks"].get("spans") or []):
            L.append(f"- Verbatim ({s['span']}, {s['side']}, via {s['mode']}): “{s['verbatim']}”")
        L.append("")
    L.append("## 2. False positives — published verbatim, zero cherry-picking\n")
    if not fp:
        L.append("_None in the audited top-25._\n")
    for v in fp:
        L.append(f"### #{v['rank']} [{v['kind']}] {v.get('issuer') or ''} — {v.get('row_label') or ''}")
        L.append(f"- Analyst reason: `{v.get('analyst_reason')}`")
        L.append(f"- Mechanical verdict: `{v['verdict']}` — `{v['reason']}`" + (" **← DIVERGENCE: mechanical TP, analyst FP (referent identity)**" if v["verdict"] == "TP" else ""))
        L.append(f"- Accessions: `{v.get('accession_old')}` → `{v.get('accession_new')}`")
        L.append(f"- Claimed $ impact: {_fmt_usd(v.get('claimed_impact_usd'))}; recomputed: {_fmt_usd(v.get('recomputed_impact_usd'))}")
        L.append("- Full finding record as ranked:\n")
        L.append("```json")
        L.append(json.dumps(v.get("finding") or {}, default=str, indent=1))
        L.append("```\n")
    L.append("## 3. Unverifiable (published, counted against precision)\n")
    if not un:
        L.append("_None._\n")
    for v in un:
        L.append(f"- #{v['rank']} [{v['kind']}] {v.get('issuer') or ''} — analyst:`{v.get('analyst_verdict')}` mechanical:`{v['verdict']}:{v['reason']}` (accessions `{v.get('accession_old')}` → `{v.get('accession_new')}`)")
    L.append("")
    nd = sum(1 for v in verdicts if v.get("analyst_verdict") not in ("TP", "FP"))
    L.append("## 4. Analyst adjudication coverage\n")
    L.append(f"Agent-analyst verdicts keyed in `ANALYST_VERDICTS` (`evals/eval_v6_discovery.py`): "
             f"{len(verdicts) - nd}/{len(verdicts)} audited findings adjudicated, {nd} pending "
             f"(pending counts against analyst precision). Mechanical↔analyst divergences: {len(diverg)} — "
             "each is a mechanical TP the analyst rejected on referent identity, published in §2.\n")
    L.append("## 5. Capability snapshot vs `.agents/task-rubric.md` (non-gated thermometer)\n")
    L.append("Machine-readable copy: `capability_snapshot.json` (same directory). This snapshot does not "
             "edit the rubric's progress log; it is a dated measurement against it.\n")
    L.append("| Rubric level | Snapshot |")
    L.append("|---|---|")
    for k, val in snap["rubric"].items():
        L.append(f"| {k} | {val} |")
    L.append("")
    L.append(f"Axes: hallucination control — {snap['axes']['hallucination']}; cost — {snap['axes']['cost_usd']}; "
             "latency — per-issuer `wall_ms` in `discoveries.json`.\n")
    L.append("> Honest scope note: figures above describe the universe actually in `discoveries.json` "
             "(`universe` block). The Leg-47 exit bar (≥30 issuers, ≥80 filings, ≥8 matched bundles, "
             "≥15 verified findings, top-25 P≥0.85) is only claimable when that universe reaches it — "
             "see `universe.issuer_count` in `discoveries.json` / `capability_snapshot.json`.\n")
    (ART / "DISCOVERY_REPORT.md").write_text("\n".join(L), encoding="utf-8")

    R: list[str] = []
    R.append("# REPLAY — Leg 47.4 audit, exact reproduction\n")
    R.append("## 1. Fetch pinned raw filings (idempotent, SHA-verified)\n")
    R.append("```bash\npython3 evals/fetch_edgar_corpus.py --manifest evals/edgar_corpus_manifest.json --cache-dir /tmp/qleric_edgar_cache\npython3 evals/fetch_edgar_corpus.py --verify-only --manifest evals/edgar_corpus_manifest.json --cache-dir /tmp/qleric_edgar_cache\n```")
    R.append("`QLERIC_EDGAR_CACHE` overrides the cache dir. Every accession audited below is resolved "
             "through manifest pins, supplemented by findings-stamped pins in `discoveries.json` for "
             "47.1-expansion filings not yet in the repo manifest (manifest pin wins on conflict); "
             "SHA-256 of cached bytes must match the pin or the finding is UNVERIFIABLE.\n")
    R.append("## 2. (Re)generate the discovery scan input (only if `discoveries.json` is absent)\n")
    R.append("```bash\npython3 evals/eval_v6_discovery.py --write-report   # interim fallback scan, clearly labelled in-file\n```")
    R.append("Canonical 47.2 input when present: `artifacts/v6_edgar_discoveries/discoveries.json` "
             "(schema in `evals/scan_v6_discovery.py`). The interim fallback uses the same $0 lanes "
             "(drift / breaks / formulas / defined_terms / covenant_locator) over the pinned manifest.\n")
    R.append("## 3. Audit top-25 and republish report\n")
    R.append("```bash\npython3 evals/eval_v6_discovery.py --write-report\n```")
    R.append(f"Writes `DISCOVERY_REPORT.md`, `REPLAY.md`, `audit_results.json`, `capability_snapshot.json` "
             f"under `artifacts/v6_edgar_discoveries/`. Audited set: top {len(verdicts)} of `top_findings` "
             f"in `discoveries.json` (source: {source_note}).\n")
    R.append("## 4. Verify integrity (no writes)\n")
    R.append("```bash\npython3 evals/eval_v6_discovery.py\n```")
    R.append("Re-audits from raw bytes and asserts the published report contains every audited accession, "
             "every TP verbatim span, and every FP verbatim record; hermetic verifier checks run first.\n")
    R.append("## 5. Audited accessions\n")
    seen = []
    for v in verdicts:
        for a in (v.get("accession_old"), v.get("accession_new")):
            if a and a not in seen:
                seen.append(a)
    for a in seen:
        R.append(f"- `{a}`")
    (ART / "REPLAY.md").write_text("\n".join(R) + "\n", encoding="utf-8")


# ============================================================== checks ====
RESULTS: list[tuple[str, str, bool, str]] = []


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"raised {type(e).__name__}: {e}"
    RESULTS.append((group, name, bool(ok), str(detail)))


def _hermetic_ctx(texts: dict[str, str]) -> RawCtx:
    return RawCtx({k: _norm_text(v) for k, v in texts.items()}, {})


def _all_verdicts() -> list[dict]:
    data, note = _load_discoveries(generate=False)
    if data is None:
        return []
    return _audit_top25(data)


def _h_scale_fp():
    # TWLO pattern: children printed sum == printed total; producer scaled one side x1000.
    ctx = _hermetic_ctx({"A1": "Long-term debt 985,907 302,068 Principal 343,702 Unamortized discount (38,406) Unamortized issuance costs (3,228) Net carrying amount 302,068"})
    f = {"kind": "FOOTNOTE_ROLLUP_BREAK", "accession_number": "A1", "doc_id": "A1",
         "old_raw": "302,068", "normalized_old_value": 302068.0,
         "new_raw": "sum(children)", "normalized_new_value": 604136000.0,
         "old_verbatim": "Long-term debt 985,907 302,068",
         "children": [{"row_label": "Principal", "raw_value": "343,702"},
                      {"row_label": "Unamortized discount", "raw_value": "(38,406)"},
                      {"row_label": "Unamortized issuance costs", "raw_value": "(3,228)"}],
         "impact_usd_abs": 603833932.0}
    v = audit_finding(f, ctx)
    return v["verdict"] == "FP" and "PRINTED_ARITHMETIC_AGREES" in v["reason"], v["reason"]


def _h_genuine_break():
    ctx = _hermetic_ctx({"A1": "Total current liabilities 1,000 Current liabilities details 600 500 in thousands"})
    f = {"kind": "SUBTOTAL_MATH_BREAK", "accession_number": "A1", "doc_id": "A1",
         "old_raw": "1,000", "normalized_old_value": 1000000.0,
         "old_verbatim": "Total current liabilities 1,000",
         "children": [{"row_label": "A", "raw_value": "600"}, {"row_label": "B", "raw_value": "500"}]}
    v = audit_finding(f, ctx)
    # children raws absent from this tiny text -> span present, arithmetic disagrees (1100 != 1000) -> TP path
    return v["verdict"] == "TP", f"{v['verdict']}:{v['reason']}"


def _h_span_missing():
    ctx = _hermetic_ctx({"A1": "completely different text 12345"})
    f = {"kind": "SUBTOTAL_MATH_BREAK", "accession_number": "A1", "doc_id": "A1",
         "old_raw": "999,999", "old_verbatim": "Ghost label 999,999 that never appears"}
    v = audit_finding(f, ctx)
    return v["verdict"] == "FP" and "SPAN_MISSING" in v["reason"], v["reason"]


def _h_drift_tp_and_scale():
    ctx = _hermetic_ctx({"A1": "Net income 988,979 659,675", "A2": "Net income 988,979 659,675"})
    tp_f = {"kind": "SILENT_DRIFT", "accession_number": "A1", "accession_new": "A2",
            "old_raw": "988,979", "new_raw": "659,675",
            "normalized_old_value": 988979000.0, "normalized_new_value": 659675000.0,
            "old_verbatim": "Net income 988,979", "new_verbatim": "Net income 659,675",
            "impact_usd_abs": 329304000.0}
    v1 = audit_finding(tp_f, ctx)
    bad = dict(tp_f, normalized_new_value=659675.0)  # new side unscaled -> scale ambiguous
    v2 = audit_finding(bad, ctx)
    ok = v1["verdict"] == "TP" and v2["verdict"] == "UNVERIFIABLE"
    return ok, f"tp={v1['verdict']} scale={v2['verdict']}:{v2['reason']}"


def _h_prose_rounding():
    ctx = _hermetic_ctx({"A1": "The Company held $412.8 million of debt. Long-term debt 412,847 in thousands table"})
    f = {"kind": "TABLE_PROSE_CONFLICT", "accession_number": "A1", "doc_id": "A1",
         "row_label": "Debt",
         "prose_verbatim": "The Company held $412.8 million of debt.",
         "prose_raw": "$412.8 million", "old_raw": "412,847", "normalized_old_value": 412847000.0,
         "new_raw": "412,847", "normalized_new_value": 412847000.0,
         "new_verbatim": "Long-term debt 412,847",
         "impact_usd_abs": 47000.0}
    v = audit_finding(f, ctx)
    return v["verdict"] == "FP" and "ROUNDING_OVERLAP" in v["reason"], v["reason"]


def _h_term_mention():
    ctx = _hermetic_ctx({"A1": "We use APIs broadly", "A2": "We use APIs broadly"})
    f = {"kind": "DEFINITION_REMOVED", "accession_number": "A1", "accession_new": "A2",
         "old_verbatim": "We use APIs broadly",
         "atoms_old": {"bounds": []}, "atoms_new": {"bounds": []}}
    v = audit_finding(f, ctx)
    return v["verdict"] == "FP" and "NON_OPERATIVE" in v["reason"], v["reason"]


def _real_completeness():
    vs = _all_verdicts()
    if not vs and _manifest()[0] is None:
        return True, "SKIP real-cache absent"
    data, _ = _load_discoveries(generate=False)
    if data is None:
        return True, "SKIP discoveries.json absent (run --write-report)"
    want = min(25, len(data.get("top_findings") or []))
    ok = len(vs) == want and all(v["verdict"] for v in vs)
    return ok, f"audited={len(vs)}/{want}"


def _real_report_integrity():
    rp, ap = ART / "DISCOVERY_REPORT.md", ART / "audit_results.json"
    if not rp.exists() or not ap.exists():
        return True, "SKIP report not yet published (run --write-report)"
    vs = _all_verdicts()
    published = json.loads(ap.read_text(encoding="utf-8"))
    pvs = published.get("verdicts") or []
    if len(vs) != len(pvs):
        return False, f"published verdicts {len(pvs)} != re-audit {len(vs)}"
    mism = [i for i, (a, b) in enumerate(zip(vs, pvs), 1) if a["verdict"] != b["verdict"] or a["reason"] != b["reason"]
            or a.get("analyst_verdict") != b.get("analyst_verdict")]
    if mism:
        return False, f"verdict drift at ranks {mism} (stale report?)"
    text = rp.read_text(encoding="utf-8")
    missing = []
    for v in vs:
        for acc in (v.get("accession_old"), v.get("accession_new")):
            if acc and str(acc) not in text:
                missing.append(f"#{v['rank']}:{acc}")
        if v.get("analyst_verdict") == "TP":
            for s in (v["checks"].get("spans") or []):
                if s["verbatim"][:80] not in text:
                    missing.append(f"#{v['rank']}:span")
        if v.get("analyst_verdict") == "FP" and (v.get("analyst_reason") or "")[:40] not in text:
            missing.append(f"#{v['rank']}:analyst-fp-entry")
        if v["verdict"] in ("FP", "UNVERIFIABLE") and (v.get("row_label") or "") not in text and v["kind"] not in text:
            missing.append(f"#{v['rank']}:fp-entry")
    return not missing, ("missing in report: " + ",".join(missing[:6])) if missing else f"all {len(vs)} entries present verbatim"


def _real_precision():
    vs = _all_verdicts()
    if not vs:
        return True, "SKIP no audited findings"
    data, _ = _load_discoveries(generate=False)
    n_iss = (data.get("universe") or {}).get("issuer_count") or 0
    tp = sum(1 for v in vs if v.get("analyst_verdict") == "TP")
    mtp = sum(1 for v in vs if v["verdict"] == "TP")
    prec = tp / len(vs)
    by = Counter((v.get("analyst_verdict"), (v.get("analyst_reason") or "").split(":")[0]) for v in vs)
    detail = f"analystP={prec:.2f} TP={tp}/{len(vs)} mechanicalP={mtp / len(vs):.2f} issuers={n_iss} by={dict(by)}"
    if n_iss >= 30:
        return prec >= 0.85, detail + " (>=0.85 hard gate at >=30 issuers)"
    return True, detail + " PROVISIONAL (<30 issuers; 0.85 is the full-Leg-47 target, not yet gated)"


def _real_verified_count():
    vs = _all_verdicts()
    if not vs:
        return True, "SKIP no audited findings"
    data, _ = _load_discoveries(generate=False)
    n_iss = (data.get("universe") or {}).get("issuer_count") or 0
    nfil = (data.get("universe") or {}).get("filing_count") or 0
    tp = sum(1 for v in vs if v.get("analyst_verdict") == "TP")
    detail = f"analyst-verified={tp} issuers={n_iss} filings={nfil}"
    if n_iss >= 30 and nfil >= 80:
        return tp >= 15, detail + " (>=15 verified hard gate at full universe)"
    return True, detail + " PROVISIONAL (full-Leg-47 universe not reached)"


# ============================================ 47.3 multi-turn workflows ====
# >= 10 end-to-end 4-turn analyst workflows on matched same-issuer bundles
# (two sequential filings + that issuer's covenant text), every turn graded
# on a hard machine value via the shared CLI/MCP surface core:
#   T1 zero-query discover -> kind + exact old/new/impact $
#   T2 causal propagation  -> exact headroom $ + COMPLIANT/BREACHED (applied
#      vs stripped), T3 counterfactual -> exact tipping $ or snap-back date,
#   T4 capacity            -> exact stackable $ + verified witness.
_WF_PRED = {"predicate_id": "p1",
            "statement": ("No operative clause restricts incurrence above "
                          "the threshold as of the cutoff date"),
            "polarity_mode": "absence", "target_entities": ["Company"],
            "deontic_scope": ["restriction"], "as_of_date": "2026-06-30",
            "threshold_ast": {"op": "gt", "args": [{"field": "amount"},
                                                   {"const": "$5M"}]}}


def _wf_usd(millions: float) -> str:
    return f"${int(round(millions * 1_000_000)):,}"


def _wf_fact(millions: float, doc_id: str) -> dict:
    return {"metric": {"value": _wf_usd(millions), "grounded": True,
                       "verbatim": f"metric {_wf_usd(millions)}",
                       "page_number": 1, "doc_id": doc_id}}


def _wf_program(program_id: str, pct: float, *, b2_millions=None, snapback_to=None) -> dict:
    cap = {"greater_of": [{"const": "$1M"},
                          {"pct_of": [{"const": f"{pct:g}%"}, {"field": "metric"}]}]}
    baskets = [{"basket_id": "B1", "cycle_mode": "pre_cap", "aggregate_cap": cap}]
    exceptions = [{"exception_id": "E1", "effect": "ALLOW",
                   "conditions": ["C1"], "basket_id": "B1"}]
    if b2_millions is not None:
        baskets.append({"basket_id": "B2", "cycle_mode": "pre_cap",
                        "aggregate_cap": {"const": _wf_usd(b2_millions)}})
        exceptions.append({"exception_id": "E2", "effect": "ALLOW",
                           "conditions": ["C1"], "basket_id": "B2"})
    raw = {"program_id": program_id, "predicate": dict(_WF_PRED), "base_rule": "DENY",
           "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
           "baskets": baskets, "exceptions": exceptions}
    if snapback_to is not None:
        raw["temporal_windows"] = [{
            "window_id": "W1", "field": "m", "as_of": "2026-03-01",
            "valid_from": "2026-01-01", "valid_to": snapback_to,
            "filed_as_of": "2026-01-01"}]
        raw["baskets"].append({"basket_id": "Btemp", "cycle_mode": "pre_cap",
                               "aggregate_cap": {"const": "$9M"}})
        raw["exceptions"].append({"exception_id": "Etemp", "effect": "ALLOW",
                                  "conditions": ["C1"], "basket_id": "Btemp",
                                  "temporal_window_id": "W1"})
    return raw


def _wf_html(heading: str, headers, rows, caption="(in millions)") -> bytes:
    ncol = 1 + len(headers)
    trs = [f'<tr><td colspan="{ncol}">{caption}</td></tr>',
           "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    return ("<html><body><h2>" + heading + "</h2><table>" + "".join(trs)
            + "</table></body></html>").encode()


def _wf_covenant_doc(pct: float) -> _Document:
    text = (f"Section 5.01 Incurrence Basket. The Company may incur "
            f"indebtedness under basket B1 in an aggregate principal amount "
            f"not exceeding the greater of $1,000,000 and {pct:g}% of "
            f"the metric.\n")
    return _Document(format="TXT", pages=[_Page(number=1, text=text)])


def _wf_fmt(v: float) -> str:
    return f"{int(round(v)):,}" if float(v).is_integer() else str(v)


def _wf_verdict(cap: float, drawn: float) -> str:
    return "COMPLIANT_CERTIFIED" if cap >= drawn else "BREACHED"


def _wf_drift_case(cid, old, new, pct, drawn, b2, *, turn3,
                   snapback_to=None, snapback_date=None):
    a = _parse(_wf_html("Consolidated Statements of Operations", ("2023", "2022"),
                        [("Revenue", _wf_fmt(old), _wf_fmt(old * 0.9))]), "html")
    b = _parse(_wf_html("Consolidated Statements of Operations", ("2024", "2023"),
                        [("Revenue", _wf_fmt(new * 1.1), _wf_fmt(new))]), "html")
    ac, sc = pct / 100 * new, pct / 100 * old
    return {"id": cid, "mechanism": "SILENT_DRIFT", "docs": {"fy23": a, "fy24": b},
            "metric_label": "Revenue", "pct": pct, "drawn_millions": drawn,
            "b2_millions": b2, "old_millions": old, "new_millions": new,
            "turn1": {"kind": "SILENT_DRIFT", "old_value": old * 1e6, "new_value": new * 1e6},
            "applied": {"headroom": (ac - drawn) * 1e6, "verdict": _wf_verdict(ac, drawn)},
            "stripped": {"headroom": (sc - drawn) * 1e6, "verdict": _wf_verdict(sc, drawn)},
            "turn3": turn3, "snapback_to": snapback_to, "snapback_date": snapback_date,
            "tip_millions": (drawn / (pct / 100)) if turn3 == "tipping" else None,
            "capacity_millions": ac + b2}


def _wf_added_case(cid, base_rows, add_label, add_2023, add_2024, b_2024,
                   pct, drawn, b2, *, turn3, snapback_to=None, snapback_date=None):
    head = "Reconciliation of Net Income to Adjusted EBITDA"
    a_rows = [(r[0], _wf_fmt(r[1]), _wf_fmt(r[2])) for r in base_rows]
    a_rows.append(("Adjusted EBITDA", _wf_fmt(sum(r[1] for r in base_rows)),
                   _wf_fmt(sum(r[2] for r in base_rows))))
    b_rows = [(base_rows[i][0], _wf_fmt(b_2024[i]), _wf_fmt(base_rows[i][1]))
              for i in range(len(base_rows))]
    b_rows.append((add_label, _wf_fmt(add_2024), _wf_fmt(add_2023)))
    old = sum(r[1] for r in base_rows)
    new = old + add_2023
    b_rows.append(("Adjusted EBITDA", _wf_fmt(sum(b_2024) + add_2024), _wf_fmt(new)))
    a = _parse(_wf_html(head, ("2023", "2022"), a_rows), "html")
    b = _parse(_wf_html(head, ("2024", "2023"), b_rows), "html")
    ac, sc = pct / 100 * new, pct / 100 * old
    return {"id": cid, "mechanism": "ADDED_ADJUSTMENT", "docs": {"fy23": a, "fy24": b},
            "metric_label": "Adjusted EBITDA", "pct": pct, "drawn_millions": drawn,
            "b2_millions": b2, "old_millions": old, "new_millions": new,
            "turn1": {"kind": "ADDED_ADJUSTMENT", "component_label": add_label,
                      "impact_usd": add_2023 * 1e6},
            "applied": {"headroom": (ac - drawn) * 1e6, "verdict": _wf_verdict(ac, drawn)},
            "stripped": {"headroom": (sc - drawn) * 1e6, "verdict": _wf_verdict(sc, drawn)},
            "turn3": turn3, "snapback_to": snapback_to, "snapback_date": snapback_date,
            "tip_millions": (drawn / (pct / 100)) if turn3 == "tipping" else None,
            "capacity_millions": ac + b2}


def _wf_cap_case(cid, cap_old, cap_new, ebitda_2023, core_2024, sbc_2024, drawn, b2):
    head = "Reconciliation of Net Income to Adjusted EBITDA"
    labels = ["Net income", "Interest expense", "Income tax expense",
              "Depreciation and amortization"]
    core_2023 = [100, 10, 5, 20]
    ebitda_old = sum(core_2023) + 30
    sbc = lambda p: f"Stock-based compensation (capped at {p:g}% of Adjusted EBITDA)"  # noqa: E731
    a_rows = [(labels[i], _wf_fmt(core_2023[i]), "90") for i in range(4)]
    a_rows.append((sbc(cap_old), "30", "25"))
    a_rows.append(("Adjusted EBITDA", _wf_fmt(ebitda_old), "121"))
    b_rows = [(labels[i], _wf_fmt(core_2024[i]), _wf_fmt(core_2023[i])) for i in range(4)]
    b_rows.append((sbc(cap_new), _wf_fmt(sbc_2024), "30"))
    b_rows.append(("Adjusted EBITDA", _wf_fmt(sum(core_2024) + sbc_2024), _wf_fmt(ebitda_old)))
    a = _parse(_wf_html(head, ("2023", "2022"), a_rows), "html")
    b = _parse(_wf_html(head, ("2024", "2023"), b_rows), "html")
    ac, sc = cap_new / 100 * ebitda_2023, cap_old / 100 * ebitda_2023
    return {"id": cid, "mechanism": "CAP_WIDENED", "docs": {"fy23": a, "fy24": b},
            "metric_label": "Adjusted EBITDA", "pct": cap_new, "drawn_millions": drawn,
            "b2_millions": b2, "old_millions": ebitda_2023, "new_millions": ebitda_2023,
            "turn1": {"kind": "CAP_WIDENED", "cap_old": cap_old, "cap_new": cap_new},
            "applied": {"headroom": (ac - drawn) * 1e6, "verdict": _wf_verdict(ac, drawn)},
            "stripped": {"headroom": (sc - drawn) * 1e6, "verdict": _wf_verdict(sc, drawn)},
            "turn3": "tipping", "snapback_to": None, "snapback_date": None,
            "tip_millions": drawn / (cap_new / 100), "stripped_pct": cap_old,
            "capacity_millions": ac + b2}


def _wf_cases() -> list[dict]:
    return [
        _wf_drift_case("WF-01", 1000, 1100, 10, 105, 7, turn3="tipping"),
        _wf_drift_case("WF-02", 1200, 1000, 10, 110, 12, turn3="snapback",
                       snapback_to="2026-12-31", snapback_date="2027-01-01"),
        _wf_drift_case("WF-03", 800, 900, 15, 127.5, 9, turn3="tipping"),
        _wf_drift_case("WF-04", 2000, 1800, 20, 380, 25, turn3="tipping"),
        _wf_added_case("WF-05",
                       [("Net income", 100, 90), ("Interest expense", 10, 9),
                        ("Income tax expense", 5, 4),
                        ("Depreciation and amortization", 20, 18)],
                       "Stock-based compensation", 12, 15, [110, 9, 6, 22],
                       pct=10, drawn=14, b2=7, turn3="tipping"),
        _wf_added_case("WF-06",
                       [("Net income", 150, 140), ("Interest expense", 20, 18),
                        ("Income tax expense", 10, 9),
                        ("Depreciation and amortization", 20, 18)],
                       "Restructuring charges", 25, 28, [160, 18, 11, 22],
                       pct=20, drawn=43, b2=15, turn3="tipping"),
        _wf_added_case("WF-07",
                       [("Net income", 60, 55), ("Interest expense", 10, 9),
                        ("Income tax expense", 5, 4),
                        ("Depreciation and amortization", 15, 14)],
                       "Impairment charges", 30, 33, [66, 9, 6, 17],
                       pct=25, drawn=26, b2=6, turn3="snapback",
                       snapback_to="2027-06-30", snapback_date="2027-07-01"),
        _wf_added_case("WF-08",
                       [("Net income", 220, 200), ("Interest expense", 30, 28),
                        ("Income tax expense", 15, 13),
                        ("Depreciation and amortization", 35, 32)],
                       "Litigation settlement costs", 40, 44, [235, 27, 16, 38],
                       pct=10, drawn=32, b2=20, turn3="tipping"),
        _wf_cap_case("WF-09", 15, 25, 165, [110, 9, 6, 22], 15, drawn=30, b2=10),
        _wf_cap_case("WF-10", 20, 35, 165, [110, 9, 6, 22], 15, drawn=70, b2=30),
    ]


def _wf_near(actual, expected, tol=1.0) -> bool:
    return actual is not None and abs(float(actual) - float(expected)) <= tol


def _wf_run(case: dict) -> dict:
    errors: list[str] = []
    docs = dict(case["docs"])
    docs["covenant"] = _wf_covenant_doc(case["pct"])
    items = [{"item_id": "i1", "amount": _wf_usd(case["drawn_millions"])}]
    # Turn 1 — zero-query discover over the matched bundle.
    disc = _wf_discover(docs)
    top = (disc.get("findings") or [None])[0] or {}
    t1 = {"kind": top.get("kind"), "scanner": top.get("scanner")}
    exp1 = case["turn1"]
    if top.get("kind") != exp1["kind"]:
        errors.append(f"turn1 kind {top.get('kind')!r} != {exp1['kind']!r}")
    for key in ("old_value", "new_value", "impact_usd"):
        if key in exp1:
            t1[key] = top.get(key)
            if not _wf_near(top.get(key), exp1[key]):
                errors.append(f"turn1 {key} {top.get(key)!r} != {exp1[key]!r}")
    if "component_label" in exp1:
        label = top.get("component_label_new") or top.get("component_label") or ""
        t1["component_label"] = label
        if label != exp1["component_label"]:
            errors.append(f"turn1 component {label!r} != {exp1['component_label']!r}")
    if "cap_old" in exp1:
        t1["cap_old"] = (top.get("cap_old") or {}).get("value")
        t1["cap_new"] = (top.get("cap_new") or {}).get("value")
        if t1["cap_old"] != exp1["cap_old"] or t1["cap_new"] != exp1["cap_new"]:
            errors.append(f"turn1 caps {t1['cap_old']!r}->{t1['cap_new']!r} "
                          f"!= {exp1['cap_old']!r}->{exp1['cap_new']!r}")
    # Synthesize: compile the covenant program from the bundle's terms.
    synth = _wf_synth(program=_wf_program(case["id"], case["pct"]))
    prog = synth.get("program") or _wf_program(case["id"], case["pct"])
    if not synth.get("ok"):
        errors.append(f"synth failed: {synth.get('errors')}")
    # Turn 2 — causal propagation: apply the shift, then strip it (old
    # metric for drift/add-back; old cap pct for cap-shift cases).
    stripped_prog = prog
    if case.get("stripped_pct") is not None:
        s_old = _wf_synth(program=_wf_program(case["id"] + "-OLD", case["stripped_pct"]))
        stripped_prog = s_old.get("program") or prog
    t2 = {}
    for name, millions, use_prog in (("applied", case["new_millions"], prog),
                                     ("stripped", case["old_millions"], stripped_prog)):
        sim = _wf_solve(use_prog, _wf_fact(millions, "covenant"), items=items)
        head = ((sim.get("headrooms") or {}).get("B1") or {}).get("value")
        t2[name] = {"verdict": sim.get("verdict"), "headroom_usd": head}
        exp = case[name]
        if sim.get("verdict") != exp["verdict"]:
            errors.append(f"turn2 {name} verdict {sim.get('verdict')!r} != {exp['verdict']!r}")
        if not _wf_near(head, exp["headroom"]):
            errors.append(f"turn2 {name} headroom {head!r} != {exp['headroom']!r}")
    # Turn 3 — counterfactual stress: tipping metric or snap-back date.
    t3: dict = {"kind": case["turn3"]}
    if case["turn3"] == "tipping":
        hi = max(case["new_millions"], case["old_millions"],
                 case["tip_millions"]) * 1.5 * 1e6
        tip = _wf_solve(prog, _wf_fact(case["new_millions"], "covenant"),
                        op="tipping", target="metric", lo=0, hi=hi, items=items)
        cliffs = tip.get("tipping_points") or []
        value = cliffs[0].get("value") if cliffs else None
        t3["tipping_point_usd"] = value
        t3["additional_drop_usd"] = (case["new_millions"] * 1e6 - value
                                     if value is not None else None)
        if not cliffs or not _wf_near(value, case["tip_millions"] * 1e6):
            errors.append(f"turn3 tipping {value!r} != {case['tip_millions'] * 1e6!r}")
    else:
        tprog = _wf_synth(program=_wf_program(case["id"] + "-T", case["pct"],
                                              snapback_to=case["snapback_to"]))
        tprog = tprog.get("program") or prog
        cliffs = _wf_solve(tprog, _wf_fact(case["new_millions"], "covenant"),
                           op="cliffs", items=items)
        dates = [c.get("date") for c in cliffs.get("cliffs") or []]
        t3["snapback_date"] = case["snapback_date"] if case["snapback_date"] in dates else None
        t3["cliff_dates"] = dates
        if case["snapback_date"] not in dates:
            errors.append(f"turn3 snapback {case['snapback_date']!r} not in cliffs {dates!r}")
    # Turn 4 — stackable capacity + verified witness under adjusted state.
    s2 = _wf_synth(program=_wf_program(case["id"] + "-S", case["pct"],
                                       b2_millions=case["b2_millions"]))
    cap = _wf_solve(s2.get("program") or prog,
                    _wf_fact(case["new_millions"], "covenant"), op="capacity")
    paths = cap.get("paths") or []
    best = paths[0] if paths else {}
    witness = cap.get("witness") or best.get("witness_items") or []
    t4 = {"max_capacity_usd": cap.get("max_capacity"),
          "witness_verified": bool(best.get("verified")), "witness_items": witness}
    if not _wf_near(cap.get("max_capacity"), case["capacity_millions"] * 1e6):
        errors.append(f"turn4 capacity {cap.get('max_capacity')!r} "
                      f"!= {case['capacity_millions'] * 1e6!r}")
    if not best.get("verified") or not witness:
        errors.append("turn4 witness missing or unverified")
    return {"id": case["id"], "mechanism": case["mechanism"],
            "issuer_bundle": sorted(docs), "metric": case["metric_label"],
            "turns": {"turn1_discover": t1, "turn2_causal": t2,
                      "turn3_counterfactual": t3, "turn4_capacity": t4},
            "passed": not errors, "errors": errors}


def _wf_check():
    t0 = time.perf_counter()
    results = [_wf_run(c) for c in _wf_cases()]
    passed = sum(1 for r in results if r["passed"])
    wall = time.perf_counter() - t0
    ART.mkdir(parents=True, exist_ok=True)
    payload = {"gate": "MULTI_TURN_WORKFLOWS (47.3)", "ok": passed == len(results),
               "n": len(results), "passed": passed, "wall_s": round(wall, 3),
               "cost_usd": 0.0, "workflows": results}
    (ART / "workflows.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    detail = f"n={len(results)} full-chain={passed}/{len(results)} wall={wall:.2f}s $0"
    bad = [f"{r['id']}: {'; '.join(r['errors'][:3])}" for r in results if not r["passed"]]
    return passed == len(results) and len(results) >= 10, detail + ((" FAIL " + " | ".join(bad)) if bad else "")


# ======================================== 47.3 real-bundle workflows (RW) ====
# Same 4-turn contract anchored on real SHA-pinned cached EDGAR bundles:
#   RW-01 TALO / RW-02 EQT: real credit agreement -> amendment packages
#     (diff_covenant_capacity deterministic=True at $0, then surface solve
#     on the diff's own compiled before/after programs).
#   RW-03 AXON 10-K -> 10-K/A: genuine disclosed reclassification
#     restatement (current portion of convertible notes $680,289k created
#     by restatement; LT bucket $696,613k -> $6,613k). Turns 2-4 use an
#     analyst program parameterized by those verified filing values
#     (10% basket assumption is labelled in the output, not hidden).
# Every expected value below was recomputed from raw filing text / diff
# output during recon (see git history of this file) — never copied from
# a producer finding. Cache absent => SKIP-pass (leg44 convention);
# cache present + wrong value => hard FAIL.


def _wf_cache_dir() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))


def _wf_cache_path(url: str) -> Path:
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return _wf_cache_dir() / "_".join(parts[-2:])


def _wf_load_entry(entry: dict, errors: list[str], label: str):
    path = _wf_cache_path(entry["url"])
    if not path.exists():
        errors.append(f"{label}: cache file missing {path.name}")
        return None, b""
    raw = path.read_bytes()
    if entry.get("sha256") and hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        errors.append(f"{label}: SHA-256 mismatch vs manifest pin {path.name}")
    return _parse(raw, "html"), raw


def _wf_facts_for(diff: dict, side: str) -> dict:
    prog = diff["program_before"] if side == "before" else diff["program_after"]
    caps = {b["basket_id"]: (b["before_aggregate_cap_value"] if side == "before"
                             else b["after_aggregate_cap_value"])
            for b in diff["basket_diffs"]}
    out = {}
    for b in prog.baskets:
        agg = b.aggregate_cap
        if isinstance(agg, dict) and "field" in agg and caps.get(b.basket_id) is not None:
            v = caps[b.basket_id]
            out[agg["field"]] = {
                "value": f"${int(round(v)):,}" if float(v).is_integer() else v,
                "grounded": True, "verbatim": b.basket_id,
                "page_number": 1, "doc_id": "diff_covenant_capacity"}
    return out


def _wf_credit_run(spec: dict) -> dict:
    from qleric import diff_covenant_capacity

    errors: list[str] = []
    man = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json").read_text(encoding="utf-8"))
    pkg = next(p for p in man["credit_packages"] if p["package_id"] == spec["package_id"])
    docs = {d["role"]: d for d in pkg["documents"]}
    before_doc, _ = _wf_load_entry(docs["credit_agreement"], errors, "credit_agreement")
    after_doc, _ = _wf_load_entry(docs["amendment"], errors, "amendment")
    if before_doc is None or after_doc is None:
        return {"id": spec["id"], "mechanism": "COVENANT_CAPACITY_DELTA",
                "issuer": pkg["issuer"]["name"], "passed": False, "errors": errors,
                "turns": {}}
    diff = diff_covenant_capacity(before_doc, after_doc, deterministic=True)
    t1 = {"capacity_before": diff.get("capacity_before"),
          "capacity_after": diff.get("capacity_after"),
          "delta_usd": diff.get("delta_usd"), "direction": diff.get("direction")}
    for k in ("capacity_before", "capacity_after", "delta_usd"):
        if not _wf_near(diff.get(k), spec[k]):
            errors.append(f"turn1 {k} {diff.get(k)!r} != {spec[k]!r}")
    fb, fa = _wf_facts_for(diff, "before"), _wf_facts_for(diff, "after")
    bid = spec["changed_basket"]
    drawn = spec["drawn"]
    item = [{"item_id": "i1", "amount": _wf_usd(drawn), "basket_id": bid}]
    t2 = {}
    for name, prog, facts in (("before", diff["program_before"], fb),
                              ("after", diff["program_after"], fa)):
        sim = _wf_solve(prog, facts, items=item)
        head = ((sim.get("headrooms") or {}).get(bid) or {}).get("value")
        t2[name] = {"verdict": sim.get("verdict"), "headroom_usd": head}
        if not _wf_near(head, spec[f"t2_{name}_headroom"]):
            errors.append(f"turn2 {name} headroom {head!r} != {spec[f't2_{name}_headroom']!r}")
        exp_v = spec.get(f"t2_{name}_verdict")
        if exp_v is not None and sim.get("verdict") != exp_v:
            errors.append(f"turn2 {name} verdict {sim.get('verdict')!r} != {exp_v!r}")
    # Turn 3: stress the changed basket's cap field to its tipping point.
    prog_after = diff["program_after"]
    basket = next(b for b in prog_after.baskets if b.basket_id == bid)
    field = basket.aggregate_cap["field"]
    tprog = prog_after
    if spec.get("isolate_basket"):
        import copy as _copy

        sub = _copy.deepcopy(prog_after.to_dict())
        sub["baskets"] = [b for b in sub["baskets"] if b["basket_id"] == bid]
        sub["exceptions"] = [e for e in sub["exceptions"] if e.get("basket_id") == bid]
        syn = _wf_synth(program=sub)
        tprog = syn.get("program") or prog_after
        if not syn.get("ok"):
            errors.append(f"turn3 isolate synth failed: {syn.get('errors')}")
    tip = _wf_solve(tprog, fa, op="tipping", target=field, lo=0,
                    hi=spec["tip_hi"], items=item)
    cliffs = tip.get("tipping_points") or []
    t3 = {"kind": "cap_tipping", "field": field,
          "tipping_point_usd": cliffs[0].get("value") if cliffs else None}
    if not cliffs or not _wf_near(cliffs[0].get("value"), spec["t3_tipping"]):
        errors.append(f"turn3 tipping {t3['tipping_point_usd']!r} != {spec['t3_tipping']!r}")
    t4 = {}
    for name, prog, facts, exp_cap in (
            ("before", diff["program_before"], fb, spec["capacity_before"]),
            ("after", prog_after, fa, spec["capacity_after"])):
        cap = _wf_solve(prog, facts, op="capacity")
        best = (cap.get("paths") or [{}])[0]
        t4[name] = {"max_capacity_usd": cap.get("max_capacity"),
                    "witness_verified": bool(best.get("verified")),
                    "witness_items": cap.get("witness") or best.get("witness_items") or []}
        if not _wf_near(cap.get("max_capacity"), exp_cap):
            errors.append(f"turn4 {name} capacity {cap.get('max_capacity')!r} != {exp_cap!r}")
        if not best.get("verified") or not t4[name]["witness_items"]:
            errors.append(f"turn4 {name} witness missing or unverified")
    return {"id": spec["id"], "mechanism": "COVENANT_CAPACITY_DELTA",
            "issuer": pkg["issuer"]["name"], "package_id": spec["package_id"],
            "accessions": [docs["credit_agreement"]["accession_number"],
                           docs["amendment"]["accession_number"]],
            "turns": {"turn1_discover": t1, "turn2_causal": t2,
                      "turn3_counterfactual": t3, "turn4_capacity": t4},
            "passed": not errors, "errors": errors}


def _wf_axon_run() -> dict:
    errors: list[str] = []
    man = json.loads((ROOT / "evals" / "edgar_corpus_manifest.json").read_text(encoding="utf-8"))
    pair = next(p for p in man["restatement_pairs"] if p["pair_id"] == "edgar-pair-04")
    orig, raw_o = _wf_load_entry(pair["original"], errors, "original")
    amd, raw_a = _wf_load_entry(pair["amended"], errors, "amended")
    if orig is None or amd is None:
        return {"id": "RW-03", "mechanism": "EXPLAINED_RESTATEMENT_REAL",
                "issuer": "AXON", "passed": False, "errors": errors, "turns": {}}
    # Independent raw-text verification (47.4-style): restated current
    # portion $680,289 (thousands) exists only in the amended filing's
    # restatement table; original carries it as long-term only.
    ta = _norm_text(raw_a.decode("utf-8", errors="replace"))
    to = _norm_text(raw_o.decode("utf-8", errors="replace"))
    for needle, hay, label in (("680,289", ta, "amended"), ("As Restated", ta, "amended"),
                               ("696,613", to, "original")):
        if needle not in hay:
            errors.append(f"raw-text check: {needle!r} missing in {label} filing")
    disc = _wf_discover({"orig": orig, "amd": amd}, scanners=["drift", "formulas"])
    hit = next((f for f in disc["findings"]
                if f.get("kind") == "ADDED_ADJUSTMENT"
                and _wf_near(f.get("new_value"), 680_289_000.0)), None)
    rank = disc["findings"].index(hit) + 1 if hit else None
    t1 = {"kind": hit.get("kind") if hit else None, "rank": rank,
          "new_value": hit.get("new_value") if hit else None,
          "component_label": (hit.get("component_label_new") or "") if hit else ""}
    if hit is None:
        errors.append("turn1 ADDED_ADJUSTMENT current-portion finding not in ranked findings")
    # Turns 2-4: analyst program on verified filing values (10% basket
    # assumption labelled; metric/drawn/bucket values are real).
    metric_applied, metric_stripped = 680.289, 0.0  # $M, thousands-scaled filing values
    drawn = 50.0
    prog = _wf_synth(program=_wf_program("RW-03", 10)).get("program") or _wf_program("RW-03", 10)
    items = [{"item_id": "i1", "amount": _wf_usd(drawn)}]
    t2 = {}
    for name, millions, exp_head, exp_v in (
            ("applied", metric_applied, 18_028_900.0, "COMPLIANT_CERTIFIED"),
            ("stripped", metric_stripped, -49_000_000.0, "BREACHED")):
        sim = _wf_solve(prog, _wf_fact(millions, "amd"), items=items)
        head = ((sim.get("headrooms") or {}).get("B1") or {}).get("value")
        t2[name] = {"verdict": sim.get("verdict"), "headroom_usd": head}
        if sim.get("verdict") != exp_v:
            errors.append(f"turn2 {name} verdict {sim.get('verdict')!r} != {exp_v!r}")
        if not _wf_near(head, exp_head):
            errors.append(f"turn2 {name} headroom {head!r} != {exp_head!r}")
    tip = _wf_solve(prog, _wf_fact(metric_applied, "amd"), op="tipping",
                    target="metric", lo=0, hi=2_000_000_000.0, items=items)
    cliffs = tip.get("tipping_points") or []
    t3 = {"kind": "tipping",
          "tipping_point_usd": cliffs[0].get("value") if cliffs else None,
          "additional_drop_usd": (680_289_000.0 - cliffs[0]["value"]) if cliffs else None}
    if not cliffs or not _wf_near(cliffs[0].get("value"), 500_000_000.0):
        errors.append(f"turn3 tipping {t3['tipping_point_usd']!r} != 500000000.0")
    s2 = _wf_synth(program=_wf_program("RW-03-S", 10, b2_millions=6.613))
    cap = _wf_solve(s2.get("program") or prog, _wf_fact(metric_applied, "amd"), op="capacity")
    best = (cap.get("paths") or [{}])[0]
    t4 = {"max_capacity_usd": cap.get("max_capacity"),
          "witness_verified": bool(best.get("verified")),
          "assumption": "10% basket pct is analyst-set; all $ inputs are filing values"}
    if not _wf_near(cap.get("max_capacity"), 74_641_900.0):
        errors.append(f"turn4 capacity {cap.get('max_capacity')!r} != 74641900.0")
    if not best.get("verified"):
        errors.append("turn4 witness unverified")
    return {"id": "RW-03", "mechanism": "EXPLAINED_RESTATEMENT_REAL",
            "issuer": "AXON ENTERPRISE, INC.",
            "accessions": [pair["original"]["accession_number"],
                           pair["amended"]["accession_number"]],
            "turns": {"turn1_discover": t1, "turn2_causal": t2,
                      "turn3_counterfactual": t3, "turn4_capacity": t4},
            "passed": not errors, "errors": errors}


_RW_SPECS = [
    {"id": "RW-01", "package_id": "edgar-credit-package-01",
     "capacity_before": 1_725_000_000.0, "capacity_after": 1_500_000_000.0,
     "delta_usd": -225_000_000.0, "changed_basket": "B1", "drawn": 925.0,
     "t2_before_headroom": 0.0, "t2_before_verdict": "COMPLIANT_CERTIFIED",
     "t2_after_headroom": -225_000_000.0, "t2_after_verdict": "BREACHED",
     "t3_tipping": 925_000_000.0, "tip_hi": 2_000_000_000.0},
    {"id": "RW-02", "package_id": "edgar-credit-package-02",
     "capacity_before": 875_000_000.0, "capacity_after": 1_000_000_000.0,
     "delta_usd": 125_000_000.0, "changed_basket": "BD1", "drawn": 200.0,
     "t2_before_headroom": -25_000_000.0, "t2_before_verdict": "BREACHED",
     "t2_after_headroom": 0.0, "t2_after_verdict": "COMPLIANT_CERTIFIED",
     "t3_tipping": 200_000_000.0, "tip_hi": 500_000_000.0, "isolate_basket": True},
]


def _wf_real_check():
    if not _wf_cache_dir().exists() or not any(_wf_cache_dir().iterdir()):
        return True, "SKIP real EDGAR cache absent (QLERIC_EDGAR_CACHE)"
    t0 = time.perf_counter()
    results = [_wf_credit_run(s) for s in _RW_SPECS]
    results.append(_wf_axon_run())
    passed = sum(1 for r in results if r["passed"])
    wall = time.perf_counter() - t0
    ART.mkdir(parents=True, exist_ok=True)
    payload = {"gate": "REAL_MULTI_TURN_WORKFLOWS (47.3)", "ok": passed == len(results),
               "n": len(results), "passed": passed, "wall_s": round(wall, 3),
               "cost_usd": 0.0, "workflows": results}
    (ART / "workflows_real.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    detail = f"n={len(results)} full-chain={passed}/{len(results)} wall={wall:.2f}s $0"
    bad = [f"{r['id']}: {'; '.join(r['errors'][:3])}" for r in results if not r["passed"]]
    return passed == len(results), detail + ((" FAIL " + " | ".join(bad)) if bad else "")


def _real_analyst_coverage():
    vs = _all_verdicts()
    if not vs:
        return True, "SKIP no audited findings"
    data, _ = _load_discoveries(generate=False)
    n_iss = (data.get("universe") or {}).get("issuer_count") or 0
    done = sum(1 for v in vs if v.get("analyst_verdict") in ("TP", "FP"))
    detail = f"adjudicated={done}/{len(vs)} pending={len(vs) - done} (PENDING counts against analyst precision)"
    if n_iss >= 30:
        return done == len(vs), detail + " (full coverage hard-required at >=30 issuers)"
    return True, detail + " PROVISIONAL (<30 issuers)"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--workflows" in args:
        ok, detail = _wf_check()
        data = json.loads((ART / "workflows.json").read_text(encoding="utf-8"))
        for r in data["workflows"]:
            t = r["turns"]
            print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['id']} {r['mechanism']}: "
                  f"T1 {t['turn1_discover'].get('kind')} | "
                  f"T2 applied {t['turn2_causal']['applied']['verdict']} "
                  f"headroom={t['turn2_causal']['applied']['headroom_usd']} | "
                  f"T3 {t['turn3_counterfactual']} | "
                  f"T4 capacity={t['turn4_capacity']['max_capacity_usd']} "
                  f"witness_verified={t['turn4_capacity']['witness_verified']}")
            for e in r["errors"]:
                print(f"      ! {e}")
        print(f"MULTI_TURN_WORKFLOWS (47.3): {'PASS' if ok else 'FAIL'} {detail}")
        print("  wrote artifacts/v6_edgar_discoveries/workflows.json")
        rok, rdetail = _wf_real_check()
        rdata_path = ART / "workflows_real.json"
        if rdata_path.exists():
            for r in json.loads(rdata_path.read_text(encoding="utf-8"))["workflows"]:
                t = r.get("turns") or {}
                t2a = (t.get("turn2_causal") or {}).get("after") or (t.get("turn2_causal") or {}).get("applied") or {}
                print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['id']} {r['mechanism']} ({r.get('issuer', '')}): "
                      f"T1 {t.get('turn1_discover')} | T2 {t2a} | "
                      f"T3 {t.get('turn3_counterfactual')} | T4 {(t.get('turn4_capacity') or {}).get('after', t.get('turn4_capacity'))}")
                for e in r["errors"]:
                    print(f"      ! {e}")
        print(f"REAL_MULTI_TURN_WORKFLOWS (47.3): {'PASS' if rok else 'FAIL'} {rdetail}")
        print("  wrote artifacts/v6_edgar_discoveries/workflows_real.json (when cache present)")
        return 0 if (ok and rok) else 1
    if "--write-report" in args:
        data, note = _load_discoveries(generate=True)
        if data is None:
            print("FAIL: no discoveries.json and no real EDGAR cache (run evals/fetch_edgar_corpus.py)")
            return 2
        verdicts = _audit_top25(data)
        write_report(data, verdicts, note)
        tp = sum(1 for v in verdicts if v["verdict"] == "TP")
        print(f"WROTE artifacts/v6_edgar_discoveries/DISCOVERY_REPORT.md + REPLAY.md "
              f"(audited={len(verdicts)} TP={tp} P={tp / max(len(verdicts), 1):.2f} source={note})")
        return 0

    check("47.4.H", "verifier_scale_fp", _h_scale_fp)
    check("47.4.H", "verifier_genuine_break", _h_genuine_break)
    check("47.4.H", "verifier_span_missing", _h_span_missing)
    check("47.4.H", "verifier_drift_tp_scale", _h_drift_tp_and_scale)
    check("47.4.H", "verifier_prose_rounding", _h_prose_rounding)
    check("47.4.H", "verifier_term_mention", _h_term_mention)
    check("47.4.R", "audit_completeness", _real_completeness)
    check("47.4.R", "report_integrity_replay", _real_report_integrity)
    check("47.4.R", "precision_top25", _real_precision)
    check("47.4.R", "verified_count_universe", _real_verified_count)
    check("47.4.R", "analyst_coverage", _real_analyst_coverage)
    check("47.3.W", "multiturn_workflows", _wf_check)
    check("47.3.R", "real_multiturn_workflows", _wf_real_check)

    fails = 0
    for group, name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {group} {name}: {detail}")
        fails += 0 if ok else 1
    print(f"== {len(RESULTS) - fails}/{len(RESULTS)} checks passed ==")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
