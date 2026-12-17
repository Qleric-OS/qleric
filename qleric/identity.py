"""Seam 1 — semantic table identity (Leg 48.2).

Assigns one canonical ``statement_type`` per table (``income_statement``,
``balance_sheet``, ``cash_flow``, ``equity_rollforward``, ``sbc_footnote``,
``debt_maturity``, ``segment_breakdown``, ``nongaap_reconciliation``,
``other``) so a shared row label (HOOD income vs SBC footnote) can never
silently pair cross-table. Keyless ($0): deterministic heading/title/
section rules, then row fingerprints. Optional LLM path: one batched
call per filing, per-table keyless fallback on any failure. Guards
(:func:`pair_blocked_by_identity`) refuse cross-type, cross-duration
(``3M`` vs ``FY``) and future-period pairings in ``tables/drift.py``.
"""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "STATEMENT_TYPES", "classify_evidence", "classify_table",
    "classify_tables", "table_signatures", "duration_of", "period_year",
    "pair_blocked_by_identity", "disambiguate_renames", "nonfinancial_gate",
    "CANONICAL_METRICS", "METRIC_FIELD_ALIASES", "canonical_metric",
    "claim_duration",
]

STATEMENT_TYPES = (
    "income_statement", "balance_sheet", "cash_flow", "equity_rollforward",
    "sbc_footnote", "debt_maturity", "segment_breakdown",
    "nongaap_reconciliation", "other",
)
_TYPES = frozenset(STATEMENT_TYPES)

_WS = re.compile(r"\s+")
_YEAR_RE = re.compile(r"^(?:\(?\s*)(19|20)\d{2}\)?\s*$")
_PERIOD_YEAR_RE = re.compile(r"(19|20)\d{2}")
_DUR_RES = (
    ("9M", re.compile(r"(?i)\b(?:nine|9)\s*months?\b|\b39\s*weeks?\b")),
    ("6M", re.compile(r"(?i)\b(?:six|6)\s*months?\b|\b26\s*weeks?\b")),
    ("3M", re.compile(r"(?i)\b(?:three|3)\s*months?\b|\b1[23]\s*weeks?\b")),
    ("FY", re.compile(r"(?i)\b(?:twelve|12)\s*months?\b|\byears?\b|\bfiscal\b|\bfull\s+year\b|\bannual\b|\b5[23]\s*weeks?\b")),
)

# Heading/title rules, most-specific first (footnote headings beat row fingerprints).
_HEADING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (t, re.compile(p)) for t, p in (
        ("sbc_footnote", r"(?i)stock[- ]based compensation|share[- ]based (?:compensation|payment)|stock compensation|employee stock (?:purchase|option)|sbc\b"),
        ("debt_maturity", r"(?i)maturit\w* of (?:long[- ]term )?debt|debt maturit|principal maturit|scheduled (?:debt )?maturit|maturities of (?:long[- ]term )?debt"),
        ("nongaap_reconciliation", r"(?i)non[- ]gaap|reconciliation of (?:net income|adjusted|.*ebitda)"),
        ("equity_rollforward", r"(?i)changes in (?:stockholders|shareholders|members|equity)|statement of changes in .*equity|equity roll[- ]?forward"),
        ("income_statement", r"(?i)statements? of profit or loss|profit or loss and other comprehensive income"),
        ("balance_sheet", r"(?i)balance sheets?\b|statements? of financial position|financial position"),
        ("cash_flow", r"(?i)statements? of cash flows?|cash flows?\b.*(?:provided|used)"),
        ("segment_breakdown", r"(?i)segment (?:information|results|data|breakdown|reporting)|reportable segments?|business segments?"),
        ("income_statement", r"(?i)statements? of operations|income statements?|statements? of earnings|results of operations"),
    ))

_FOOTNOTE_OTHER_RE = re.compile(r"(?i)fair value (?:measurements?|hierarchy|at reporting)|(?:operating|finance) leases?\b|\bleases?\b\s*(?:note|information)|\bincome taxes\b|\bdeferred taxes\b")
_SBC_ROW_RE = re.compile(r"(?i)unrecognized (?:stock|share).*compensation|grant[- ]date fair value|aggregate intrinsic value|options outstanding|rsus?\b|psus?\b|weighted[- ]average exercise|forfeited|vested and expected to vest")
_YEAR_ROW_RE = re.compile(r"^\s*\(?(?:19|20)\d{2}\)?\s*$")


def _norm(text: Any) -> str:
    return _WS.sub(" ", str(text or "")).strip().lower()


def _labels(rows: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for r in rows or ():
        if isinstance(r, Mapping):
            out.append(_norm(r.get("label") or r.get("row_label") or ""))
        else:
            out.append(_norm(r))
    return [x for x in out if x]


def duration_of(header: str) -> str | None:
    """``3M|6M|9M|FY`` evidence in a column header, else ``None``."""
    for name, rx in _DUR_RES:
        if rx.search(header or ""):
            return name
    return None


@lru_cache(maxsize=8192)
def period_year(period_key: str) -> int | None:
    m = _PERIOD_YEAR_RE.search(period_key or "")
    return int(m.group()) if m else None


def classify_evidence(*, heading: str = "", title: str = "",
                      columns: Sequence[Any] = (),
                      row_labels: Sequence[Any] = (),
                      section_labels: Sequence[Any] = ()) -> str:
    """Keyless $0 classification from heading/title/column/row evidence."""
    head = _norm(" ".join([heading or "", title or "",
                           " ".join(_labels(section_labels))]))
    rows = _labels(row_labels)
    row_text = " | ".join(rows)
    for stype, rx in _HEADING_RULES:
        if head and rx.search(head):
            return stype
    # Footnote tables (fair-value hierarchy, leases, taxes) are "other":
    # their rows may contain "total assets" without being a balance sheet.
    if head and _FOOTNOTE_OTHER_RE.search(head):
        return "other"
    if "fair value" in row_text and "level 1" in row_text \
            and ("level 2" in row_text or "level 3" in row_text):
        return "other"
    # Row fingerprints (heading absent or uninformative).
    if sum(1 for r in rows if _SBC_ROW_RE.search(r)) >= 2:
        return "sbc_footnote"
    year_rows = sum(1 for r in rows if _YEAR_ROW_RE.match(r or ""))
    if rows and year_rows >= max(2, int(0.6 * len(rows))) and (
            "debt" in head or "principal" in row_text or "maturit" in row_text):
        return "debt_maturity"
    if "total assets" in rows:
        return "balance_sheet"
    if "net cash" in row_text and "operating activities" in row_text:
        return "cash_flow"
    if ("total stockholders" in row_text or "total shareholders" in row_text) \
            and ("issuance" in row_text or "repurchase" in row_text):
        return "equity_rollforward"
    if "segment" in row_text and ("total" in row_text or "revenue" in row_text):
        return "segment_breakdown"
    if "adjusted ebitda" in row_text and ("reconciliation" in head or "add:" in row_text):
        return "nongaap_reconciliation"
    has_rev = any("revenue" in r or "sales" in r for r in rows)
    if has_rev and any("gross profit" in r or "cost of" in r for r in rows) \
            and any("net income" in r or "operating income" in r or "net loss" in r
                    or "operating profit" in r or "profit for" in r for r in rows):
        return "income_statement"
    return "other"


def nonfinancial_gate(tbl: Mapping[str, Any]) -> str | None:
    """H1.2 structural gate reason (``toc``/``cover_address``/``signature``)
    or None. Delegates to the hierarchy implementation (lazy: no cycle)."""
    try:
        from .tables.hierarchy import nonfinancial_gate as _gate
    except Exception:
        return None
    return _gate(tbl)


def classify_table(tbl: Mapping[str, Any], *, heading: str = "") -> str:
    """Keyless type for one ``tables_to_json`` dict."""
    if nonfinancial_gate(tbl) is not None:
        return "other"
    rows = list(tbl.get("rows") or [])
    titles = [str(s.get("title") or "") for s in (tbl.get("subtables") or [])
              if isinstance(s, Mapping)]
    return classify_evidence(
        heading=heading,
        title=" ".join(titles) or str(tbl.get("continued_caption") or ""),
        columns=list(tbl.get("columns") or []),
        row_labels=[r.get("label") for r in rows if isinstance(r, Mapping)],
        section_labels=[r.get("label") for r in rows
                        if isinstance(r, Mapping) and r.get("kind") == "section"],
    )


def table_signatures(tables: Sequence[Mapping[str, Any]], doc: Any = None) -> list[dict[str, Any]]:
    """Compact per-table evidence for the batched LLM call (bounded size)."""
    headings: list[str] = []
    if doc is not None and tables:
        try:
            from .tables.hierarchy import _table_scope_fingerprint

            for i, tbl in enumerate(tables):
                try:
                    headings.append(str(_table_scope_fingerprint(tbl, doc, i).get("heading") or ""))
                except Exception:
                    headings.append("")
        except Exception:
            headings = []
    sigs: list[dict[str, Any]] = []
    for i, tbl in enumerate(tables or ()):
        rows = list(tbl.get("rows") or [])
        sigs.append({
            "index": i,
            "heading": (headings[i] if i < len(headings) else "")[:200],
            "title": " ".join(str(s.get("title") or "") for s in (tbl.get("subtables") or [])
                              if isinstance(s, Mapping))[:200],
            "columns": [str(c)[:60] for c in list(tbl.get("columns") or [])[:8]],
            "row_labels": [str(r.get("label") or "")[:80] for r in rows
                           if isinstance(r, Mapping)][:15],
            "keyless": classify_evidence(
                heading=(headings[i] if i < len(headings) else ""),
                title=" ".join(str(s.get("title") or "") for s in (tbl.get("subtables") or [])
                               if isinstance(s, Mapping)),
                columns=list(tbl.get("columns") or []),
                row_labels=[r.get("label") for r in rows if isinstance(r, Mapping)],
                section_labels=[r.get("label") for r in rows
                                if isinstance(r, Mapping) and r.get("kind") == "section"]),
        })
    return sigs


_LLM_SYSTEM = (
    "You classify financial tables. For each table index return exactly one "
    f"statement_type from {list(STATEMENT_TYPES)}. Judge by heading, title, "
    "columns and row labels together; a stock-compensation footnote is "
    "sbc_footnote even when its rows name expense lines. Return JSON only: "
    '{"labels": [{"index": 0, "statement_type": "income_statement"}]}.'
)


def _llm_labels(sigs: Sequence[Mapping[str, Any]],
                chat_fn: Callable[..., Any]) -> dict[int, str]:
    import json as _json

    user = _json.dumps({"tables": [dict(s) for s in sigs]}, ensure_ascii=False)
    out = chat_fn(_LLM_SYSTEM, user,
                  '{"labels": [{"index": 0, "statement_type": "other"}]}')
    labels: dict[int, str] = {}
    if isinstance(out, Mapping):
        for item in out.get("labels") or []:
            if not isinstance(item, Mapping):
                continue
            try:
                idx = int(item.get("index"))
            except (TypeError, ValueError):
                continue
            stype = str(item.get("statement_type") or "").strip().lower()
            if stype in _TYPES:
                labels[idx] = stype
    # Coverage guard: a partial/misaligned reply is a failed call, not evidence.
    if sigs and len(labels) < max(1, len(sigs) // 2):
        return {}
    return labels


def classify_tables(tables: Sequence[Mapping[str, Any]], doc: Any = None,
                    *, chat_fn: Callable[..., Any] | None = None) -> list[str]:
    """One type per table; ``chat_fn=None`` = keyless $0. When given, one
    batched call classifies the filing. Deterministic caption/row rules
    stay primary: the LLM only fills tables the keyless rules leave
    ``other`` (measured: LLM overrides of typed tables degrade precision).
    Any LLM failure falls back per-table to the keyless result."""
    sigs = table_signatures(tables, doc=doc)
    keyless = [str(s.get("keyless") or "other") for s in sigs]
    if chat_fn is None or not sigs:
        return keyless
    try:
        labels = _llm_labels(sigs, chat_fn)
    except Exception:
        return keyless
    return [keyless[i] if keyless[i] != "other" else labels.get(i, "other")
            for i in range(len(keyless))]


def _claim_type(claim: Any) -> str:
    if type(claim) is dict or isinstance(claim, Mapping):
        return str(claim.get("statement_type") or "other")
    return str(getattr(claim, "statement_type", "") or "other")


def _claim_header(claim: Any) -> str:
    if type(claim) is dict or isinstance(claim, Mapping):
        return str(claim.get("col_header") or "")
    return str(getattr(claim, "col_header", "") or "")


def _claim_duration(claim: Any) -> str | None:
    """Stamped vote duration wins; else the claim's own header evidence."""
    stamped = claim.get("duration") if (type(claim) is dict or isinstance(claim, Mapping)) \
        else getattr(claim, "duration", None)
    if stamped in ("3M", "6M", "9M", "FY"):
        return str(stamped)
    return duration_of(_claim_header(claim))


def _claim_filed_year(claim: Any, filed_years: Sequence[int] = ()) -> int | None:
    src = claim.get("filed_as_of") if (type(claim) is dict or isinstance(claim, Mapping)) \
        else getattr(claim, "filed_as_of", "")
    year = period_year(str(src or ""))
    if year:
        return year
    years = [int(y) for y in filed_years if y]
    return min(years) if years else None


def pair_blocked_by_identity(old_claim: Any, new_claim: Any, period_key: str,
                             filed_years: Sequence[int] = ()) -> bool:
    """Seam-1 pairing guard: types must match; period must be a real
    historical year; strict duration; non-future (maturity buckets decay)."""
    ta, tb = _claim_type(old_claim), _claim_type(new_claim)
    if ta != tb:
        return True
    # Historical-period guard: a non-date column header (lease payments,
    # fair-value captions, metric columns) is never a comparative period.
    year = period_year(period_key)
    if year is None:
        return True
    da, db = _claim_duration(old_claim), _claim_duration(new_claim)
    if da and db and da != db:
        return True
    limits = [y for y in (_claim_filed_year(old_claim, filed_years),
                          _claim_filed_year(new_claim, filed_years)) if y]
    if limits and year > min(limits):
        return True
    if ta == "debt_maturity" and limits and year >= min(limits):
        return True  # current/future maturity bucket decays; not a comparative
    if ta == "debt_maturity" or tb == "debt_maturity":
        # Bucket-year rows (LEN-style schedules): a bucket year at/after
        # its own filing year is still decaying, never a comparative.
        for c in (old_claim, new_claim):
            rk = str(c.get("row_key") or "") if (type(c) is dict or isinstance(c, Mapping)) \
                else str(getattr(c, "row_key", "") or "")
            if _YEAR_RE.match(rk.strip()):
                ry = period_year(rk)
                fy = _claim_filed_year(c, filed_years)
                if ry is not None and fy is not None and ry >= fy:
                    return True
    return False


def disambiguate_renames(candidates: Sequence[Mapping[str, Any]],
                         *, chat_fn: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    """Resolve ambiguous renamed-row candidates: keyless token containment
    (>=0.7 one-way; numeric equality alone never suffices) or one batched
    LLM verdict. Returns accepted candidates, inputs unmutated."""
    def _toks(s: Any) -> set[str]:
        return {t for t in _norm(s).split() if len(t) > 2}

    def _keyless(c: Mapping[str, Any]) -> bool:
        a, b = _toks(c.get("old_label")), _toks(c.get("new_label"))
        if not a or not b:
            return False
        return len(a & b) / min(len(a), len(b)) >= 0.7

    cands = [dict(c) for c in candidates or ()]
    verdicts = {i: _keyless(c) for i, c in enumerate(cands)}
    if chat_fn is not None and cands:
        try:
            import json as _json

            out = chat_fn(
                "Decide whether each renamed row pair names the same financial "
                "line item. Return JSON only: "
                '{"verdicts": [{"index": 0, "same_referent": true}]}.',
                _json.dumps({"candidates": cands}, ensure_ascii=False),
                '{"verdicts": [{"index": 0, "same_referent": false}]}')
            if isinstance(out, Mapping):
                for item in out.get("verdicts") or []:
                    if isinstance(item, Mapping) and "index" in item:
                        try:
                            verdicts[int(item["index"])] = bool(item.get("same_referent"))
                        except (TypeError, ValueError):
                            pass
        except Exception:
            pass
    accepted: list[dict[str, Any]] = []
    for i, c in enumerate(cands):
        if verdicts.get(i):
            c["decision"] = "same_referent"
            c["reason"] = "llm" if chat_fn is not None else "token_containment"
            accepted.append(c)
    return accepted


# ---------------------------------------------------------------------------
# H4.1 — canonical metric aliasing (additive; raw row_key never mutated)
# ---------------------------------------------------------------------------

CANONICAL_METRICS = (
    "revenue", "cost_of_revenue", "gross_profit", "operating_income",
    "interest_expense", "interest_income", "other_income_expense",
    "income_before_tax", "income_tax_expense", "net_income", "ebit",
    "ebitda", "da", "cash", "accounts_receivable", "inventory",
    "total_assets", "total_current_assets", "accounts_payable",
    "total_current_liabilities", "total_liabilities", "total_equity",
    "retained_earnings", "total_debt", "long_term_debt", "short_term_debt",
    "operating_cash_flow", "capex", "research_and_development",
    "selling_general_administrative", "diluted_shares", "eps_diluted",
)

# Program field name -> canonical concept (bind resolves exact keys first,
# then these aliases; identity fields map to themselves implicitly).
METRIC_FIELD_ALIASES: dict[str, str] = {
    "cash_and_cash_equivalents": "cash", "cash_and_equivalents": "cash",
    "total_revenue": "revenue", "total_revenues": "revenue",
    "net_revenue": "revenue", "net_revenues": "revenue",
    "total_net_revenue": "revenue", "total_net_revenues": "revenue",
    "operating_revenue": "revenue", "operating_revenues": "revenue",
    "net_sales": "revenue", "sales": "revenue",
    "cost_of_sales": "cost_of_revenue", "cost_of_goods_sold": "cost_of_revenue",
    "operating_income_loss": "operating_income",
    "income_from_operations": "operating_income",
    "income_loss_from_operations": "operating_income",
    "net_income_loss": "net_income", "net_loss": "net_income",
    "net_earnings": "net_income", "net_profit": "net_income",
    "income_tax_expense_benefit": "income_tax_expense",
    "provision_for_income_taxes": "income_tax_expense",
    "ebitda_consolidated": "ebitda", "consolidated_ebitda": "ebitda",
    "depreciation_and_amortization": "da",
    "depreciation_amortization": "da",
    "depreciation_amortization_expense": "da",
    "total_debt_borrowings": "total_debt",
    "long_term_borrowings": "long_term_debt",
    "short_term_borrowings": "short_term_debt",
    "current_borrowings": "short_term_debt",
    "non_current_borrowings": "long_term_debt",
    "profit_for_the_period": "net_income",
    "profit_for_the_year": "net_income",
    "net_cash_from_operating_activities": "operating_cash_flow",
    "net_cash_provided_by_operating_activities": "operating_cash_flow",
    "capital_expenditures": "capex",
    "weighted_average_diluted_shares": "diluted_shares",
    "diluted_eps": "eps_diluted",
    "selling_general_and_administrative": "selling_general_administrative",
    "total_stockholders_equity": "total_equity",
    "total_shareholders_equity": "total_equity",
    "accumulated_deficit": "retained_earnings",
}

_REVENUE_EXACT = frozenset({
    "revenue", "revenues", "total revenue", "total revenues", "net revenue",
    "net revenues", "total net revenue", "total net revenues", "net sales",
    "sales", "total sales", "operating revenue", "operating revenues",
    "total operating revenue", "total operating revenues",
    "total premiums earned",
    "turnover", "total turnover", "net turnover",
})
_CASH_EXACT = frozenset({
    "cash and cash equivalents", "cash and cash equivalent",
    "cash and equivalents", "cash", "cash cash equivalents",
    "cash and cash equivalents at end of period",
})


@lru_cache(maxsize=8192)
def _canon_label_str(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _canon_label(text: Any) -> str:
    return _canon_label_str(str(text or ""))


def canonical_metric(raw: Any, statement_type: str = "") -> str | None:
    """Map a raw financial label onto a canonical accounting concept.

    Additive read-only aliasing: the raw ``row_key``/``row_label`` is
    never mutated. Returns ``None`` when the label names no known
    concept (or names a look-alike that must stay distinct: deferred
    revenue/taxes, restricted cash, comprehensive income, margins,
    per-share amounts other than EPS, maturity schedules).
    """
    s = _canon_label(raw)
    if not s:
        return None
    return _canonical_for_label(s, str(statement_type or ""))


@lru_cache(maxsize=8192)
def _canonical_for_label(s: str, statement_type: str = "") -> str | None:
    # Per-share / share-count concepts first (they embed "net income").
    if "per share" in s or s.startswith("eps") or " eps" in s or s.endswith(" eps"):
        if "diluted" in s:
            return "eps_diluted"
        return None
    if "weighted average" in s and "shares" in s:
        return "diluted_shares" if "diluted" in s else None
    if ("comprehensive income" in s or "comprehensive loss" in s
            or "other comprehensive" in s):
        return None
    if "margin" in s or "percentage" in s or s.endswith(" ratio"):
        return None
    if "deferred" in s and ("revenue" in s or "tax" in s):
        return None
    if "maturit" in s and "debt" in s:
        return None
    if s in _CASH_EXACT:
        return "cash"
    if s.startswith("cash and cash equivalents") and "beginning" not in s \
            and "restricted" not in s:
        return "cash"
    if s == "restricted cash" or s.startswith("restricted cash"):
        return None
    if s == "total assets":
        return "total_assets"
    if s == "total current assets":
        return "total_current_assets"
    if s == "total current liabilities":
        return "total_current_liabilities"
    if s == "total liabilities":
        return "total_liabilities"
    if s.startswith("total ") and ("stockholders equity" in s
                                   or "shareholders equity" in s
                                   or "members equity" in s
                                   or "shareholders deficit" in s
                                   or "stockholders deficit" in s
                                   or s == "total equity"):
        return "total_equity"
    if ("retained earnings" in s or s.startswith("accumulated deficit")
            or s == "accumulated deficit"):
        return "retained_earnings"
    if s == "total debt" or s == "total borrowings" or s == "total indebtedness":
        return "total_debt"
    if s == "borrowings" and statement_type == "balance_sheet":
        return "total_debt"
    if s in ("short term debt", "short term borrowings", "current borrowings",
             "current portion of long term debt",
             "current maturities of long term debt") \
            or s.startswith("short term debt"):
        return "short_term_debt"
    if s in ("long term debt", "long term borrowings", "non current borrowings") \
            or s.startswith("long term debt"):
        return "long_term_debt"
    if "operating activities" in s and "net cash" in s:
        return "operating_cash_flow"
    if s in ("capital expenditures", "capital expenditure",
             "purchases of property and equipment",
             "payments for property and equipment"):
        return "capex"
    if s.startswith("accounts receivable") or s in (
            "trade receivables", "trade receivable"):
        return "accounts_receivable"
    if s in ("inventory", "inventories", "inventory net") \
            or s.startswith("inventories"):
        return "inventory"
    if s.startswith("accounts payable"):
        return "accounts_payable"
    if "depreciation and amortization" in s or "depreciation amortization" in s \
            or s in ("depreciation", "amortization", "depreciation expense",
                     "amortization expense"):
        return "da"
    if s in ("ebitda", "consolidated ebitda"):
        return "ebitda"
    if s == "ebit" or s.startswith("earnings before interest and taxes"):
        return "ebit"
    if s.startswith("interest expense"):
        return "interest_expense"
    if s.startswith("interest income"):
        return "interest_income"
    if s.startswith("other income") and ("expense" in s or "net" in s) \
            or s.startswith("total other income"):
        return "other_income_expense"
    if ("before income tax" in s or "before provision for income taxes" in s
            or s in ("profit before tax", "earnings before tax",
                     "income before taxes", "pretax income",
                     "income before income taxes")):
        return "income_before_tax"
    if s.startswith("income tax expense") or s.startswith("provision for income tax"):
        return "income_tax_expense"
    if "before" not in s and (s.startswith("operating income")
                              or s.startswith("income from operations")
                              or s.startswith("operating loss")
                              or s.startswith("loss from operations")
                              or s.startswith("operating profit")
                              or s.startswith("income loss from operations")):
        return "operating_income"
    if s.startswith("gross profit"):
        return "gross_profit"
    if (s.startswith("cost of revenue") or s.startswith("cost of revenues")
            or s.startswith("cost of sales") or s.startswith("cost of goods sold")
            or s.startswith("cost of services")
            or s.startswith("total cost of revenue")):
        return "cost_of_revenue"
    if s.startswith("research and development"):
        return "research_and_development"
    if s.startswith("selling general and administrative"):
        return "selling_general_administrative"
    if (s.startswith("net income") or s.startswith("net loss")
            or s.startswith("net earnings") or s.startswith("net profit")):
        return "net_income"
    if s in ("profit for the period", "profit for the year"):
        return "net_income"
    if s in _REVENUE_EXACT or s.startswith("revenue from contracts") \
            or s.startswith("revenues from contracts") \
            or s.startswith("total premiums earned"):
        return "revenue"
    return None


def claim_duration(claim: Any) -> str | None:
    """Verified duration of a claim: stamped vote wins, else header."""
    return _claim_duration(claim)
