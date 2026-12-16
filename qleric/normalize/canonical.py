"""Canonical scalar/date/money parsing shared by resolve and verify ($0, domain-free)."""
from __future__ import annotations

import re
from typing import Any


# Canonical scalar normalization for contradiction detection (Slice 7.3)
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
_MONEY_SCALAR_RE = re.compile(
    r"^\s*\$\s*([\d,]+(?:\.\d+)?)(?:\s*(thousand|million|billion|[MBK]))?\s*$", re.I
)
_PCT_SCALAR_RE = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s*(?:%|percent)\s*$", re.I)
_DUR_SCALAR_RE = re.compile(
    r"^\s*(?:([a-z]+)\s*\(\s*(\d+)\s*\)|(\d+)|([a-z]+))\s+(day|week|month|year)s?\s*$", re.I
)
_DATE_ISO_RE = re.compile(r"^\s*((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\s*$")
_DATE_MDY_RE = re.compile(r"^\s*(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})\s*$")
_DATE_MON_RE = re.compile(
    r"^\s*(?:(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?([A-Za-z]+)\.?\s*,?\s*(\d{4})|"
    r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4}))\s*$",
    re.I,
)
_NUM_UNIT_RE = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s+([A-Za-z][A-Za-z /\-]{1,40})\s*$")
_STR_STOP = frozenset({"the", "of", "state", "commonwealth", "province", "republic"})

_INLINE_MONEY_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)(?:\s*(thousand|million|billion))?", re.I)
_INLINE_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\b", re.I)
_INLINE_DUR_RE = re.compile(
    r"\b(?:(?:[a-z]+\s*\(\s*(\d+)\s*\)|(\d+)|(" + "|".join(_WORD_NUMS) + r"))\s+(day|week|month|year)s?)\b",
    re.I,
)


_PLAIN_NUM_RE = re.compile(r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*$")


def _canon_scalar(val: str) -> tuple[str, object]:
    """Canonicalize short scalar values (money, date, duration, percent, unit, text) domain-freely."""
    s = " ".join((val or "").strip().split())
    if not s:
        return ("str", "")

    m = _MONEY_SCALAR_RE.match(s)
    if m:
        num = float(m.group(1).replace(",", ""))
        sc = (m.group(2) or "").lower()
        mult = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}.get(sc, 1.0)
        return ("money", round(num * mult, 2))

    m = _PCT_SCALAR_RE.match(s)
    if m:
        return ("pct", round(float(m.group(1).replace(",", "")), 4))

    m = _DUR_SCALAR_RE.match(s.lower())
    if m:
        raw_n = m.group(2) or m.group(3)
        if raw_n:
            n = float(raw_n)
        else:
            wn = (m.group(1) or m.group(4) or "").lower()
            n = float(_WORD_NUMS.get(wn, -1))
        if n >= 0:
            return ("dur", round(n * _UNIT_DAYS[m.group(5).lower()], 2))

    m = _DATE_ISO_RE.match(s)
    if m:
        return ("date", (int(m.group(1)), int(m.group(2)), int(m.group(3))))
    m = _DATE_MDY_RE.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        if a > 12 and b <= 12:
            return ("date", (y, b, a))
        return ("date", (y, a, b))
    m = _DATE_MON_RE.match(s)
    if m:
        if m.group(1):
            d, mon, y = int(m.group(1)), _MONTH_MAP.get(m.group(2).lower()), int(m.group(3))
        else:
            mon, d, y = _MONTH_MAP.get(m.group(4).lower()), int(m.group(5)), int(m.group(6))
        if mon:
            return ("date", (y, mon, d))

    m = _NUM_UNIT_RE.match(s)
    if m:
        return ("num_unit", (round(float(m.group(1).replace(",", "")), 4), m.group(2).lower().strip(".")))

    toks = [w for w in re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split() if w not in _STR_STOP]
    return ("str", " ".join(toks) if toks else s.lower())


def _clause_figures(text: str) -> dict[str, set]:
    money: set[float] = set()
    for m in _INLINE_MONEY_RE.finditer(text or ""):
        num = float(m.group(1).replace(",", ""))
        mult = {"thousand": 1e3, "million": 1e6, "billion": 1e9}.get((m.group(2) or "").lower(), 1.0)
        money.add(round(num * mult, 2))
    pct = {round(float(m.group(1)), 4) for m in _INLINE_PCT_RE.finditer(text or "")}
    dur: set[float] = set()
    for m in _INLINE_DUR_RE.finditer(text or ""):
        if m.group(1) or m.group(2):
            n = float(m.group(1) or m.group(2))
        else:
            n = float(_WORD_NUMS.get((m.group(3) or "").lower(), -1))
        if n >= 0:
            dur.add(round(n * _UNIT_DAYS[m.group(4).lower()], 2))
    return {"money": money, "pct": pct, "dur": dur}


def _parse_comparable(val: Any) -> tuple[str, Any]:
    """Parse scalar into canonical typed comparable pair for deterministic checks."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return ("num", float(val))
    s = str(val or "").strip()
    m = _PLAIN_NUM_RE.match(s)
    if m:
        return ("num", float(m.group(1).replace(",", "")))
    ck = _canon_scalar(s)
    if ck[0] in ("money", "pct", "dur", "date", "num_unit"):
        return ck
    return ("str", ck[1])


def _unambiguous_num_value(token: str) -> float | None:
    """Value of a locale-unambiguous numeric token, else None.

    Both separators present -> last is decimal; repeated separator with
    3-digit groups -> thousands; single separator with trailing digits
    != 3 -> decimal. A single separator with exactly 3 trailing digits
    (``1,250`` / ``1.250``) is locale-ambiguous -> None (caller decides).
    """
    t = (token or "").strip().rstrip(".,")
    if not t or not t[0].isdigit() or not all(c.isdigit() or c in ".," for c in t):
        return None
    has_d, has_c = "." in t, "," in t
    if has_d and has_c:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        oth = "." if dec == "," else ","
        if t.count(dec) > 1:
            return None
        intpart, frac = t.split(dec)
        intpart = intpart.replace(oth, "")
        if not intpart.isdigit() or not frac.isdigit():
            return None
        return float(f"{intpart}.{frac}")
    for sep in (",", "."):
        if sep not in t:
            continue
        parts = t.split(sep)
        if len(parts) > 2:
            return float(t.replace(sep, "")) if all(len(p) == 3 for p in parts[1:]) else None
        if len(parts[1]) != 3:
            return float(f"{parts[0]}.{parts[1]}")
        return None
    return float(t) if t.isdigit() else None


def _eu_token_value(val: Any) -> float | None:
    """EU-unambiguous numeric magnitude (``1.250,50``, ``€25.000.000``), else None.

    Only intercepts tokens whose EU reading is unambiguous so existing
    US-grammar behavior is untouched for every other shape.
    """
    s = str(val or "").strip()
    neg = False
    for _ in range(3):
        s = s.strip()
        if s[:1] in "$€£¥":
            s = s[1:].strip()
            continue
        if s.startswith("(") and s.endswith(")"):
            neg = True
            s = s[1:-1].strip()
            continue
        break
    if s[:1] == "-":
        neg = True
        s = s[1:].strip()
    m = re.search(r"\d[\d.,]*", s)
    if not m:
        return None
    if re.match(r"(?:thousand|million|billion|trillion|[kmbt])\b",
                s[m.end():].strip().lower()):
        return None  # scale suffix belongs to the money grammar below
    tok = m.group(0).rstrip(".,")
    has_d, has_c = "." in tok, "," in tok
    is_eu = (has_d and has_c and tok.rfind(",") > tok.rfind(".")
             or has_c and not has_d and tok.count(",") == 1
             and len(tok.rsplit(",", 1)[1]) != 3
             or has_d and tok.count(".") > 1)
    if not is_eu:
        return None
    v = _unambiguous_num_value(tok)
    if v is None:
        return None
    return -v if neg and v > 0 else v


def _extract_numeric(val: Any) -> float | None:
    """Extract numeric magnitude from scalar, money, pct, dur, or num_unit."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    _eu = _eu_token_value(val)
    if _eu is not None:
        return _eu
    ck = _parse_comparable(val)
    if ck[0] in ("num", "money", "pct", "dur"):
        return float(ck[1])
    if ck[0] == "num_unit":
        return float(ck[1][0])
    s = str(val).strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner and not inner.startswith("-"):
            ic = _parse_comparable(inner)
            if ic[0] in ("num", "money"):
                return -abs(float(ic[1]))
    figs = _clause_figures(s)
    if len(figs["money"]) == 1:
        return float(next(iter(figs["money"])))
    if len(figs["pct"]) == 1:
        return float(next(iter(figs["pct"])))
    if len(figs["dur"]) == 1:
        return float(next(iter(figs["dur"])))
    return None


# ---------------------------------------------------------------------------
# Claim-figure helpers (extracted from the deleted firewall; pure, $0)
# ---------------------------------------------------------------------------

_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\b", re.I)
_SYM_CODE = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
_MONEY_RE = re.compile(
    r"[$€£¥]\s*([\d,]+(?:\.\d+)?)\s*(thousand|million|billion|trillion|[KMBT])?\b", re.I)
_MONEY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\s*([\d,]+(?:\.\d+)?)")
_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent|pct)(?![a-z])", re.I)
_DUR_RE = re.compile(
    r"(?:([a-z]+)\s*\(\s*(\d+)\s*\)|(\d+(?:\.\d+)?)|([a-z]+))\s+(day|week|month|year)s?\b", re.I)
_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_SCALE_MULT = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
    "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12,
}
_SEC_REF_RE = re.compile(
    r"\b(section|sections|sec\.?|secs\.?|article|articles|art\.?|clause|clauses|"
    r"exhibit|exhibits|schedule|schedules|appendix|appendices|annex|annexes|"
    r"addendum|attachment|item|items|part|parts|chapter|chapters|paragraph|para\.?|"
    r"table|tables)\s+(?:no\.?\s+)?"
    r"([IVXLC]+|\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:\([a-z0-9]{1,3}\))*|[A-Z](?:-\d+|\.\d+)*)"
    r"(?![A-Za-z0-9])", re.I)
_SEC_KIND_NORM = {
    "sections": "section", "sec": "section", "sec.": "section", "secs": "section",
    "secs.": "section", "articles": "article", "art": "article", "art.": "article",
    "clauses": "clause", "exhibits": "exhibit", "schedules": "schedule",
    "appendices": "appendix", "annexes": "annex", "items": "item", "parts": "part",
    "chapters": "chapter", "para": "paragraph", "para.": "paragraph", "tables": "table",
}
_SECT_SYM_RE = re.compile(r"§+\s*(\d+(?:\.\d+)*(?:-\d+)?(?:\([a-z0-9]{1,3}\))*)")
_SCALE_WORD_RE = re.compile(r"(?i)\b(hundreds?|thousands?|millions?|billions?|trillions?)\b")
_NEG_NOUN_RE = re.compile(
    r"(?i)\b(loss|expense|cost|outflow|deficit|charge|decline|liability|shortfall|impairment)\b")
_POS_NOUN_RE = re.compile(r"(?i)\b(income|profit|gain|surplus|revenue)\b")
_NON_GAAP_RE = re.compile(r"(?i)\b(non[-\s]?gaap|adjusted|excluding|underlying|pro\s*forma)\b")
_GAAP_RE = re.compile(r"(?i)\b(gaap|in accordance with u\.?s\.? gaap)\b")
_PER_SHARE_RE = re.compile(
    r"(?i)(per\s*share|\beps\b|earnings per share|percent|percentage|\bratio\b|\bmargin\b|%|per\s*unit)")


def _norm_ws(s: Any) -> str:
    return " ".join(str(s or "").split())


def _figures(text: str) -> dict[str, set[float]]:
    """Canonical money/pct/duration figures (short-scale aware: $50M)."""
    money: set[float] = set()
    for m in _MONEY_RE.finditer(text or ""):
        try:
            num = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        mult = _SCALE_MULT.get((m.group(2) or "").lower(), 1.0)
        money.add(round(num * mult, 2))
    for m in _MONEY_CODE_RE.finditer(text or ""):
        try:
            money.add(round(float(m.group(2).replace(",", "")), 2))
        except ValueError:
            pass
    pct: set[float] = set()
    for m in _PCT_RE.finditer(text or ""):
        try:
            pct.add(round(float(m.group(1)), 4))
        except ValueError:
            pass
    dur: set[float] = set()
    for m in _DUR_RE.finditer(text or ""):
        raw_n = m.group(2) or m.group(3)
        if raw_n:
            try:
                n = float(raw_n)
            except ValueError:
                continue
        else:
            wn = (m.group(1) or m.group(4) or "").lower()
            n = float(_WORD_NUMS.get(wn, -1))
        if n >= 0:
            dur.add(round(n * _UNIT_DAYS[m.group(5).lower()], 2))
    return {"money": money, "pct": pct, "dur": dur}


def _plain_numbers(text: str) -> set[float]:
    folded = re.sub(
        r"[A-Za-z]+",
        lambda m: str(_WORD_NUMS[m.group(0).lower()]) if m.group(0).lower() in _WORD_NUMS else m.group(0),
        text or "",
    )
    out: set[float] = set()
    for m in _NUM_RE.finditer(folded):
        try:
            out.add(round(float(m.group(0).replace(",", "")), 6))
        except ValueError:
            pass
    return out


def _detect_currencies(text: str) -> set[str]:
    found: set[str] = set()
    for sym, code in _SYM_CODE.items():
        if sym in (text or ""):
            found.add(code)
    for m in _CODE_RE.finditer(text or ""):
        found.add(m.group(1).upper())
    return found


def _section_cores(text: str) -> set[str]:
    """Normalized ``kind:token`` section identities for override/patch matching."""
    out: set[str] = set()
    for m in _SEC_REF_RE.finditer(text or ""):
        kind = _SEC_KIND_NORM.get(m.group(1).lower(), m.group(1).lower())
        out.add(f"{kind}:{m.group(2).lower().rstrip('.')}")
    for m in _SECT_SYM_RE.finditer(text or ""):
        out.add(f"§:{m.group(1).lower()}")
    return out


def _sec_match(canon_id: str, cores: set[str]) -> bool:
    if not canon_id or not cores:
        return False
    probe = {_norm_ws(canon_id).lower()}
    probe |= _section_cores(canon_id)
    probe |= _section_cores(f"section {canon_id}")
    for core in cores:
        kind, _, tok = core.partition(":")
        if core in probe:
            return True
        for p in probe:
            pk, _, ptok = p.partition(":")
            if ptok and ptok == tok and (pk == kind or pk in {"", "section"} or kind in {"", "section"}):
                return True
    # Bare-token fallback: "Section 8.2" id text contains the same token.
    low = _norm_ws(canon_id).lower()
    for core in cores:
        tok = core.partition(":")[2]
        if tok and re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low):
            return True
    return False


def _claim_field(claim: dict[str, Any]) -> str:
    for key in ("field", "predicate_id", "name"):
        if isinstance(claim.get(key), str) and claim[key].strip():
            return claim[key].strip()
    return claim.get("claim_id", "claim")


def _parse_num_cell(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw or "").strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.match(r"^([+-]?[\d.]+)\s*(thousand|million|billion|trillion|[KMBT])?$", s, re.I)
    if not m:
        return None
    try:
        return float(m.group(1)) * _SCALE_MULT.get((m.group(2) or "").lower(), 1.0)
    except ValueError:
        return None


def _l4_explicit_neg(raw: Any) -> bool:
    """True when the raw figure carries an explicit leading ``-``/paren sign."""
    if isinstance(raw, bool) or raw is None:
        return False
    if isinstance(raw, (int, float)):
        return raw < 0
    s = _norm_ws(raw)
    return bool(re.match(r"^[\(\-\u2212]\s*[$\u20ac\u00a3\u00a5]?\s*\d", s)
                or re.match(r"^-\s*(?:[$\u20ac\u00a3\u00a5]\s*)?\d", s))


def _l4_num(raw: Any) -> float | None:
    """Best-effort single numeric figure from a claim/table value.

    Explicit leading ``-``/parenthesis signs are preserved (``_canon_scalar``
    money parsing drops them): ``-$18.4M`` and ``($18.4M)`` both return
    ``-18.4e6``. Unsigned prose magnitudes stay positive for ``_l4_signed``.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, dict):
        return _l4_num(raw.get("value", raw.get("amount")))
    s = _norm_ws(raw)
    if not s:
        return None
    out: float | None = None
    kind, val = _canon_scalar(s)
    if kind in ("money", "pct", "dur", "num"):
        try:
            out = float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            out = None
    if out is None:
        figs = _figures(s)
        for k in ("money", "pct", "dur"):
            if len(figs.get(k) or ()) == 1:
                out = float(next(iter(figs[k])))
                break
    if out is None:
        out = _parse_num_cell(s)
    if out is None:
        neg = s.startswith("(") and s.endswith(")")
        core = s[1:-1] if neg else s
        nums = _plain_numbers(core)
        if len(nums) == 1:
            out = float(next(iter(nums)))
    if out is not None and out > 0 and _l4_explicit_neg(s):
        return -out
    return out


def _l4_close(a: float | None, b: float | None, tol: float | None = None) -> bool:
    """Table-internal closeness (loose) or claim-precision closeness (``tol``)."""
    if a is None or b is None:
        return False
    if tol is not None:
        return abs(a - b) <= tol + 1e-9 + 1e-12 * max(abs(a), abs(b))
    return abs(a - b) <= max(0.01, 1e-4 * max(abs(a), abs(b)))


def _l4_claim_value(raw: Any) -> tuple[float | None, float]:
    """Claim figure plus its stated-precision tolerance (E6 ULP rule).

    Tolerance is half a ULP of the *stated* figure: decimals in the claim
    string times its scale word/suffix. ``$412.8M`` -> tol 5e4 (accepts
    412,814,000), ``$412.81M`` -> 5e3 (36,000 off rejects), ``2.5`` -> 0.05
    (EPS rounding 2.45 accepted). Numeric-typed claims carry no stated
    precision: tight-exact fallback (tol 0), failing toward reject.
    """
    if raw is None or isinstance(raw, bool):
        return None, 0.0
    if isinstance(raw, (int, float)):
        return float(raw), 0.0
    if isinstance(raw, dict):
        return _l4_claim_value(raw.get("value", raw.get("amount")))
    s = _norm_ws(raw)
    num = _l4_num(s)
    if num is None:
        return None, 0.0
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    if not m:
        return num, 0.0
    tok = m.group(0)
    decimals = len(tok.split(".", 1)[1]) if "." in tok else 0
    scale = 1.0
    tail = s[m.end(): m.end() + 16]
    wm = _SCALE_WORD_RE.search(tail)
    if wm:
        scale = _l4_scale_word_mult(wm.group(0)) or 1.0
    else:
        sm = re.match(r"\s*(thousand|million|billion|trillion|[KMBT])\b", tail, re.I)
        if sm:
            scale = _SCALE_MULT.get(sm.group(1).lower(), 1.0)
    return num, 0.5 * (10.0 ** -decimals) * scale


def _l4_scale_ratio(a: float, b: float, tol: float = 0.0) -> float | None:
    """Power-of-ten (10^k) scale ratio when ``a`` is a scale copy of ``b``."""
    if not b:
        return None
    for k in range(-12, 13):
        if k == 0:
            continue
        p = 10.0 ** k
        if abs(a - b * p) <= max(tol, 1e-6 * abs(a), 1e-9):
            return p
    return None


def _l4_signed(claim_num: float | None, latest: float | None,
               claim: dict[str, Any]) -> float | None:
    """E4 sign normalization: unsigned magnitude + negative head noun
    (``Operating loss of $18.4M``) matches a parenthesized table negative.
    Explicit-sign claims are authoritative (``-$18.4M``/``($18.4M)`` already
    signed by ``_l4_num``) and are never noun-flipped. An unsigned positive
    with a positive head noun (``income of $18.4M``) stays positive so
    the caller rejects explicit flips (``REJECTED_NEGATION_FLIP``).
    """
    if claim_num is None or latest is None or claim_num == 0:
        return claim_num
    if (latest < 0) == (claim_num < 0):
        return claim_num
    if _l4_explicit_neg(claim.get("value")) or _l4_explicit_neg(claim.get("amount")):
        return claim_num
    text = " ".join(str(x or "") for x in
                    (claim.get("value"), _claim_field(claim),
                     claim.get("row_key"), claim.get("label")))
    if latest < 0 and claim_num > 0 and _NEG_NOUN_RE.search(text) \
            and not _POS_NOUN_RE.search(text):
        return -claim_num
    return claim_num


def _l4_basis(text: Any) -> str:
    s = str(text or "")
    if _NON_GAAP_RE.search(s):
        return "non_gaap"
    if _GAAP_RE.search(s):
        return "gaap"
    return "unknown"


def _l4_claim_basis(claim: dict[str, Any]) -> str:
    for k in ("basis", "accounting_basis", "basis_of_accounting"):
        v = claim.get(k)
        if isinstance(v, str) and v.strip():
            b = _l4_basis(v)
            if b != "unknown":
                return b
            low = v.strip().lower().replace("-", "_").replace(" ", "_")
            if low in ("non_gaap", "nongaap"):
                return "non_gaap"
            if low == "gaap":
                return "gaap"
    text = " ".join(str(claim.get(k) or "") for k in
                    ("value", "field", "row_key", "row", "line_item", "label"))
    return _l4_basis(text)


def _l4_item_basis(item: dict[str, Any]) -> str:
    for k in ("basis", "accounting_basis"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            b = _l4_basis(v)
            if b != "unknown":
                return b
    text = " ".join(str(item.get(k) or "") for k in
                    ("row_label", "row_key", "col_header", "verbatim"))
    return _l4_basis(text)


def _l4_scale_word_mult(text: Any) -> float | None:
    m = _SCALE_WORD_RE.search(str(text or ""))
    if not m:
        return None
    w = m.group(1).lower().rstrip("s")
    return {"hundred": 1e2, "thousand": 1e3, "million": 1e6,
            "billion": 1e9, "trillion": 1e12}.get(w)
