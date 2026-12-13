"""Pure-data derived formula AST: offline $0 evaluation and replay.

Stdlib only. No domain vocabularies, no pack imports, no model calls.
All nodes are plain JSON data; leaves resolve strictly from grounded
field records or grounded table rows. Unit, scale, and currency checks
are fail-closed: mixed or ambiguous operands raise unless the schema
wraps them in an explicit ``convert`` node or an explicit leaf ``as``
assertion.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

ALGEBRA_VERSION = "1.0"

PRIMARY_OPS = frozenset({
    "add", "sub", "mul", "div", "min", "max", "sum",
    "pct_of", "ratio", "date_add_days", "coalesce", "if_else",
})
_COMPARISON_OPS = frozenset({"gt", "ge", "lt", "le", "eq", "ne"})
_LOGIC_OPS = frozenset({"and", "or", "not"})
_CONVERT_OPS = frozenset({"convert", "convert_currency", "convert_unit"})
ALLOWED_OPS = PRIMARY_OPS | _COMPARISON_OPS | _LOGIC_OPS | _CONVERT_OPS

MAX_EXPR_DEPTH = 16
MAX_EXPR_NODES = 128

_MONEY_TOL = 0.01
_PCT_TOL = 1e-4
_NUM_TOL = 1e-6

_CURRENCY_SYMBOLS = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY"}
_CURRENCY_CODES = frozenset({"USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "CNY", "INR"})
_SCALE_WORDS = {
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
    "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12,
}
_UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
_WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_TRUE_TOKS = frozenset({"true", "yes", "y"})
_FALSE_TOKS = frozenset({"false", "no", "n"})

_PCT_RE = re.compile(r"^\s*([+-]?[\d,]+(?:\.\d+)?)\s*(%|percent|pct)\s*$", re.I)
_DATE_ISO_RE = re.compile(r"^\s*((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\s*$")
_DATE_MDY_RE = re.compile(r"^\s*(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})\s*$")
_DATE_MON_RE = re.compile(
    r"^\s*(?:(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?([A-Za-z]+)\.?\s*,?\s*(\d{4})|"
    r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4}))\s*$", re.I)
_DUR_RE = re.compile(
    r"^\s*(?:([a-z]+)\s*\(\s*(\d+)\s*\)|(\d+(?:\.\d+)?)|([a-z]+))\s+(day|week|month|year)s?\s*$", re.I)
_DUR_HYPHEN_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(day|week|month|year)s?\s*$", re.I)
_NUM_UNIT_RE = re.compile(r"^\s*([+-]?[\d,]+(?:\.\d+)?)\s*([A-Za-z][A-Za-z /\-]{0,40})?\s*$")
_NUM_SEARCH_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_CODE_SEARCH_RE = re.compile(r"\b(USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|INR)\b", re.I)
_SCALE_WORD_SEARCH_RE = re.compile(r"\b(thousand|million|billion|trillion)\b", re.I)
_SHORT_SCALE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([KMB])\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_TABLE_META_KEYS = frozenset({
    "verbatim", "bboxes", "bbox", "page_number", "pages", "spans",
    "label", "row", "row_key", "row_label", "item", "line",
})
_TABLE_LABEL_KEYS = ("label", "row", "row_key", "row_label", "item", "line", "account", "description")


class AlgebraError(ValueError):
    """Raised when a derived formula is malformed or fails closed."""


def _norm_key(text: Any) -> str:
    return _NON_ALNUM_RE.sub(" ", str(text or "").lower()).strip()


def _norm_unit(unit: Any) -> str:
    u = str(unit or "").strip().lower().rstrip(".")
    u = " ".join(u.split())
    if len(u) > 3 and u.endswith("s") and not u.endswith("ss"):
        u = u[:-1]
    return u


def _detect_currency(text: str) -> str | None:
    if not text:
        return None
    found: set[str] = set()
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in text:
            found.add(code)
    for m in _CODE_SEARCH_RE.finditer(text):
        found.add(m.group(1).upper())
    if len(found) > 1:
        return "MIXED"
    if found:
        return next(iter(found))
    return None


def _detect_scale(text: str) -> tuple[float, str]:
    if not text:
        return 1.0, ""
    low = text.lower()
    mult = 1.0
    label = ""
    for m in _SCALE_WORD_SEARCH_RE.finditer(low):
        w = m.group(1).lower()
        mult = _SCALE_WORDS[w]
        label = w
    for m in _SHORT_SCALE_RE.finditer(text):
        mult = _SCALE_WORDS[m.group(2).lower()]
        label = m.group(2).upper()
    return mult, label


def _parse_money_text(s: str) -> tuple[float, str | None] | None:
    t = " ".join((s or "").split()).strip()
    if not t:
        return None
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg = True
        t = t[1:-1].strip()
    cur = _detect_currency(t)
    if cur == "MIXED":
        return None
    if cur is None:
        return None
    mult, _ = _detect_scale(t)
    cleaned = _CODE_SEARCH_RE.sub(" ", t)
    cleaned = _SCALE_WORD_SEARCH_RE.sub(" ", cleaned)
    for sym in _CURRENCY_SYMBOLS:
        cleaned = cleaned.replace(sym, " ")
    cleaned = re.sub(r"[KMB]\b", " ", cleaned)
    m = _NUM_SEARCH_RE.search(cleaned)
    if not m:
        return None
    try:
        num = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    val = num * mult * (-1.0 if neg else 1.0)
    return round(val, 2), cur


def _parse_pct_text(s: str) -> float | None:
    m = _PCT_RE.match(s or "")
    if not m:
        return None
    try:
        return round(float(m.group(1).replace(",", "")), 6)
    except ValueError:
        return None


def _parse_date_text(s: str) -> _dt.date | None:
    t = " ".join((s or "").split()).strip()
    if not t:
        return None
    m = _DATE_ISO_RE.match(t)
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = _DATE_MDY_RE.match(t)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        try:
            if a > 12 and b <= 12:
                return _dt.date(y, b, a)
            return _dt.date(y, a, b)
        except ValueError:
            return None
    m = _DATE_MON_RE.match(t)
    if m:
        try:
            if m.group(1):
                d, mon, y = int(m.group(1)), _MONTH_MAP.get(m.group(2).lower()), int(m.group(3))
            else:
                mon, d, y = _MONTH_MAP.get(m.group(4).lower()), int(m.group(5)), int(m.group(6))
            if mon:
                return _dt.date(y, mon, d)
        except ValueError:
            return None
    return None


def _parse_dur_text(s: str) -> float | None:
    t = " ".join((s or "").split()).strip()
    if not t:
        return None
    m = _DUR_RE.match(t.lower()) or _DUR_HYPHEN_RE.match(t.lower())
    if not m:
        return None
    try:
        if m.re is _DUR_HYPHEN_RE:
            n = float(m.group(1))
            unit = m.group(2).lower()
        else:
            raw_n = m.group(2) or m.group(3)
            if raw_n:
                n = float(raw_n)
            else:
                wn = (m.group(1) or m.group(4) or "").lower()
                n = float(_WORD_NUMS.get(wn, -1))
            if n < 0:
                return None
            unit = m.group(5).lower()
        return round(n * _UNIT_DAYS[unit], 4)
    except (ValueError, KeyError):
        return None


def _parse_num_unit_text(s: str) -> tuple[float, str | None, float] | None:
    t = " ".join((s or "").split()).strip()
    if not t:
        return None
    mult, _ = _detect_scale(t)
    cleaned = _SCALE_WORD_SEARCH_RE.sub(" ", t)
    cleaned = _SHORT_SCALE_RE.sub(lambda m: m.group(1) + " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    m = _NUM_UNIT_RE.match(cleaned)
    if not m:
        return None
    try:
        num = float(m.group(1).replace(",", "")) * mult
    except ValueError:
        return None
    unit_raw = (m.group(2) or "").strip()
    if unit_raw and unit_raw.upper() in _CURRENCY_CODES:
        return None
    unit = _norm_unit(unit_raw) if unit_raw else ""
    return num, unit, mult


def _typed_value(value: Any, hint: str | None = None, verbatim: Any = None) -> dict[str, Any]:
    if value is None:
        return {"kind": "null", "num": None, "date": None, "bool": None,
                "str": None, "currency": None, "unit": ""}
    if isinstance(value, bool):
        return {"kind": "bool", "num": 1.0 if value else 0.0, "date": None,
                "bool": value, "str": None, "currency": None, "unit": "bool"}
    if isinstance(value, int) and not isinstance(value, bool):
        return _typed_number(float(value), hint)
    if isinstance(value, float):
        return _typed_number(value, hint)
    if isinstance(value, _dt.date) and not isinstance(value, _dt.datetime):
        return {"kind": "date", "num": None, "date": value, "bool": None,
                "str": None, "currency": None, "unit": "date"}
    s = str(value).strip()
    if not s:
        return {"kind": "null", "num": None, "date": None, "bool": None,
                "str": None, "currency": None, "unit": ""}
    low = s.lower()
    if low in ("true", "false"):
        b = low == "true"
        return {"kind": "bool", "num": 1.0 if b else 0.0, "date": None,
                "bool": b, "str": None, "currency": None, "unit": "bool"}
    money = _parse_money_text(s)
    if money is not None:
        amt, cur = money
        if cur is None and verbatim:
            cur = _detect_currency(str(verbatim))
            if cur == "MIXED":
                cur = None
        return {"kind": "money", "num": amt, "date": None, "bool": None,
                "str": None, "currency": cur or "UNKNOWN", "unit": cur or "UNKNOWN"}
    pct = _parse_pct_text(s)
    if pct is not None:
        return {"kind": "pct", "num": pct, "date": None, "bool": None,
                "str": None, "currency": None, "unit": "%"}
    dtv = _parse_date_text(s)
    if dtv is not None:
        return {"kind": "date", "num": None, "date": dtv, "bool": None,
                "str": None, "currency": None, "unit": "date"}
    dur = _parse_dur_text(s)
    if dur is not None and (hint == "dur" or hint is None):
        if hint == "dur" or not _NUM_UNIT_RE.match(s) or "day" in low or "week" in low or "month" in low or "year" in low:
            return {"kind": "dur", "num": dur, "date": None, "bool": None,
                    "str": None, "currency": None, "unit": "days"}
    nu = _parse_num_unit_text(s)
    if nu is not None:
        num, unit, _ = nu
        if hint == "money":
            cur = _detect_currency(s) or (_detect_currency(str(verbatim)) if verbatim else None)
            if cur == "MIXED":
                cur = None
            return {"kind": "money", "num": round(num, 2), "date": None, "bool": None,
                    "str": None, "currency": cur or "UNKNOWN", "unit": cur or "UNKNOWN"}
        if hint == "pct":
            return {"kind": "pct", "num": round(num, 6), "date": None, "bool": None,
                    "str": None, "currency": None, "unit": "%"}
        if hint == "dur":
            return {"kind": "dur", "num": round(num, 4), "date": None, "bool": None,
                    "str": None, "currency": None, "unit": "days"}
        return {"kind": "number", "num": num, "date": None, "bool": None,
                "str": None, "currency": None, "unit": unit or ""}
    if hint == "money":
        raise AlgebraError(f"cannot parse money literal {s!r}")
    if hint == "pct":
        raise AlgebraError(f"cannot parse percent literal {s!r}")
    if hint == "date":
        raise AlgebraError(f"cannot parse date literal {s!r}")
    if hint == "dur":
        raise AlgebraError(f"cannot parse duration literal {s!r}")
    return {"kind": "str", "num": None, "date": None, "bool": None,
            "str": s, "currency": None, "unit": "str"}


def _typed_number(num: float, hint: str | None) -> dict[str, Any]:
    if hint == "money":
        return {"kind": "money", "num": round(float(num), 2), "date": None,
                "bool": None, "str": None, "currency": "UNKNOWN", "unit": "UNKNOWN"}
    if hint == "pct":
        return {"kind": "pct", "num": round(float(num), 6), "date": None,
                "bool": None, "str": None, "currency": None, "unit": "%"}
    if hint == "dur":
        return {"kind": "dur", "num": round(float(num), 4), "date": None,
                "bool": None, "str": None, "currency": None, "unit": "days"}
    return {"kind": "number", "num": float(num), "date": None, "bool": None,
            "str": None, "currency": None, "unit": ""}


def _as_bool(tv: dict[str, Any], ctx: str) -> bool:
    if tv.get("kind") == "bool":
        return bool(tv.get("bool"))
    if tv.get("kind") == "number":
        return abs(float(tv.get("num") or 0.0)) > 1e-12
    if tv.get("kind") == "str":
        low = str(tv.get("str") or "").strip().lower()
        if low in _TRUE_TOKS:
            return True
        if low in _FALSE_TOKS:
            return False
    raise AlgebraError(f"{ctx}: expected boolean, got {tv.get('kind')}")


def _round_money(x: float) -> float:
    return round(float(x), 2)


def _round_num(x: float) -> float:
    return round(float(x), 6)


def _num_out(vals: list[float], result: float) -> int | float:
    if all(float(v).is_integer() for v in vals) and float(result).is_integer():
        try:
            return int(result)
        except (OverflowError, ValueError):
            pass
    return _round_num(result)


# ---------------------------------------------------------------------------
# Expression compilation (pure-data validation + normalization)
# ---------------------------------------------------------------------------

_ARITY: dict[str, tuple[int, int | None]] = {
    "add": (2, None), "sub": (2, 2), "mul": (2, None), "div": (2, 2),
    "min": (1, None), "max": (1, None), "sum": (1, None),
    "pct_of": (2, 2), "ratio": (2, 2), "date_add_days": (2, 2),
    "coalesce": (1, None), "if_else": (3, 3),
    "convert": (1, 1), "convert_currency": (1, 1), "convert_unit": (1, 1),
    "gt": (2, 2), "ge": (2, 2), "lt": (2, 2), "le": (2, 2),
    "eq": (2, 2), "ne": (2, 2),
    "and": (1, None), "or": (1, None), "not": (1, 1),
}
_OP_ALIASES = {"greater_of": "max", "lesser_of": "min"}

_LEAF_AS_KINDS = frozenset({"money", "number", "pct", "date", "dur", "bool", "str"})


def _check_arity(op: str, n: int) -> None:
    lo, hi = _ARITY[op]
    if n < lo or (hi is not None and n > hi):
        if hi is None:
            raise AlgebraError(f"op {op!r} expects >= {lo} args, got {n}")
        if lo == hi:
            raise AlgebraError(f"op {op!r} expects {lo} args, got {n}")
        raise AlgebraError(f"op {op!r} expects {lo}..{hi} args, got {n}")


def compile_expr(node: Any) -> dict[str, Any]:
    """Validate and normalize a pure-data expression tree."""
    compiled, _ = _compile_node(node, depth=0, counter=[0])
    return compiled


def _compile_node(node: Any, *, depth: int, counter: list[int]) -> tuple[dict[str, Any], int]:
    counter[0] += 1
    if counter[0] > MAX_EXPR_NODES:
        raise AlgebraError(f"expression exceeds {MAX_EXPR_NODES} nodes")
    if depth > MAX_EXPR_DEPTH:
        raise AlgebraError(f"expression exceeds depth {MAX_EXPR_DEPTH}")
    if node is None or isinstance(node, (bool, int, float, str)):
        if isinstance(node, float) and (node != node or node in (float("inf"), float("-inf"))):
            raise AlgebraError("non-finite const literal")
        return {"const": node}, 1
    if not isinstance(node, dict):
        raise AlgebraError(f"expression node must be an object, got {type(node).__name__}")
    for bad in ("__", "lambda", "eval", "exec", "import"):
        if any(bad in str(k) for k in node.keys()):
            raise AlgebraError(f"forbidden expression key {bad!r}")

    if "field" in node:
        name = node.get("field")
        if not isinstance(name, str) or not name.strip():
            raise AlgebraError(f"field leaf requires non-empty name: {node!r}")
        out: dict[str, Any] = {"field": name.strip()}
        if node.get("as") is not None:
            ask = str(node.get("as")).strip().lower()
            if ask not in _LEAF_AS_KINDS:
                raise AlgebraError(f"leaf 'as' must be one of {sorted(_LEAF_AS_KINDS)}, got {node.get('as')!r}")
            out["as"] = ask
        for ck in ("currency", "unit"):
            if node.get(ck) is not None:
                if not isinstance(node.get(ck), str) or not str(node.get(ck)).strip():
                    raise AlgebraError(f"leaf {ck!r} must be a non-empty string")
                out[ck] = str(node.get(ck)).strip()
        if node.get("rate") is not None:
            try:
                out["rate"] = float(node.get("rate"))
            except (TypeError, ValueError):
                raise AlgebraError(f"leaf 'rate' must be numeric, got {node.get('rate')!r}") from None
        if node.get("default") is not None:
            dflt = node.get("default")
            if not isinstance(dflt, (bool, int, float, str)) or dflt is None:
                raise AlgebraError("'default' must be a scalar literal")
            out["default"] = dflt
        unknown = set(node.keys()) - {"field", "as", "currency", "unit", "rate", "default"}
        if unknown:
            raise AlgebraError(f"unknown leaf keys {sorted(unknown)}")
        return out, 1

    if "table" in node:
        tname = node.get("table")
        if not isinstance(tname, str) or not tname.strip():
            raise AlgebraError(f"table leaf requires non-empty table name: {node!r}")
        out = {"table": tname.strip()}
        row = node.get("row", node.get("row_key", node.get("label")))
        col = node.get("column", node.get("col", node.get("period", node.get("period_key"))))
        if row is not None:
            if not isinstance(row, str) or not row.strip():
                raise AlgebraError("table 'row' must be a non-empty string")
            out["row"] = row.strip()
        if col is not None:
            if not isinstance(col, str) or not col.strip():
                raise AlgebraError("table 'column' must be a non-empty string")
            out["column"] = col.strip()
        if "row" not in out and "column" not in out:
            raise AlgebraError("table leaf requires 'row' and/or 'column'")
        if node.get("as") is not None:
            ask = str(node.get("as")).strip().lower()
            if ask not in _LEAF_AS_KINDS:
                raise AlgebraError(f"table leaf 'as' must be one of {sorted(_LEAF_AS_KINDS)}")
            out["as"] = ask
        for ck in ("currency", "unit"):
            if node.get(ck) is not None:
                out[ck] = str(node.get(ck)).strip()
        unknown = set(node.keys()) - {"table", "row", "row_key", "label", "column",
                                       "col", "period", "period_key", "as", "currency", "unit"}
        if unknown:
            raise AlgebraError(f"unknown table leaf keys {sorted(unknown)}")
        return out, 1

    if "const" in node or "literal" in node or "value" in node:
        if sum(k in node for k in ("const", "literal", "value")) > 1:
            raise AlgebraError("const leaf holds a single literal key")
        lit = node.get("const", node.get("literal", node.get("value")))
        if not isinstance(lit, (bool, int, float, str)) and lit is not None:
            raise AlgebraError(f"const literal must be scalar, got {type(lit).__name__}")
        if isinstance(lit, float) and (lit != lit or lit in (float("inf"), float("-inf"))):
            raise AlgebraError("non-finite const literal")
        unknown = set(node.keys()) - {"const", "literal", "value"}
        if unknown:
            raise AlgebraError(f"unknown const leaf keys {sorted(unknown)}")
        return {"const": lit}, 1

    if "cond" in node or "then" in node or "else" in node:
        if not all(k in node for k in ("cond", "then", "else")):
            raise AlgebraError("if_else object form requires cond/then/else")
        unknown = set(node.keys()) - {"cond", "then", "else"}
        if unknown:
            raise AlgebraError(f"unknown if_else keys {sorted(unknown)}")
        c, _ = _compile_node(node["cond"], depth=depth + 1, counter=counter)
        t, _ = _compile_node(node["then"], depth=depth + 1, counter=counter)
        e, _ = _compile_node(node["else"], depth=depth + 1, counter=counter)
        return {"op": "if_else", "args": [c, t, e]}, 1

    if "op" in node:
        op_raw = str(node.get("op")).strip().lower()
        op = _OP_ALIASES.get(op_raw, op_raw)
        if op not in ALLOWED_OPS:
            raise AlgebraError(f"unsupported op {node.get('op')!r}")
        raw_args = node.get("args")
        if not isinstance(raw_args, list):
            raise AlgebraError(f"op {op!r} requires list 'args'")
        _check_arity(op, len(raw_args))
        cargs = [_compile_node(a, depth=depth + 1, counter=counter)[0] for a in raw_args]
        out = {"op": op, "args": cargs}
        if op in _CONVERT_OPS:
            out.update(_compile_convert_opts(node, op))
        elif set(node.keys()) - {"op", "args"}:
            raise AlgebraError(f"unknown keys for op {op!r}: {sorted(set(node.keys()) - {'op', 'args'})}")
        return out, 1

    if len(node) == 1:
        only = next(iter(node.keys()))
        op_key = _OP_ALIASES.get(str(only).lower(), str(only).lower())
        if op_key in ALLOWED_OPS:
            op = op_key
            raw_args = node[only]
            arg_list = raw_args if isinstance(raw_args, list) else [raw_args]
            _check_arity(op, len(arg_list))
            cargs = [_compile_node(a, depth=depth + 1, counter=counter)[0] for a in arg_list]
            return {"op": op, "args": cargs}, 1
    raise AlgebraError(f"unrecognized expression node: {node!r}")


def _compile_convert_opts(node: dict[str, Any], op: str) -> dict[str, Any]:
    rate = node.get("rate", node.get("factor", node.get("multiplier")))
    if rate is None or isinstance(rate, bool):
        raise AlgebraError(f"op {op!r} requires explicit numeric 'rate'")
    try:
        rate_f = float(rate)
    except (TypeError, ValueError):
        raise AlgebraError(f"op {op!r} requires explicit numeric 'rate'") from None
    if rate_f != rate_f or rate_f in (float("inf"), float("-inf")) or rate_f == 0.0:
        raise AlgebraError(f"op {op!r} requires finite non-zero 'rate'")
    to_cur = node.get("to_currency", node.get("to", node.get("currency")))
    to_unit = node.get("to_unit", node.get("unit"))
    if op == "convert_currency" and to_cur is None:
        raise AlgebraError("convert_currency requires 'to_currency'")
    if op == "convert_unit" and to_unit is None:
        raise AlgebraError("convert_unit requires 'to_unit'")
    if to_cur is None and to_unit is None:
        raise AlgebraError(f"op {op!r} requires 'to_currency' or 'to_unit'")
    if to_cur is not None and to_unit is not None:
        raise AlgebraError(f"op {op!r} takes one target, not both")
    out: dict[str, Any] = {"rate": rate_f}
    if to_cur is not None:
        if not isinstance(to_cur, str) or not to_cur.strip():
            raise AlgebraError("'to_currency' must be a non-empty string")
        out["to_currency"] = to_cur.strip().upper()
    else:
        if not isinstance(to_unit, str) or not to_unit.strip():
            raise AlgebraError("'to_unit' must be a non-empty string")
        out["to_unit"] = _norm_unit(to_unit)
    unknown = set(node.keys()) - {"op", "args", "rate", "factor", "multiplier",
                                   "to", "to_currency", "currency", "to_unit", "unit"}
    if unknown:
        raise AlgebraError(f"unknown convert keys {sorted(unknown)}")
    return out


def collect_leaf_refs(compiled: dict[str, Any]) -> list[dict[str, Any]]:
    """List field/table leaf references in deterministic document order."""
    out: list[dict[str, Any]] = []

    def _walk(n: Any) -> None:
        if not isinstance(n, dict):
            return
        if "field" in n or "table" in n:
            out.append(dict(n))
            return
        for a in n.get("args", []) or []:
            _walk(a)

    _walk(compiled)
    return out


def _leaf_deps(compiled: dict[str, Any], derived_names: set[str]) -> set[str]:
    deps: set[str] = set()
    for leaf in collect_leaf_refs(compiled):
        if leaf.get("field") in derived_names:
            deps.add(str(leaf["field"]))
        if leaf.get("table") in derived_names:
            deps.add(str(leaf["table"]))
    return deps


def order_derived_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Topologically order derived specs; raises on cycles."""
    names = [str(s.get("name")) for s in specs]
    by_name = {str(s.get("name")): s for s in specs}
    if len(set(names)) != len(names):
        raise AlgebraError("duplicate derived field name")
    exprs = {n: by_name[n].get("expr") for n in names}
    compiled = {n: compile_expr(e) for n, e in exprs.items()}
    name_set = set(names)
    deps = {n: sorted(_leaf_deps(compiled[n], name_set) - {n}) for n in names}
    for n in names:
        if str(n) in _leaf_deps(compiled[n], {str(n)}):
            raise AlgebraError(f"derived field {n!r} references itself")
    order: list[str] = []
    done: set[str] = set()
    while len(order) < len(names):
        progressed = False
        for n in names:
            if n in done:
                continue
            if all(d in done for d in deps[n]):
                order.append(n)
                done.add(n)
                progressed = True
        if not progressed:
            cyc = [n for n in names if n not in done]
            raise AlgebraError(f"derived field cycle: {cyc}")
    return [by_name[n] for n in order]


# ---------------------------------------------------------------------------
# Table cell resolution
# ---------------------------------------------------------------------------

def _match_column_key(row: dict[str, Any], target: str) -> str | None:
    if target in row:
        return target
    low = target.lower()
    for k in row.keys():
        if str(k).lower() == low:
            return str(k)
    want = _norm_key(target)
    for k in row.keys():
        if _norm_key(k) == want:
            return str(k)
    for k in row.keys():
        kk = _norm_key(k)
        if kk and want and (kk in want or want in kk):
            return str(k)
    return None


def _row_labels(row: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for k in _TABLE_LABEL_KEYS:
        if isinstance(row.get(k), str) and str(row[k]).strip():
            labels.append(str(row[k]))
    if not labels:
        for k, v in row.items():
            if k in _TABLE_META_KEYS or not isinstance(v, str) or not v.strip():
                continue
            if _NUM_SEARCH_RE.fullmatch(v.strip().replace(",", "").replace("$", "").strip()):
                continue
            labels.append(v)
            break
    return labels


def _match_row(rows: list[dict[str, Any]], target: str) -> dict[str, Any] | None:
    want = _norm_key(target)
    if not want:
        return None
    for row in rows:
        if not isinstance(row, dict):
            continue
        for lab in _row_labels(row):
            if _norm_key(lab) == want:
                return row
    for row in rows:
        if not isinstance(row, dict):
            continue
        for lab in _row_labels(row):
            lab_n = _norm_key(lab)
            if lab_n and (lab_n in want or want in lab_n):
                return row
    return None


def _resolve_table_cells(
    table_value: Any,
    row: str | None,
    column: str | None,
    *,
    tables_reconciliation: dict[str, Any] | None = None,
    table_name: str = "",
) -> list[Any]:
    rows: list[dict[str, Any]] = []
    if isinstance(table_value, list):
        rows = [r for r in table_value if isinstance(r, dict)]
    if rows:
        if row is not None and column is not None:
            hit = _match_row(rows, row)
            if hit is None:
                raise AlgebraError(f"table {table_name!r}: row {row!r} not found")
            ck = _match_column_key(hit, column)
            if ck is None or hit.get(ck) in (None, ""):
                raise AlgebraError(f"table {table_name!r}: column {column!r} not found in row {row!r}")
            return [hit[ck]]
        if row is not None:
            hit = _match_row(rows, row)
            if hit is None:
                raise AlgebraError(f"table {table_name!r}: row {row!r} not found")
            vals = [v for k, v in hit.items() if k not in _TABLE_META_KEYS and v not in (None, "")]
            if not vals:
                raise AlgebraError(f"table {table_name!r}: row {row!r} holds no cells")
            return vals
        if column is not None:
            vals = []
            for r in rows:
                ck = _match_column_key(r, column)
                if ck is not None and r.get(ck) not in (None, ""):
                    vals.append(r[ck])
            if not vals:
                raise AlgebraError(f"table {table_name!r}: column {column!r} holds no cells")
            return vals
    items = (tables_reconciliation or {}).get("items") if isinstance(tables_reconciliation, dict) else None
    if isinstance(items, list) and row is not None and column is not None:
        want_r = _norm_key(row)
        want_p = _norm_key(column)
        for it in items:
            if not isinstance(it, dict):
                continue
            rk = _norm_key(it.get("row_key") or it.get("row_label") or "")
            pk = _norm_key(it.get("period_key") or it.get("col_header") or "")
            if rk == want_r and pk == want_p:
                if it.get("scaled_value") is not None:
                    return [it["scaled_value"]]
                if it.get("numeric_value") is not None:
                    return [it["numeric_value"]]
                if it.get("raw_value") not in (None, ""):
                    return [it["raw_value"]]
    raise AlgebraError(f"table {table_name!r}: no grounded rows to resolve row={row!r} column={column!r}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class _EvalContext:
    def __init__(
        self,
        fields: dict[str, dict[str, Any]],
        *,
        tables_reconciliation: dict[str, Any] | None = None,
        allow_null_leaves: bool = False,
        collect: bool = True,
    ) -> None:
        self.fields = fields
        self.tables = tables_reconciliation
        self.allow_null_leaves = allow_null_leaves
        self.collect = collect
        self.steps: list[dict[str, Any]] = []
        self.resolved: list[dict[str, Any]] = []

    def _json_num(self, v: Any) -> Any:
        if isinstance(v, bool):
            return v
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return round(v, 6)
        return v


def _apply_leaf_assertion(tv: dict[str, Any], leaf: dict[str, Any], label: str) -> dict[str, Any]:
    ask = leaf.get("as")
    want_cur = leaf.get("currency")
    want_unit = leaf.get("unit")
    rate = leaf.get("rate")
    if ask is None and want_cur is None and want_unit is None and rate is None and "default" not in leaf:
        return tv
    if tv.get("kind") == "null" and leaf.get("default") is not None:
        tv = _typed_value(leaf["default"])
    if tv.get("kind") == "null":
        return tv
    if ask is not None:
        if ask == "money":
            if tv["kind"] == "money":
                pass
            elif tv["kind"] == "number" and not tv.get("unit"):
                tv = {"kind": "money", "num": _round_money(float(tv["num"])), "date": None,
                      "bool": None, "str": None, "currency": "UNKNOWN", "unit": "UNKNOWN"}
            else:
                raise AlgebraError(f"{label}: cannot assert {tv['kind']} as money")
        elif ask == "number":
            if tv["kind"] != "number":
                raise AlgebraError(f"{label}: cannot assert {tv['kind']} as number")
        elif ask == "pct":
            if tv["kind"] == "number" and not tv.get("unit"):
                tv = {"kind": "pct", "num": _round_num(float(tv["num"])), "date": None,
                      "bool": None, "str": None, "currency": None, "unit": "%"}
            elif tv["kind"] != "pct":
                raise AlgebraError(f"{label}: cannot assert {tv['kind']} as pct")
        elif ask == "dur":
            if tv["kind"] == "number" and not tv.get("unit"):
                tv = {"kind": "dur", "num": round(float(tv["num"]), 4), "date": None,
                      "bool": None, "str": None, "currency": None, "unit": "days"}
            elif tv["kind"] != "dur":
                raise AlgebraError(f"{label}: cannot assert {tv['kind']} as duration")
        elif ask == "date":
            if tv["kind"] != "date":
                raise AlgebraError(f"{label}: cannot assert {tv['kind']} as date")
        elif ask == "bool":
            tv = {"kind": "bool", "num": 1.0 if _as_bool(tv, label) else 0.0, "date": None,
                  "bool": _as_bool(tv, label), "str": None, "currency": None, "unit": "bool"}
        elif ask == "str":
            tv = {"kind": "str", "num": None, "date": None, "bool": None,
                  "str": str(tv.get("str") if tv.get("str") is not None else tv.get("num")),
                  "currency": None, "unit": "str"}
    if want_cur is not None:
        if tv["kind"] != "money":
            raise AlgebraError(f"{label}: currency assertion needs money, got {tv['kind']}")
        want = str(want_cur).strip().upper()
        if tv.get("currency") not in (want, "UNKNOWN"):
            raise AlgebraError(f"{label}: currency {tv.get('currency')} != asserted {want}")
        tv = dict(tv)
        tv["currency"] = want
        tv["unit"] = want
    if want_unit is not None:
        if tv["kind"] != "number":
            raise AlgebraError(f"{label}: unit assertion needs a number, got {tv['kind']}")
        want_u = _norm_unit(want_unit)
        if tv.get("unit") not in (want_u, ""):
            raise AlgebraError(f"{label}: unit {tv.get('unit')!r} != asserted {want_u!r}")
        tv = dict(tv)
        tv["unit"] = want_u
    if rate is not None:
        if tv["kind"] not in ("money", "number", "pct", "dur"):
            raise AlgebraError(f"{label}: rate applies to numerics, got {tv['kind']}")
        tv = dict(tv)
        tv["num"] = tv["num"] * float(rate)
    return tv


def _typed_from_derived(rec: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Rebuild a typed value for a derived intermediate from its stored kind."""
    if not rec.get("derived"):
        return None
    deriv = rec.get("derivation")
    if not isinstance(deriv, dict) or deriv.get("error"):
        return None
    kind = deriv.get("kind")
    if kind not in ("money", "number", "pct", "dur", "date", "bool"):
        return None
    val = rec.get("value")
    if kind == "date":
        dtv = _parse_date_text(str(val)) if not isinstance(val, _dt.date) else val
        if dtv is None:
            raise AlgebraError(f"leaf field {name!r} holds a bad date {val!r}")
        return {"kind": "date", "num": None, "date": dtv, "bool": None,
                "str": None, "currency": None, "unit": "date"}
    if kind == "bool":
        return {"kind": "bool", "num": 1.0 if val else 0.0, "date": None,
                "bool": bool(val), "str": None, "currency": None, "unit": "bool"}
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise AlgebraError(f"leaf field {name!r} holds non-numeric {val!r}") from None
    if kind == "money":
        cur = deriv.get("currency") or rec.get("currency") or "UNKNOWN"
        return {"kind": "money", "num": num, "date": None, "bool": None,
                "str": None, "currency": cur, "unit": cur}
    if kind == "pct":
        return {"kind": "pct", "num": num, "date": None, "bool": None,
                "str": None, "currency": None, "unit": "%"}
    if kind == "dur":
        return {"kind": "dur", "num": num, "date": None, "bool": None,
                "str": None, "currency": None, "unit": "days"}
    return {"kind": "number", "num": num, "date": None, "bool": None,
            "str": None, "currency": None, "unit": deriv.get("unit") or rec.get("unit") or ""}

def _resolve_field_leaf(leaf: dict[str, Any], ctx: _EvalContext) -> dict[str, Any]:
    name = str(leaf["field"])
    rec = ctx.fields.get(name)
    if not isinstance(rec, dict) or rec.get("value") is None or not rec.get("grounded"):
        if ctx.allow_null_leaves or leaf.get("default") is not None:
            tv: dict[str, Any] = {"kind": "null", "num": None, "date": None, "bool": None,
                                  "str": None, "currency": None, "unit": ""}
            return _apply_leaf_assertion(tv, leaf, f"field {name!r}")
        raise AlgebraError(f"leaf field {name!r} is ungrounded or null")
    if rec.get("decision") == "NEEDS_REVIEW":
        if ctx.allow_null_leaves:
            return {"kind": "null", "num": None, "date": None, "bool": None,
                    "str": None, "currency": None, "unit": ""}
        raise AlgebraError(f"leaf field {name!r} is NEEDS_REVIEW")
    if isinstance(rec.get("value"), list):
        raise AlgebraError(f"leaf field {name!r} is a table; use a table leaf with row/column")
    tv = _typed_from_derived(rec, name)
    if tv is None:
        tv = _typed_value(rec.get("value"), None, rec.get("verbatim"))
    tv = _apply_leaf_assertion(tv, leaf, f"field {name!r}")
    if tv.get("kind") == "null":
        if ctx.allow_null_leaves:
            return tv
        raise AlgebraError(f"leaf field {name!r} parsed as null")
    if tv.get("kind") == "str":
        raise AlgebraError(f"leaf field {name!r} is non-numeric text {rec.get('value')!r}")
    if ctx.collect:
        ctx.resolved.append({"kind": "field", "ref": name, "raw_value": rec.get("value"),
                             "parsed": _jsonable_typed(tv), "unit": tv.get("unit"),
                             "currency": tv.get("currency")})
        ctx.steps.append({"op": "field", "ref": name, "raw": rec.get("value"),
                          "parsed": _jsonable_typed(tv), "unit": tv.get("unit")})
    return tv


def _resolve_table_leaf(leaf: dict[str, Any], ctx: _EvalContext) -> Any:
    tname = str(leaf["table"])
    rec = ctx.fields.get(tname)
    if not isinstance(rec, dict) or not rec.get("grounded"):
        tables_ok = isinstance(ctx.tables, dict) and bool(ctx.tables.get("items"))
        if not tables_ok:
            if ctx.allow_null_leaves:
                return {"kind": "null", "num": None, "date": None, "bool": None,
                        "str": None, "currency": None, "unit": ""}
            raise AlgebraError(f"leaf table {tname!r} is ungrounded")
    elif rec.get("decision") == "NEEDS_REVIEW":
        if ctx.allow_null_leaves:
            return {"kind": "null", "num": None, "date": None, "bool": None,
                    "str": None, "currency": None, "unit": ""}
        raise AlgebraError(f"leaf table {tname!r} is NEEDS_REVIEW")
    table_value = rec.get("value") if isinstance(rec, dict) else None
    cells = _resolve_table_cells(table_value, leaf.get("row"), leaf.get("column"),
                                 tables_reconciliation=ctx.tables, table_name=tname)
    single = leaf.get("row") is not None and leaf.get("column") is not None
    tvs: list[dict[str, Any]] = []
    for cell in cells:
        tv = _typed_value(cell)
        tv = _apply_leaf_assertion(tv, leaf, f"table {tname!r}")
        if tv.get("kind") in ("null", "str"):
            raise AlgebraError(f"table {tname!r} cell {cell!r} is non-numeric")
        tvs.append(tv)
    label = f"{tname}.{leaf.get('row') or '*'}.{leaf.get('column') or '*'}"
    if single:
        tv = tvs[0]
        if ctx.collect:
            ctx.resolved.append({"kind": "table", "ref": label, "raw_value": cells[0],
                                 "parsed": _jsonable_typed(tv), "unit": tv.get("unit"),
                                 "currency": tv.get("currency")})
            ctx.steps.append({"op": "table", "ref": label, "raw": cells[0],
                              "parsed": _jsonable_typed(tv), "unit": tv.get("unit")})
        return tv
    if ctx.collect:
        ctx.resolved.append({"kind": "table_range", "ref": label,
                             "raw_value": list(cells),
                             "parsed": [_jsonable_typed(t) for t in tvs],
                             "unit": tvs[0].get("unit") if tvs else "",
                             "currency": tvs[0].get("currency") if tvs else None})
        ctx.steps.append({"op": "table_range", "ref": label, "count": len(tvs),
                          "unit": tvs[0].get("unit") if tvs else ""})
    return tvs


def _jsonable_typed(tv: dict[str, Any]) -> Any:
    kind = tv.get("kind")
    if kind == "date" and isinstance(tv.get("date"), _dt.date):
        return tv["date"].isoformat()
    if kind == "bool":
        return bool(tv.get("bool"))
    if kind == "str":
        return tv.get("str")
    if kind == "null":
        return None
    return tv.get("num")


def _tv_display(tv: dict[str, Any]) -> Any:
    return _jsonable_typed(tv)


def _flatten_tvs(items: list[Any], op: str) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for it in items:
        if isinstance(it, list):
            if op not in ("add", "sum", "min", "max"):
                raise AlgebraError(f"op {op!r} cannot take a table range")
            flat.extend(it)
        else:
            flat.append(it)
    return flat


def _require_commensurate(tvs: list[dict[str, Any]], op: str) -> str:
    kinds = {t.get("kind") for t in tvs}
    if len(kinds) > 1:
        raise AlgebraError(f"op {op!r}: mixed kinds {sorted(str(k) for k in kinds)}")
    kind = next(iter(kinds))
    if kind == "money":
        curs = {t.get("currency") for t in tvs}
        if len(curs) > 1:
            raise AlgebraError(f"op {op!r}: mixed currencies {sorted(str(c) for c in curs)}; wrap in convert")
        return "money"
    if kind == "number":
        units = {t.get("unit") or "" for t in tvs}
        if len(units) > 1:
            raise AlgebraError(f"op {op!r}: mixed units {sorted(units)}; wrap in convert")
        return "number"
    if kind in ("pct", "dur", "date", "bool", "str"):
        return str(kind)
    raise AlgebraError(f"op {op!r}: unsupported kind {kind!r}")


def _eval_op(op: str, raw_args: list[Any], node: dict[str, Any], ctx: _EvalContext) -> Any:
    if op == "coalesce":
        for i, sub in enumerate(node["args"]):
            sub_ctx = _EvalContext(ctx.fields, tables_reconciliation=ctx.tables, allow_null_leaves=True)
            sub_ctx.steps = ctx.steps
            sub_ctx.resolved = ctx.resolved
            try:
                val = _eval_node(sub, sub_ctx)
            except AlgebraError:
                continue
            if isinstance(val, list):
                val = val[0] if val else {"kind": "null"}
            if isinstance(val, dict) and val.get("kind") != "null":
                ctx.steps.append({"op": "coalesce", "picked": i, "output": _tv_display(val),
                                  "unit": val.get("unit")})
                return val
        raise AlgebraError("coalesce: every operand is null or ungrounded")
    if op == "if_else":
        cond = _eval_node(node["args"][0], ctx)
        if isinstance(cond, list):
            raise AlgebraError("if_else: condition must be scalar")
        flag = _as_bool(cond, "if_else")
        branch = node["args"][1] if flag else node["args"][2]
        other = node["args"][2] if flag else node["args"][1]
        val = _eval_node(branch, ctx)
        if isinstance(val, list):
            raise AlgebraError("if_else: branches must be scalar")
        try:
            probe_ctx = _EvalContext(ctx.fields, tables_reconciliation=ctx.tables, allow_null_leaves=True)
            other_val = _eval_node(other, probe_ctx)
            if isinstance(other_val, dict) and other_val.get("kind") != "null":
                _require_commensurate([val, other_val], "if_else")
        except AlgebraError as e:
            if "mixed" in str(e) or " kinds" in str(e):
                raise
        if not isinstance(val, dict) or val.get("kind") == "null":
            raise AlgebraError("if_else: taken branch is null")
        ctx.steps.append({"op": "if_else", "cond": flag, "output": _tv_display(val),
                          "unit": val.get("unit")})
        return val

    vals = [_eval_node(a, ctx) for a in node["args"]]
    if op in ("add", "sum", "min", "max"):
        flat = _flatten_tvs(vals, op)
        if any(v.get("kind") == "null" for v in flat):
            raise AlgebraError(f"op {op!r}: null operand")
        kind = _require_commensurate(flat, op)
        if kind == "date":
            raise AlgebraError(f"op {op!r}: dates cannot be aggregated")
        if kind == "bool":
            raise AlgebraError(f"op {op!r}: booleans cannot be aggregated")
        if kind == "str":
            raise AlgebraError(f"op {op!r}: text cannot be aggregated")
        nums = [float(v["num"]) for v in flat]
        if op == "min":
            res = min(nums)
        elif op == "max":
            res = max(nums)
        else:
            res = sum(nums)
        return _wrap_numeric_result(kind, flat, res, op, ctx)
    if op == "sub":
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError("op 'sub' needs scalar operands")
        if a.get("kind") == "null" or b.get("kind") == "null":
            raise AlgebraError("op 'sub': null operand")
        if a["kind"] == "date" and b["kind"] == "date":
            days = float((a["date"] - b["date"]).days)
            out = {"kind": "dur", "num": days, "date": None, "bool": None,
                   "str": None, "currency": None, "unit": "days"}
            ctx.steps.append({"op": "sub", "inputs": [_tv_display(a), _tv_display(b)],
                              "output": days, "unit": "days"})
            return out
        if a["kind"] == "date" and b["kind"] == "dur":
            out_date = a["date"] + _dt.timedelta(days=-int(round(float(b["num"]))))
            out = {"kind": "date", "num": None, "date": out_date, "bool": None,
                   "str": None, "currency": None, "unit": "date"}
            ctx.steps.append({"op": "sub", "inputs": [_tv_display(a), _tv_display(b)],
                              "output": out_date.isoformat(), "unit": "date"})
            return out
        kind = _require_commensurate([a, b], op)
        if kind in ("date", "bool", "str"):
            raise AlgebraError(f"op 'sub' cannot combine {kind}")
        return _wrap_numeric_result(kind, [a, b], float(a["num"]) - float(b["num"]), op, ctx)
    if op == "mul":
        flat = _flatten_tvs(vals, op)
        if any(v.get("kind") == "null" for v in flat):
            raise AlgebraError("op 'mul': null operand")
        return _eval_mul(flat, ctx)
    if op == "div":
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError("op 'div' needs scalar operands")
        if a.get("kind") == "null" or b.get("kind") == "null":
            raise AlgebraError("op 'div': null operand")
        return _eval_div(a, b, ctx)
    if op == "pct_of":
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError("op 'pct_of' needs scalar operands")
        if a.get("kind") == "null" or b.get("kind") == "null":
            raise AlgebraError("op 'pct_of': null operand")
        kind = _require_commensurate([a, b], op)
        if kind in ("date", "bool", "str"):
            raise AlgebraError("op 'pct_of' needs numerics")
        den = float(b["num"])
        if den == 0.0:
            raise AlgebraError("op 'pct_of': division by zero")
        res = _round_num(float(a["num"]) / den * 100.0)
        out = {"kind": "pct", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": "%"}
        ctx.steps.append({"op": "pct_of", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": "%"})
        return out
    if op == "ratio":
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError("op 'ratio' needs scalar operands")
        if a.get("kind") == "null" or b.get("kind") == "null":
            raise AlgebraError("op 'ratio': null operand")
        kind = _require_commensurate([a, b], op)
        if kind in ("date", "bool", "str"):
            raise AlgebraError("op 'ratio' needs numerics")
        den = float(b["num"])
        if den == 0.0:
            raise AlgebraError("op 'ratio': division by zero")
        res = _round_num(float(a["num"]) / den)
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ""}
        ctx.steps.append({"op": "ratio", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ""})
        return out
    if op == "date_add_days":
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError("op 'date_add_days' needs scalar operands")
        if a.get("kind") != "date":
            raise AlgebraError(f"op 'date_add_days': first operand must be a date, got {a.get('kind')}")
        if b.get("kind") == "dur":
            days = float(b["num"])
        elif b.get("kind") == "number" and not b.get("unit"):
            days = float(b["num"])
        else:
            raise AlgebraError(f"op 'date_add_days': days must be a plain number, got {b.get('kind')}:{b.get('unit')}")
        if abs(days - round(days)) > 1e-9:
            raise AlgebraError("op 'date_add_days': days must be integral")
        out_date = a["date"] + _dt.timedelta(days=int(round(days)))
        out = {"kind": "date", "num": None, "date": out_date, "bool": None,
               "str": None, "currency": None, "unit": "date"}
        ctx.steps.append({"op": "date_add_days", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": out_date.isoformat(), "unit": "date"})
        return out
    if op in ("gt", "ge", "lt", "le", "eq", "ne"):
        a, b = vals
        if isinstance(a, list) or isinstance(b, list):
            raise AlgebraError(f"op {op!r} needs scalar operands")
        if a.get("kind") == "null" or b.get("kind") == "null":
            res = (op == "eq") if (a.get("kind") == "null" and b.get("kind") == "null") else (op == "ne")
            if a.get("kind") == "null" or b.get("kind") == "null":
                out = {"kind": "bool", "num": 1.0 if res else 0.0, "date": None,
                       "bool": res, "str": None, "currency": None, "unit": "bool"}
                ctx.steps.append({"op": op, "inputs": [_tv_display(a), _tv_display(b)],
                                  "output": res, "unit": "bool"})
                return out
        result = _compare(op, a, b)
        out = {"kind": "bool", "num": 1.0 if result else 0.0, "date": None,
               "bool": result, "str": None, "currency": None, "unit": "bool"}
        ctx.steps.append({"op": op, "inputs": [_tv_display(a), _tv_display(b)],
                          "output": result, "unit": "bool"})
        return out
    if op in ("and", "or"):
        flags = [_as_bool(v, op) for v in _flatten_tvs(vals, "and")]
        res = all(flags) if op == "and" else any(flags)
        out = {"kind": "bool", "num": 1.0 if res else 0.0, "date": None,
               "bool": res, "str": None, "currency": None, "unit": "bool"}
        ctx.steps.append({"op": op, "inputs": flags, "output": res, "unit": "bool"})
        return out
    if op == "not":
        flag = _as_bool(vals[0], op)
        res = not flag
        out = {"kind": "bool", "num": 1.0 if res else 0.0, "date": None,
               "bool": res, "str": None, "currency": None, "unit": "bool"}
        ctx.steps.append({"op": op, "inputs": [flag], "output": res, "unit": "bool"})
        return out
    if op in _CONVERT_OPS:
        inner = vals[0]
        if isinstance(inner, list):
            raise AlgebraError(f"op {op!r} needs a scalar operand")
        if inner.get("kind") == "null":
            raise AlgebraError(f"op {op!r}: null operand")
        return _eval_convert(op, inner, node, ctx)
    raise AlgebraError(f"unsupported op {op!r}")


def _wrap_numeric_result(kind: str, operands: list[dict[str, Any]], res: float, op: str,
                         ctx: _EvalContext) -> dict[str, Any]:
    if kind == "money":
        cur = operands[0].get("currency")
        out = {"kind": "money", "num": _round_money(res), "date": None, "bool": None,
               "str": None, "currency": cur, "unit": cur}
        ctx.steps.append({"op": op, "inputs": [_tv_display(v) for v in operands],
                          "output": out["num"], "unit": cur})
        return out
    if kind == "pct":
        out = {"kind": "pct", "num": _round_num(res), "date": None, "bool": None,
               "str": None, "currency": None, "unit": "%"}
        ctx.steps.append({"op": op, "inputs": [_tv_display(v) for v in operands],
                          "output": out["num"], "unit": "%"})
        return out
    if kind == "dur":
        out = {"kind": "dur", "num": round(float(res), 4), "date": None, "bool": None,
               "str": None, "currency": None, "unit": "days"}
        ctx.steps.append({"op": op, "inputs": [_tv_display(v) for v in operands],
                          "output": out["num"], "unit": "days"})
        return out
    unit = operands[0].get("unit") or ""
    out_v = _num_out([float(v["num"]) for v in operands], res)
    out = {"kind": "number", "num": float(out_v), "date": None, "bool": None,
           "str": None, "currency": None, "unit": unit}
    ctx.steps.append({"op": op, "inputs": [_tv_display(v) for v in operands],
                      "output": out_v, "unit": unit})
    return out


def _eval_mul(operands: list[dict[str, Any]], ctx: _EvalContext) -> dict[str, Any]:
    for v in operands:
        if v.get("kind") in ("date", "bool", "str"):
            raise AlgebraError(f"op 'mul': cannot multiply {v.get('kind')}")
    monies = [v for v in operands if v.get("kind") == "money"]
    if len(monies) > 1:
        raise AlgebraError("op 'mul': money * money is undefined; wrap in convert")
    durs = [v for v in operands if v.get("kind") == "dur"]
    if durs and (monies or len(durs) > 1):
        raise AlgebraError("op 'mul': duration mixes only with scalars")
    if durs:
        factor = 1.0
        for v in operands:
            if v.get("kind") == "dur":
                continue
            if v.get("kind") == "number" and not v.get("unit"):
                factor *= float(v["num"])
            elif v.get("kind") == "pct":
                factor *= float(v["num"]) / 100.0
            else:
                raise AlgebraError(f"op 'mul': duration cannot mix with {v.get('kind')}")
        res = round(float(durs[0]["num"]) * factor, 4)
        out = {"kind": "dur", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": "days"}
        ctx.steps.append({"op": "mul", "inputs": [_tv_display(v) for v in operands],
                          "output": res, "unit": "days"})
        return out
    unitful = [v for v in operands if v.get("kind") == "number" and v.get("unit")]
    if len(unitful) > 1 and not monies:
        raise AlgebraError("op 'mul': ambiguous composite units; wrap in convert")
    for v in operands:
        if v.get("kind") not in ("money", "number", "pct"):
            raise AlgebraError(f"op 'mul': cannot multiply {v.get('kind')}")
    prod = 1.0
    for v in operands:
        if v.get("kind") == "pct":
            prod *= float(v["num"]) / 100.0
        else:
            prod *= float(v["num"])
    if monies:
        cur = monies[0].get("currency")
        res = _round_money(prod)
        out = {"kind": "money", "num": res, "date": None, "bool": None,
               "str": None, "currency": cur, "unit": cur}
        ctx.steps.append({"op": "mul", "inputs": [_tv_display(v) for v in operands],
                          "output": res, "unit": cur})
        return out
    pcts = [v for v in operands if v.get("kind") == "pct"]
    if pcts and all(v.get("kind") == "pct" for v in operands):
        res = _round_num(prod * 100.0)
        out = {"kind": "pct", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": "%"}
        ctx.steps.append({"op": "mul", "inputs": [_tv_display(v) for v in operands],
                          "output": res, "unit": "%"})
        return out
    unit = unitful[0].get("unit") if unitful else ""
    res = _round_num(prod)
    out = {"kind": "number", "num": res, "date": None, "bool": None,
           "str": None, "currency": None, "unit": unit or ""}
    ctx.steps.append({"op": "mul", "inputs": [_tv_display(v) for v in operands],
                      "output": res, "unit": unit or ""})
    return out


def _eval_div(a: dict[str, Any], b: dict[str, Any], ctx: _EvalContext) -> dict[str, Any]:
    ka, kb = a.get("kind"), b.get("kind")
    if ka in ("date", "bool", "str") or kb in ("date", "bool", "str"):
        raise AlgebraError("op 'div': dates/booleans/text cannot divide")
    denom = float(b["num"]) / 100.0 if kb == "pct" else float(b["num"]) if kb in ("money", "number", "pct", "dur") else None
    if denom is None:
        raise AlgebraError(f"op 'div': bad divisor kind {kb!r}")
    if denom == 0.0:
        raise AlgebraError("op 'div': division by zero")
    numer = float(a["num"]) / 100.0 if ka == "pct" and kb != "pct" else None
    if ka == "money" and kb == "money":
        if a.get("currency") != b.get("currency"):
            raise AlgebraError(f"op 'div': mixed currencies {a.get('currency')} vs {b.get('currency')}")
        res = _round_num(float(a["num"]) / float(b["num"]))
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ""}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ""})
        return out
    if ka == "money" and kb in ("number", "pct", "dur"):
        if kb == "number" and b.get("unit"):
            res = _round_money(float(a["num"]) / float(b["num"]))
            out = {"kind": "money", "num": res, "date": None, "bool": None,
                   "str": None, "currency": a.get("currency"), "unit": a.get("currency")}
            ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                              "output": res, "unit": a.get("currency")})
            return out
        res = _round_money(float(a["num"]) / denom)
        out = {"kind": "money", "num": res, "date": None, "bool": None,
               "str": None, "currency": a.get("currency"), "unit": a.get("currency")}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": a.get("currency")})
        return out
    if ka == "money":
        raise AlgebraError(f"op 'div': money cannot divide by {kb}")
    if ka == "dur" and kb == "dur":
        res = _round_num(float(a["num"]) / float(b["num"]))
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ""}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ""})
        return out
    if ka == "dur" and kb in ("number", "pct"):
        if kb == "number" and b.get("unit"):
            raise AlgebraError("op 'div': duration cannot divide by unit-ful")
        res = round(float(a["num"]) / denom, 4)
        out = {"kind": "dur", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": "days"}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": "days"})
        return out
    if ka == "number" and kb == "number":
        ua, ub = a.get("unit") or "", b.get("unit") or ""
        if ua and ub and ua != ub:
            raise AlgebraError(f"op 'div': mixed units {ua!r} vs {ub!r}")
        if ua and ub:
            res = _round_num(float(a["num"]) / float(b["num"]))
            out = {"kind": "number", "num": res, "date": None, "bool": None,
                   "str": None, "currency": None, "unit": ""}
            ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                              "output": res, "unit": ""})
            return out
        if ub and not ua:
            raise AlgebraError("op 'div': unitless cannot divide by unit-ful")
        res = _round_num(float(a["num"]) / float(b["num"]))
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ua}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ua})
        return out
    if ka == "pct" and kb == "pct":
        res = _round_num(float(a["num"]) / float(b["num"]))
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ""}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ""})
        return out
    if ka == "pct" and kb == "number" and not b.get("unit"):
        res = _round_num(float(a["num"]) / float(b["num"]))
        out = {"kind": "pct", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": "%"}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": "%"})
        return out
    if ka == "number" and not a.get("unit") and kb == "pct":
        _ = numer
        res = _round_num(float(a["num"]) / (float(b["num"]) / 100.0))
        out = {"kind": "number", "num": res, "date": None, "bool": None,
               "str": None, "currency": None, "unit": ""}
        ctx.steps.append({"op": "div", "inputs": [_tv_display(a), _tv_display(b)],
                          "output": res, "unit": ""})
        return out
    raise AlgebraError(f"op 'div': cannot divide {ka} by {kb}")


def _compare(op: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    ka, kb = a.get("kind"), b.get("kind")
    if ka != kb:
        raise AlgebraError(f"op {op!r}: mixed kinds {ka} vs {kb}")
    if ka == "money" and a.get("currency") != b.get("currency"):
        raise AlgebraError(f"op {op!r}: mixed currencies {a.get('currency')} vs {b.get('currency')}")
    if ka == "number" and (a.get("unit") or "") != (b.get("unit") or ""):
        raise AlgebraError(f"op {op!r}: mixed units {a.get('unit')!r} vs {b.get('unit')!r}")
    if ka in ("money", "number", "pct", "dur"):
        xa, xb = float(a["num"]), float(b["num"])
        tol = _MONEY_TOL if ka == "money" else _NUM_TOL
        if op == "eq":
            return abs(xa - xb) <= tol
        if op == "ne":
            return abs(xa - xb) > tol
        if op == "lt":
            return xa < xb - tol
        if op == "le":
            return xa <= xb + tol
        if op == "gt":
            return xa > xb + tol
        if op == "ge":
            return xa >= xb - tol
    if ka == "date":
        xa, xb = a["date"], b["date"]
        if op == "eq":
            return xa == xb
        if op == "ne":
            return xa != xb
        if op == "lt":
            return xa < xb
        if op == "le":
            return xa <= xb
        if op == "gt":
            return xa > xb
        if op == "ge":
            return xa >= xb
    if ka == "bool":
        xa, xb = bool(a.get("bool")), bool(b.get("bool"))
        if op == "eq":
            return xa == xb
        if op == "ne":
            return xa != xb
        raise AlgebraError(f"op {op!r}: booleans support only eq/ne")
    if ka == "str":
        xa, xb = str(a.get("str")), str(b.get("str"))
        if op == "eq":
            return xa == xb
        if op == "ne":
            return xa != xb
        raise AlgebraError(f"op {op!r}: text supports only eq/ne")
    raise AlgebraError(f"op {op!r}: cannot compare {ka}")


def _eval_convert(op: str, inner: dict[str, Any], node: dict[str, Any], ctx: _EvalContext) -> dict[str, Any]:
    rate = float(node["rate"])
    to_cur = node.get("to_currency")
    to_unit = node.get("to_unit")
    if to_cur is not None:
        if inner.get("kind") == "money":
            res = _round_money(float(inner["num"]) * rate)
        elif inner.get("kind") == "number" and not inner.get("unit"):
            res = _round_money(float(inner["num"]) * rate)
        else:
            raise AlgebraError(f"op {op!r}: currency target needs money or plain number, got {inner.get('kind')}")
        out = {"kind": "money", "num": res, "date": None, "bool": None,
               "str": None, "currency": to_cur, "unit": to_cur}
        ctx.steps.append({"op": op, "inputs": [_tv_display(inner)], "rate": rate,
                          "output": res, "unit": to_cur,
                          "from": inner.get("currency") or inner.get("unit")})
        return out
    if inner.get("kind") != "number":
        raise AlgebraError(f"op {op!r}: unit target needs a number, got {inner.get('kind')}")
    res = _round_num(float(inner["num"]) * rate)
    out = {"kind": "number", "num": res, "date": None, "bool": None,
           "str": None, "currency": None, "unit": to_unit or ""}
    ctx.steps.append({"op": op, "inputs": [_tv_display(inner)], "rate": rate,
                      "output": res, "unit": to_unit or "",
                      "from": inner.get("unit")})
    return out


def _eval_node(node: dict[str, Any], ctx: _EvalContext) -> Any:
    if "const" in node:
        tv = _typed_value(node.get("const"))
        if tv.get("kind") == "str":
            raise AlgebraError(f"const literal {node.get('const')!r} is non-numeric text")
        if ctx.collect:
            ctx.steps.append({"op": "const", "raw": node.get("const"),
                              "parsed": _tv_display(tv), "unit": tv.get("unit")})
        return tv
    if "field" in node:
        return _resolve_field_leaf(node, ctx)
    if "table" in node:
        return _resolve_table_leaf(node, ctx)
    op = str(node.get("op"))
    return _eval_op(op, [], node, ctx)


def evaluate_compiled(
    compiled: dict[str, Any],
    fields: dict[str, dict[str, Any]],
    *,
    tables_reconciliation: dict[str, Any] | None = None,
    tolerance: float | None = None,
    light: bool = False,
) -> dict[str, Any]:
    """Evaluate an already-compiled expression (compile_expr output).

    Identical result shape/semantics to :func:`evaluate` without the
    per-call AST recompilation; for hot loops holding compiled nodes.
    ``light=True`` skips leaf step/resolved collection (hot loops that
    read only value/kind/currency/unit).
    """
    ctx = _EvalContext(fields, tables_reconciliation=tables_reconciliation,
                       collect=not light)
    result = _eval_node(compiled, ctx)
    if isinstance(result, list):
        raise AlgebraError("top-level expression resolved to a table range")
    if not isinstance(result, dict) or result.get("kind") == "null":
        raise AlgebraError("expression resolved to null")
    value = _tv_display(result)
    if isinstance(value, float):
        value = round(value, 6)
    return {
        "op": compiled.get("op", "const"),
        "args": compiled.get("args", [compiled] if "op" not in compiled else []),
        "expr": compiled,
        "resolved_operands": ctx.resolved,
        "unit": result.get("unit") or "",
        "currency": result.get("currency"),
        "value": value,
        "kind": result.get("kind"),
        "steps": ctx.steps,
        "tolerance": tolerance,
        "algebra_version": ALGEBRA_VERSION,
    }


def evaluate(
    expr: Any,
    fields: dict[str, dict[str, Any]],
    *,
    tables_reconciliation: dict[str, Any] | None = None,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Evaluate a pure-data expression against grounded field records."""
    compiled = compile_expr(expr)
    ctx = _EvalContext(fields, tables_reconciliation=tables_reconciliation)
    result = _eval_node(compiled, ctx)
    if isinstance(result, list):
        raise AlgebraError("top-level expression resolved to a table range")
    if not isinstance(result, dict) or result.get("kind") == "null":
        raise AlgebraError("expression resolved to null")
    value = _tv_display(result)
    if isinstance(value, float):
        value = round(value, 6)
    return {
        "op": compiled.get("op", "const"),
        "args": compiled.get("args", [compiled] if "op" not in compiled else []),
        "expr": compiled,
        "resolved_operands": ctx.resolved,
        "unit": result.get("unit") or "",
        "currency": result.get("currency"),
        "value": value,
        "kind": result.get("kind"),
        "steps": ctx.steps,
        "tolerance": tolerance,
        "algebra_version": ALGEBRA_VERSION,
    }


def _error_kind(exc: Exception) -> str:
    msg = str(exc).lower()
    if "needs_review" in msg or "ungrounded" in msg:
        return "UNGROUNDED_OPERAND"
    if "currency" in msg or "currencies" in msg:
        return "CURRENCY_MISMATCH"
    if "unit" in msg or "kinds" in msg or "kind" in msg:
        return "UNIT_MISMATCH"
    if "zero" in msg:
        return "DIV_BY_ZERO"
    if "row" in msg or "column" in msg or "cell" in msg or "table" in msg:
        return "MISSING_CELL"
    if "cycle" in msg:
        return "CYCLE"
    if "args" in msg or "arity" in msg or "expects" in msg:
        return "ARITY_ERROR"
    if "parse" in msg or "non-numeric" in msg or "literal" in msg:
        return "PARSE_ERROR"
    return "EVAL_ERROR"


def _failed_derivation(expr: Any, exc: Exception, partial: _EvalContext | None = None) -> dict[str, Any]:
    try:
        compiled = compile_expr(expr)
    except Exception:
        compiled = {"op": "unknown", "args": []}
    op = compiled.get("op", "const") if isinstance(compiled, dict) else "unknown"
    args = compiled.get("args", []) if isinstance(compiled, dict) else []
    return {
        "op": op,
        "args": args,
        "expr": compiled,
        "resolved_operands": list(partial.resolved) if partial else [],
        "unit": None,
        "currency": None,
        "value": None,
        "steps": list(partial.steps) if partial else [],
        "error": str(exc),
        "error_kind": _error_kind(exc),
        "algebra_version": ALGEBRA_VERSION,
    }


def evaluate_derived_fields(
    derived_specs: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    fields: dict[str, dict[str, Any]],
    *,
    tables_reconciliation: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate derived specs in dependency order over base + derived records."""
    if not derived_specs:
        return {}
    ordered = order_derived_specs(list(derived_specs))
    combined: dict[str, dict[str, Any]] = dict(fields)
    out: dict[str, dict[str, Any]] = {}
    for spec in ordered:
        name = str(spec.get("name"))
        expr = spec.get("expr")
        tolerance = spec.get("tolerance")
        want_unit = spec.get("unit")
        want_cur = spec.get("currency")
        want_scale = spec.get("scale")
        ctx = _EvalContext(combined, tables_reconciliation=tables_reconciliation)
        try:
            compiled = compile_expr(expr)
            result = _eval_node(compiled, ctx)
            if isinstance(result, list):
                raise AlgebraError("top-level expression resolved to a table range")
            if not isinstance(result, dict) or result.get("kind") == "null":
                raise AlgebraError("expression resolved to null")
            if want_cur is not None:
                want_c = str(want_cur).strip().upper()
                if result.get("kind") != "money" or result.get("currency") != want_c:
                    raise AlgebraError(
                        f"derived {name!r}: currency {result.get('currency')} != declared {want_c}")
            if want_unit is not None:
                want_u = _norm_unit(want_unit) if result.get("kind") == "number" else str(want_unit).strip()
                got_u = result.get("unit") or ""
                cmp_want = want_u.upper() if result.get("kind") == "money" else want_u
                cmp_got = str(got_u).upper() if result.get("kind") == "money" else _norm_unit(got_u)
                if cmp_got != cmp_want:
                    raise AlgebraError(f"derived {name!r}: unit {got_u!r} != declared {want_unit!r}")
            want_type = str(spec.get("type") or "number").strip().lower()
            if want_type in ("money", "number", "pct", "date", "dur") and result.get("kind") != want_type:
                raise AlgebraError(
                    f"derived {name!r}: kind {result.get('kind')} != declared type {want_type!r}")
            value = _tv_display(result)
            if isinstance(value, float):
                value = round(value, 6)
            scale_f = 1.0
            if want_scale is not None:
                try:
                    scale_f = float(want_scale)
                except (TypeError, ValueError):
                    raise AlgebraError(f"derived {name!r}: bad scale {want_scale!r}") from None
                if scale_f != 1.0:
                    if result.get("kind") not in ("money", "number", "pct", "dur"):
                        raise AlgebraError(f"derived {name!r}: scale needs a numeric result")
                    value = round(float(value) * scale_f, 6)
                    ctx.steps.append({"op": "scale", "factor": scale_f, "output": value,
                                      "unit": result.get("unit") or ""})
            derivation = {
                "op": compiled.get("op", "const"),
                "args": compiled.get("args", [compiled] if "op" not in compiled else []),
                "expr": compiled,
                "resolved_operands": ctx.resolved,
                "unit": result.get("unit") or "",
                "currency": result.get("currency"),
                "value": value,
                "kind": result.get("kind"),
                "steps": ctx.steps,
                "tolerance": tolerance,
                "scale": scale_f,
                "algebra_version": ALGEBRA_VERSION,
            }
            leaf_names: list[str] = []
            for leaf in collect_leaf_refs(compiled):
                if leaf.get("field"):
                    leaf_names.append(str(leaf["field"]))
                elif leaf.get("table"):
                    leaf_names.append(str(leaf["table"]))
            rec = {
                "value": value,
                "grounded": True,
                "derived": True,
                "derivation": derivation,
                "unit": result.get("unit") or "",
                "source": "derived",
                "confidence": "high",
                "depends_on": leaf_names,
            }
            if result.get("currency"):
                rec["currency"] = result["currency"]
            out[name] = rec
            combined[name] = rec
        except AlgebraError as exc:
            derivation = _failed_derivation(expr, exc, ctx)
            leaf_names = []
            try:
                for leaf in collect_leaf_refs(compile_expr(expr)):
                    if leaf.get("field"):
                        leaf_names.append(str(leaf["field"]))
                    elif leaf.get("table"):
                        leaf_names.append(str(leaf["table"]))
            except AlgebraError:
                pass
            kind = _error_kind(exc)
            abstain = {
                "UNGROUNDED_OPERAND": "UNGROUNDED_OPERAND",
                "CURRENCY_MISMATCH": "UNIT_MISMATCH",
                "UNIT_MISMATCH": "UNIT_MISMATCH",
                "DIV_BY_ZERO": "DERIVATION_FAILED",
                "MISSING_CELL": "UNGROUNDED_OPERAND",
            }.get(kind, "DERIVATION_FAILED")
            rec = {
                "value": None,
                "grounded": False,
                "derived": True,
                "derivation": derivation,
                "source": "derived",
                "confidence": "none",
                "depends_on": leaf_names,
                "abstain_kind": abstain,
                "note": str(exc),
            }
            out[name] = rec
            combined[name] = rec
    return out


def _values_match(stored: Any, replayed: Any, kind: str | None, tolerance: float | None) -> bool:
    if stored is None or replayed is None:
        return stored is None and replayed is None
    if kind == "date":
        return str(stored) == str(replayed)
    if kind == "bool":
        return bool(stored) is bool(replayed)
    if isinstance(stored, bool) or isinstance(replayed, bool):
        return stored is replayed
    try:
        xs, xr = float(stored), float(replayed)
    except (TypeError, ValueError):
        return str(stored) == str(replayed)
    if tolerance is not None:
        try:
            tol = float(tolerance)
        except (TypeError, ValueError):
            tol = _NUM_TOL
        return abs(xs - xr) <= max(tol, 1e-12)
    if kind == "money":
        return abs(xs - xr) <= _MONEY_TOL
    if kind == "pct":
        return abs(xs - xr) <= 0.01
    return abs(xs - xr) <= max(_NUM_TOL, 1e-6 * max(abs(xs), abs(xr)))


def replay_derivation(
    derivation: dict[str, Any],
    fields: dict[str, dict[str, Any]],
    *,
    tables_reconciliation: dict[str, Any] | None = None,
    require_leaf: bool = False,
) -> dict[str, Any]:
    """Re-execute a stored derivation AST from leaf values at $0."""
    if not isinstance(derivation, dict):
        return {"ok": False, "error": "derivation must be an object"}
    if derivation.get("error"):
        return {"ok": True, "skipped": True, "reason": "failed derivation replays as fail-closed"}
    expr = derivation.get("expr")
    if expr is None and derivation.get("op") is not None:
        expr = {"op": derivation.get("op"), "args": derivation.get("args", [])}
    if expr is None:
        return {"ok": False, "error": "derivation holds no expr"}
    try:
        compiled = compile_expr(expr)
    except AlgebraError as exc:
        return {"ok": False, "error": f"bad derivation expr: {exc}"}
    # Evaluate AST directly so short-circuit ops (coalesce / if_else) only
    # demand grounding on actually taken leaves; every resolved leaf still
    # checks grounded/value/NEEDS_REVIEW inside _eval_node.
    ctx = _EvalContext(fields, tables_reconciliation=tables_reconciliation)
    try:
        result = _eval_node(compiled, ctx)
    except AlgebraError as exc:
        return {"ok": False, "error": f"replay failed: {exc}"}
    if require_leaf and not ctx.resolved:
        return {"ok": False, "error": "derived field has no grounded leaf references"}
    if isinstance(result, list):
        return {"ok": False, "error": "replay resolved to a table range"}
    if not isinstance(result, dict) or result.get("kind") == "null":
        return {"ok": False, "error": "replay resolved to null"}
    replayed_value: Any = _tv_display(result)
    if isinstance(replayed_value, float):
        replayed_value = round(replayed_value, 6)
    try:
        stored_scale = float(derivation.get("scale", 1.0))
    except (TypeError, ValueError):
        return {"ok": False, "error": "derivation holds a bad scale"}
    if stored_scale != 1.0:
        if result.get("kind") not in ("money", "number", "pct", "dur"):
            return {"ok": False, "error": "derivation scale needs a numeric result"}
        replayed_value = round(float(replayed_value) * stored_scale, 6)
    stored_value = derivation.get("value")
    kind = derivation.get("kind") or result.get("kind")
    tolerance = derivation.get("tolerance")
    if not _values_match(stored_value, replayed_value, kind, tolerance):
        return {"ok": False, "error": f"value mismatch stored={stored_value!r} replayed={replayed_value!r}",
                "stored": stored_value, "replayed": replayed_value}
    stored_unit = derivation.get("unit")
    replayed_unit = result.get("unit") or ""
    if stored_unit is not None and str(stored_unit) != str(replayed_unit):
        if not (str(stored_unit).upper() == str(replayed_unit).upper() and kind == "money"):
            return {"ok": False, "error": f"unit mismatch stored={stored_unit!r} replayed={replayed_unit!r}"}
    stored_cur = derivation.get("currency")
    if stored_cur is not None and stored_cur != result.get("currency"):
        return {"ok": False, "error": f"currency mismatch stored={stored_cur!r} replayed={result.get('currency')!r}"}
    return {"ok": True, "value": replayed_value, "unit": replayed_unit,
            "currency": result.get("currency"), "kind": result.get("kind")}
