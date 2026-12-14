"""Table dispatcher: header match -> rows as items with cell bboxes.

Branch 6 query-time half (moved verbatim from core). Parse-time structure
(Table detection) stays in ingest; packs own their column keys.
"""
from __future__ import annotations

import functools
import re as _re

from ..ingest.types import Document

_FOOTER_RE = _re.compile(r"(?i)\b(subtotals?|totals?|balance|amount due|grand total)\b")
_SUMMARY_RE = _re.compile(
    r"(?i)^\s*(subtotals?|totals?|balance|amount due|grand total|total due)\s*:?\s*$")

_SOURCE_RE = _re.compile(r"(?i)^\s*source\s*:")

_MONEY_RE = _re.compile(r"[$%£€¥]|\d{1,3}(,\d{3})+(\.\d+)?|\d,\d{2}(?!\d)"
                        r"|\b(?:USD|EUR|GBP)\s*[\d,]+")
_NUMERIC_TOK = _re.compile(r"^\(?[\d.]+\)?$")
_YEAR_ONLY = _re.compile(r"^\(?\d{4}\)?$")
_FUSE_CAP = 4  # max leading rows absorbed into the header block
_FUSE_WORDS = 7  # fused cells are labels, not sentences

def _is_data_row(row: list[str] | None) -> bool:
    """A row carries values (not header text) if any cell does.

    Money is $/£/€/¥/%, thousands separators, a whole numeric cell, or
    2+ bare numbers ('1 1' quantities). One embedded digit ('Less than
    1 year', 'Sep. 30, 2014 (1)') is header phrasing, not a value;
    parenthesized groups count only when they ARE the cell ('(3.5)').
    A row of nothing but years ('2011', '2010') labels columns.
    """
    return _is_data_row_t(tuple(row or ()))


_PAREN_STRIP_RE = _re.compile(r"\([^()]*\)")
_DIGIT_RE = _re.compile(r"\d")
_ALPHA_RE = _re.compile(r"[a-z]")
_NON_ALNUM_RE = _re.compile(r"[^a-z0-9]+")
_FN_PAREN_RE = _re.compile(r"\(\d{1,2}\)")
_VALUE_CELL_RE = _re.compile(r"[$£€¥]\s*\d|\d[\d,.]*\s*%|\b(?:USD|EUR|GBP)\s*[\d,]+")

@functools.lru_cache(maxsize=4096)
def _is_data_row_t(row_t: tuple[str | None, ...]) -> bool:
    cells = [s for c in row_t if (s := (c or "").strip())]
    if not cells: return False
    if all(_YEAR_ONLY.match(c) for c in cells): return False
    for c in cells:
        if _MONEY_RE.search(c): return True
        if _NUMERIC_TOK.match(c) and not _YEAR_ONLY.match(c): return True
        bare = _PAREN_STRIP_RE.sub("", c) if "(" in c else c
        n_num = 0
        for t in bare.split():
            if _NUMERIC_TOK.match(t) and not _YEAR_ONLY.match(t):
                n_num += 1
                if n_num >= 2: return True
    return False

_YEAR_UNIT_CELL_RE = _re.compile(r"^\(?(?:19|20)\d{2}\)?$|^[$€£¥%]+$")

def _is_year_unit_row(row: list[str] | None) -> bool:
    """True for a stacked header row of years plus currency/percent fragments.

    SEC change columns put ``$``/``%`` cells beside bare years
    (``2025 | 2024 | 2023 | $ | %``); ``_is_data_row`` reads the ``$`` as
    money and refuses fusion, collapsing every year column onto the
    dateless first header. A row whose every filled cell is a bare year
    or a currency/percent fragment labels columns, never carries data.
    """
    cells = [(c or "").strip() for c in (row or []) if (c or "").strip()]
    if not cells: return False
    if not any(_YEAR_ONLY.match(c) for c in cells): return False
    return all(_YEAR_UNIT_CELL_RE.match(c) for c in cells)

def _fuse_leading(heads: list[str], rows: list[list[str]]) -> tuple[list[str], int]:
    """Stack leading non-data rows into per-column header text.

    Multi-line headers land half in heads, half in rows[0..]; fusion
    rejoins them before matching and keeps them out of items. Stops at
    the first data/empty/ragged/long row, fuses at most _FUSE_CAP rows,
    and only when a data row exists below (dateless tables keep every
    row). Fused cells are labels (<= _FUSE_WORDS words), never prose.
    Returns (stacked heads, n fused).
    """
    if not heads or not any(h.strip() for h in heads): return heads, 0
    if not any(_is_data_row(r) for r in rows): return heads, 0
    stacked = list(heads)
    n = 0
    for r in rows[:_FUSE_CAP]:
        if len(r) != len(heads) or (_is_data_row(r) and not _is_year_unit_row(r)): break
        if not any((c or "").strip() for c in r): break
        if any(len((c or "").split()) > _FUSE_WORDS for c in r): break  # prose sentence, not a header label
        stacked = [((h or "") + " " + (c or "")).strip() for h, c in zip(stacked, r)]
        n += 1
    return stacked, n
_PERIOD_RE = _re.compile(
    r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\.?\s+\d{1,2},?\s+(\d{4})\b")
_YEAR_TOKEN_RE = _re.compile(r"\b((?:19|20)\d{2})\b")
_PERIOD_GROUP = "__period__"  # implicit home for pure year/date money columns
_UNIT_VAL_RE = _re.compile(r"^\d[\d,]*(?:\.\d+)?\s+[A-Za-z]{1,6}$")
_SIGNED_NUM_RE = _re.compile(r"^[+-]?\(?[\d,]+(?:\.\d+)?\)?$")
_COMP_HDR_SPLIT_RE = _re.compile(r"\s*[/&]\s*")
_COMP_VAL_SPLIT_RE = _re.compile(r"\s*(?:@|×|(?<=\d)\s*x\s*(?=[$€£¥A-Z\d])|/)\s*")

@functools.lru_cache(maxsize=4096)
def _is_value_cell(c: str | None) -> bool:
    """True when cell text carries an actual numeric datum (never bare years, dates, or unit captions)."""
    s = (c or "").strip()
    if not s or not _DIGIT_RE.search(s): return False
    if _YEAR_TOKEN_RE.fullmatch(s) or _YEAR_ONLY.match(s) or _PERIOD_RE.search(s): return False
    if _FN_PAREN_RE.fullmatch(s): return False  # footnote marker like (1)
    if _VALUE_CELL_RE.search(s): return True
    if _SIGNED_NUM_RE.match(s) and not _YEAR_ONLY.fullmatch(s): return True
    if _UNIT_VAL_RE.match(s): return True
    return False

def _is_value_headed(heads: list[str], rows: list[list[str]], groups: list, label_names: list[str]) -> bool:
    """Detect value-headed tables where row 0 already carries data rather than column names."""
    if not heads or len(heads) < 2 or not rows: return False
    h0 = (heads[0] or "").strip()
    if not h0 or _is_value_cell(h0): return False
    if _SUMMARY_RE.match(_PAREN_STRIP_RE.sub("", h0)) or _FOOTER_RE.search(h0): return False
    if any(_PERIOD_RE.search(h or "") or _YEAR_TOKEN_RE.search(h or "") for h in heads): return False
    measure_syns = [syn for g, syns in groups if g not in label_names for syn in syns]
    if any(syn in (h or "").lower() for h in heads[1:] for syn in measure_syns): return False
    val_cols = [j for j in range(1, len(heads)) if _is_value_cell(heads[j])]
    if not val_cols: return False
    # Currency/percent rows with '$' or '%' in row 0 must also repeat '$' or '%' in row 1
    # to distinguish true data row-0 (Quantum) from mis-tagged financial statement headers (UNM_2014).
    for j in val_cols:
        hj = (heads[j] or "").strip()
        r0j = (rows[0][j] if j < len(rows[0]) else "").strip()
        if hj.startswith("$") and not r0j.startswith("$"): return False
        if hj.endswith("%") and not r0j.endswith("%"): return False
    for j in val_cols:
        col_vals = [r[j] if j < len(r) else "" for r in rows]
        if any(_is_value_cell(v) for v in col_vals): return True
    # Also promote compact 2-column key-value spec tables whose row 0 holds a unit/numeric datum
    if len(heads) == 2 and len(h0) <= 80 and len(rows) <= 10 and any(len((r[0] or "").strip()) > 0 for r in rows): return True
    return False

@functools.lru_cache(maxsize=8192)
def _norm_key(s: str | None) -> str:
    """Deterministic output-key slug: lowercase, non-alnum runs to one _."""
    return _NON_ALNUM_RE.sub("_", (s or "").lower()).strip("_")

def _series_key(stacked_j: str, stacked: list[str], j: int) -> str:
    """Per-column key for a series member: date token, else year token,
    else nearest-left year + own header, else own header text."""
    s = stacked_j or ""
    m = _PERIOD_RE.search(s)
    if m: return _norm_key(m.group(0))
    y = _YEAR_TOKEN_RE.search(s)
    if y: return y.group(1)
    for k in range(j - 1, -1, -1):
        ly = _YEAR_TOKEN_RE.search(stacked[k] or "")
        if ly: return _norm_key(ly.group(1) + " " + s)
    return _norm_key(s)

def _money_frac(cells: list[str]) -> float:
    """Share of non-empty body cells carrying money/numeric content."""
    vals = [(c or "").strip() for c in cells if (c or "").strip()]
    if not vals: return 0.0
    return sum(1 for c in vals
               if _MONEY_RE.search(c) or _NUMERIC_TOK.match(c)) / len(vals)
def _text_heavy(cells: list[str]) -> bool:
    """A label column: non-empty bodies are mostly non-money text."""
    vals = [(c or "").strip() for c in cells if (c or "").strip()]
    return bool(vals) and sum(1 for c in vals
                              if not (_MONEY_RE.search(c)
                                      or _NUMERIC_TOK.match(c))) / len(vals) >= 0.5

def _label_like(cells: list[str], s0: str, groups: list, label_names: list[str]) -> bool:
    """Positional-label test for the first column: mostly text (Electric),
    all years (2015 row labels), or lettered but unanchored (5.55% Notes).
    Year-token headers and measure synonyms stay measures, not labels.
    """
    vals = [(c or "").strip() for c in cells if (c or "").strip()]
    if not vals: return False
    if _text_heavy(cells): return True
    if all(_YEAR_ONLY.match(c) for c in vals): return True
    if not _ALPHA_RE.search(" ".join(vals).lower()): return False
    if _PERIOD_RE.search(s0 or "") or _YEAR_TOKEN_RE.search(s0 or ""): return False
    return not any(syn in (s0 or "") for g, syns in groups
                   if g not in label_names for syn in syns)

def _table_items(doc: Document, f: dict) -> list[dict]:
    """Row-grounded line items: header match -> rows as items with cell bboxes.

    columns is a list of header synonyms (each its own output key, the flat
    shape) or a canonical map {output key: [synonyms]} where one
    key absorbs several spellings. With series=True a canonical group may
    span several period-distinguished columns (multi-year statements);
    the label column may then be positional (empty header, text bodies).
    Series members emit under deterministic per-column keys; single
    columns keep their canonical key.
    """
    all_cols_mode = bool(f.get("all_columns"))
    raw_cols = f.get("columns", [])
    if isinstance(raw_cols, dict):
        groups = [(g, [s.lower() for s in syns]) for g, syns in raw_cols.items()]
    else:
        groups = [(c.lower(), [c.lower()]) for c in raw_cols]
    by_group = dict(groups)
    series = bool(f.get("series"))
    label_names = [c.lower() for c in (f.get("label_columns") or [])]
    extra = f.get("footer_re")
    extra_re = _re.compile(extra) if isinstance(extra, str) else extra
    items: list[dict] = []
    for t in doc.tables:
        if all_cols_mode:
            if not t.headers or not any(h.strip() for h in t.headers) or not t.rows: continue
            stacked, n_fused = _fuse_leading(t.headers, t.rows)
            body = t.rows[n_fused:]
            if not body: continue
            col_key: dict[int, str] = {}
            taken: set[str] = set()
            for j in range(len(stacked)):
                base = _norm_key(stacked[j]) or (f"col_{j}" if j > 0 else "label")
                k, n = base, 2
                while k in taken:
                    k = f"{base}__{n}"
                    n += 1
                taken.add(k)
                col_key[j] = k
            for ri, row in enumerate(body, start=n_fused):
                cells = t.cells[ri] if ri < len(t.cells) else []
                item = {}
                for j, k in col_key.items():
                    if j < len(row):
                        item[k] = row[j].strip()
                if not any(item.values()): continue
                verbatim = " ".join(v for v in item.values() if v)
                boxes = [cells[j] for j in col_key if j < len(cells) and item.get(col_key[j])]
                items.append({**item, "verbatim": verbatim, "bboxes": boxes, "page_number": t.page_number})
            continue

        value_headed = False
        raw_heads = t.headers
        raw_rows = t.rows
        raw_cells = t.cells
        if series and label_names and _is_value_headed(raw_heads, raw_rows, groups, label_names):
            value_headed = True
            raw_rows = [raw_heads] + list(raw_rows)
            raw_cells = ([t.header_cells] if t.header_cells else [[]]) + list(raw_cells or [])
            raw_heads = [""] + [f"col_{j}" for j in range(1, len(raw_heads))]

        heads = [h.lower() for h in raw_heads]
        if value_headed:
            stacked, n_fused = list(raw_heads), 0
        else:
            stacked, n_fused = _fuse_leading(raw_heads, raw_rows)
        stacked = [s.lower() for s in stacked]
        claim: dict[str, list[int]] = {g: [] for g, _ in groups}
        used: dict[int, str] = {}
        compound: dict[int, list[str]] = {}
        veto = False
        body = raw_rows[n_fused:]
        ncol = len(heads)
        col_cells = [[r[j] if j < len(r) else "" for r in body] for j in range(ncol)]
        pos_col = -1
        if series and label_names and not any(claim.get(c) for c in label_names):
            lab = next((c for c in label_names if c in claim), None)
            def _col_val_ok(j: int) -> bool:
                if value_headed: return any(_is_value_cell(c) or _MONEY_RE.search(c) or _NUMERIC_TOK.match((c or "").strip())
                               for c in col_cells[j] if (c or "").strip())
                return _money_frac(col_cells[j]) >= 0.5

            if (lab is not None and ncol
                    and _label_like(col_cells[0], stacked[0] if stacked else "",
                                    groups, label_names)
                    and any((stacked[j] or "").strip() and _col_val_ok(j)
                            for j in range(1, ncol) if j < len(stacked))):
                claim[lab].append(0)
                used[0] = lab
                pos_col = 0
        for g, syns in groups:
            if claim[g]: continue
            j0 = next((j for j, h in enumerate(heads)
                       if j != pos_col and any(s in h for s in syns)), None)
            if j0 is not None:
                if j0 in used:
                    if not series and j0 not in compound:
                        # Check whether a compound delimiter ('/' or '&') cleanly splits both header & cells
                        h_parts = [p.strip() for p in _COMP_HDR_SPLIT_RE.split(heads[j0]) if p.strip()]
                        if len(h_parts) >= 2:
                            part_groups: list[str] = []
                            ok_parts = True
                            for hp in h_parts:
                                matched_gs = [gg for gg, ssyns in groups if any(ss in hp for ss in ssyns)]
                                if len(matched_gs) != 1 or matched_gs[0] in part_groups:
                                    ok_parts = False
                                    break
                                part_groups.append(matched_gs[0])
                            if ok_parts and all(
                                gg == used[j0] or not claim.get(gg) for gg in part_groups
                            ):
                                non_empty_vals = [c.strip() for c in col_cells[j0] if (c or "").strip()]
                                split_ok = sum(
                                    1 for v in non_empty_vals
                                    if len(_COMP_VAL_SPLIT_RE.split(v, maxsplit=len(part_groups) - 1)) == len(part_groups)
                                    and all(p.strip() for p in _COMP_VAL_SPLIT_RE.split(v, maxsplit=len(part_groups) - 1))
                                )
                                if non_empty_vals and split_ok * 2 >= len(non_empty_vals):
                                    compound[j0] = part_groups
                                    for pg_key in part_groups:
                                        if j0 not in claim[pg_key]:
                                            claim[pg_key].append(j0)
                                    used[j0] = part_groups[0]
                                    continue
                    elif j0 in compound and g in compound[j0]: continue
                    veto = True
                    break
                used[j0] = g
                claim[g].append(j0)
        if veto: continue  # ambiguous headers: 2+ groups claim one header (spanning cells)
        if not series:
            if not heads or sum(1 for g, syns in groups
                               if any(s in h for h in stacked for s in syns)) < 2:
                continue  # not an item table: need 2+ column hits
            label_syns = [s for c in label_names for s in by_group.get(c, [c])]
            if label_syns and not any(any(lb in h for h in stacked) for lb in label_syns): continue  # no item-name column: terms/decoy table, not items
        if series and not any(claim.get(c) for c in label_names): continue  # no label column, positional or matched: not items
        # Fused labels may initiate the match: word-cap keeps prose out,
        # lookahead keeps dateless tables whole, heads-first matching keeps
        # working tables identical. Unmatched groups never take used slots.
        for g, syns in groups:
            if claim[g]: continue
            for j, s in enumerate(stacked):
                if j not in used and any(syn in s and syn not in heads[j] for syn in syns):
                    used[j] = g
                    claim[g].append(j)
                    break
        if series:
            claim.setdefault(_PERIOD_GROUP, [])
            for j in range(ncol):
                if j in used: continue
                s = stacked[j] if j < len(stacked) else ""
                val_ok = (
                    (value_headed and any(_is_value_cell(c) or _MONEY_RE.search(c) or _NUMERIC_TOK.match((c or "").strip())
                                          for c in col_cells[j] if (c or "").strip()))
                    or _money_frac(col_cells[j]) >= 0.5
                )
                if not s.strip() or not val_ok: continue
                anchored = next((g for g, syns in groups
                                 if g not in label_names and any(syn in s for syn in syns)), None)
                owner = anchored
                if owner is None:
                    for k in range(j - 1, -1, -1):
                        if k in used and used[k] not in label_names:
                            owner = used[k]
                            break
                if owner is None:
                    owner = _PERIOD_GROUP
                used[j] = owner
                claim.setdefault(owner, []).append(j)
            if not any(claim.get(c) for c in label_names): continue  # no label column, positional or matched: not items
            if not any(j for g, js in claim.items()
                       if g not in label_names for j in js):
                continue  # label but no measure columns
        if not series and label_names and body:
            nonlabel = [j for g, js in claim.items() if g not in label_names for j in js]
            if nonlabel and not any(_money_frac(col_cells[j]) >= 0.5 for j in nonlabel): continue  # item tables price their lines: no money column, not items
        col_key: dict[int, str] = {}
        if series:
            taken: set[str] = set()
            for g, _ in groups + [(_PERIOD_GROUP, [])]:
                for j in claim.get(g, []):
                    if g != _PERIOD_GROUP and len(claim[g]) == 1:
                        col_key[j] = g
                        continue
                    base = _series_key(stacked[j] if j < len(stacked) else "", stacked, j)
                    base = base or f"period_{j}"
                    k, n = base, 2
                    while k in taken:
                        k = f"{base}__{n}"
                        n += 1
                    taken.add(k)
                    col_key[j] = k
        else:
            for g, _ in groups:
                if claim[g] and claim[g][0] not in compound:
                    col_key[claim[g][0]] = g
        for ri, row in enumerate(body, start=n_fused):
            cells = raw_cells[ri] if ri < len(raw_cells) else []
            item = {}
            ordered_cols: list[int] = []
            for j in range(ncol):
                if j in compound and j < len(row):
                    cgroups = compound[j]
                    val = (row[j] or "").strip()
                    parts = _COMP_VAL_SPLIT_RE.split(val, maxsplit=len(cgroups) - 1) if val else []
                    if len(parts) == len(cgroups):
                        for cg, pv in zip(cgroups, parts):
                            item[cg] = pv.strip()
                    else:
                        item[cgroups[0]] = val
                    ordered_cols.append(j)
                elif j in col_key and j < len(row):
                    item[col_key[j]] = row[j].strip()
                    ordered_cols.append(j)
            if not any(item.values()): continue
            name_cols = [c for c in label_names if c in item]
            if name_cols and not any(item.get(c) for c in name_cols): continue  # nameless row: subheader/footer/address, not an item
            if name_cols:
                label_val = next((item[c] for c in name_cols if item.get(c)), "")
                data_vals = [v for k, v in item.items()
                             if k not in name_cols and v and _DIGIT_RE.search(v)]
                if not data_vals: continue  # section subheader: label but no data (ETR)
                if _SOURCE_RE.match(label_val): continue  # filing caption, not an item (Musclepharm Source:)
                bare = _PAREN_STRIP_RE.sub("", label_val)
                if (_SUMMARY_RE.match(bare) or (extra_re and extra_re.fullmatch(bare.strip().rstrip(":")))) and len(data_vals) <= 1: continue  # sparse summary row
            else:
                vals = [v for v in item.values() if v]
                has_name = any(item.get(k) for k in ("description", "item", "details"))
                if any(_FOOTER_RE.search(c) or (extra_re and extra_re.search(c)) for c in row if c.strip()) and (len(vals) <= 2 or not has_name): continue  # summary/footer row (label may sit in an unmapped column)
            verbatim = " ".join(
                (row[j] or "").strip() for j in ordered_cols if j < len(row) and (row[j] or "").strip()
            )
            boxes = [cells[j] for j in ordered_cols if j < len(cells)]
            items.append({**item, "verbatim": verbatim, "bboxes": boxes,
                          "page_number": t.page_number})
    return items
