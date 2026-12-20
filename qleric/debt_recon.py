"""Two-level capital-structure reconciliation (deterministic, no FX invention).

Reconciles extractor rows (see the shared ROW contract) against printed
totals from a debt schedule and reports *how* they tie out:

- tranches only                                   -> ``EXACT_GROSS``
- tranches + finance leases (adjustments excluded) -> ``EXACT_GROSS_WITH_LEASES``
- tranches + leases + signed adjustments (carrying) -> ``EXACT_CARRYING``
- anything else (or no printed total at all)       -> ``UNRECONCILED_DELTA``

Rows are plain dicts::

    {"label": str, "kind": "tranche"|"adjustment"|"finance_lease"|"meta",
     "amount": float|int|None,        # native scaled value, signed as printed
     "currency": str,                 # "USD"/"EUR"/.../"" (unknown)
     "carrying_usd": float|None,      # USD carrying value, if the filing gives one
     "secured_hint": ..., "entity_group": str, "period": str,
     "due_year": int|None}

Printed totals are plain dicts::

    {"label": str, "amount": float|int|None, "currency": str,
     "carrying_usd": float|None, "period": str, "entity_group": str,
     "is_carrying": bool}

plus optional ``half_ulp``/``ulp`` rounding keys (see Tolerance).

Currency / FX
-------------
Sums are computed in exactly ONE currency: the printed total's currency.
A row contributes:

- ``amount``        if ``row.currency == target`` (case-insensitive);
- ``carrying_usd``  else if ``target == "USD"`` and ``carrying_usd`` is not None;
- otherwise the row is EXCLUDED -- never converted at an invented/implied
  rate.  No rate literals, tables, or FX imports live here.

Excluded non-meta rows are counted in ``excluded_rows``; the subset that
failed only because no USD carrying value was available against a USD
target is ``excluded_no_usd``.  ``partial`` is True iff at least one
*tranche* row was excluded from the reported sums: a match is still
reported (the included rows may genuinely tie to a subtotal), but
``partial=True`` warns that some tranche debt was not summed, so the
total may not cover the whole schedule.  (Lease/adjustment exclusions
alone do not set ``partial``.)  Meta rows (and unknown kinds) are never
summed and never counted as excluded.

Signed adjustments
------------------
``adjustments_sum`` uses each row's stored signed ``amount`` exactly
as given (discounts are expected to be stored negative by the extractor
when printed parenthesized).  Signs are never second-guessed from labels.

Printed-total selection / precedence
------------------------------------
Matching is searched in a fixed tier order; the first match wins.
Within a tier, usable printed totals (``amount`` numeric) are tried in
input order, each in its own currency:

1. ``EXACT_GROSS`` -- non-carrying total vs gross tranches sum.
2. ``EXACT_GROSS_WITH_LEASES`` -- non-carrying total vs gross + leases.
3. ``EXACT_CARRYING`` -- carrying total vs carrying sum; then
   non-carrying (unlabeled) total vs carrying sum.

Every usable printed total is evaluated (a schedule printing both
"Total debt" and "Total carrying amount" can therefore be
``EXACT_CARRYING`` against the latter while unreconciled against the
former); the result echoes the winner as ``printed_label`` /
``printed_is_carrying`` alongside ``printed_total``.

So a single unlabeled total matching several candidates resolves
``EXACT_GROSS`` > ``EXACT_GROSS_WITH_LEASES`` > ``EXACT_CARRYING``, and an
explicitly-carrying total is only ever compared to the carrying sum.
The reported ``printed_total``/``currency``/sums are those of the
matched total.  On no match, the fallback ("best candidate") total is
the first carrying total if any exists, else the first non-carrying
total, and the best candidate is ``carrying_sum`` in the first case,
``gross_tranches_sum`` in the second.  With no usable printed total at
all, ``printed_total`` is None and deltas are None -- a total is never
invented; sums are then computed in the single currency the rows
unambiguously imply (the sole native currency, or USD when every row is
USD-native or carries a USD value), else 0.0 with currency "".

A printed total with currency "" likewise falls back to that implied
row currency.

Sign convention
---------------
``delta_native = candidate_sum - printed_total`` (matched candidate, or
best candidate when unreconciled).  E.g. tranches summing to 985 against
a printed 1000 gives ``delta_native == -15``: the rows are 15 short of
the printed total.  ``delta_usd`` equals ``delta_native`` only when the
comparison currency is USD, else None.

Tolerance
---------
``tolerance`` (scaled units) overrides the default; the tolerance
actually used is always returned so a tie-out is auditable.  Default:
if every included row and the printed total carry explicit ``half_ulp``
(or ``ulp``) rounding keys, the tolerance is the sum of those half-ulps
(rows + printed total) -- the worst-case accumulated rounding error at
the filer's own stated granularity (e.g. 0.5 per $million row), which
adapts to coarser/finer scaled units.  Otherwise the default is a flat
1.0 scaled unit, deliberately NOT ``0.5 * n_rows``: rows and totals are
both printed (already-rounded) filing values, whose cross-foot drift
is a unit or so regardless of row count, and a per-row allowance would
silently bless a real gap (e.g. $15m on a $1,000m total) once a schedule
has many rows.  With the flat default, delta 1.0 ties out and delta 2.0
does not; larger genuine rounding drifts surface as
``UNRECONCILED_DELTA`` for review instead of a false EXACT.  Callers
wanting a different bound pass ``tolerance=`` explicitly.  A match
requires ``abs(delta) <= tolerance``.

Caller responsibility
---------------------
This function sums exactly the rows it is given: it does not dedupe
identical labels across ``entity_group`` values, filter by ``period``,
or drop subtotal/guarantor rows.  In particular, if a caller passes
BOTH parent-company tranche rows AND subsidiary tranche rows for the
same debt, the debt is double-counted -- recon will not detect or fix
that.  Pass one comparable (period/entity) slice with each debt once,
as the extractor is expected to produce (``entity_group`` is carried
on rows precisely so the caller can slice).

Worked example
--------------
Tranches 600 + 385 (gross 985), finance lease 20, adjustments
discount -30 / premium +10 / issuance -5 (sum -25), so
gross+leases = 1005 and carrying = 980.  Against a printed gross total
of 1000: no tier matches (default tolerance 1.0),
status is ``UNRECONCILED_DELTA``, best candidate is gross, and
``delta_native == 985 - 1000 == -15``.  Against a printed carrying
total of 980 the same rows give ``EXACT_CARRYING`` with delta 0.
"""

from __future__ import annotations

import math

__all__ = ["reconcile_capital_structure"]

_KINDS = ("tranche", "finance_lease", "adjustment")


def _num(value):
    """Finite float for int/float input (bools excluded), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _currency(value):
    return str(value).strip().upper() if value is not None else ""


def _half_ulp(container):
    """(half_ulp, explicit?) from half_ulp/ulp keys; fallback 0.5/explicit=False."""
    half = _num(container.get("half_ulp"))
    if half is not None:
        return half, True
    ulp = _num(container.get("ulp"))
    if ulp is not None:
        return ulp / 2.0, True
    return 0.5, False


def _infer_currency(rows):
    """Single currency implied by non-meta rows, else "" (see module docstring)."""
    currencies = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in _KINDS:
            continue
        if _num(row.get("amount")) is None:
            continue
        cur = _currency(row.get("currency"))
        if cur:
            currencies.add(cur)
    if len(currencies) == 1:
        return next(iter(currencies))
    if not currencies:
        return ""
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in _KINDS:
            continue
        if _num(row.get("amount")) is None:
            continue
        if _currency(row.get("currency")) == "USD":
            continue
        if _num(row.get("carrying_usd")) is None:
            return ""
    return "USD"


def _sums_for(rows, target):
    """Kind sums in `target` currency plus inclusion/exclusion bookkeeping."""
    sums = {"tranche": 0.0, "finance_lease": 0.0, "adjustment": 0.0}
    info = {
        "included_rows": 0,
        "excluded_rows": 0,
        "excluded_no_usd": 0,
        "excluded_tranches": 0,
        "half_ulp_sum": 0.0,
        "all_half_ulp_explicit": True,
    }
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in _KINDS:
            continue  # meta / unknown kinds: never summed, never excluded
        kind = row["kind"]
        amount = _num(row.get("amount"))
        value = None
        if amount is not None:
            if _currency(row.get("currency")) == target:
                value = amount
            elif target == "USD":
                value = _num(row.get("carrying_usd"))
        if value is None:
            info["excluded_rows"] += 1
            if kind == "tranche":
                info["excluded_tranches"] += 1
            if (
                amount is not None
                and target == "USD"
                and _currency(row.get("currency")) != "USD"
                and _num(row.get("carrying_usd")) is None
            ):
                info["excluded_no_usd"] += 1
            continue
        sums[kind] += value
        info["included_rows"] += 1
        half, explicit = _half_ulp(row)
        info["half_ulp_sum"] += half
        info["all_half_ulp_explicit"] = info["all_half_ulp_explicit"] and explicit
    info["gross_tranches_sum"] = sums["tranche"]
    info["leases_sum"] = sums["finance_lease"]
    info["adjustments_sum"] = sums["adjustment"]
    info["carrying_sum"] = (
        sums["tranche"] + sums["finance_lease"] + sums["adjustment"]
    )
    return info


def _tolerance_for(info, printed, override):
    if override is not None:
        return override
    if printed is not None:
        half, explicit = _half_ulp(printed)
        if info["all_half_ulp_explicit"] and explicit:
            return info["half_ulp_sum"] + half
        return 1.0
    if info["included_rows"] and info["all_half_ulp_explicit"]:
        return info["half_ulp_sum"]
    return 1.0


def reconcile_capital_structure(rows, printed_totals, *, tolerance=None):
    """Reconcile capital-structure rows against printed totals.

    See the module docstring for selection precedence, sign convention,
    tolerance derivation, and the partial/excluded flag semantics.
    """
    override = None
    if tolerance is not None:
        override = _num(tolerance)
        if override is None or override < 0:
            raise ValueError("tolerance must be a non-negative number")

    rows = [r for r in (rows or []) if isinstance(r, dict)]
    usable = [
        t
        for t in (printed_totals or [])
        if isinstance(t, dict) and _num(t.get("amount")) is not None
    ]
    carrying_totals = [t for t in usable if t.get("is_carrying")]
    gross_totals = [t for t in usable if not t.get("is_carrying")]

    cache = {}
    inferred = []

    def sums_for(target):
        if target not in cache:
            cache[target] = _sums_for(rows, target)
        return cache[target]

    def target_for(total):
        cur = _currency(total.get("currency"))
        if cur:
            return cur
        if not inferred:
            inferred.append(_infer_currency(rows))
        return inferred[0]

    def candidate_value(info, name):
        if name == "gross":
            return info["gross_tranches_sum"]
        if name == "gross_with_leases":
            return info["gross_tranches_sum"] + info["leases_sum"]
        return info["carrying_sum"]

    # Fixed tier search: first match wins (see module docstring).
    tiers = (
        ("EXACT_GROSS", "gross", gross_totals),
        ("EXACT_GROSS_WITH_LEASES", "gross_with_leases", gross_totals),
        ("EXACT_CARRYING", "carrying", carrying_totals),
        ("EXACT_CARRYING", "carrying", gross_totals),
    )
    chosen = None
    info = None
    currency = ""
    status = "UNRECONCILED_DELTA"
    matched_candidate = None
    delta_native = None
    used_tolerance = override if override is not None else 0.0

    for tier_status, candidate, totals in tiers:
        for total in totals:
            cur = target_for(total)
            cand_info = sums_for(cur)
            tol = _tolerance_for(cand_info, total, override)
            delta = candidate_value(cand_info, candidate) - _num(total["amount"])
            if abs(delta) <= tol:
                chosen, info, currency = total, cand_info, cur
                status, matched_candidate, delta_native = (
                    tier_status,
                    candidate,
                    delta,
                )
                used_tolerance = tol
                break
        if chosen is not None:
            break

    if chosen is None and usable:
        # Deterministic fallback: first carrying total if any, else first
        # non-carrying; best candidate is carrying_sum iff a carrying
        # total exists, else gross.
        chosen = carrying_totals[0] if carrying_totals else gross_totals[0]
        currency = target_for(chosen)
        info = sums_for(currency)
        used_tolerance = _tolerance_for(info, chosen, override)
        best = (
            info["carrying_sum"]
            if carrying_totals
            else info["gross_tranches_sum"]
        )
        delta_native = best - _num(chosen["amount"])

    if chosen is None:
        if not inferred:
            inferred.append(_infer_currency(rows))
        currency = inferred[0]
        info = sums_for(currency)
        used_tolerance = _tolerance_for(info, None, override)

    return {
        "status": status,
        "delta_usd": (
            delta_native
            if delta_native is not None and currency == "USD"
            else None
        ),
        "delta_native": delta_native,
        "gross_tranches_sum": info["gross_tranches_sum"],
        "leases_sum": info["leases_sum"],
        "adjustments_sum": info["adjustments_sum"],
        "carrying_sum": info["carrying_sum"],
        "printed_total": _num(chosen["amount"]) if chosen is not None else None,
        "printed_label": chosen.get("label") if chosen is not None else None,
        "printed_is_carrying": bool(chosen.get("is_carrying")) if chosen is not None else False,
        "currency": currency,
        "tolerance": used_tolerance,
        "excluded_rows": info["excluded_rows"],
        "excluded_no_usd": info["excluded_no_usd"],
        "partial": info["excluded_tranches"] > 0,
        "matched_candidate": matched_candidate,
        "included_rows": info["included_rows"],
    }
