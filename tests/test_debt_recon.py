"""Consumer-visible tests for qleric.debt_recon.reconcile_capital_structure.

Fixtures are synthetic ROW / printed-total dicts per the shared contract;
no extractor import is needed (rows are duck-typed).
"""

import math

import pytest

from qleric.debt_recon import reconcile_capital_structure

CONTRACT_KEYS = {
    "status",
    "delta_usd",
    "delta_native",
    "gross_tranches_sum",
    "leases_sum",
    "adjustments_sum",
    "carrying_sum",
    "printed_total",
    "currency",
    "tolerance",
}


def row(label, kind="tranche", amount=None, currency="USD", carrying_usd=None,
        entity_group="", **extra):
    r = {
        "label": label,
        "kind": kind,
        "amount": amount,
        "currency": currency,
        "carrying_usd": carrying_usd,
        "secured_hint": "unspecified",
        "entity_group": entity_group,
        "period": "2024-12-31",
        "due_year": None,
    }
    r.update(extra)
    return r


def total(label, amount, currency="USD", is_carrying=False, **extra):
    t = {
        "label": label,
        "amount": amount,
        "currency": currency,
        "carrying_usd": None,
        "period": "2024-12-31",
        "entity_group": "",
        "is_carrying": is_carrying,
    }
    t.update(extra)
    return t


def base_rows():
    # gross 985, leases 20, adjustments -30+10-5=-25, carrying 980
    return [
        row("Term Loan B", amount=600),
        row("Senior Notes", amount=385),
        row("Finance leases", kind="finance_lease", amount=20),
        row("Unamortized discount", kind="adjustment", amount=-30),
        row("Premium", kind="adjustment", amount=10),
        row("Debt issuance costs", kind="adjustment", amount=-5),
    ]


def test_contract_keys_and_exact_gross():
    result = reconcile_capital_structure(
        [row("A", amount=600), row("B", amount=385)],
        [total("Total debt", 985)],
    )
    assert CONTRACT_KEYS <= result.keys()
    assert result["status"] == "EXACT_GROSS"
    assert result["matched_candidate"] == "gross"
    assert result["gross_tranches_sum"] == 985
    assert result["printed_total"] == 985
    assert result["printed_label"] == "Total debt"
    assert result["printed_is_carrying"] is False
    assert result["delta_native"] == 0
    assert result["delta_usd"] == 0
    assert result["currency"] == "USD"
    assert result["tolerance"] == 1.0  # flat default, auditable
    assert result["partial"] is False
    assert result["excluded_rows"] == 0


def test_gross_with_leases_only_matches_at_that_level():
    # gross 985, gross+leases 1005, carrying 980: printed 1005 is neither
    # gross nor carrying, so only the leases tier can claim it.
    result = reconcile_capital_structure(base_rows(), [total("Total debt", 1005)])
    assert result["status"] == "EXACT_GROSS_WITH_LEASES"
    assert result["matched_candidate"] == "gross_with_leases"
    assert result["leases_sum"] == 20
    assert result["delta_native"] == 0


def test_exact_carrying_includes_signed_adjustments():
    result = reconcile_capital_structure(
        base_rows(), [total("Total carrying amount", 980, is_carrying=True)]
    )
    assert result["status"] == "EXACT_CARRYING"
    assert result["adjustments_sum"] == -25  # -30 discount +10 premium -5 issuance
    assert result["carrying_sum"] == 980
    assert result["printed_is_carrying"] is True
    assert result["delta_native"] == 0


def test_both_printed_totals_evaluated_carrying_wins_when_gross_misses():
    # Real schedules print both totals: gross printed 1000 misses (985),
    # carrying printed 980 hits.  Both must be evaluated, not just first.
    result = reconcile_capital_structure(
        base_rows(),
        [
            total("Total debt", 1000),
            total("Total carrying amount", 980, is_carrying=True),
        ],
    )
    assert result["status"] == "EXACT_CARRYING"
    assert result["printed_total"] == 980
    assert result["printed_label"] == "Total carrying amount"
    assert result["delta_native"] == 0


def test_unreconciled_delta_is_computed_minus_printed():
    result = reconcile_capital_structure(
        [row("A", amount=600), row("B", amount=385)],
        [total("Total debt", 1000)],
    )
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["delta_native"] == -15  # 985 - 1000, not +15
    assert result["delta_usd"] == -15
    assert result["gross_tranches_sum"] == 985
    assert result["matched_candidate"] is None


def test_unreconciled_best_candidate_is_carrying_when_carrying_total_exists():
    # carrying 980 vs printed carrying 1000 -> delta -20, NOT gross delta -15.
    result = reconcile_capital_structure(
        base_rows(), [total("Total carrying amount", 1000, is_carrying=True)]
    )
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["delta_native"] == -20
    assert result["carrying_sum"] == 980


def test_no_printed_total_never_invents_one():
    result = reconcile_capital_structure([row("A", amount=100)], [])
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["printed_total"] is None
    assert result["printed_label"] is None
    assert result["delta_native"] is None
    assert result["delta_usd"] is None
    # Single-currency rows still sum (in their own currency, no FX invented).
    assert result["gross_tranches_sum"] == 100
    assert result["currency"] == "USD"


def test_empty_rows():
    result = reconcile_capital_structure([], [])
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["gross_tranches_sum"] == 0
    assert result["leases_sum"] == 0
    assert result["adjustments_sum"] == 0
    assert result["carrying_sum"] == 0
    assert result["printed_total"] is None
    assert result["delta_native"] is None
    assert result["partial"] is False
    assert result["excluded_rows"] == 0


def test_tolerance_pins_delta_one_exact_delta_two_unreconciled():
    rows = [row("A", amount=999)]
    exact = reconcile_capital_structure(rows, [total("Total", 1000)])
    assert exact["status"] == "EXACT_GROSS"
    assert exact["delta_native"] == -1
    assert exact["tolerance"] == 1.0

    over = reconcile_capital_structure([row("A", amount=998)], [total("Total", 1000)])
    assert over["status"] == "UNRECONCILED_DELTA"
    assert over["delta_native"] == -2


def test_default_tolerance_does_not_bless_15_gap_on_1000():
    # Many rows must not loosen the default into blessing a $15m gap.
    rows = [row(f"T{i}", amount=100) for i in range(9)] + [row("T9", amount=85)]
    result = reconcile_capital_structure(rows, [total("Total debt", 1000)])
    assert result["gross_tranches_sum"] == 985
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["delta_native"] == -15
    assert result["tolerance"] == 1.0


def test_explicit_tolerance_overrides_and_just_over_fails():
    rows = [row("A", amount=999.4)]
    within = reconcile_capital_structure(rows, [total("Total", 1000)], tolerance=0.5)
    assert within["status"] == "UNRECONCILED_DELTA"  # delta -0.6 > 0.5
    assert within["tolerance"] == 0.5
    assert within["delta_native"] == pytest.approx(-0.6)

    ok = reconcile_capital_structure(
        [row("A", amount=999.6)], [total("Total", 1000)], tolerance=0.5
    )
    assert ok["status"] == "EXACT_GROSS"
    assert ok["delta_native"] == pytest.approx(-0.4)


def test_negative_tolerance_rejected():
    with pytest.raises(ValueError):
        reconcile_capital_structure([], [], tolerance=-1)


def test_explicit_half_ulps_tighten_default():
    # Filier granularity $10k units: row+printed half-ulps 0.01+0.01=0.02,
    # so a 0.04 gap that the flat 1.0 default would bless is UNRECONCILED.
    rows = [row("A", amount=100.04, half_ulp=0.01)]
    result = reconcile_capital_structure(
        rows, [total("Total", 100, half_ulp=0.01)]
    )
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["tolerance"] == pytest.approx(0.02)

    ok = reconcile_capital_structure(
        [row("A", amount=100.01, half_ulp=0.01)],
        [total("Total", 100, half_ulp=0.01)],
    )
    assert ok["status"] == "EXACT_GROSS"


def test_identical_labels_in_different_entity_groups_both_count():
    # No dedup inside recon: parent + subsidiary rows both sum as given.
    # (Caller responsibility -- see module docstring -- to pass each debt once.)
    rows = [
        row("Senior Notes", amount=100, entity_group=""),
        row("Senior Notes", amount=50, entity_group="SubCo"),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 150)])
    assert result["gross_tranches_sum"] == 150
    assert result["status"] == "EXACT_GROSS"


def test_current_portion_adjustment_only_hits_carrying():
    rows = [
        row("Notes", amount=1000),
        row("Less: current portion", kind="adjustment", amount=-100),
    ]
    gross = reconcile_capital_structure(rows, [total("Total debt", 1000)])
    assert gross["status"] == "EXACT_GROSS"  # adjustment ignored at gross tier
    assert gross["adjustments_sum"] == -100
    assert gross["carrying_sum"] == 900

    carrying = reconcile_capital_structure(
        rows, [total("Carrying", 900, is_carrying=True)]
    )
    assert carrying["status"] == "EXACT_CARRYING"


def test_eur_only_schedule_reconciles_natively_without_usd_delta():
    rows = [
        row("EUR Loan", amount=600, currency="EUR"),
        row("EUR Notes", amount=385, currency="EUR"),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 985, currency="EUR")])
    assert result["status"] == "EXACT_GROSS"
    assert result["currency"] == "EUR"
    assert result["delta_native"] == 0
    assert result["delta_usd"] is None
    assert result["partial"] is False


def test_eur_row_with_carrying_usd_uses_printed_usd_value():
    # EUR 100 tranche whose printed USD column is 110, plus USD tranche:
    # the USD sum must use 110 (filing-given), never an invented rate.
    rows = [
        row("USD Notes", amount=390),
        row("EUR Loan", amount=100, currency="EUR", carrying_usd=110),
    ]
    result = reconcile_capital_structure(rows, [total("Total debt", 500)])
    assert result["status"] == "EXACT_GROSS"
    assert result["gross_tranches_sum"] == 500
    assert result["excluded_rows"] == 0
    assert result["partial"] is False
    assert result["delta_usd"] == 0


def test_eur_row_without_carrying_usd_excluded_partial_unreconciled():
    # No FX invention: EUR 100 must NOT be converted to reach the USD 110
    # total (a 1.10 rate would fake an exact tie).  Excluded + partial.
    rows = [row("EUR Loan", amount=100, currency="EUR", carrying_usd=None)]
    result = reconcile_capital_structure(rows, [total("Total", 110)])
    assert result["status"] == "UNRECONCILED_DELTA"
    assert result["gross_tranches_sum"] == 0
    assert result["excluded_rows"] == 1
    assert result["excluded_no_usd"] == 1
    assert result["partial"] is True
    assert result["delta_native"] == -110


def test_partial_flag_even_when_included_rows_coincidentally_match():
    rows = [
        row("USD Notes", amount=100),
        row("EUR Loan", amount=999, currency="EUR"),  # excluded, no carrying_usd
    ]
    result = reconcile_capital_structure(rows, [total("Total", 100)])
    assert result["status"] == "EXACT_GROSS"
    assert result["partial"] is True  # some tranche debt was not summed
    assert result["excluded_rows"] == 1


def test_meta_rows_ignored_even_with_amounts():
    rows = [
        row("Notes", amount=100),
        row("Weighted-average rate", kind="meta", amount=9999),
        row("Maturity table subtotal", kind="meta", amount=555),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 100)])
    assert result["status"] == "EXACT_GROSS"
    assert result["gross_tranches_sum"] == 100
    assert result["excluded_rows"] == 0
    assert result["included_rows"] == 1


def test_unlabeled_total_precedence_gross_over_carrying_when_coincide():
    # leases 0 + adjustments 0: gross == gross+leases == carrying == 100.
    rows = [
        row("Notes", amount=100),
        row("Finance leases", kind="finance_lease", amount=0),
        row("Discount", kind="adjustment", amount=0),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 100)])
    assert result["status"] == "EXACT_GROSS"


def test_unlabeled_total_precedence_gross_with_leases_over_carrying():
    # gross 100, gross+leases 120, carrying 120 (adjustments 0):
    # printed 120 matches tiers 2 and 3; tier 2 must win.
    rows = [
        row("Notes", amount=100),
        row("Finance leases", kind="finance_lease", amount=20),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 120)])
    assert result["status"] == "EXACT_GROSS_WITH_LEASES"


def test_zero_amount_tranche_counts_but_adds_nothing():
    rows = [
        row("Notes", amount=100),
        row("Undrawn revolver", amount=0),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 100)])
    assert result["status"] == "EXACT_GROSS"
    assert result["gross_tranches_sum"] == 100
    assert result["included_rows"] == 2
    assert result["tolerance"] == 1.0


def test_none_amount_tranche_excluded_and_partial():
    rows = [
        row("Notes", amount=100),
        row("Undisclosed tranche", amount=None),
    ]
    result = reconcile_capital_structure(rows, [total("Total", 100)])
    assert result["status"] == "EXACT_GROSS"
    assert result["partial"] is True
    assert result["excluded_rows"] == 1
    assert result["excluded_no_usd"] == 0


def test_module_has_no_fx_rate_literals():
    # Behavioural backstop is the EUR test above; also pin that the module
    # source carries no conversion-rate table/imports by construction.
    import pathlib

    src = pathlib.Path(__file__).parent.parent.joinpath(
        "qleric", "debt_recon.py"
    ).read_text()
    for forbidden in ("exchange_rate", "fx_rate", "EURUSD", "EUR_USD", "1.10"):
        assert forbidden not in src
    assert math.isfinite(1.0)  # sanity: module import itself succeeded
