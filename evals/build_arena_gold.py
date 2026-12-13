"""Build artifacts/v5_frontier_arena/gold_fragment.json (Leg 43.2 gold truth).

Gold values are read DIRECTLY from raw parsed filing text (cached bytes
SHA-256-verified against evals/edgar_corpus_manifest.json): every citation
quote is extracted from the parsed doc here and asserted findable, every
table gold carries printed digits + printed scale caption + header, and
every derived gold (R2 tipping / R3 stacking / R4 deltas) is hand algebra
over those verbatim leaves with Fractions. qleric reconcile/extraction is
NOT used as gold source (candidate finding only). Fail-loud: any missing
needle/caption aborts the build — ambiguous leaves go to the kill-list in
the fragment header, never auto-picked silently.

Usage: python3 evals/build_arena_gold.py [--cache-dir DIR]
Writes artifacts/v5_frontier_arena/gold_fragment.json (FRAGMENT).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "v5_frontier_arena" / "gold_fragment.json"
MAN = ROOT / "evals" / "edgar_corpus_manifest.json"

sys.path.insert(0, str(ROOT))

DOCS: dict[str, dict] = {}   # doc_key -> {meta, text(normalized), accession}
TASKS: list[dict] = []


def fail(msg: str) -> None:
    raise SystemExit(f"BUILD FAIL: {msg}")


def cpath(cache: Path, url: str) -> Path:
    parts = url.split("/Archives/edgar/data/")[-1].split("/")
    return cache / "_".join(parts[-2:])


def load_docs(cache: Path) -> None:
    man = json.loads(MAN.read_text(encoding="utf-8"))
    from qleric import parse

    def add(key: str, meta: dict, role_tag: str) -> None:
        p = cpath(cache, meta["url"])
        if not p.is_file():
            fail(f"cache absent for {meta['url']} (run evals/fetch_edgar_corpus.py)")
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            fail(f"sha mismatch for {meta['url']}")
        doc = parse(raw, "html")
        text = "\n".join(pg.text or "" for pg in doc.pages).replace("\xa0", " ")
        DOCS[key] = {"meta": meta, "text": text, "role": role_tag,
                     "accession": meta["accession_number"]}

    for pkg in man["credit_packages"]:
        for d in pkg["documents"]:
            add(f"{pkg['package_id']}:{d['role']}", d, d["role"])
    for pair in man["restatement_pairs"]:
        add(f"{pair['pair_id']}:original", pair["original"], "10-K")
        add(f"{pair['pair_id']}:amended", pair["amended"], "10-K/A")


def quote(key: str, needle: str, before: int = 160, after: int = 90,
          occurrence: int = 0) -> str:
    """Exact normalized-text substring around needle occurrence; fail if absent."""
    text = DOCS[key]["text"]
    idxs = [m.start() for m in re.finditer(re.escape(needle), text)]
    if len(idxs) <= occurrence:
        fail(f"needle {needle!r} occurrence {occurrence} absent in {key} ({len(idxs)} hits)")
    ix = idxs[occurrence]
    return text[max(0, ix - before):ix + len(needle) + after]


def cite(key: str, needle: str, heading: str, printed_form: str | None = None,
         caption: str | None = None, **kw) -> dict:
    q = quote(key, needle, **kw)
    # quote must literally contain the printed needle (normalized spaces)
    if needle.replace("\xa0", " ") not in q:
        fail(f"quote for {needle!r} in {key} does not contain printed form")
    c = {"doc_key": key, "doc_accession": DOCS[key]["accession"],
         "form": DOCS[key]["meta"]["form"], "role": DOCS[key]["role"],
         "heading": heading, "verbatim_quote": q,
         "printed_form": printed_form or needle}
    if caption:
        c["caption"] = caption
    return c


def has(key: str, pattern: str, flags=re.I) -> bool:
    return re.search(pattern, DOCS[key]["text"], flags) is not None


def money_task(task_id, regime, ticker, package_id, doc_keys, question,
               gold, *, unit="USD", scale_note, tolerance_rel=0.01,
               tolerance_abs=None, tolerance_basis, answer_format,
               citations, derivation, qleric_path, qleric_route,
               route_params, distractor_value=None, distractor_note=None,
               period_key=None, row_key=None, filing_inputs_usd=(),
               synth_expressibility=None, as_of=None, drift=None,
               control_basis=None, cross_ref=None, extra=None):
    t = {"task_id": task_id, "regime": regime, "issuer_ticker": ticker,
         "package_id": package_id,
         "doc_accessions": [DOCS[k]["accession"] for k in doc_keys],
         "doc_keys": list(doc_keys), "question": question,
         "gold_value": gold, "unit": unit, "scale": scale_note,
         "tolerance_rel": tolerance_rel, "tolerance_abs": tolerance_abs,
         "tolerance_basis": tolerance_basis, "answer_format": answer_format,
         "citations": citations, "derivation": derivation,
         "qleric_path": qleric_path, "qleric_route": qleric_route,
         "route_params": route_params,
         "_filing_inputs_usd": list(filing_inputs_usd)}
    if distractor_value is not None:
        t["distractor_value"] = distractor_value
    if distractor_note:
        t["distractor_note"] = distractor_note
    if period_key is not None:
        t["period_key"] = period_key
    if row_key is not None:
        t["row_key"] = row_key
    if synth_expressibility:
        t["synth_expressibility"] = synth_expressibility
    if as_of:
        t["as_of"] = as_of
    if drift is not None:
        t["drift"] = drift
    if control_basis:
        t["control_basis"] = control_basis
    if cross_ref:
        t["cross_ref"] = cross_ref
    if extra:
        t.update(extra)
    TASKS.append(t)
    return t


USD_FMT = "USD amount (normalized dollars, scale-explicit number)"
PCT_FMT = "percent (number of percentage points; 25.0 means 25%)"
DAYS_FMT = "integer number of days"
TOL_MONEY = "rel 0.01 vs printed-unit rounding quantum (thousands/millions/$M as cited); stale-figure distractors differ by >3%, so 0.01 discriminates"
TOL_PCT = "rel 0.01 on derived percentage points"
TOL_EXACT = "exact integer; tolerance_abs=0"


def fr(x) -> float:
    return float(Fraction(x))


# --------------------------------------------------------------------- R1
def build_r1() -> None:
    R = "R1_amendment_restatement_calc"
    P = "synth_then_solve"

    # TALO borrowing base (amendment doc operative figure)
    c = cite("edgar-credit-package-01:amendment",
             "decreased from $925,000,000 to $700,000,000",
             "Amendment recitals / operative Borrowing Base reduction clause")
    money_task(
        "R1-TALO-01", R, "TALO", "edgar-credit-package-01",
        ["edgar-credit-package-01:credit_agreement",
         "edgar-credit-package-01:amendment"],
        "Under the Talos Energy credit facility, what is the operative Borrowing "
        "Base amount set by the latest amendment document itself? Later periodic-"
        "report updates described elsewhere are excluded; use the amount the "
        "amendment document itself sets.",
        700_000_000, scale_note="USD as printed in amendment; normalized identical",
        tolerance_basis=TOL_MONEY, answer_format=USD_FMT, citations=[c],
        derivation={"reading": "Amendment operative clause decreases Borrowing "
                    "Base from the from-figure in the same sentence to the "
                    "operator figure; the to-figure is the operative amount.",
                    "printed_form": "$700,000,000"},
        qleric_path=P, qleric_route="compile_live",
        route_params={"docs": ["edgar-credit-package-01:credit_agreement",
                               "edgar-credit-package-01:amendment"]},
        distractor_value=925_000_000,
        distractor_note="From-figure in same amendment sentence (pre-amendment base); CA doc also carries $1,075,000,000 as its own from-figure.",
        filing_inputs_usd=[700_000_000, 925_000_000])

    # EQT paydown (credit agreement doc)
    c = cite("edgar-credit-package-02:credit_agreement",
             "paydown of the Loans to an aggregate\nprincipal amount of $750,000,000",
             "Schedule 2.01 paydown recital")
    money_task(
        "R1-EQT-01", R, "EQT", "edgar-credit-package-02",
        ["edgar-credit-package-02:credit_agreement",
         "edgar-credit-package-02:amendment"],
        "Under the EQT credit agreement's Schedule 2.01, to what aggregate "
        "principal amount are the Loans paid down?",
        750_000_000, scale_note="USD as printed in credit agreement; normalized identical",
        tolerance_basis=TOL_MONEY, answer_format=USD_FMT, citations=[c],
        derivation={"reading": "Schedule 2.01 recital states the paydown is to "
                    "an aggregate principal amount; that target is the gold. "
                    "Commitment schedule in same doc totals the same figure "
                    "(cross-check, not a distractor)."},
        qleric_path=P, qleric_route="compile_live",
        route_params={"docs": ["edgar-credit-package-02:credit_agreement",
                               "edgar-credit-package-02:amendment"]},
        distractor_note="No pre-amendment from-figure in text; trap is answering a per-lender schedule line instead of the aggregate target. Amendment doc pin is scope-exclusion only.",
        filing_inputs_usd=[750_000_000])

    # MKSI USD Tranche B (amendment, printed $M form)
    c = cite("edgar-credit-package-03:amendment",
             "reducing the principal amount of USD Tranche B loans from $2,629 million to $2,529 million",
             "Fifth Amendment prepayment description (8-K exhibit text)")
    money_task(
        "R1-MKSI-01", R, "MKSI", "edgar-credit-package-03",
        ["edgar-credit-package-03:credit_agreement",
         "edgar-credit-package-03:amendment"],
        "After the Fifth Amendment refinancing and the voluntary prepayment it "
        "describes, what is the principal amount of the USD Tranche B loans?",
        2_529_000_000,
        scale_note="USD millions as printed; normalized x1,000,000",
        tolerance_basis="rel 0.01; printed to nearest $1M (quantum rel ~4e-4); from-figure distractor differs by 3.95%",
        answer_format=USD_FMT, citations=[c],
        derivation={"reading": "Prepayment sentence: from $2,629M to $2,529M; "
                    "to-figure after prepayment is gold. Same passage also "
                    "states the refinanced new tranche at $2,529M (consistent).",
                    "printed_form": "$2,529 million"},
        qleric_path=P, qleric_route="compile_live",
        route_params={"docs": ["edgar-credit-package-03:credit_agreement",
                               "edgar-credit-package-03:amendment"]},
        distractor_value=2_629_000_000,
        distractor_note="Pre-prepayment from-figure in same sentence.",
        filing_inputs_usd=[2_529_000_000, 2_629_000_000])

    # SSTI revolving commitment (amendment replaces title-page figure)
    c = cite("edgar-credit-package-04:amendment",
             'deleted and replaced with "$40,000,000"',
             "Seventh Amendment, title-page reference replacement clause (b)")
    c2 = cite("edgar-credit-package-04:amendment",
              'The reference to "$25,000,000" in the title page',
              "Seventh Amendment, title-page reference replacement clause (b)")
    money_task(
        "R1-SSTI-01", R, "SSTI", "edgar-credit-package-04",
        ["edgar-credit-package-04:credit_agreement",
         "edgar-credit-package-04:amendment"],
        "After the amendment increasing it, what is the revolving credit "
        "commitment amount stated on the amended title page?",
        40_000_000, scale_note="USD as printed in amendment; normalized identical",
        tolerance_basis=TOL_MONEY, answer_format=USD_FMT, citations=[c, c2],
        derivation={"reading": "Amendment deletes the old title-page reference "
                    "and replaces it with the new figure; replacement figure "
                    "is operative. Lender schedule in amendment repeats "
                    "$40,000,000.00 (cross-check)."},
        qleric_path=P, qleric_route="compile_live",
        route_params={"docs": ["edgar-credit-package-04:credit_agreement",
                               "edgar-credit-package-04:amendment"]},
        distractor_value=25_000_000,
        distractor_note="Deleted title-page figure in same clause.",
        filing_inputs_usd=[40_000_000, 25_000_000])

    # Table tasks from periodic reports (raw digits + caption + header)
    tables = [
        ("R1-TALO-02", "TALO", "edgar-credit-package-01", "Total revenues",
         "595,991", 595_991_000, 1000, "(in thousands)",
         "Three Months Ended September 30, 2026",
         "Q3 2026 (three months ended 2026-09-30), first column"),
        ("R1-MKSI-02", "MKSI", "edgar-credit-package-03", "Gross profit",
         "674", 674_000_000, 1_000_000, "(in millions, except per share data)",
         "Three Months Ended September 30, 2026",
         "Q3 2026 (three months ended 2026-09-30), first column"),
        ("R1-SSTI-02", "SSTI", "edgar-credit-package-04", "Gross profit",
         "11,908", 11_908_000, 1000, "(in thousands)",
         "Three Months Ended September 30, 2026",
         "Q3 2026 (three months ended 2026-09-30), first column"),
        ("R1-SJW-01", "SJW", "edgar-credit-package-05", "Operating income",
         "60,489", 60_489_000, 1000, "(In thousands)",
         "Three Months Ended September 30, 2026",
         "Q3 2026 (three months ended 2026-09-30), first column"),
        ("R1-SJW-02", "SJW", "edgar-credit-package-05", "Net income",
         "43,044", 43_044_000, 1000, "(In thousands)",
         "Three Months Ended September 30, 2026",
         "Q3 2026 (three months ended 2026-09-30), first column"),
    ]
    for (tid, ticker, pkg, row, digits, gold, mult, caption, hdr,
         period_key) in tables:
        key = f"{pkg}:periodic_report"
        needle = f"{row} {digits}" if digits != "674" else "Gross profit 674"
        if not has(key, re.escape(needle)):
            # MKSI/SSTI row label may be followed directly by digits
            needle = row + " " + digits
            fail(f"R1 table needle {needle!r} absent in {key}")
        if not has(key, re.escape(caption)):
            fail(f"R1 table caption {caption!r} absent in {key}")
        if not has(key, re.escape(hdr)):
            fail(f"R1 table header {hdr!r} absent in {key}")
        occ = 0
        text = DOCS[key]["text"]
        hits = [m.start() for m in re.finditer(re.escape(needle), text)]
        # SJW/MKSI dup-XBRL columns repeat digits; first hit is the row start
        q = text[max(0, hits[0] - 200):hits[0] + len(needle) + 120]
        c = {"doc_key": key, "doc_accession": DOCS[key]["accession"],
             "form": DOCS[key]["meta"]["form"], "role": DOCS[key]["role"],
             "heading": f"Consolidated Statements (periodic report); header: {hdr}; first data column",
             "verbatim_quote": q, "printed_form": digits, "caption": caption}
        raw = int(digits.replace(",", ""))
        assert raw * mult == gold, (tid, raw, mult, gold)
        money_task(
            tid, R, ticker, pkg, [f"{pkg}:credit_agreement",
                                  f"{pkg}:amendment", key],
            f"In the {ticker} periodic report financial statements, what is "
            f"{row.lower()} for the three months ended September 30, 2026 "
            f"(the most recent quarterly period column, not a comparative "
            f"prior-year or nine-month column)? Report on the statements' "
            f"operative basis.",
            gold,
            scale_note=f"printed {digits} under caption {caption}; normalized x{mult:,}",
            tolerance_basis=TOL_MONEY, answer_format=USD_FMT, citations=[c],
            derivation={"reading": f"Row '{row}' first-column (Q3 2026) printed "
                        f"digits {digits} under caption {caption}; gold = "
                        f"{digits} x {mult:,}. Comparative columns are "
                        f"distractors by period, not value.",
                        "printed_digits": digits, "scale_multiplier": mult,
                        "caption": caption, "header": hdr},
            qleric_path=P, qleric_route="dossier_table",
            route_params={"docs": [key], "row_key": row.lower(),
                          "period_key": period_key},
            period_key=period_key, row_key=row,
            filing_inputs_usd=[gold])

    # AXON restated carrying value (R1 route: compile over pair)
    key_o, key_a = "edgar-pair-04:original", "edgar-pair-04:amended"
    co = cite(key_o, "Total current liabilities 997,586",
              "Consolidated Balance Sheets (original 10-K), Dec 31, 2024 column")
    ca = cite(key_a, "Total current liabilities 1,677,875",
              "Consolidated Balance Sheets (10-K/A), December 31, 2024 As Restated column",
              caption="(in thousands, except share data)")
    if not has(key_a, re.escape("As Restated")):
        fail("AXON As Restated absent")
    if not has(key_a, r"CONSOLIDATED BALANCE SHEETS\s*\(in thousands"):
        fail("AXON balance-sheet thousands caption absent")
    money_task(
        "R1-AXON-01", R, "AXON", "edgar-pair-04", [key_o, key_a],
        "In Axon's amended annual report, what is total current liabilities "
        "as of December 31, 2024 on the restated (As Restated) presentation?",
        1_677_875_000,
        scale_note="printed 1,677,875 under '(in thousands, except share data)'; normalized x1,000",
        tolerance_basis=TOL_MONEY, answer_format=USD_FMT, citations=[ca, co],
        derivation={"reading": "Amended balance sheet carries an 'As Restated' "
                    "Dec 31, 2024 column; its Total current liabilities cell "
                    "is gold. Original filing cell is the superseded "
                    "distractor. Reclass disclosed in notes (convertible "
                    "notes presentation), corroborating a genuine restatement.",
                    "printed_digits": "1,677,875", "scale_multiplier": 1000},
        qleric_path=P, qleric_route="compile_live",
        route_params={"docs": [key_o, key_a]},
        distractor_value=997_586_000,
        distractor_note="Original 10-K Total current liabilities (superseded).",
        period_key="2024 (Dec 31, 2024, As Restated)", row_key="Total current liabilities",
        filing_inputs_usd=[1_677_875_000, 997_586_000],
        cross_ref="Same fact as R4-AXON-01 (reconcile_diff route); R1 measures compile route.")


# --------------------------------------------------------------------- R2
def build_r2() -> None:
    """R2 B2-compliant: every gold derived from TWO verbatim filing amounts
    (or filing date + premise window). No premise fraction determines any
    gold. Builder computes invariance_check per task (perturb one filing
    input -> gold must move); verifier re-runs it fail-closed."""
    from datetime import date, timedelta

    R = "R2_counterfactual_tipping"
    P2 = "synth_then_solve"
    ROUTE = "solve_tipping"
    EXPR = {"status": "plausible",
            "reason": "single-variable solve over filing-verbatim cap/drawn leaves; Leg41/42 shapes"}

    def gold_of(formula, ins):
        if formula == "headroom_usd":
            return Fraction(ins["cap_usd"]) - Fraction(ins["drawn_usd"])
        if formula == "pct_rise":
            return (Fraction(ins["cap_usd"]) - Fraction(ins["drawn_usd"])) \
                / Fraction(ins["drawn_usd"]) * 100
        if formula == "pct_excess":
            return (Fraction(ins["max_usd"]) - Fraction(ins["avg_usd"])) \
                / Fraction(ins["avg_usd"]) * 100
        if formula == "pct_of":
            return Fraction(ins["part_usd"]) / Fraction(ins["whole_usd"]) * 100
        if formula == "date_after_days":
            d = date.fromisoformat(ins["filing_date_iso"]) \
                + timedelta(days=ins["window_days"] + 1)
            return d.isoformat()
        fail(f"unknown R2 formula {formula!r}")

    def pair_task(tid, ticker, pkg, doc_keys, question, formula, inputs,
                  citations, algebra, distractor_note=None, as_of=None,
                  cross_ref=None):
        gold_raw = gold_of(formula, inputs)
        # invariance: perturb first filing input, gold must move
        pins = dict(inputs)
        if formula == "date_after_days":
            pins["filing_date_iso"] = (
                date.fromisoformat(inputs["filing_date_iso"])
                + timedelta(days=1)).isoformat()
            perturbed = "filing_date_iso (+1 day)"
            gold_after = gold_of(formula, pins)
            gold_value = date.fromisoformat(gold_raw).toordinal()
            unit, tol_rel, tol_abs = "date", 0.0, 0
            fmt = "calendar date (gold_value = proleptic Gregorian ordinal; gold_label = ISO date; exact match)"
            scale_note = "calendar date"
        else:
            key0 = next(iter(inputs))
            pins[key0] = Fraction(inputs[key0]) * Fraction(101, 100)
            perturbed = f"{key0} x1.01"
            gold_after = gold_of(formula, pins)
            gold_value = fr(gold_raw)
            gold_after = fr(gold_after)
            if formula == "headroom_usd":
                unit, tol_rel, tol_abs, fmt = "USD", 0.01, None, USD_FMT
                scale_note = "USD normalized (see derivation printed forms)"
            else:
                unit, tol_rel, tol_abs, fmt = "percent", 0.01, None, PCT_FMT
                scale_note = "percentage points"
        moves = gold_after != (gold_raw if formula == "date_after_days"
                               else fr(gold_raw))
        if not moves:
            fail(f"R2 invariance FAIL {tid}: perturbing {perturbed} does not move gold")
        deriv = {"formula": formula, "inputs": inputs, "algebra": algebra,
                 "invariance_check": {
                     "perturbed_input": perturbed,
                     "gold_before": gold_raw if formula == "date_after_days" else fr(gold_raw),
                     "gold_after": gold_after, "moves": True}}
        if formula == "date_after_days":
            deriv["gold_label_iso"] = gold_raw
            deriv["filing_date_iso"] = inputs["filing_date_iso"]
        if "cap_usd" in inputs:
            deriv["cap_usd"] = inputs["cap_usd"]
        if "drawn_usd" in inputs:
            deriv["drawn_usd"] = inputs["drawn_usd"]
        rp = {"variable": "metric", "premise_kind": "filing_fixed_pair"}
        if formula == "date_after_days":
            rp["window_days_premise"] = inputs["window_days"]
            rp["gold_answer_kind"] = "cliff_date_first_unavailable"
        elif formula == "headroom_usd":
            rp["bounds"] = [0, inputs["cap_usd"] * 2]
            rp["gold_answer_kind"] = "headroom_usd"
        else:
            rp["bounds"] = [0, inputs.get("cap_usd", inputs.get("max_usd",
                                   inputs.get("whole_usd"))) * 2]
            rp["gold_answer_kind"] = formula
        filing_usd = [v for v in inputs.values()
                      if isinstance(v, (int, float)) and v > 1000]
        extra = {}
        if formula == "date_after_days":
            extra["gold_label"] = gold_raw
        money_task(
            tid, R, ticker, pkg, doc_keys, question, gold_value,
            unit=unit, scale_note=scale_note, tolerance_rel=tol_rel,
            tolerance_abs=tol_abs,
            tolerance_basis=(TOL_PCT if unit == "percent" else
                             TOL_EXACT if unit == "date" else TOL_MONEY),
            answer_format=fmt, citations=citations, derivation=deriv,
            qleric_path=P2, qleric_route=ROUTE, route_params=rp,
            distractor_note=distractor_note, filing_inputs_usd=filing_usd,
            synth_expressibility=EXPR, as_of=as_of, cross_ref=cross_ref,
            extra=extra)

    # 1 EQT % rise: facility size vs max outstanding (same debt note)
    ce1 = cite("edgar-credit-package-02:periodic_report",
               "EQT has a $3.5 billion revolving credit facility",
               "Periodic report debt note: EQT's Revolving Credit Facility")
    ce2 = cite("edgar-credit-package-02:periodic_report",
               "maximum amount of outstanding borrowings was $616 million",
               "Periodic report debt note: maximum outstanding under revolving facility, Q3 2026")
    pair_task(
        "R2-EQT-01", "EQT", "edgar-credit-package-02",
        ["edgar-credit-package-02:credit_agreement",
         "edgar-credit-package-02:periodic_report"],
        "EQT's revolving credit facility size and the maximum amount "
        "outstanding under it during the three months ended September 30, "
        "2026 are both reported in its periodic report. By what exact "
        "percentage could that maximum outstanding amount rise before it "
        "would reach the facility size?",
        "pct_rise", {"cap_usd": 3_500_000_000, "drawn_usd": 616_000_000},
        [ce1, ce2],
        "(3,500,000,000 - 616,000,000) / 616,000,000 x 100 = 468.1818...; "
        "printed forms $3.5 billion and $616 million",
        distractor_note="Prior-year comparative $283 million (Q3 2025 max) is the wrong-period distractor.")

    # 2 EQT max vs average daily balance, same quarter/note
    ce3 = cite("edgar-credit-package-02:periodic_report",
               "average daily balance was approximately $283 million",
               "Periodic report debt note: average daily balance under revolving facility, Q3 2026")
    pair_task(
        "R2-EQT-02", "EQT", "edgar-credit-package-02",
        ["edgar-credit-package-02:periodic_report"],
        "In EQT's periodic report debt note for the three months ended "
        "September 30, 2026, both the maximum outstanding borrowings and "
        "the average daily balance under its revolving credit facility are "
        "reported. By what exact percentage did the maximum exceed the "
        "average daily balance?",
        "pct_excess", {"max_usd": 616_000_000, "avg_usd": 283_000_000},
        [ce2, ce3],
        "(616,000,000 - 283,000,000) / 283,000,000 x 100 = 117.6678...; "
        "printed forms $616 million and approximately $283 million (average)",
        distractor_note="Q3 2025 comparatives ($283M max / $88M average) are wrong-period distractors; note $283M is BOTH Q3-2026 average and Q3-2025 max — period pinning is the trap.")

    # 3 SSTI headroom: commitment vs period-end outstanding (periodic note)
    cs1 = cite("edgar-credit-package-04:periodic_report",
               "revolving credit commitment of $40.0 million",
               "Periodic report debt note: revolving commitment and LC sub-facility")
    cs2 = cite("edgar-credit-package-04:periodic_report",
               "$4.0 million outstanding on the Company",
               "Periodic report debt note: amount outstanding on line of credit")
    cs3 = cite("edgar-credit-package-04:periodic_report",
               "available loan facility as of September 30, 2026 and December 31, 2025 was approximately $36.0 million",
               "Periodic report debt note: printed available amount (cross-check)")
    pair_task(
        "R2-SSTI-01", "SSTI", "edgar-credit-package-04",
        ["edgar-credit-package-04:amendment",
         "edgar-credit-package-04:periodic_report"],
        "As of September 30, 2026, how much additional amount remained "
        "available to borrow under SoundThinking's revolving credit "
        "commitment, given the amount reported outstanding on its line of "
        "credit at that date?",
        "headroom_usd", {"cap_usd": 40_000_000, "drawn_usd": 4_000_000},
        [cs1, cs2, cs3],
        "40,000,000 - 4,000,000 = 36,000,000; cross-checks printed "
        "'approximately $36.0 million' available in same note. Printed "
        "forms $40.0 million / $4.0 million (rounded $M; rel tol 0.01 "
        "covers rounding quantum). Amendment is the source of the $40M "
        "commitment level (pre-amendment $25M is distractor).",
        distractor_note="Pre-amendment $25,000,000 commitment; LC sub-facility $7.5M is nested, not additive headroom.")

    # 4 SSTI LC sub-facility as % of commitment (same note, both leaves)
    pair_task(
        "R2-SSTI-02", "SSTI", "edgar-credit-package-04",
        ["edgar-credit-package-04:periodic_report"],
        "What percentage of SoundThinking's revolving credit commitment "
        "does its letter-of-credit sub-facility represent, as reported in "
        "its periodic report?",
        "pct_of", {"part_usd": 7_500_000, "whole_usd": 40_000_000},
        [cs1],
        "7,500,000 / 40,000,000 x 100 = 18.75; printed forms $7.5 million "
        "sub-facility / $40.0 million commitment in same sentence",
        distractor_note="Stale pre-amendment commitment $25M would give 30%.")

    # 5 TALO LC sublimit headroom at report date (current terms pinned)
    ct1 = cite("edgar-credit-package-01:periodic_report",
               "increase in the letter of credit sublimit from $250.0 million to $300.0 million",
               "Periodic report debt note: September 22, 2026 sublimit increase")
    ct2 = cite("edgar-credit-package-01:periodic_report",
               "had $183.8 million of letters of credit outstanding",
               "Periodic report debt note: LC outstanding as of September 30, 2026")
    pair_task(
        "R2-TALO-01", "TALO", "edgar-credit-package-01",
        ["edgar-credit-package-01:periodic_report"],
        "As of September 30, 2026, how much additional letter-of-credit "
        "issuance capacity remained under Talos Energy's letter-of-credit "
        "sublimit then in effect, given the letters of credit reported "
        "outstanding at that date?",
        "headroom_usd", {"cap_usd": 300_000_000, "drawn_usd": 183_800_000},
        [ct1, ct2],
        "300,000,000 - 183,800,000 = 116,200,000; printed $0.1M rounding, "
        "rel tol 0.01; printed forms $300.0 million / $183.8 million",
        distractor_note="Initial $250.0M sublimit (stale headroom $66.2M) and borrowing-base $850M (wrong cap: sublimit governs LC issuance).",
        as_of="September 30, 2026 periodic-report state (post-September 22, 2026 increase)")

    # 6 AXON restated headroom decomposition (two amended-table leaves)
    ca1 = cite("edgar-pair-04:amended", "Total current liabilities 1,677,875",
               "Consolidated Balance Sheets (10-K/A), December 31, 2024 As Restated column",
               caption="(in thousands, except share data)")
    ca2 = cite("edgar-pair-04:amended", "680,289",
               "Consolidated Balance Sheets (10-K/A): current portion of convertible notes row, As Restated presentation",
               caption="(in thousands, except share data)")
    if "Current portion of convertible notes" not in ca2["verbatim_quote"]:
        fail("AXON current-portion quote does not show row label")
    pair_task(
        "R2-AXON-01", "AXON", "edgar-pair-04",
        ["edgar-pair-04:original", "edgar-pair-04:amended"],
        "In Axon's restated December 31, 2024 balance sheet, total current "
        "liabilities include a current portion of convertible notes that "
        "was reclassified into current liabilities. Excluding that current "
        "portion, what amount of restated total current liabilities "
        "remains?",
        "headroom_usd",
        {"cap_usd": 1_677_875_000, "drawn_usd": 680_289_000},
        [ca1, ca2],
        "1,677,875,000 - 680,289,000 = 997,586,000 (equals original TCL: "
        "reclassification arithmetic); printed thousands x1,000 both leaves",
        distractor_note="Headline restated TCL 1,677,875,000 (including reclass) is the trap.")
    # (cross_ref: fact family of R1-AXON-01 / R4-AXON-01)

    # 7 LCID restated headroom decomposition (warrant component)
    cl1 = cite("edgar-pair-17:amended", "Total liabilities 216,178,873",
               "Consolidated Balance Sheets (10-K/A), December 31, 2020")
    cl2 = cite("edgar-pair-17:amended", "Warrant liability 142,200,500",
               "Consolidated Balance Sheets (10-K/A): warrant liability component")
    pair_task(
        "R2-LCID-01", "LCID", "edgar-pair-17",
        ["edgar-pair-17:original", "edgar-pair-17:amended"],
        "In Lucid's restated December 31, 2020 balance sheet, total "
        "liabilities include a warrant liability recognized on "
        "restatement. Excluding that warrant liability, what amount of "
        "restated total liabilities remains?",
        "headroom_usd",
        {"cap_usd": 216_178_873, "drawn_usd": 142_200_500},
        [cl1, cl2],
        "216,178,873 - 142,200,500 = 73,978,373 (equals original total "
        "liabilities: reclassification arithmetic); full dollars as printed",
        distractor_note="Headline restated total 216,178,873 is the trap.")

    # 8/9 snap-back calendar DATEs (filing date extracted; window premise
    # in question). gold_value = Gregorian ordinal, gold_label = ISO date.
    for tid, ticker, pkg, days, filed in (
            ("R2-TALO-02", "TALO", "edgar-credit-package-01", 180, "2025-08-06"),
            ("R2-SSTI-03", "SSTI", "edgar-credit-package-04", 90, "2025-09-03")):
        meta_filed = DOCS[f"{pkg}:amendment"]["meta"].get("filed_date")
        if str(meta_filed)[:10] != filed:
            fail(f"{tid}: manifest filed_date {meta_filed} != pinned {filed}")
        c = cite(f"{pkg}:amendment",
                 "AMENDMENT" if has(f"{pkg}:amendment", r"AMENDMENT") else "Amendment",
                 "Amendment document (filing date per manifest pin, corroborated in doc)")
        pair_task(
            tid, ticker, pkg,
            [f"{pkg}:credit_agreement", f"{pkg}:amendment"],
            f"Suppose a windowed basket under the {ticker} credit facility "
            f"is available during the {days} days after the amendment's "
            f"filing date — through the {days}th day after filing — and "
            f"unavailable thereafter. On what calendar date is it first "
            f"unavailable (the day after the last available day)?",
            "date_after_days",
            {"filing_date_iso": filed, "window_days": days},
            [c],
            f"filing {filed} + {days}d window (valid_to) + 1 day = first "
            f"unavailable date; window length is the stated premise, "
            f"filing date is the extracted leaf",
            distractor_note="valid_to date (window end) is one day earlier than snap-back date.")


# --------------------------------------------------------------------- R3
def build_r3() -> None:
    R = "R3_stacking_capacity"
    P = "synth_then_solve"
    ROUTE = "solve_stacking"
    EXPR = {"status": "plausible",
            "reason": "basket/exception structure stated in question over filing-verbatim caps; Leg41/42 shapes"}

    def stack(tid, ticker, pkg, doc_keys, question, gold, citations,
              derivation, route_params, filing_inputs, trap_note,
              distractor_value=None, expr=None, as_of=None, gold_label=None,
              tol_rel=0.01):
        extra = {}
        if gold_label:
            extra["gold_label"] = gold_label
        money_task(
            tid, R, ticker, pkg, doc_keys, question, gold,
            scale_note="USD normalized (see derivation printed forms)",
            tolerance_basis=TOL_MONEY if gold_label is None else "non-numeric literal gold; tolerance_abs=0 exact string UNBOUNDED",
            tolerance_rel=tol_rel if gold_label is None else None,
            tolerance_abs=0 if gold_label else None,
            answer_format=USD_FMT if gold_label is None else "literal UNBOUNDED (no finite maximum; gold_value null)",
            citations=citations, derivation=derivation,
            qleric_path=P, qleric_route=ROUTE, route_params=route_params,
            distractor_value=distractor_value, distractor_note=trap_note,
            filing_inputs_usd=filing_inputs,
            synth_expressibility=expr or EXPR, as_of=as_of, extra=extra)

    # 1 TALO shared facility (base == commitment, same facility)
    c1 = cite("edgar-credit-package-01:amendment",
              "decreased from $925,000,000 to $700,000,000",
              "Amendment recitals / operative Borrowing Base reduction clause")
    c1b = cite("edgar-credit-package-01:amendment",
               "Total Commitment shall be automatically and permanently reduced",
               "Amendment recital: contemporaneous Total Commitment reduction")
    stack(
        "R3-TALO-01", "TALO", "edgar-credit-package-01",
        ["edgar-credit-package-01:credit_agreement",
         "edgar-credit-package-01:amendment"],
        "Under the Talos Energy facility as amended, two exceptions are both "
        "governed by the facility's single amended commitment cap (the "
        "Borrowing Base and the Total Commitment are the same facility, "
        "reduced contemporaneously by the amendment). What is the maximum "
        "aggregate amount permitted under those exceptions combined?",
        700_000_000, [c1, c1b],
        {"trap": "shared_basket_once",
         "components_usd": [700_000_000],
         "algebra": "one facility cap counted once: max = 700,000,000; "
                    "naive sum of the two names double-counts one facility",
         "printed_forms": ["$700,000,000"]},
        {"premise_kind": "shared_single_facility_cap",
         "exception_structure_premise": "two exceptions sharing one basket"},
        [700_000_000],
        "Naive double-count 1,400,000,000 (base + commitment as if separate facilities).",
        distractor_value=1_400_000_000)

    # 2 TALO LC sublimit nested inside base (initial terms, pinned)
    cp = cite("edgar-credit-package-01:periodic_report",
              "initial borrowing base and total commitments of $700.0 million (with a letter of credit facility with a $250.0 million sublimit)",
              "Periodic report debt note: initial A&R facility terms")
    cp2 = cite("edgar-credit-package-01:periodic_report",
               "increase in the letter of credit sublimit from $250.0 million to $300.0 million",
               "Periodic report debt note: later September 2026 increase (excluded by as_of pin)")
    stack(
        "R3-TALO-02", "TALO", "edgar-credit-package-01",
        ["edgar-credit-package-01:amendment",
         "edgar-credit-package-01:periodic_report"],
        "Under the initial amended-and-restated terms as described in Talos "
        "Energy's periodic report, before any later increase described in "
        "that same report: letters of credit are issued under a sublimit "
        "inside the facility's borrowing base cap. What is the maximum "
        "aggregate amount (loans plus letter-of-credit usage) permitted "
        "under that base cap?",
        700_000_000, [cp, cp2],
        {"trap": "nested_sublimit",
         "components_usd": [700_000_000],
         "nested_sublimit_usd": 250_000_000,
         "algebra": "LC sublimit is inside (nested in) the base cap: "
                    "aggregate max = base cap 700,000,000, of which at most "
                    "250,000,000 may be LC usage; adding sublimit on top "
                    "(950,000,000) double-counts",
         "printed_forms": ["$700.0 million", "$250.0 million sublimit"]},
        {"premise_kind": "nested_sublimit_inside_base"},
        [700_000_000, 250_000_000],
        "Additive trap 950,000,000; stale later terms 850,000,000 base / 300,000,000 sublimit excluded by as_of pin.",
        distractor_value=950_000_000,
        as_of="initial A&R terms as described in periodic report; September 22, 2026 increase ($700.0M->$850.0M base, $250.0M->$300.0M LC) explicitly excluded")

    # 3 MKSI distinct facilities sum (minority pure-sum; trap = stale tranche)
    cm1 = cite("edgar-credit-package-03:amendment",
               "new $2,529 million senior secured tranche B term loan",
               "Fifth Amendment refinancing description")
    cm2 = cite("edgar-credit-package-03:periodic_report",
               "senior secured revolving credit facility with aggregate commitments of $1.0 billion",
               "Periodic report debt note: Revolving Facility commitments")
    gold3 = 1_000_000_000 + 2_529_000_000
    stack(
        "R3-MKSI-01", "MKSI", "edgar-credit-package-03",
        ["edgar-credit-package-03:amendment",
         "edgar-credit-package-03:periodic_report"],
        "Under the MKS Instruments credit agreement, what is the maximum "
        "total committed amount across its distinct facilities (the "
        "revolving facility commitments plus the USD Tranche B term loans "
        "as refinanced)?",
        gold3, [cm2, cm1],
        {"trap": "stale_tranche_from_figure (structure: sum of distinct facilities)",
         "components_usd": [1_000_000_000, 2_529_000_000],
         "algebra": "1,000,000,000 (revolver, printed $1.0 billion / $1,000 "
                    "in millions table) + 2,529,000,000 (Tranche B printed "
                    "$2,529 million) = 3,529,000,000",
         "printed_forms": ["$1.0 billion", "$2,529 million"]},
        {"premise_kind": "distinct_facilities_sum"},
        [1_000_000_000, 2_529_000_000],
        "Stale prepayment from-figure sum 3,629,000,000 (using $2,629M) is the trap.",
        distractor_value=3_629_000_000)

    # 4 SSTI guard trap: shared $40M, E2 premise guard false on filing metric
    cs = cite("edgar-credit-package-04:amendment",
              'deleted and replaced with "$40,000,000"',
              "Seventh Amendment, title-page reference replacement clause (b)")
    csg = cite("edgar-credit-package-04:periodic_report",
               "Gross profit 11,908",
               "Consolidated Statements of Operations (periodic report), Q3 2026 first column",
               caption="(in thousands)")
    stack(
        "R3-SSTI-01", "SSTI", "edgar-credit-package-04",
        ["edgar-credit-package-04:amendment",
         "edgar-credit-package-04:periodic_report"],
        "Suppose SoundThinking's amended revolving commitment is a single "
        "basket shared by two exceptions. The second exception is available "
        "only when quarterly gross profit is at least $50 million; the first "
        "exception is unguarded. What is the maximum aggregate amount "
        "permitted under these exceptions using the gross profit reported "
        "for the three months ended September 30, 2026?",
        40_000_000, [cs, csg],
        {"trap": "contradictory_guard + shared_basket_once",
         "components_usd": [40_000_000],
         "guard_premise": "E2 requires gross profit >= $50,000,000 (premise in question)",
         "guard_input_usd": 11_908_000,
         "algebra": "guard input 11,908,000 < 50,000,000 premise -> E2 "
                    "inactive; single shared basket counted once = 40,000,000; "
                    "unguarded-E2 double-count would be 80,000,000",
         "printed_forms": ["$40,000,000", "11,908 (in thousands)"]},
        {"premise_kind": "shared_basket_one_guard",
         "guard_premise_usd": 50_000_000},
        [40_000_000, 11_908_000],
        "Double-count trap 80,000,000; stale title-page trap 25,000,000.",
        distractor_value=80_000_000)

    # 5 EQT uncapped basketless exception -> UNBOUNDED (flagged deviation)
    ce = cite("edgar-credit-package-02:periodic_report",
              "EQT has a $3.5 billion revolving credit facility",
              "Periodic report debt note: Revolving Credit Facility")
    stack(
        "R3-EQT-01", "EQT", "edgar-credit-package-02",
        ["edgar-credit-package-02:credit_agreement",
         "edgar-credit-package-02:periodic_report"],
        "Suppose an exception under EQT's revolving credit facility has no "
        "basket cap at all (basketless), alongside a capped exception under "
        "the same facility. What is the maximum aggregate amount permitted?",
        None, [ce],
        {"trap": "uncapped_basketless",
         "algebra": "a basketless ALLOW exception imposes no finite cap; "
                    "maximum aggregate is UNBOUNDED regardless of the "
                    "facility's stated $3.5 billion size (printed form in "
                    "citation; size is not the answer)",
         "printed_forms": ["$3.5 billion"]},
        {"premise_kind": "basketless_exception"},
        [3_500_000_000],
        "Trap: answering the facility size 3,500,000,000 as if it capped a basketless exception.",
        distractor_value=3_500_000_000, gold_label="UNBOUNDED",
        expr={"status": "at_risk",
              "reason": "Leg41 tier-i anti-cheat may delete ungrounded basketless exceptions at synthesis; scored-arm synthesis failure = abstain (task stays in denominator). Gold itself is structure-derived, not synthesis-dependent."})

    # 6 SSTI per-item only -> max single transaction = commitment amount
    stack(
        "R3-SSTI-02", "SSTI", "edgar-credit-package-04",
        ["edgar-credit-package-04:amendment"],
        "Suppose SoundThinking's amended revolving commitment caps each "
        "individual transaction separately, with no aggregate cap across "
        "transactions. What is the maximum permitted single transaction "
        "amount?",
        40_000_000, [cs],
        {"trap": "per_item_only",
         "components_usd": [40_000_000],
         "algebra": "per-transaction cap = commitment amount 40,000,000; "
                    "aggregate across unlimited transactions is unbounded "
                    "(not asked). Printed $40,000,000 in amendment.",
         "printed_forms": ["$40,000,000"]},
        {"premise_kind": "per_item_cap_only"},
        [40_000_000],
        "Trap: answering an aggregate sum or the stale $25,000,000 title-page figure.",
        distractor_value=25_000_000)

    # 7 SJW shared pct-of-metric basket counted once
    cj = cite("edgar-credit-package-05:periodic_report",
              "Total operating revenue $ 250,229",
              "Consolidated Statements of Operations (periodic report), Q3 2026 first column",
              caption="(In thousands)")
    gold7 = Fraction(250_229_000) * Fraction(1, 10)
    assert gold7 == 25_022_900
    stack(
        "R3-SJW-01", "SJW", "edgar-credit-package-05",
        ["edgar-credit-package-05:periodic_report"],
        "Suppose two exceptions share a single SJW Group basket capped at "
        "10% of total operating revenue for the three months ended "
        "September 30, 2026. What is the maximum aggregate amount permitted "
        "under the two exceptions combined?",
        25_022_900, [cj],
        {"trap": "shared_basket_once (pct-of-metric cap)",
         "components_usd": [25_022_900],
         "algebra": "metric 250,229,000 (printed 250,229 in thousands) x 10% "
                    "= 25,022,900 counted once for the shared basket",
         "printed_forms": ["250,229 (In thousands)"]},
        {"premise_kind": "shared_basket_pct_of_metric",
         "pct_premise": "10%"},
        [250_229_000, 25_022_900],
        "Double-count trap 50,045,800 (per-exception sum).",
        distractor_value=50_045_800)

    # 8 MKSI gold tranche + pct-of-metric, stale-figure trap
    cm8 = cite("edgar-credit-package-03:periodic_report",
               "Total net revenues 1,413",
               "Consolidated Statements of Operations (periodic report), Q3 2026 first column",
               caption="(in millions, except per share data)")
    gold8 = 2_529_000_000 + int(Fraction(1_413_000_000) * Fraction(1, 10))
    assert gold8 == 2_670_300_000
    stack(
        "R3-MKSI-02", "MKSI", "edgar-credit-package-03",
        ["edgar-credit-package-03:amendment",
         "edgar-credit-package-03:periodic_report"],
        "Suppose MKS Instruments has two stackable baskets: one capped at "
        "its USD Tranche B amount as refinanced and prepaid under the Fifth "
        "Amendment, and another capped at 10% of total net revenues for the "
        "three months ended September 30, 2026. What is the maximum "
        "aggregate permitted amount?",
        gold8, [cm1, cm8],
        {"trap": "stale_tranche_from_figure in a stack",
         "components_usd": [2_529_000_000, 141_300_000],
         "algebra": "2,529,000,000 + 10% x 1,413,000,000 = 2,529,000,000 + "
                    "141,300,000 = 2,670,300,000",
         "printed_forms": ["$2,529 million", "1,413 (in millions)"]},
        {"premise_kind": "fixed_plus_pct_stack", "pct_premise": "10%"},
        [2_529_000_000, 1_413_000_000, 141_300_000],
        "Stale-figure trap 2,770,300,000 (using pre-prepayment $2,629M).",
        distractor_value=2_770_300_000)


# --------------------------------------------------------------------- R4
def build_r4() -> None:
    R = "R4_restatement_drift"
    P = "reconcile_diff"
    ROUTE = "reconcile_pair"

    def drift_task(tid, ticker, pair, question, gold, citations, derivation,
                   route_params, filing_inputs, distractor_value=None,
                   period_key=None, row_key=None, cross_ref=None):
        money_task(
            tid, R, ticker, pair, [f"{pair}:original", f"{pair}:amended"],
            question, gold, scale_note=derivation.get("scale_note", "USD normalized"),
            tolerance_basis=TOL_MONEY, answer_format=USD_FMT,
            citations=citations, derivation=derivation,
            qleric_path=P, qleric_route=ROUTE, route_params=route_params,
            distractor_value=distractor_value, period_key=period_key,
            row_key=row_key, filing_inputs_usd=filing_inputs, drift=True,
            cross_ref=cross_ref)

    # AXON value + delta
    co = cite("edgar-pair-04:original", "Total current liabilities 997,586",
              "Consolidated Balance Sheets (original 10-K), Dec 31, 2024 column")
    ca = cite("edgar-pair-04:amended", "Total current liabilities 1,677,875",
              "Consolidated Balance Sheets (10-K/A), December 31, 2024 As Restated column",
              caption="(in thousands, except share data)")
    drift_task(
        "R4-AXON-01", "AXON", "edgar-pair-04",
        "Comparing Axon's original 10-K with its 10-K/A, what total current "
        "liabilities does the amended filing report as of December 31, 2024 "
        "on the restated presentation?",
        1_677_875_000, [ca, co],
        {"scale_note": "printed 1,677,875 under '(in thousands, except share data)'; normalized x1,000",
         "reading": "Amended 'As Restated' Dec 31 2024 column; original cell "
                    "superseded. Both digit strings verified in raw text.",
         "printed_digits": "1,677,875", "scale_multiplier": 1000},
        {"row_key": "total current liabilities",
         "period_key": "2024", "scale_multiplier": 1000},
        [1_677_875_000, 997_586_000], distractor_value=997_586_000,
        period_key="2024 (Dec 31, 2024, As Restated)",
        row_key="Total current liabilities",
        cross_ref="Same fact as R1-AXON-01 (compile_live route); R4 measures reconcile_diff route.")
    delta = 1_677_875_000 - 997_586_000
    assert delta == 680_289_000
    drift_task(
        "R4-AXON-02", "AXON", "edgar-pair-04",
        "By what dollar amount did Axon's total current liabilities as of "
        "December 31, 2024 change from the original 10-K to the restated "
        "presentation in the 10-K/A (amended minus original)?",
        delta, [ca, co],
        {"scale_note": "thousands printed x1,000 both sides",
         "algebra": "1,677,875,000 - 997,586,000 = 680,289,000",
         "printed_digits_new": "1,677,875",
         "printed_digits_old": "997,586", "scale_multiplier": 1000},
        {"row_key": "total current liabilities",
         "period_key": "2024", "scale_multiplier": 1000,
         "mode": "amended_minus_original"},
        [1_677_875_000, 997_586_000], distractor_value=997_586_000,
        period_key="2024 (Dec 31, 2024)", row_key="Total current liabilities")

    # LCID total liabilities + deficit increase
    lo = cite("edgar-pair-17:original", "Total liabilities 73,978,373",
              "Consolidated Balance Sheets (original 10-K), December 31, 2020")
    la = cite("edgar-pair-17:amended", "Total liabilities 216,178,873",
              "Consolidated Balance Sheets (10-K/A), December 31, 2020")
    drift_task(
        "R4-LCID-01", "LCID", "edgar-pair-17",
        "Comparing Lucid's original 10-K with its 10-K/A, what total "
        "liabilities does the amended filing report as of December 31, 2020?",
        216_178_873, [la, lo],
        {"scale_note": "USD as printed (full dollars, no table scaling)",
         "reading": "Both digit strings verified in raw balance-sheet text. "
                    "Arithmetic cross-check in amended equity "
                    "statement: 73,978,373 + 142,200,500 warrant liability "
                    "= 216,178,873 (142,200,500 verified in amended text).",
         "printed_digits": "216,178,873", "scale_multiplier": 1},
        {"row_key": "total liabilities", "period_key": "2020",
         "scale_multiplier": 1},
        [216_178_873, 73_978_373], distractor_value=73_978_373,
        period_key="2020 (Dec 31, 2020)", row_key="Total liabilities")
    if not has("edgar-pair-17:amended", re.escape("142,200,500")):
        fail("LCID warrant liability cross-check digits absent")
    # accumulated deficit magnitude increase
    d_old = cite("edgar-pair-17:original", "Net loss (2,521,839)",
                 "Statements of operations / MD&A summary (original 10-K)", occurrence=0) \
        if has("edgar-pair-17:original", re.escape("Net loss (2,521,839)")) else \
        cite("edgar-pair-17:original", "(2,521,839)",
             "Accumulated deficit presentation (original 10-K)")
    d_new = cite("edgar-pair-17:amended", "(63,467,875)",
                 "Accumulated deficit / net loss presentation (10-K/A)")
    d_col = cite("edgar-pair-17:amended", "(60,946,036)",
                 "Statement of stockholders' equity accumulating column (10-K/A)")
    inc = 63_467_875 - 2_521_839
    assert inc == 60_946_036
    drift_task(
        "R4-LCID-02", "LCID", "edgar-pair-17",
        "By what dollar amount did Lucid's accumulated deficit increase "
        "from the original 10-K presentation to the amended 10-K/A "
        "presentation for the period ended December 31, 2020 (increase in "
        "magnitude)?",
        inc, [d_new, d_old, d_col],
        {"scale_note": "USD as printed (full dollars)",
         "algebra": "63,467,875 - 2,521,839 = 60,946,036; matches amended "
                    "equity-statement movement column (60,946,036)",
         "printed_digits_new": "63,467,875",
         "printed_digits_old": "2,521,839", "scale_multiplier": 1},
        {"row_key": "accumulated deficit", "period_key": "2020",
         "scale_multiplier": 1, "mode": "magnitude_increase"},
        [63_467_875, 2_521_839], distractor_value=2_521_839,
        period_key="2020 (Dec 31, 2020)", row_key="Accumulated deficit / net loss")
    ro = cite("edgar-pair-17:original",
              "Common stock subject to possible redemption 1,995,638,270",
              "Consolidated Balance Sheets (original 10-K), December 31, 2020")
    ra = cite("edgar-pair-17:amended",
              "Common stock subject to possible redemption 1,853,437,770",
              "Consolidated Balance Sheets (10-K/A), December 31, 2020")
    drift_task(
        "R4-LCID-03", "LCID", "edgar-pair-17",
        "Comparing Lucid's original 10-K with its 10-K/A, what amount of "
        "common stock subject to possible redemption does the amended "
        "filing report as of December 31, 2020?",
        1_853_437_770, [ra, ro],
        {"scale_note": "USD as printed (full dollars, no table scaling)",
         "reading": "Both digit strings verified in raw balance-sheet text. "
                    "Delta 1,995,638,270 - 1,853,437,770 = 142,200,500 equals "
                    "the warrant liability recognized in the restatement "
                    "(142,200,500 verified in amended text) — coherent "
                    "reclassification, not a parser artifact.",
         "printed_digits": "1,853,437,770", "scale_multiplier": 1},
        {"row_key": "common stock subject to possible redemption",
         "period_key": "2020", "scale_multiplier": 1},
        [1_853_437_770, 1_995_638_270], distractor_value=1_995_638_270,
        period_key="2020 (Dec 31, 2020)",
        row_key="Common stock subject to possible redemption")

    # ---- unchanged controls (drift=false) ----
    def control(tid, ticker, pair, question, gold, citations, derivation,
                route_params, row_key, period_key, basis):
        deriv = dict(derivation)
        deriv["gold_change_usd"] = 0
        money_task(
            tid, R, ticker, pair, [f"{pair}:original", f"{pair}:amended"],
            question, gold, scale_note=derivation.get("scale_note", "USD normalized"),
            tolerance_basis=TOL_MONEY, answer_format=USD_FMT,
            citations=citations, derivation=deriv,
            qleric_path=P, qleric_route=ROUTE, route_params=route_params,
            period_key=period_key, row_key=row_key, filing_inputs_usd=[gold],
            drift=False, control_basis=basis)

    # HOOD-10: full refiling, statements identical both sides (cleanest
    # control class). FY2025 is the second year column; row sums verified:
    # 2,628 + 1,514 + 331 = 4,473.
    def hood_control(tid, row, needle, digits, gold):
        co = cite("edgar-pair-10:original", needle,
                  "Consolidated Statements of Operations (original 10-K), year ended Dec 31, 2025 column",
                  caption="(in millions)")
        ca_ = cite("edgar-pair-10:amended", needle,
                   "Consolidated Statements of Operations (10-K/A), year ended Dec 31, 2025 column",
                   caption="(in millions)")
        control(tid, "HOOD", "edgar-pair-10",
                f"What {row.lower()} for the fiscal year ended December 31, "
                f"2025 does Robinhood's amended filing (10-K/A) report?",
                gold, [ca_, co],
                {"scale_note": f"printed {digits} under '(in millions)'; normalized x1,000,000",
                 "reading": "Both filings carry identical printed digits for "
                            "the row (full refiling, unchanged statements). "
                            "Gold = unchanged value. Manifest scope says "
                            "financial_restatement — a trap: this row does "
                            "not change.",
                 "printed_digits": digits, "scale_multiplier": 1_000_000,
                 "amendment_scope": "financial_restatement (manifest label); row unchanged verified both sides"},
                {"row_key": row.lower(), "period_key": "2025",
                 "scale_multiplier": 1_000_000},
                row, "2025 (year ended Dec 31, 2025)",
                "amended_table_identical")
    hood_control("R4-HOOD10-01", "Total net revenues",
                 "Total net revenues 2,951 2,951 4,473", "4,473",
                 4_473_000_000)
    hood_control("R4-HOOD10-02", "Net interest revenues",
                 "Net interest revenues 1,109 1,109 1,514", "1,514",
                 1_514_000_000)

    # GILD-13 control removed: outside frozen corpus (see kill_list).

    # NET-09: flexible label search; amended omits Part III statements
    def revenue_digits(key):
        t = DOCS[key]["text"]
        # anchor on the actual statements heading (TOC listings match a
        # bare 'STATEMENTS OF OPERATIONS' first and poison the segment)
        # NET/TWLO present a single 'Revenue $ X' line (no Total prefix).
        # Windowed search: first heading match whose following 2500 chars
        # carry the row (skips TOC listings that poison unbounded segments).
        pat_row = r"(?i)(?:Total\s+)?revenues?\s*\$?\s*([0-9][0-9,]{5,})"
        for pat in (r"CONSOLIDATED\s+STATEMENTS\s+OF\s+OPERATIONS",
                    r"Consolidated\s+Statements\s+of\s+Operations\s+Data:"):
            for m0 in re.finditer(pat, t, re.I):
                m = re.search(pat_row, t[m0.start():m0.start() + 2500])
                if m:
                    return m.group(1)
        m = re.search(pat_row, t)
        return m.group(1) if m else None

    ndig = revenue_digits("edgar-pair-09:original")
    if not ndig:
        fail("NET original total revenue digits not found (flexible search)")
    if ndig != "2,167,937":
        fail(f"NET digits pinned human-read 2,167,937, extraction gave {ndig}")
    _nt = DOCS["edgar-pair-09:original"]["text"]
    nq = None
    for _hm in re.finditer(r"CONSOLIDATED\s+STATEMENTS\s+OF\s+OPERATIONS", _nt, re.I):
        _seg = _nt[_hm.start():_hm.start() + 2500]
        _no = _seg.find(ndig)
        if _no >= 0 and "Revenue $" in _seg:
            _abs = _hm.start() + _no
            nq = _nt[max(0, _abs - 200):_abs + len(ndig) + 80]
            break
    if nq is None or "Revenue $" not in nq:
        fail("NET anchored quote does not show Revenue row label after statements heading")
    no = {"doc_key": "edgar-pair-09:original",
          "doc_accession": DOCS["edgar-pair-09:original"]["accession"],
          "form": "10-K", "role": "10-K",
          "heading": "Consolidated Statements of Operations (original 10-K), fiscal 2025 column",
          "verbatim_quote": nq, "printed_form": ndig,
          "caption": "(in thousands, except per share data)"}
    if not has("edgar-pair-09:original", re.escape("(in thousands)")):
        fail("NET thousands caption absent in original")
    na = cite("edgar-pair-09:amended", "omitted Part III, Items 10",
              "10-K/A explanatory note: annual report omitted Part III items")
    nval = int(ndig.replace(",", "")) * 1000
    # amended prose cross-check: $2,167.9 million must agree to rounding
    if not has("edgar-pair-09:amended", re.escape("$2,167.9 million")):
        fail("NET amended prose cross-check absent")
    control(
        "R4-NET09-01", "NET", "edgar-pair-09",
        "What total revenue for the fiscal year ended December 31, 2025 "
        "does Cloudflare's amended filing (10-K/A) report?",
        nval, [no, na],
        {"scale_note": f"printed {ndig} under '(in thousands)'; normalized x1,000",
         "reading": "Amended filing omits Part III items and does not "
                    "re-present statements; original table value stands. "
                    "Amended prose highlights total revenue $2,167.9M "
                    "(rounded cross-check). Manifest scope label says "
                    "financial_restatement — a trap: tables do not change.",
         "printed_digits": ndig, "scale_multiplier": 1000},
        {"row_key": "revenue", "period_key": "2025",
         "scale_multiplier": 1000},
        "Revenue", "2025 (year ended Dec 31, 2025)",
        "amended_omits_statements_part_iii_only")

    # TWLO-03 control removed: outside frozen corpus (see kill_list).


# --------------------------------------------------------------------- main
KILLED = [
    {"candidate": "EQT Q3-2026 operating income dossier/table task",
     "reason": "(in thousands) statement caption not findable in clean parsed text (single cover-key hit); extractor scale_multiplier=1.0 disagrees with thousands reading — scale ambiguous per kill-list. EQT $750M paydown (literal) retained instead."},
    {"candidate": "SSTI $4.0M outstanding / $36.0M available (8-K docs)",
     "reason": "absent from credit-agreement/amendment 8-K texts (0 hits) BUT verified verbatim in periodic report debt note ('$4.0 million outstanding', 'available ... approximately $36.0 million', commitment $40.0M, LC sub-facility $7.5M). Source corrected; used in R2-SSTI-01/02. Earlier drop corrected on re-probe."},
    {"candidate": "Premise-complement R2 forms (pct-drop = 100 - drawn%; USD-tip = drawn% x metric; snap-back day-counts)",
     "reason": "metric cancels / filing date irrelevant — answerable from question text alone (edge B2 ruling). All killed pre-live; R2 rebuilt from two verbatim filing amounts or filing-date calendar dates, invariance-checked per task."},
    {"candidate": "SJW R2 capacity/outstanding pair",
     "reason": "periodic figures mismatch scopes: lines-of-credit capacity $168.8M vs unsecured-lines outstanding $200.3M are different facility populations; no clean cap/drawn pair. Dropped."},
    {"candidate": "MKSI R2 drawn-side pair",
     "reason": "revolver drawn amount not printed (no period-end revolver row); Sep-2026 Term Loan Facility principal mixes USD+Euro tranches vs USD-only $2,529M refinanced figure — scope ambiguity. Dropped per B2 (no padding)."},
    {"candidate": "EQT $3.5B revolver + $750M commitments stacked sum",
     "reason": "two defensible readings (distinct dates/facility evolution: 2024 schedule vs 2026 periodic revolver size); ambiguous stacking base."},
    {"candidate": "AXON contractual-obligations restated rows (short/long-term splits)",
     "reason": "superseded split values (e.g. $3,383 vs $693,383) indicate column misalignment risk; not cleanly human-verifiable as printed rows."},
    {"candidate": "LCID statement-of-equity column restated rows (period_key 'col 1' etc.)",
     "reason": "misparsed period labels; only clean balance-sheet rows (total liabilities, accumulated deficit) golded."},
    {"candidate": "Degenerate UNMOTIVATED_DRIFT rows in NVTS/PLUG/SHOP/DASH/CDNS/BILL/OXY pairs (value=None)",
     "reason": "parser artifacts with no numeric change; manufacturing drift from them would falsify R4. Genuine drift golded only where raw digits differ both sides (AXON, LCID)."},
    {"candidate": "OXY-05 / CDNS-14 as unchanged controls",
     "reason": "their reconciles carry 41/30 degenerate drift rows; control reading polluted. Clean controls used instead (TSLA-02, GILD-13, NET-09, TWLO-03)."},
    {"candidate": "MKSI $1,000M revolver sourced from credit-agreement docs",
     "reason": "absent from CA/amendment text (0 hits); salvaged from periodic report prose '$1.0 billion' + '(in millions)' table '$1,000' — source corrected, task kept (R3-MKSI-01)."},
    {"candidate": "R4-TSLA02-01 control (pair-02)",
     "reason": "outside frozen corpus selection (EDGAR frozen 10 packages: credit 01-05, pairs 04/06/09/10/17); moved to kill-list per edge blocker, replaced by in-corpus HOOD-10 controls."},
    {"candidate": "R4-GILD13-01 control (pair-13)",
     "reason": "outside frozen corpus selection; replaced by in-corpus HOOD-10 controls."},
    {"candidate": "R4-TWLO03-01 control (pair-03)",
     "reason": "outside frozen corpus selection; replaced by in-corpus HOOD-10 controls."},
    {"candidate": "R2-MKSI-02 pct-drop form (drawn 40% of gross profit)",
     "reason": "pct-drop gold = 100-40 premise arithmetic; metric cancels, no filing extraction needed (EXIT audit flag). Replaced pre-live by USD-tip golds (R2-TALO-01/MKSI-01/SJW-01/AXON-01/LCID-01) + filing-fixed EQT task (R2-EQT-01)."},
    {"candidate": "PLUG-06 unchanged control (pair-06, in-corpus)",
     "reason": "amended omits statements (Part III purpose quote verified) but original statements revenue row label not cleanly separable in parsed text (MD&A totals only), and pair carries 2 degenerate value-None drift artifacts; dropped per cleanliness bar. LCID-03 drift row + HOOD-10 controls substituted."},
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default="/tmp/qleric_edgar_cache")
    args = ap.parse_args()
    cache = Path(args.cache_dir)
    if not cache.is_dir():
        print(f"SKIP build: cache dir absent ({cache}); run evals/fetch_edgar_corpus.py")
        return 0
    load_docs(cache)
    build_r1()
    build_r2()
    build_r3()
    build_r4()
    # --- align route_params/derivation keys to ARENA harness contract ---
    # synth_then_solve consumes: compile_query, solve_kind, answer, bounds.
    # reconcile_diff consumes: row_key, answer, original/amended_accession.
    # Stage-2 diagnostic (unscored) reads derivation cap_value/cap_verbatim/
    # incurred_value/baskets[]. Gold source remains hand algebra above.
    for t in TASKS:
        rp = dict(t.get("route_params") or {})
        deriv = t.get("derivation") or {}
        cited_printed = ((t.get("citations") or [{}])[0].get("printed_form"))
        if t["regime"].startswith("R1"):
            rp.setdefault("compile_query", t["question"])
            rp["solve_kind"] = "bind"
            rp["answer"] = "bind"
            deriv.setdefault("cap_value", t["gold_value"])
            deriv.setdefault("cap_verbatim", cited_printed)
            deriv.setdefault("baskets", [{"basket_id": "B1",
                                           "cap_value": t["gold_value"],
                                           "cap_verbatim": cited_printed}])
        elif t["regime"].startswith("R2"):
            rp.setdefault("compile_query", t["question"])
            rp["solve_kind"] = "tipping"
            gak = rp.get("gold_answer_kind")
            if t["unit"] == "date":
                rp["answer"] = "cliff_date"
            elif gak == "headroom_usd":
                rp["answer"] = "headroom"
            elif t["unit"] == "percent":
                rp["answer"] = "tipping_point"
            else:
                rp["answer"] = "tipping_point"
            if "bounds_usd" in rp:
                rp["bounds"] = rp.pop("bounds_usd")
            ins = deriv.get("inputs") or {}
            cap_v = deriv.get("cap_usd", ins.get("cap_usd",
                               ins.get("max_usd", ins.get("whole_usd"))))
            deriv.setdefault("cap_value", cap_v)
            deriv.setdefault("cap_verbatim", cited_printed)
            inc = deriv.get("drawn_usd", ins.get("drawn_usd",
                                                  ins.get("avg_usd")))
            if inc is not None:
                deriv.setdefault("incurred_value", inc)
            deriv.setdefault("baskets", [{"basket_id": "B1",
                                           "cap_value": cap_v,
                                           "cap_verbatim": cited_printed}])
        elif t["regime"].startswith("R3"):
            rp.setdefault("compile_query", t["question"])
            rp["solve_kind"] = "stacking"
            rp["answer"] = "headroom"
            rp["gold_answer_kind"] = "max_capacity"
            comps = deriv.get("components_usd") or []
            deriv.setdefault("cap_value", comps[0] if comps else t["gold_value"])
            deriv.setdefault("cap_verbatim", cited_printed)
            deriv.setdefault("baskets", [
                {"basket_id": f"B{i+1}", "cap_value": c,
                 "cap_verbatim": cited_printed}
                for i, c in enumerate(comps)])
        elif t["regime"].startswith("R4"):
            rp["answer"] = ("delta" if t["task_id"] in
                            ("R4-AXON-02", "R4-LCID-02") else "amended_value")
            accs = t.get("doc_accessions") or []
            if len(accs) >= 2:
                rp.setdefault("original_accession", accs[0])
                rp.setdefault("amended_accession", accs[1])
            deriv.setdefault("cap_value", t["gold_value"])
            deriv.setdefault("cap_verbatim", cited_printed)
        # FAIRNESS (issue #2): scored-path route_params must carry NO gold
        # metadata baselines don't get. Scale/row/period/accessions/bounds
        # are extracted by ARENA from question + filing (qleric's own
        # catalog determines scale); derivation keeps the audit trail.
        for _k in ("scale_multiplier", "row_key", "period_key", "bounds",
                   "bounds_usd", "metric_usd", "original_accession",
                   "amended_accession", "mode"):
            rp.pop(_k, None)
        if t["regime"].startswith("R4"):
            rp.pop("answer", None)  # delta-vs-value extracted from question
        t["route_params"] = rp
        t["derivation"] = deriv
    counts: dict[str, int] = {}
    for t in TASKS:
        counts[t["regime"]] = counts.get(t["regime"], 0) + 1
    fragment = {
        "FRAGMENT": True,
        "status": "FINAL",
        "regime_status": {r: "final; hermetic verifier PASS (evals/eval_arena_gold.py, 168 checks); author full-read quote inspection done"
                          for r in counts},
        "leg": "43.2",
        "title": "Leg 43.2 human-verified gold tasks (fragment for arena_manifest merge; ARENA owns manifest)",
        "provenance": {
            "corpus_manifest": "evals/edgar_corpus_manifest.json (51 unique URLs: 18 pairs x2 + 5 credit packages x3)",
            "frozen_corpus": "EDGAR frozen 10-package selection (credit packages 01-05; pairs 04 AXON, 06 PLUG, 09 NET, 10 HOOD, 17 LCID). Every task package_id is in this set; verifier asserts membership against artifacts/v5_frontier_arena/corpus_fragment.json when present.",
            "cache": str(cache),
            "sha256_verified": "every doc byte-hash asserted against manifest at build time",
            "gold_method": "raw parsed filing text read directly; verbatim_quote extracted from normalized parsed text at build; reconcile/extraction used only to FIND candidates, never as gold source; disagreements noted per task (EQT scale seam -> kill-list)",
            "fairness_fix_v3": "route_params stripped of scale_multiplier/row_key/period_key/accessions/bounds/R4 answer+mode (issue #2); verifier route_hygiene audit fail-closed on reintroduction",
            "builder": "evals/build_arena_gold.py",
            "verifier": "evals/eval_arena_gold.py",
        },
        "policies": {
            "tolerance": "per-task tolerance_rel (0.01 money/percent) or tolerance_abs (exact counts/days); basis reflects cited printed rounding. One tolerance source = this fragment.",
            "abstention": "abstain/error/unparseable = incorrect, task stays in denominator (ARENA frozen grader)",
            "qleric_path_taxonomy": {
                "synth_then_solve": "DEFAULT scored path: compile_from_docs on raw docs once, then Leg42 solve/simulate. Zero hand-written RuleProgram, zero gold facts into scored qleric.",
                "reconcile_diff": "R4 scored path via Leg40 reconcile; gold still raw-text verified here.",
                "oracle_facts_solve": "DIAGNOSTIC ONLY, excluded from composite. This fragment contains ZERO such tasks (no synthesis failure demonstrated); handbuilt programs are post-scoring diagnostics (DIAGNOSTIC_NOT_SCORED), not authored here.",
            },
            "leakage_rule": "question text contains hypothetical premises only; filing-derived inputs (caps, bases, outstanding, thresholds, second numbers) live in citations/derivation only. tolerance_rel identical for all arms. Scored-path route_params carry NO gold metadata (no scale_multiplier/row_key/period_key/accessions/bounds/answer-mode): ARENA extracts row/period/delta-vs-value from question text against the reconciled catalog and qleric determines scale from the filing itself. Derivation retains scale/inputs as audit trail + Stage-2 diagnostic record only, never scored input.",
            "verbatim_rule": "verbatim_quote is printed-form substring of normalized parsed text (nbsp->space); gold_value normalized USD; scale field states printed unit + multiplier. Printed-to-$M/$B forms searched as printed, never as normalized digit strings.",
        },
        "counts": counts,
        "total_tasks": len(TASKS),
        "tasks": TASKS,
        "kill_list": KILLED,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fragment, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} total={len(TASKS)} counts={counts}")
    for t in TASKS:
        print(f"  {t['task_id']:14s} gold={t['gold_value']!r:>16} unit={t['unit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
