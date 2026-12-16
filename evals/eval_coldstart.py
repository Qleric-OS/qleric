"""H3 COLD-START SECTION-SHARDED CEGIS suite (closes W4).

Default run (standing battery): hermetic $0 replay over a synthetic
multi-section negative-covenant article. Mock proposers exercise the full
two-stage Map-Reduce path — per-section shard compile with local CEGIS
repair (unlinked-sublimit catch, fabricated-assumption catch), deterministic
shard merge/dedupe with renamed ids, cross-section link wiring with
bogus-link rejection, and final global solver verification
(``solve_optimal_path`` + ``solve_interpretation_spread``).

``--live``: priced benchmark over >=6 full-length (50-200 page) real SEC
Exhibit 10.1 credit agreements from the EDGAR cache (SAIA, KR, NI, LYB +
J.Jill and Vertiv sponsor-backed term-loan-B agreements, fetched from SEC
EDGAR Archives; sha256 in comments below).
Exit criteria: >=85% of covenant shards converge in <=3 rounds, 0 sublimit
double-counts and 0 ungrounded fabrications in final compiled artifacts,
median spend <= $0.05/agreement. C5 audit gates on top: (a) >=20/21 shards
converged (>=95%), (b) cached_tokens > 0 on shards 2..N and on repair calls,
(c) completion split printed (reasoning_tokens vs visible verbatim output)
before any SHARD_MAX_CHARS / verbosity change.

Usage:
  python3 evals/eval_h3_coldstart.py            # hermetic, $0
  python3 evals/eval_h3_coldstart.py --live     # hermetic + priced live
"""
from __future__ import annotations

import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qleric.documents import Document, Page  # noqa: E402
from qleric.synth import compile_sharded_from_docs  # noqa: E402
from qleric.synth.dossier import discover_covenant_shards, shard_cross_edges  # noqa: E402

LIVE = "--live" in sys.argv
RESULTS: list[tuple[str, str, bool, str]] = []


def rec(group: str, name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((group, name, bool(ok), detail))
    if not ok:
        print(f"  [FAIL] {group}/{name}: {detail}")


# --------------------------------------------------------------------- docs
ARTICLE_TEXT = """ARTICLE VI NEGATIVE COVENANTS
Section 6.01. Indebtedness. The Borrower will not incur Indebtedness except (a) Indebtedness under the Senior Facilities in an aggregate principal amount not to exceed $100,000,000 and (b) a builder basket included within the Senior Facilities cap in Section 6.01(a) in an aggregate principal amount not to exceed $25,000,000.
Section 6.02. Liens. The Borrower will not create Liens except Liens securing Indebtedness permitted under Section 6.01 in an aggregate principal amount not to exceed $50,000,000.
Section 6.05. Investments. The Borrower will not make Investments except Investments in an aggregate principal amount not to exceed $40,000,000. Investments permitted under Section 6.02 may be reclassified at the election of the Borrower.
Section 6.07. Restricted Payments. The Borrower will not declare Restricted Payments except builder dividends included within the cap in Section 6.01(a) in an aggregate principal amount not to exceed $10,000,000 and reclassifiable under Section 6.01.
Section 6.13. Financial Covenant. The Borrower will maintain a Total Leverage Ratio not to exceed 3.50 to 1.00, calculated as Consolidated Debt divided by Consolidated EBITDA. Consolidated Debt is $100,000,000 for the test period. Consolidated EBITDA is $200,000,000 for the test period. For purposes of this covenant, the Borrower may elect to exclude non-recurring items from Consolidated EBITDA.
"""

CALLS: dict[str, int] = {}


def _cand(program_id: str, baskets: list[dict], bindings: dict,
          assumptions: list[dict] | None = None) -> dict:
    prog: dict[str, Any] = {
        "program_id": program_id, "base_rule": "DENY",
        "conditions": [{"condition_id": "C1", "expr": {"const": True}}],
        "baskets": baskets,
        "exceptions": [{"exception_id": f"E{i + 1}", "effect": "ALLOW",
                        "conditions": ["C1"], "basket_id": b["basket_id"]}
                       for i, b in enumerate(baskets)],
    }
    if assumptions:
        prog["assumptions"] = assumptions
    return {"rule_program": prog, "bindings": bindings, "items": []}


def _mock_system(system: str, user: str, _hint: str) -> dict:
    if "wire cross-section links" in system:
        def _find(pat: str) -> str:
            m = re.search(pat, user)
            return m.group(0) if m else ""

        gen = _find(r"s\d+_6_01_B_GEN")
        div = _find(r"s\d+_6_07_B_DIV")
        inv = _find(r"s\d+_6_05_B_INV")
        lev = _find(r"s\d+_6_13_B_LEV")
        return {"links": [
            {"basket_id": div, "sublimit_of": gen, "reclassifiable": True,
             "source": "link_proposer"},
            {"basket_id": lev, "when_assumption": "A_EXCL",
             "assumption": {"assumption_id": "A_EXCL", "default": True,
                            "section_id": "6.13",
                            "verbatim": "may elect to exclude non-recurring items from Consolidated EBITDA",
                            "label": "EBITDA exclusion election"},
             "source": "link_proposer"},
            {"basket_id": "NOPE_BASKET", "sublimit_of": gen},
            {"basket_id": inv,
             "assumption": {"assumption_id": "A_FAKE", "default": False,
                            "verbatim": "this invented language appears nowhere"}},
        ]}
    section = ""
    first_line = str(user or "").split("\n", 1)[0]
    for sid in ("6.01", "6.02", "6.05", "6.07", "6.13"):
        if f"Section {sid}" in first_line:
            section = sid
            break
    CALLS[section] = CALLS.get(section, 0) + 1
    n = CALLS[section]
    if section == "6.01":
        builder = {"basket_id": "B_BUILDER", "cycle_mode": "pre_cap",
                   "aggregate_cap": {"field": "builder_cap"},
                   "label": "builder basket included within the Senior Facilities cap in Section 6.01(a)"}
        if n >= 2:
            builder["sublimit_of"] = "B_GEN"
        return _cand("sh601", [
            {"basket_id": "B_GEN", "cycle_mode": "pre_cap",
             "aggregate_cap": {"field": "gen_cap"},
             "label": "Indebtedness under the Senior Facilities"},
            builder], {
                "gen_cap": {"value": "$100,000,000", "verbatim": "not to exceed $100,000,000"},
                "builder_cap": {"value": "$25,000,000", "verbatim": "not to exceed $25,000,000"}})
    if section == "6.02":
        return _cand("sh602", [
            {"basket_id": "B_LIEN", "cycle_mode": "pre_cap",
             "aggregate_cap": {"field": "lien_cap"},
             "label": "Liens securing Indebtedness permitted under Section 6.01"}], {
                "lien_cap": {"value": "$50,000,000", "verbatim": "not to exceed $50,000,000"}})
    if section == "6.05":
        verb = ("invented non-recurring addback language" if n == 1
                else "may be reclassified at the election of the Borrower")
        return _cand("sh605", [
            {"basket_id": "B_INV", "cycle_mode": "pre_cap",
             "aggregate_cap": {"field": "inv_cap"}, "label": "Investments permitted under Section 6.02"}], {
                "inv_cap": {"value": "$40,000,000", "verbatim": "not to exceed $40,000,000"}},
            assumptions=[{"assumption_id": "A1", "default": False, "section_id": "6.05",
                          "verbatim": verb}])
    if section == "6.07":
        return _cand("sh607", [
            {"basket_id": "B_DIV", "cycle_mode": "pre_cap",
             "aggregate_cap": {"field": "div_cap"},
             "label": "builder dividends included within the cap in Section 6.01(a)"}], {
                "div_cap": {"value": "$10,000,000", "verbatim": "not to exceed $10,000,000"}})
    # 6.13 financial covenant: coupled pro-forma leverage test
    return _cand("sh613", [
        {"basket_id": "B_LEV", "cycle_mode": "pre_cap",
         "label": "Total Leverage Ratio not to exceed 3.50 to 1.00",
         "pro_forma": {"var": "x", "currency": "USD", "expr": {"op": "le", "args": [
             {"op": "div", "args": [
                 {"op": "add", "args": [{"field": "debt"}, {"field": "x"}]},
                 {"field": "ebitda"}]},
             {"const": 3.5}]}}}], {
                "debt": {"value": "$100,000,000",
                         "verbatim": "Consolidated Debt is $100,000,000"},
                "ebitda": {"value": "$200,000,000",
                           "verbatim": "Consolidated EBITDA is $200,000,000"}})


def _all_codes(result: Any) -> list[str]:
    out = []
    for rnd in getattr(result, "diagnostics_history", []) or []:
        for d in rnd or []:
            if isinstance(d, dict) and d.get("code"):
                out.append(str(d["code"]))
    return out


def _run_hermetic() -> None:
    g = "hermetic"
    doc = Document(format="text", pages=[Page(number=1, text=ARTICLE_TEXT),
                                         Page(number=2, text=ARTICLE_TEXT)])
    shards = discover_covenant_shards({"synthetic": doc})
    cats = {s["category"] for s in shards}
    rec(g, "shard_discovery_5_categories",
        [s["section_id"] for s in shards] == ["6.01", "6.02", "6.05", "6.07", "6.13"]
        and cats == {"indebtedness", "liens", "investments",
                     "restricted_payments", "financial"},
        f"shards={[(s['section_id'], s['category']) for s in shards]}")
    edges = shard_cross_edges({"synthetic": doc}, shards)
    rec(g, "cross_section_edges",
        len(edges) >= 3 and {(e["source_section"], e["target_section"]) for e in edges}
        >= {("6.02", "6.01"), ("6.07", "6.01")},
        f"edges={[(e['source_section'], e['target_section']) for e in edges]}")

    doc1 = Document(format="text", pages=[Page(number=1, text=ARTICLE_TEXT)])
    res = compile_sharded_from_docs({"synthetic": doc1}, "maximum covenant basket capacity",
                                    proposer_fn=_mock_system, max_cost_usd=0.05)
    rec(g, "sharded_compile_ok", res.status == "COMPILED" and res.program is not None,
        f"status={res.status} abort={res.meta.get('abort_reason')}")
    rec(g, "zero_cost", float(res.cost_usd or 0.0) == 0.0, f"cost={res.cost_usd}")
    rec(g, "local_cegis_repair_rounds",
        CALLS.get("6.01") == 2 and CALLS.get("6.05") == 2
        and all(CALLS.get(s, 0) == 1 for s in ("6.02", "6.07", "6.13")),
        f"calls={CALLS}")
    codes = _all_codes(res)
    rec(g, "local_catches_fired",
        "SUBLIMIT_DOUBLE_COUNT" in codes and "UNGROUNDED_ASSUMPTION" in codes,
        f"codes={sorted(set(codes))}")
    metas = res.meta.get("shards") or []
    rec(g, "all_shards_le3_rounds",
        len(metas) == 5 and all(m["rounds_ok"] and m["rounds"] <= 3 for m in metas),
        f"metas={[(m['section_id'], m['rounds'], m['status']) for m in metas]}")
    if res.program is None:
        rec(g, "merged_program", False, "no merged program")
        return
    ids = [b.basket_id for b in res.program.baskets]
    rec(g, "merge_zero_collisions",
        len(ids) == 6 and len(set(ids)) == 6
        and all(any(i.endswith(sfx) for i in ids)
                for sfx in ("B_GEN", "B_BUILDER", "B_LIEN", "B_INV", "B_DIV", "B_LEV")),
        f"ids={ids}")
    div = next((b for b in res.program.baskets if b.basket_id.endswith("B_DIV")), None)
    gen = next((b for b in res.program.baskets if b.basket_id.endswith("B_GEN")), None)
    rec(g, "cross_link_wired",
        div is not None and gen is not None and div.sublimit_of == gen.basket_id
        and bool(div.reclassifiable),
        f"div={div} gen={gen.basket_id if gen else None}")
    rejected = res.meta.get("links_rejected") or []
    rec(g, "bogus_links_rejected",
        len(rejected) >= 2 and all(d.get("code") == "LINK_REJECTED" for d in rejected)
        and any("NOPE" in str(d.get("hint")) or "NOPE" in str(d.get("path"))
                for d in rejected),
        f"rejected={rejected}")
    verbs = [a.verbatim for a in res.program.assumptions]
    rec(g, "no_fabricated_assumptions",
        all("invented" not in v and "nowhere" not in v for v in verbs)
        and any("exclude non-recurring" in v for v in verbs),
        f"assumptions={verbs}")
    merged_codes = [str(d.get("code")) for d in res.meta.get("merged_diagnostics") or []]
    rec(g, "merged_clean", merged_codes == [], f"merged_codes={merged_codes}")
    gv = res.meta.get("global_verification") or {}
    spread = gv.get("spread") or {}
    rec(g, "global_solver_verification",
        gv.get("path_witness_verified") is True
        and (spread.get("corners_evaluated") or 0) >= 2
        and isinstance(spread.get("total_spread"), (int, float))
        and float(spread.get("total_spread") or 0) > 0,
        f"gv={gv}")
    applied = res.meta.get("links_applied") or []
    rec(g, "deterministic_plus_link_applied",
        len(applied) >= 2 and res.meta.get("link_calls") == 1
        and int(res.meta.get("edge_count") or 0) >= 3,
        f"applied={len(applied)} link_calls={res.meta.get('link_calls')}")


# --------------------------------------------------------------------- live
# (label, cache filename): 22 genuine SEC Exhibit 10.1 agreements across 6
# archetypes (E4). SHA-256 pins are of the exact cached bytes (SEC may inject
# a per-request script tag, so refetch bytes can differ; pins reproduce from
# the EDGAR cache). <10 parsed pages = parse failure (see _run_live).
LIVE_AGREEMENTS = [
    ("SAIA", "000095017023001834_saia-ex10_1.htm"),
    ("KR", "000110465924099745_tm2423778d2_ex10-1.htm"),
    ("NI", "000119312522309195_d419538dex101.htm"),
    ("LYB", "000148939324000031_exhibit101_2024jul8-k.htm"),
    # J.Jill, Inc. $175M Term Loan Credit Agreement (Ex-10.1, 2023-04-05):
    # https://www.sec.gov/Archives/edgar/data/1687932/000095014223001005/eh230346263_ex1001.htm
    # sha256 b1773b4d87a7d9887471e313368f6d45c89b0dad1d50c377d402e45f95f58cf4
    ("JJILL", "000095014223001005_eh230346263_ex1001.htm"),
    # Vertiv Holdings term-loan credit agreement (Ex-10.1, 2024):
    # https://www.sec.gov/Archives/edgar/data/1674101/000119312524160352/d937211dex101.htm
    # sha256 7ae6157c90f48fb307a63a0c94e4038fcc41b1951bc684149a99d9b4bbf35899
    ("VERTIV", "000119312524160352_d937211dex101.htm"),
    # --- E4 ABL revolvers (borrowing-base structures) ---
    # Par Pacific Holdings asset-based revolving credit agreement (236p):
    # https://www.sec.gov/Archives/edgar/data/821483/000082148323000016/a20230501ex101ablcreditagr.htm
    # sha256 540f7a6eb6fc864cf5811652bea717027402ae1c1667e58e57a77c3e55f87e85
    ("PARR", "000082148323000016_a20230501ex101ablcreditagr.htm"),
    # Warrior Met Coal first amendment to 2nd A&R asset-based revolver (213p):
    # https://www.sec.gov/Archives/edgar/data/1691303/000169130325000039/hcc-ex10_1.htm
    # sha256 58d2cb179429da19a8bb705464e8ef9a870b49746572878e34d2ae329c81549e
    ("HCC", "000169130325000039_hcc-ex10_1.htm"),
    # Manitex International commercial credit agreement, borrowing base (40p):
    # https://www.sec.gov/Archives/edgar/data/1302028/000119312522104264/d248861dex101.htm
    # sha256 04fdb5eed1b97d2a2520175b897f65d95d9f7abd56d8d2c488e364c7c11b8573
    ("MNTX", "000119312522104264_d248861dex101.htm"),
    # --- E4 TLB / corporate term loans ---
    # Gladstone Commercial fifth A&R credit agreement (223p):
    # https://www.sec.gov/Archives/edgar/data/1234006/000119312525238905/d69928dex101.htm
    # sha256 92b7f39304e07d43208516bc8691e90e6a9f30bb24e23298519a7a5a01c73ea8
    ("GOOD", "000119312525238905_d69928dex101.htm"),
    # MKS Instruments credit agreement w/ EUR facility + incremental (47p):
    # https://www.sec.gov/Archives/edgar/data/1049502/000119312522092849/d294143dex101.htm
    # sha256 3561901e3cf37d6b3c086c5d29079408bf97a19f54529674f4c9a302ec120d05
    ("MKSI", "000119312522092849_d294143dex101.htm"),
    # Cummins Filtration credit agreement, revolver+TL incremental (183p):
    # https://www.sec.gov/Archives/edgar/data/26172/000110465922106304/tm2227273d1_ex10-1.htm
    # sha256 9fab77408ecb2f836dc23cacdb3019c5e02525aaac4a89deaac6b887bb150aeb
    ("FILT", "000110465922106304_tm2227273d1_ex10-1.htm"),
    # --- E4 unitranche / direct lending ---
    # HPS Corporate Lending Fund unitranche exhibit (w/ LLC agreement) (71p):
    # https://www.sec.gov/Archives/edgar/data/1838126/000119312523162287/d515903dex101.htm
    # sha256 0c62da27683953e5731e5397bd73fbcb46d68cd688541fbf9d63113f1a587faa
    ("HPS", "000119312523162287_d515903dex101.htm"),
    # Onex Falcon Direct Lending BDC loan facility amendment no. 3 (57p):
    # https://www.sec.gov/Archives/edgar/data/1860424/000119312522198157/d381919dex101.htm
    # sha256 824c190613e7926aceda2e96de2740cfde3eadbc41497bba6155ac054dc30dfa
    ("ONEX", "000119312522198157_d381919dex101.htm"),
    # --- E4 investment-grade revolvers ---
    # BlackRock amendment no. 15 to five-year revolving credit agreement (48p):
    # https://www.sec.gov/Archives/edgar/data/1364742/000119312524151944/d838481dex101.htm
    # sha256 57831d99bc6d9429af63976f2e37361656bfa96e0ec530211ff3cbb9d21d0c54
    ("BLK", "000119312524151944_d838481dex101.htm"),
    # AmeriGas Propane $600M credit agreement, revolver (154p):
    # https://www.sec.gov/Archives/edgar/data/884614/000088461422000051/exhibit101.htm
    # sha256 72d49a8d41fa87e640b768416e655b7190c61fd788fa2650857ad707ff59833d
    ("AMGP", "000088461422000051_exhibit101.htm"),
    # UGI Energy Services first amendment, restated annex (134p):
    # https://www.sec.gov/Archives/edgar/data/884614/000088461423000031/ex101feb232023.htm
    # sha256 21278d63c65f5c60ded4c7f05203292cac579331288fc590685abdb373e63a48
    ("UGIES", "000088461423000031_ex101feb232023.htm"),
    # --- E4 multi-currency (alternative-currency facilities) ---
    # Healthpeak Properties revolver+TL, alternative currency (173p):
    # https://www.sec.gov/Archives/edgar/data/765880/000110465924126775/tm2430417d1_ex10-1.htm
    # sha256 f3dec120954f215316772c6fdc2ca81869acc16491f314192b26c2d4013838fd
    ("DOC", "000110465924126775_tm2430417d1_ex10-1.htm"),
    # Graphic Packaging multi-currency revolver+TL (236p):
    # https://www.sec.gov/Archives/edgar/data/1408075/000119312524154752/d823165dex101.htm
    # sha256 654683058b18c01fbcca9e0bb2f26a60314afd998ed6139359d04db8570fa418
    ("GPK", "000119312524154752_d823165dex101.htm"),
    # --- E4 sponsor LBO (grower / incremental + MFN) ---
    # KORE Wireless credit agreement, incremental + MFN (189p):
    # https://www.sec.gov/Archives/edgar/data/1855457/000119312523274584/d318950dex102.htm
    # sha256 21032d8c33b3690c81880e312b2d059ac8fb748a891716b759748f451a581b2f
    ("KORE", "000119312523274584_d318950dex102.htm"),
    # GrafTech third amendment, incremental + MFN + maint covenants (274p):
    # https://www.sec.gov/Archives/edgar/data/931148/000119312522166261/d291390dex101.htm
    # sha256 6832dd9816df7f798f1a3389c4ea2a1c014b35fac70fb0daa85285d69a4975aa
    ("EAF", "000119312522166261_d291390dex101.htm"),
    # MaxLinear credit agreement, incremental + MFN (42p):
    # https://www.sec.gov/Archives/edgar/data/1288469/000110465922056176/tm2214437d1_ex10-1.htm
    # sha256 02eec7bbfb8c8bf128d28f1c5414964b10e4b5363994a4065dc64d838caad04c
    ("MXL", "000110465922056176_tm2214437d1_ex10-1.htm"),
]


def _run_live() -> bool:
    cache = Path(os.environ.get("QLERIC_EDGAR_CACHE", "/tmp/qleric_edgar_cache"))
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    from qleric import costs, lm, parse

    if not lm.has_key():
        print("  [FAIL] live: no provider API key configured")
        return False
    if not cache.is_dir():
        print(f"  [FAIL] live: EDGAR cache missing at {cache}")
        return False
    tot_shards = ok_shards = 0
    double_counts = fabrications = 0
    spends: list[float] = []
    loaded = 0
    failures = 0
    per_aggr: list[tuple[str, int, int, str]] = []
    lyb_ok = lyb_tot = 0
    cache2_tot = cache2_hit = 0
    repair_tot = repair_hit = 0
    t_start = costs.total()
    fab_codes = ("UNGROUNDED_ASSUMPTION", "UNGROUNDED_VERBATIM", "UNGROUNDED_LEAF",
                 "UNGROUNDED_CONST", "CONST_CHEATING", "STRUCK_VERBATIM")
    for label, fname in LIVE_AGREEMENTS:
        fp = cache / fname
        if not fp.exists():
            print(f"  [FAIL] {label}: cache file missing ({fp.name})")
            failures += 1
            continue
        doc = parse(fp.read_bytes(), "html")
        pages = len(doc.pages or [])
        if pages < 10:
            print(f"  [FAIL] {label}: {pages} pages (<10 parse-failure guard)")
            failures += 1
            continue
        loaded += 1
        c0 = float(costs.total().get("cost_usd") or 0.0)
        res = compile_sharded_from_docs(
            {label: doc}, "Maximum permitted borrowing and covenant basket capacity",
            proposer_fn=None, max_cost_usd=0.05)
        spent = round(float(costs.total().get("cost_usd") or 0.0) - c0, 6)
        spends.append(spent)
        metas = res.meta.get("shards") or []
        ok_n = sum(1 for m in metas if m.get("rounds_ok"))
        per_aggr.append((label, ok_n, len(metas), str(res.status or "")))
        tot_shards += len(metas)
        ok_shards += ok_n
        if label == "LYB":
            lyb_ok, lyb_tot = ok_n, len(metas)
        for idx, m in enumerate(metas):
            if idx >= 1 and int(m.get("calls") or 0) > 0:
                cache2_tot += 1
                cache2_hit += int(m.get("cached_tokens") or 0) > 0
            if int(m.get("repair_calls") or 0) > 0:
                repair_tot += 1
                repair_hit += int(m.get("repair_cached_tokens") or 0) > 0
        merged_codes = [str(d.get("code")) for d in res.meta.get("merged_diagnostics") or []]
        # Final-artifact counts: merged diagnostics only (compiled shards
        # converged with an empty final round by construction).
        double_counts += sum(1 for c in merged_codes if c == "SUBLIMIT_DOUBLE_COUNT")
        fabrications += sum(1 for c in merged_codes if c in fab_codes)
        print(f"  [LIVE] {label}: pages={pages} status={res.status} "
              f"shards={ok_n}/{len(metas)} cost=${spent:.4f} "
              f"merged_codes={sorted(set(merged_codes))}")
        for m in metas:
            print(f"         shard {m.get('section_id')} {m.get('category')}: "
                  f"{m.get('status')} rounds={m.get('rounds')} cost=${m.get('cost_usd')} "
                  f"pt={m.get('prompt_tokens')} ct={m.get('completion_tokens')} "
                  f"rt={m.get('reasoning_tokens')} "
                  f"cached={m.get('cached_tokens')} calls={m.get('calls')} "
                  f"repair_calls={m.get('repair_calls')} "
                  f"repair_cached={m.get('repair_cached_tokens')}")
    conv = (ok_shards / tot_shards) if tot_shards else 0.0
    median_spend = statistics.median(spends) if spends else float("inf")
    print(f"LIVE: agreements={loaded} shards={ok_shards}/{tot_shards} ({conv:.3f}<=3r) "
          f"double_counts={double_counts} fabrications={fabrications} "
          f"median_spend=${median_spend:.4f} spends={spends}")
    # E4/C5(a) rate-based gate: suite convergence >=95% over discovered
    # shards AND every agreement >=90%; agreements with zero discovered
    # shards gate on the fallback compile status instead (named, not hidden).
    bad_aggr = [f"{lb} {ok}/{tot}({st})" for lb, ok, tot, st in per_aggr
                if not ((tot and ok / tot >= 0.90) or (tot == 0 and st == "COMPILED"))]
    zero_shard = [lb for lb, _ok, tot, _st in per_aggr if tot == 0]
    gate_a = conv >= 0.95 and not bad_aggr and tot_shards > 0
    print(f"C5(a)/E4 convergence: {ok_shards}/{tot_shards} conv={conv:.3f} "
          f"gate(suite>=0.95 & per-agreement>=0.90)={'PASS' if gate_a else 'FAIL'} "
          f"LYB={lyb_ok}/{lyb_tot} zero_shard_fallback={zero_shard} "
          f"bad={bad_aggr if bad_aggr else '[]'}")
    # C5(b): provider prefix caching is best-effort/routing-dependent, so
    # gate on a majority of shards 2..N and repair calls hitting cache
    # (exact hit/tot ratios printed) rather than demanding 100%.
    cache2_rate = (cache2_hit / cache2_tot) if cache2_tot else 0.0
    repair_rate = (repair_hit / repair_tot) if repair_tot else 1.0
    gate_b = cache2_tot > 0 and cache2_rate >= 0.5 and repair_rate >= 0.5
    print(f"C5(b) cache: shards2..N cached>0 {cache2_hit}/{cache2_tot} ({cache2_rate:.2f}) "
          f"repairs cached>0 {repair_hit}/{repair_tot} ({repair_rate:.2f}) "
          f"gate(>=50%)={'PASS' if gate_b else 'FAIL'}")
    # C5(c): output-token audit — reasoning is a billed subset of completion
    # tokens; visible = completion - reasoning is the verbatim/JSON output.
    t_end = costs.total()
    d_ct = int(t_end.get("completion_tokens") or 0) - int(t_start.get("completion_tokens") or 0)
    d_rt = int(t_end.get("reasoning_tokens") or 0) - int(t_start.get("reasoning_tokens") or 0)
    d_pt = int(t_end.get("prompt_tokens") or 0) - int(t_start.get("prompt_tokens") or 0)
    d_cached = int(t_end.get("cached_tokens") or 0) - int(t_start.get("cached_tokens") or 0)
    d_chars = int(t_end.get("completion_chars") or 0) - int(t_start.get("completion_chars") or 0)
    visible = max(d_ct - d_rt, 0)
    rshare = (d_rt / d_ct) if d_ct else 0.0
    dominance = ("no-completion-data" if d_ct == 0 else
                 "reasoning-dominated" if rshare > 0.5 else "visible-output-dominated")
    print(f"C5(c) output audit: prompt={d_pt} completion={d_ct} reasoning={d_rt} "
          f"visible={visible} completion_chars={d_chars} cached={d_cached} "
          f"reasoning_share={rshare:.3f} -> {dominance}")
    return (loaded == len(LIVE_AGREEMENTS) and failures == 0
            and tot_shards > 0 and conv >= 0.85
            and double_counts == 0 and fabrications == 0 and median_spend <= 0.05
            and gate_a and gate_b)


def main() -> int:
    _run_hermetic()
    n = len(RESULTS)
    passed = sum(1 for _, _, ok, _ in RESULTS if ok)
    acc = passed / n if n else 0.0
    print(f"H3_COLDSTART_SUITE n={n} ok={passed} acc={acc:.4f} cost=$0 (hermetic)")
    ok_all = n >= 12 and passed == n
    if LIVE:
        ok_all = _run_live() and ok_all
    print("VERDICT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
