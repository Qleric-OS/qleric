"""v10 Slice 3 hermetic tests ($0): shard merge quarantine + lazy closure compile."""
from __future__ import annotations

from qleric.ingest.types import Document, Page
from qleric.state import IssuerState
from qleric.surface import compile_docs, compile_query_closure
from qleric.synth.sharded import compile_sharded_from_docs


def _multi_shard_doc() -> Document:
    p1 = (
        'Section 1.01. Defined Terms. "Consolidated EBITDA" means net income plus '
        'interest and taxes.\n'
    )
    p2 = (
        "Section 7.01. Liens. The Borrower shall not incur Liens except "
        "Permitted Liens securing obligations not to exceed $100,000,000.\n"
    )
    p3 = (
        "Section 7.02. Indebtedness. The Borrower shall not incur Indebtedness "
        "except Indebtedness not to exceed $250,000,000.\n"
    )
    p4 = (
        "Section 7.06. Restricted Payments. The Borrower may make Restricted "
        "Payments not to exceed $50,000,000 in aggregate.\n"
    )
    return Document(
        format="html",
        pages=[Page(number=i + 1, text=t) for i, t in enumerate([p1, p2, p3, p4])],
    )


def _basket_candidate(prog_id: str, bid: str, cap_field: str, cap_val: str,
                      sec_id: str, verbatim: str) -> dict:
    return {
        "rule_program": {
            "program_id": prog_id,
            "base_rule": "DENY",
            "baskets": [{
                "basket_id": bid,
                "label": f"Basket {bid}",
                "cycle_mode": "post_cap",
                "aggregate_cap": {"field": cap_field},
            }],
            "exceptions": [{
                "exception_id": f"EX_{bid}",
                "effect": "ALLOW",
                "basket_id": bid,
            }],
        },
        "bindings": {
            cap_field: {
                "value": cap_val,
                "verbatim": verbatim,
                "section_id": sec_id,
            }
        },
        "citations": [{
            "target": f"baskets.{bid}",
            "verbatim": verbatim,
            "section_id": sec_id,
        }],
    }


def test_shard_merge_quarantine_isolates_broken_shard(monkeypatch):
    doc = _multi_shard_doc()
    shards = [
        {"shard_id": "s_liens", "section_id": "7.01", "title": "Liens",
         "category": "liens", "query": "liens"},
        {"shard_id": "s_debt", "section_id": "7.02", "title": "Indebtedness",
         "category": "indebtedness", "query": "indebtedness"},
        {"shard_id": "s_rp", "section_id": "7.06", "title": "Restricted Payments",
         "category": "restricted_payments", "query": "restricted payments"},
    ]

    def fake_proposer(prompt):
        q = str(prompt.get("question") or "").lower()
        if "liens" in q:
            return _basket_candidate("p_liens", "B_LIEN", "lien_cap", "$100,000,000",
                                     "7.01", "not to exceed $100,000,000")
        if "indebtedness" in q:
            return _basket_candidate("p_debt", "B_DEBT", "debt_cap", "$250,000,000",
                                     "7.02", "not to exceed $250,000,000")
        return _basket_candidate("p_rp", "B_RP", "rp_cap", "$50,000,000",
                                 "7.06", "not to exceed $50,000,000")

    # Inject a deterministic global verification failure ONLY when B_RP is present
    # in the merged program (simulating a cross-shard merge incompatibility).
    import qleric.synth.cegis as cegis_mod
    real_global = cegis_mod.run_global_verification

    def poisoned_global(compiled, facts):
        bids = {b.basket_id for b in (getattr(compiled, "baskets", ()) or ())}
        if any("B_RP" in bid for bid in bids):
            bad_bid = next(bid for bid in bids if "B_RP" in bid)
            return ([{
                "code": "PATH_WITNESS_VIOLATION",
                "path": f"baskets.{bad_bid}",
                "stage": "cegis",
                "message": "injected merge conflict on B_RP",
                "hint": {"basket_id": bad_bid},
            }], {"path_witness_verified": False})
        return real_global(compiled, facts)

    monkeypatch.setattr(cegis_mod, "run_global_verification", poisoned_global)

    res = compile_sharded_from_docs(
        [("credit", doc)], shards=shards, proposer_fn=fake_proposer,
        run_link=False, max_rounds_per_shard=2,
    )
    assert res.status == "COMPILED"
    assert res.program is not None
    assert res.meta.get("quarantine_applied") is True
    q_ids = [q["shard_id"] for q in (res.meta.get("quarantined_shards") or [])]
    assert q_ids == ["s_rp"]
    kept_bids = {b.basket_id for b in res.program.baskets}
    assert any("B_LIEN" in b for b in kept_bids)
    assert any("B_DEBT" in b for b in kept_bids)
    assert not any("B_RP" in b for b in kept_bids)


def test_shard_merge_quarantine_fails_closed_when_zero_clean_shards(monkeypatch):
    doc = _multi_shard_doc()
    shards = [
        {"shard_id": "s_liens", "section_id": "7.01", "title": "Liens",
         "category": "liens", "query": "liens"},
        {"shard_id": "s_debt", "section_id": "7.02", "title": "Indebtedness",
         "category": "indebtedness", "query": "indebtedness"},
    ]

    def fake_proposer(prompt):
        user = str(prompt.get("user") or "")
        if "7.01" in user or "Liens" in user:
            return _basket_candidate("p_liens", "B_LIEN", "lien_cap", "$100,000,000",
                                     "7.01", "not to exceed $100,000,000")
        return _basket_candidate("p_debt", "B_DEBT", "debt_cap", "$250,000,000",
                                 "7.02", "not to exceed $250,000,000")

    import qleric.synth.cegis as cegis_mod

    def always_bad(compiled, facts):
        return ([{"code": "PATH_WITNESS_VIOLATION", "path": "program",
                  "stage": "cegis", "message": "all broken"}], {})

    monkeypatch.setattr(cegis_mod, "run_global_verification", always_bad)

    res = compile_sharded_from_docs(
        [("credit", doc)], shards=shards, proposer_fn=fake_proposer,
        run_link=False, max_rounds_per_shard=2,
    )
    assert res.status == "COMPILE_FAILED"
    assert res.program is None


def test_compile_query_closure_bounds_prompt_and_caches_turn2():
    doc = _multi_shard_doc()
    base = compile_docs([("credit", doc)], issuer_id="TEST", no_llm=True)
    st = IssuerState.from_dict(base["state"])

    calls = {"n": 0, "max_prompt_chars": 0}

    def fake_proposer(prompt):
        calls["n"] += 1
        doss_txt = str((prompt.get("dossier") or {}).get("text") or "")
        calls["max_prompt_chars"] = max(calls["max_prompt_chars"], len(doss_txt))
        return _basket_candidate("p_debt", "B_DEBT", "debt_cap", "$250,000,000",
                                 "7.02", "not to exceed $250,000,000")

    # Turn 1: compiles from bounded <= 6,000-char closure
    r1 = compile_query_closure(
        st, [("credit", doc)],
        "What is the Section 7.02 Indebtedness cap?",
        max_chars=4000, proposer_fn=fake_proposer,
    )
    assert r1["ok"] and r1["compiled"] is True and r1["cache_hit"] is False
    assert r1["context_packet"]["char_len"] <= 4000
    assert calls["n"] == 1
    assert calls["max_prompt_chars"] <= 4000
    pid = r1["program_id"]
    assert pid in r1["state"]["programs"]

    # Turn 2: identical scope hits cache at $0 (zero proposer calls)
    r2 = compile_query_closure(
        r1["state"], [("credit", doc)],
        "What is the Section 7.02 Indebtedness cap?",
        max_chars=4000, proposer_fn=fake_proposer,
    )
    assert r2["ok"] and r2["compiled"] is True and r2["cache_hit"] is True
    assert r2["cost_usd"] == 0.0
    assert r2["program_id"] == pid
    assert calls["n"] == 1
