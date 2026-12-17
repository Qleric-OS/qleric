"""Hermetic $0 tests for the v9 Slice-4 blind held-out corpus + tasks.

Manifest-only checks (no network, no qleric imports): the locked
blind_heldout_stacks section must satisfy the Slice-4 selection criteria
(full Ex-10.1 >= 80pp, Ex-4.1 >= 60pp, 10-K + subsequent 10-Q, issuers
distinct from every pre-existing manifest issuer), and
evals/heldout_tasks.json must carry exactly 12 tasks (4 per tier, one per
issuer per tier) whose filings resolve to pinned blind docs and whose
expected answers carry manual provenance. SHA reproducibility itself is
proven by evals/fetch_edgar_corpus.py --verify-only, not here.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "evals" / "edgar_corpus_manifest.json"
TASKS = ROOT / "evals" / "heldout_tasks.json"
ACC_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _all_issuers(man: dict) -> set[str]:
    ciks: set[str] = set()

    def reg(sec, key="documents"):
        for e in man.get(sec) or []:
            cik = str(e["issuer"]["cik"]).lstrip("0")
            ciks.add(cik)

    for p in man.get("restatement_pairs") or []:
        ciks.add(str(p["issuer"]["cik"]).lstrip("0"))
    reg("credit_packages")
    reg("sequential_chains", "filings")
    reg("debt_stacks")
    return ciks


class TestBlindStacks(unittest.TestCase):
    def setUp(self):
        self.man = _load(MANIFEST)
        self.stacks = self.man.get("blind_heldout_stacks") or []

    def test_four_stacks_distinct_from_dev_universe(self):
        self.assertEqual(len(self.stacks), 4)
        dev_ciks = set()
        for p in self.man.get("restatement_pairs") or []:
            dev_ciks.add(str(p["issuer"]["cik"]).lstrip("0"))
        for sec in ("credit_packages", "sequential_chains", "debt_stacks"):
            for e in self.man.get(sec) or []:
                dev_ciks.add(str(e["issuer"]["cik"]).lstrip("0"))
        blind_ciks = [str(s["issuer"]["cik"]).lstrip("0") for s in self.stacks]
        self.assertEqual(len(set(blind_ciks)), 4)
        for cik in blind_ciks:
            self.assertNotIn(cik, dev_ciks)
        self.assertEqual(self.man["counts"]["blind_heldout_stacks"], 4)
        self.assertEqual(self.man["counts"]["distinct_issuers"],
                         len(dev_ciks) + 4)

    def test_each_stack_meets_selection_criteria(self):
        for st in self.stacks:
            docs = st["documents"]
            by_role = {}
            for d in docs:
                by_role.setdefault(d["role"], []).append(d)
                self.assertRegex(d["accession_number"], ACC_RE)
                self.assertRegex(d["sha256"], SHA_RE)
                self.assertIn(d["accession_number"].replace("-", ""), d["url"])
                self.assertIn(d["primary_document"], d["url"])
                self.assertIn("est_pages", d)
            credit = by_role.get("credit_agreement") or []
            self.assertTrue(credit, f"{st['stack_id']} missing credit_agreement")
            self.assertGreaterEqual(max(d["est_pages"] for d in credit), 80,
                                    f"{st['stack_id']} credit <80pp")
            indent = [d for r, ds in by_role.items() if "indenture" in r
                      for d in ds]
            self.assertTrue(indent, f"{st['stack_id']} missing indenture")
            self.assertGreaterEqual(max(d["est_pages"] for d in indent), 60,
                                    f"{st['stack_id']} indenture <60pp")
            annual = by_role.get("annual_report") or []
            quarterly = by_role.get("quarterly_report") or []
            self.assertTrue(annual and annual[0]["form"] == "10-K")
            self.assertTrue(quarterly and quarterly[0]["form"] == "10-Q")
            self.assertLess(annual[0]["report_date"],
                            quarterly[0]["report_date"],
                            "10-Q must be subsequent to 10-K")
            filed = [d["filed_date"] for d in docs]
            self.assertEqual(filed, sorted(filed))


class TestHeldoutTasks(unittest.TestCase):
    def setUp(self):
        self.man = _load(MANIFEST)
        self.data = _load(TASKS)
        self.tasks = self.data["tasks"]
        self.stacks = {s["stack_id"]: s
                       for s in self.man.get("blind_heldout_stacks") or []}

    def test_twelve_tasks_tier_and_issuer_grid(self):
        self.assertEqual(len(self.tasks), 12)
        by_tier = {1: [], 2: [], 3: []}
        for t in self.tasks:
            by_tier[t["tier"]].append(t)
        for tier, ts in by_tier.items():
            self.assertEqual(len(ts), 4, f"tier {tier} must have 4 tasks")
            self.assertEqual({t["stack_id"] for t in ts}, set(self.stacks),
                             f"tier {tier} must cover each blind issuer once")

    def test_every_task_pins_to_manifest(self):
        for t in self.tasks:
            self.assertIn(t["stack_id"], self.stacks)
            docs = {(d["role"], d["accession_number"], d["primary_document"])
                    for d in self.stacks[t["stack_id"]]["documents"]}
            self.assertTrue(t["filings"], f"{t['id']} cites no filings")
            for f in t["filings"]:
                self.assertIn((f["role"], f["accession_number"],
                               f["primary_document"]), docs,
                              f"{t['id']} filing not pinned in manifest: {f}")
            self.assertTrue(t["expected"], f"{t['id']} missing expected")
            self.assertTrue(t["derivation"], f"{t['id']} missing derivation")
            self.assertTrue(t["provenance"], f"{t['id']} missing provenance")
            for pv in t["provenance"]:
                self.assertTrue(pv["verbatim"].strip(),
                                f"{t['id']} empty verbatim")

    def test_abstain_trap_has_null_ground_truth(self):
        abstain = [t for t in self.tasks if t["kind"] == "abstain"]
        self.assertEqual(len(abstain), 1)
        exp = abstain[0]["expected"]
        self.assertEqual(exp["verdict"], "SOLVE_UNDERSPECIFIED")
        self.assertTrue(exp["refused"])
        numeric_nulls = [v for k, v in exp.items()
                         if k.endswith("_usd") or k.endswith("_pct")]
        self.assertTrue(numeric_nulls and all(v is None for v in numeric_nulls),
                        "abstention task must not carry fabricated numbers")


if __name__ == "__main__":
    unittest.main()
