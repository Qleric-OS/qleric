"""Mechanism domain-freedom lock, FieldSpec schema validation, and tie_break contract.

Pack/mechanism split: mechanism modules (`core.py`, `firewall.py`, `resolve/`,
`certify/`, `types.py`, `layout/`, `retrieval/`, `tables/`, `span/`,
`normalize/`) must never import `qleric.packs` or `qleric.primitives`
(AST-verified), and must carry zero domain words.

Run: python3 -m unittest tests.test_resolve_lock -v
Keyless, no CUAD, no LLM.
"""
from __future__ import annotations

import ast
import pathlib
import re
import unittest

from qleric import query
from qleric.documents import Document, Page
from qleric.types import validate_fields

ROOT = pathlib.Path(__file__).resolve().parent.parent
MECH_DIRS = ["layout", "retrieval", "tables", "span", "normalize", "compile", "verify"]
MECH_SUBPKGS = ["resolve", "corpus", "certify"]
MECH_FILES = [
    ROOT / "qleric" / "core.py",
    ROOT / "qleric" / "types.py",
    ROOT / "qleric" / "ir.py",
    ROOT / "qleric" / "coverage.py",
    ROOT / "qleric" / "schema.py",
    ROOT / "qleric" / "visual.py",
    ROOT / "qleric" / "heal.py",
    ROOT / "qleric" / "algebra.py",
    ROOT / "qleric" / "temporal.py",
    ROOT / "qleric" / "struck.py",
    ROOT / "qleric" / "firewall.py",
    ROOT / "qleric" / "synth.py",
    ROOT / "qleric" / "solve.py",
    *[
        f
        for d in MECH_SUBPKGS
        for f in sorted((ROOT / "qleric" / d).glob("*.py"))
        if f.name != "__init__.py"
    ],
    *[
        f
        for d in MECH_DIRS
        for f in sorted((ROOT / "qleric" / d).rglob("*.py"))
        if f.name != "__init__.py"
    ],
]
DOMAIN_WORDS = [
    "invoice", "seller", "buyer", "vendor", "receipt", "sku", "paypal", "stripe",
    "resume", "pii", "contract", "effective", "expir", "terminat", "10-k", "10-q",
    "edgar", "governing", "warranties", "royalt", "vat", "renewal", "perpetu",
]
_PII_TOKEN_FILES = {"core.py", "types.py"}


def _banned_imports(path: pathlib.Path, prefix: str) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == prefix or mod.startswith(prefix + "."):
                bad.append(f"{path.name}:{node.lineno}: from {mod} import ...")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == prefix or a.name.startswith(prefix + "."):
                    bad.append(f"{path.name}:{node.lineno}: import {a.name}")
    return bad


class TestResolveLock(unittest.TestCase):
    def test_no_packs_imports(self):
        bad = [hit for p in MECH_FILES for hit in _banned_imports(p, "qleric.packs")]
        self.assertEqual(bad, [])

    def test_no_primitives_imports(self):
        bad = [hit for p in MECH_FILES for hit in _banned_imports(p, "qleric.primitives")]
        self.assertEqual(bad, [])

    def test_no_dynamic_packs_or_primitives_import(self):
        pat = re.compile(
            r"__import__\s*\(|importlib.*(?:packs|primitives)|(?:packs|primitives)\s*\.\s*\w+\s+import"
        )
        bad = [f"{p.name}:{i}:{ln.strip()}" for p in MECH_FILES
               for i, ln in enumerate(p.read_text().splitlines(), 1) if pat.search(ln)]
        self.assertEqual(bad, [])

    def test_no_domain_words_in_mechanism(self):
        pat = re.compile(r"\b(%s)\w*\b" % "|".join(DOMAIN_WORDS), re.I)
        bad = []
        for p in MECH_FILES:
            for i, ln in enumerate(p.read_text().splitlines(), 1):
                for m in pat.finditer(ln):
                    tok = m.group(0).lower()
                    if p.name in _PII_TOKEN_FILES and tok in {"pii", "piispec", "pii_keys"}:
                        continue
                    bad.append(f"{p.name}:{i}:{tok}: {ln.strip()}")
        self.assertEqual(bad, [])


class TestFieldSchema(unittest.TestCase):
    def test_all_packs_and_adapters_validate(self):
        from qleric.packs import (
            CONTRACT_FIELDS,
            FINANCIAL_FIELDS,
            INVOICE_FIELDS,
            PII_FIELDS,
            RESUME_FIELDS,
        )
        from evals._private.spa_adapter import SPA_FIELDS
        from evals._private.sroie_adapter import FIELDS as SROIE_FIELDS
        from evals._private.vqa_adapter import question_fields
        from evals.eval_fifth import RATE_LIMIT

        for name, pack in [
            ("contract", CONTRACT_FIELDS),
            ("invoice", INVOICE_FIELDS),
            ("resume", RESUME_FIELDS),
            ("pii", PII_FIELDS),
            ("financial", FINANCIAL_FIELDS),
            ("spa", SPA_FIELDS),
            ("sroie", SROIE_FIELDS),
            ("vqa", question_fields([{"id": "q1", "question": "What is the purchase price?"}])),
            ("fifth", [RATE_LIMIT]),
        ]:
            with self.subTest(pack=name):
                validate_fields(pack)

    def test_rejects_unknown_or_retired_or_mismatched_keys(self):
        bad_specs = [
            {"name": "x", "strategy": "local", "anchros": ["date"]},
            {"name": "x", "strategy": "local", "anchor_rank": True},
            {"name": "x", "strategy": "local", "perpetual_veto": "licen"},
            {"name": "x", "strategy": "local", "section": True, "qualify_strong": "a"},
            {"name": "x", "strategy": "local", "section": True, "disqualify": "b"},
            {"name": "x", "strategy": "local", "columns": ["qty"]},
            {"name": "x", "strategy": "local", "tie_break": "random"},
            {"name": "x", "strategy": "local", "compute": "term_end"},
        ]
        for spec in bad_specs:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    validate_fields([spec])

    def test_tie_break_doc_order_vs_anchor(self):
        doc = Document(format="TXT", pages=[Page(
            number=1,
            text=(
                "This commercial arrangement is dated March 1, 2020 between Alpha Corp and Beta LLC for services.\n"
                "Unless earlier ended, this commercial arrangement expires on December 31, 2025 in full."
            ),
        )])
        base = {
            "name": "target_date",
            "strategy": "local",
            "anchors": ["expires on", "scheduled completion"],
            "normalize": r"([A-Za-z]+\s+\d{1,2},\s+\d{4})",
            "value_first": True,
        }
        doc_order = query(doc, [{**base, "tie_break": "doc_order"}], None, deep=False)
        anchor = query(doc, [{**base, "tie_break": "anchor"}], None, deep=False)
        self.assertEqual(doc_order["fields"]["target_date"]["value"], "March 1, 2020")
        self.assertEqual(anchor["fields"]["target_date"]["value"], "December 31, 2025")


if __name__ == "__main__":
    unittest.main()
