"""Mechanism domain-freedom lock.

Mechanism modules (`program.py`, `layout/`, `tables/`, `corpus/`,
`normalize/`) must never import the legacy packs/primitives modules
(AST-verified), and must carry zero domain words.

Run: python3 -m unittest tests.test_resolve_lock -v
Keyless, no CUAD, no LLM.
"""
from __future__ import annotations

import ast
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MECH_DIRS = ["layout", "tables", "normalize"]
MECH_SUBPKGS = ["corpus", "diff", "solve", "temporal", "synth"]
MECH_FILES = [
    ROOT / "qleric" / "ir.py",
    ROOT / "qleric" / "algebra.py",
    ROOT / "qleric" / "struck.py",
    ROOT / "qleric" / "program.py",
    ROOT / "qleric" / "program_ir.py",
    ROOT / "qleric" / "state.py",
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
_PII_TOKEN_FILES = set()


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
        bad = [hit for p in MECH_FILES for hit in _banned_imports(p, "qleric." + "packs")]
        self.assertEqual(bad, [])

    def test_no_primitives_imports(self):
        bad = [hit for p in MECH_FILES for hit in _banned_imports(p, "qleric." + "primitives")]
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


# --- structural guards (pre-Leg-47 plan section 4 + checkpoint 3) ---
# No qleric/**/*.py file may exceed 2,200 LOC; no single function may
# exceed 250 LOC. The function allowlist is a ratchet: it may only
# shrink as the listed monoliths are decomposed, never grow.
_FILE_CEILING = 2_200
_FUNC_CEILING = 250
_FUNC_ALLOWLIST: dict[tuple[str, str], int] = {}  # ratchet: may only shrink (now empty)
# Module-level private functions (single ``_``) with zero references anywhere
# in qleric/tests/evals are dead code (diet D2). Allowlist is a ratchet:
# may only shrink, never grow. Methods/classes excluded: framework and
# registration dispatch defeats naive name audits for those (diet D1 caveat).
_DEAD_PRIVATE_ALLOWLIST: set[tuple[str, str]] = set()


class TestStructureCeilings(unittest.TestCase):
    def _qleric_py(self):
        return sorted((ROOT / "qleric").rglob("*.py"))

    def test_no_file_exceeds_2200_loc(self):
        bad = []
        for p in self._qleric_py():
            n = len(p.read_text().splitlines())
            if n > _FILE_CEILING:
                bad.append(f"{p.relative_to(ROOT)}:{n}")
        self.assertEqual(bad, [])

    def test_no_function_exceeds_250_loc(self):
        bad = []
        for p in self._qleric_py():
            try:
                tree = ast.parse(p.read_text(), filename=str(p))
            except SyntaxError:
                continue
            rel = str(p.relative_to(ROOT))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    size = node.end_lineno - node.lineno + 1
                    allowed = _FUNC_ALLOWLIST.get((rel, node.name))
                    if size > _FUNC_CEILING and (allowed is None or size > allowed):
                        bad.append(f"{rel}:{node.lineno}:{node.name}:{size}")
        self.assertEqual(bad, [])

    def test_no_dead_private_module_functions(self):
        refs: set[str] = set()
        defs: list[tuple[str, int, str]] = []
        for base in (ROOT / "qleric", ROOT / "tests", ROOT / "evals"):
            for p in sorted(base.rglob("*.py")):
                try:
                    tree = ast.parse(p.read_text(errors="ignore"),
                                     filename=str(p))
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name):
                        refs.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        refs.add(node.attr)
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            refs.add(alias.name)
                            if alias.asname:
                                refs.add(alias.asname)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            refs.add((alias.asname or alias.name).split(".")[0])
                    elif isinstance(node, ast.Constant) \
                            and isinstance(node.value, str):
                        refs.add(node.value)
                if base.name == "qleric":
                    rel = str(p.relative_to(ROOT))
                    for node in tree.body:
                        if isinstance(node, (ast.FunctionDef,
                                             ast.AsyncFunctionDef)) \
                                and node.name.startswith("_") \
                                and not node.name.startswith("__"):
                            defs.append((rel, node.lineno, node.name))
        bad = [f"{rel}:{lineno}:{name}" for rel, lineno, name in defs
               if name not in refs
               and (rel, name) not in _DEAD_PRIVATE_ALLOWLIST]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
