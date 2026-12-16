"""Normalize circuit: capture-group cleaning pins. No CUAD, no key, no LLM.

Run: python -m unittest tests.test_normalize -v
Pins current behavior exactly (verbatim move); the ambiguous-input question
is a separate parked slice with its own filed red pair.
"""
from __future__ import annotations

import unittest

from qleric.normalize import normalize


class TestNormalize(unittest.TestCase):
    def test_capture_group_wins(self):
        self.assertEqual(normalize(r"Total Due \$?([0-9,]+\.\d{2})", "Total Due $1,240.00"), "1,240.00")

    def test_no_match_is_none(self):
        self.assertIsNone(normalize(r"\$([0-9,]+\.\d{2})", "no money here"))

    def test_alternates_tried_in_order(self):
        got = normalize(r"TOTAL: (\d+)", "Total: 42 units",
                        alternates=[r"Total: (\d+)", r"(\d+)"])
        self.assertEqual(got, "42")

    def test_last_nonempty_group_wins(self):
        self.assertEqual(normalize(r"(a)|(b)|(c)", "xx b yy"), "b")

    def test_no_pattern_returns_trimmed_span(self):
        self.assertEqual(normalize(None, "  padded span  "), "padded span")

    def test_clean_applies_to_capture(self):
        self.assertEqual(normalize(r"of ([A-Z][a-z]+)", "laws of Texas",
                                   clean=lambda s: s.upper()), "TEXAS")

    def test_clean_exception_is_none(self):
        def boom(_):
            raise ValueError("nope")
        self.assertIsNone(normalize(r"(x)", "x here", clean=boom))
        self.assertIsNone(normalize(None, "x here", clean=boom))

    def test_strip_removes_trailing_tokens(self):
        self.assertEqual(normalize(r"(.+)", "Acme Corp Ltd", strip=["Ltd", "Corp"]), "Acme")

if __name__ == "__main__":
    unittest.main()
