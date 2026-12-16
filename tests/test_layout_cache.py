"""Hermetic tests for v1.0 closing §13.1: tree/graph instance caching ($0)."""
from __future__ import annotations

import time
import unittest

from qleric.documents import Document, Page, doc_cache_key
from qleric.layout.graph import build_graph
from qleric.layout.tree import SectionNode, build_tree


def _make_doc(n_pages: int = 60) -> Document:
    pages = [
        Page(number=i + 1, text=f"Section {i + 1}.1 Operative Terms.\nBinding clause text for page {i + 1}.")
        for i in range(n_pages)
    ]
    return Document(format="TXT", pages=pages)


class TestLayoutCache(unittest.TestCase):
    def test_cache_key_shape(self):
        doc = Document(format="TXT", pages=[Page(number=1, text="abc"), Page(number=2, text="de")])
        self.assertEqual(doc_cache_key(doc), (2, 5))

    def test_warm_builds_return_same_instance(self):
        doc = _make_doc()
        self.assertIs(build_tree(doc), build_tree(doc))
        self.assertIs(build_graph(doc), build_graph(doc))
        self.assertIs(build_graph(doc).tree, build_tree(doc))

    def test_use_cache_false_rebuilds_without_clobbering(self):
        doc = _make_doc()
        first = build_tree(doc)
        fresh = build_tree(doc, use_cache=False)
        self.assertIsNot(fresh, first)
        self.assertIs(build_tree(doc), first)
        g_first = build_graph(doc)
        self.assertIsNot(build_graph(doc, use_cache=False), g_first)
        self.assertIs(build_graph(doc), g_first)

    def test_stale_key_rebuilds(self):
        doc = _make_doc()
        first = build_tree(doc)
        doc.pages.append(Page(number=61, text="Section 61.1 New Appendix.\nFresh appendix body."))
        second = build_tree(doc)
        self.assertIsNot(second, first)
        self.assertTrue(any("New Appendix" in (n.title or "") for n in _walk(second)))
        g2 = build_graph(doc)
        self.assertIs(g2.tree, second)

    def test_explicit_tree_respected_and_not_cached(self):
        doc = _make_doc()
        custom = SectionNode(id="root", title="", level=0, page_start=1, page_end=1, bbox=None)
        g = build_graph(doc, tree=custom)
        self.assertIs(g.tree, custom)
        self.assertIsNot(build_graph(doc).tree, custom)

    def test_lazy_docs_skip_cache(self):
        doc = _make_doc()
        doc.__dict__["_lazy_pdf_bytes"] = b"fake"
        try:
            self.assertIsNot(build_tree(doc), build_tree(doc))
            self.assertIsNot(build_graph(doc), build_graph(doc))
        finally:
            del doc.__dict__["_lazy_pdf_bytes"]

    def test_warm_repeat_under_point_1ms(self):
        doc = _make_doc()
        build_tree(doc)
        build_graph(doc)
        tree_ms = min(_ms(build_tree, doc), _ms(build_tree, doc), _ms(build_tree, doc),
                      _ms(build_tree, doc), _ms(build_tree, doc), _ms(build_tree, doc), _ms(build_tree, doc))
        graph_ms = min(_ms(build_graph, doc), _ms(build_graph, doc), _ms(build_graph, doc),
                       _ms(build_graph, doc), _ms(build_graph, doc), _ms(build_graph, doc), _ms(build_graph, doc))
        self.assertLess(tree_ms, 0.1, f"warm tree {tree_ms:.4f}ms")
        self.assertLess(graph_ms, 0.1, f"warm graph {graph_ms:.4f}ms")


def _walk(root: SectionNode):
    yield root
    for ch in root.children:
        yield from _walk(ch)


def _ms(fn, doc) -> float:
    t0 = time.perf_counter()
    fn(doc)
    return (time.perf_counter() - t0) * 1000.0


if __name__ == "__main__":
    unittest.main()
