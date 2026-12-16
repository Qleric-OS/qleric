"""Hermetic $0 unit tests for Phase 10 Leg 28: vectors + strikethroughs."""
from __future__ import annotations

import time

import fitz

from qleric import parse
from qleric.ingest.vectors import extract_vector_regions
from qleric.ingest.vectors import (
    classify_cluster,
    extract_hstrokes,
    is_struck,
    is_underline,
    struck_coverage,
)


def _strike_pdf(old="$100", new="$200", *, underline=False):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 100), f"Old price {old} per unit")
    pg.insert_text((72, 130), f"New price {new} per unit")
    if underline:
        for w in pg.get_text("words"):
            if w[1] < 110:
                x0, y0, x1, y1 = w[:4]
                pg.draw_line((x0, y1 + 1.0), (x1, y1 + 1.0), width=1.0)
    else:
        for w in pg.get_text("words"):
            if old.strip("$ ") in w[4]:
                _, y0, _, y1 = w[:4]
                mid = 0.5 * (y0 + y1)
                pg.draw_line((70, mid), (250, mid), width=1.0)
                break
    raw = d.tobytes()
    d.close()
    return raw


def _checkbox_pdf(checked=True):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), "Executive Sign-Off Checkbox Approved?")
    pg.draw_rect(fitz.Rect(72, 100, 84, 112), width=1.2)
    if checked:
        pg.draw_line((74, 106), (79, 111), width=1.2)
        pg.draw_line((79, 111), (90, 100), width=1.2)
    raw = d.tobytes()
    d.close()
    return raw


def _sig_pdf(signed=True):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 50), "Authorized signature below:")
    pg.draw_line((72, 200), (250, 200), width=1.0)
    if signed:
        pg.draw_line((90, 195), (140, 185), width=1.0)
        pg.draw_line((140, 185), (180, 197), width=1.0)
    raw = d.tobytes()
    d.close()
    return raw


def _chart_pdf(q1=100, q2=120):
    d = fitz.open()
    pg = d.new_page()
    pg.insert_text((72, 30), "Quarterly sales chart")
    pg.draw_line((72, 300), (300, 300), width=1.0)
    pg.draw_line((72, 150), (72, 300), width=1.0)
    for i, h in enumerate([50, 70]):
        x = 90 + i * 60
        pg.draw_rect(fitz.Rect(x, 300 - h, x + 30, 300), fill=(0.2, 0.4, 0.8), width=0.5)
        pg.insert_text((x, 310), f"Q{i + 1} {[q1, q2][i]}")
    pg.insert_text((72, 330), f"Total sales {q1 + q2}")
    raw = d.tobytes()
    d.close()
    return raw


class TestStrikeGeometry:
    def test_midband_coverage(self):
        box = [100.0, 100.0, 200.0, 112.0]  # h=12, band=[103.6,108.64]
        mid = [{"x0": 100.0, "x1": 200.0, "y": 106.0, "thickness": 1.0}]
        assert struck_coverage(box, mid) == 1.0
        assert is_struck(box, mid) is True
        # Partial 50% run fails the 75% gate.
        half = [{"x0": 100.0, "x1": 150.0, "y": 106.0, "thickness": 1.0}]
        assert is_struck(box, half) is False
        # Underline sits below the core band.
        under = [{"x0": 100.0, "x1": 200.0, "y": 113.0, "thickness": 1.0}]
        assert is_struck(box, under) is False
        assert is_underline(box, under) is True
        assert is_underline(box, mid) is False

    def test_thin_rect_counts(self):
        box = [0.0, 0.0, 100.0, 10.0]
        drawings = [{"items": [("re", [0.0, 4.0, 100.0, 5.2])], "width": 1.0, "rect": [0, 4, 100, 5.2]}]
        strokes = extract_hstrokes(drawings)
        assert len(strokes) == 1
        assert is_struck(box, strokes) is True

    def test_classify(self):
        assert classify_cluster([0, 0, 12, 12], [0]) == "checkbox"
        assert classify_cluster([0, 0, 180, 2], [0]) == "signature"
        assert classify_cluster([0, 0, 200, 150], list(range(6))) == "chart"
        assert classify_cluster([0, 0, 300, 300], list(range(10))) == "chart"

    def test_boxes_overlap_symmetric_horizontal_bar(self):
        from qleric.ingest.vectors import _boxes_overlap, cluster_drawings
        axis = (72.0, 100.0, 74.0, 300.0)
        bar = (74.0, 110.0, 180.0, 125.0)
        assert _boxes_overlap(axis, bar, 14.0) is True
        assert _boxes_overlap(bar, axis, 14.0) is True
        drawings = [{"rect": list(axis), "width": 1.0, "items": []},
                    {"rect": list(bar), "width": 1.0, "items": []}]
        assert cluster_drawings(drawings) == [[0, 1]]
        assert cluster_drawings(list(reversed(drawings))) == [[0, 1]]


class TestStruckDetection:
    def test_struck_vs_underline(self):
        raw = _strike_pdf()
        doc = parse(raw, "pdf", detect_strikethroughs=True)
        texts = [s["text"] for s in doc.meta.get("struck_spans", [])]
        assert "$100" in texts
        assert not any("200" in t for t in texts)
        raw_u = _strike_pdf(underline=True)
        doc_u = parse(raw_u, "pdf", detect_strikethroughs=True)
        assert doc_u.meta.get("struck_spans") == []

    def test_lazy_zero_overhead(self):
        raw = _strike_pdf()
        t0 = time.perf_counter()
        doc = parse(raw, "pdf")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert "struck_spans" not in doc.meta
        assert "vector_regions" not in doc.meta
        assert dt_ms < 200.0  # single-page parse stays far under budget
        # Explicit opt-in populates.
        doc2 = parse(raw, "pdf", detect_strikethroughs=True, extract_vectors=True)
        assert isinstance(doc2.meta.get("struck_spans"), list)
        assert isinstance(doc2.meta.get("vector_regions"), list)

class TestVectorRegions:
    def test_checkbox_sig_chart_kinds(self):
        assert extract_vector_regions(_checkbox_pdf(), parse(_checkbox_pdf(), "pdf"))[0]["kind"] == "checkbox"
        assert extract_vector_regions(_sig_pdf(), parse(_sig_pdf(), "pdf"))[0]["kind"] == "signature"
        regs = extract_vector_regions(_chart_pdf(), parse(_chart_pdf(), "pdf"))
        assert regs and regs[0]["kind"] == "chart"

