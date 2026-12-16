"""Slice E3: thin incremental filing watcher (qleric/watch.py).

Covers the five compensated gaps: G1 atomic state writes (tmp.<pid> +
fsync + replace + state.prev.json), G2 never-empty SHA pins +
verify_state_pins, G3 content-addressed archive + (new_sha, prior_sha)
idempotency ledger (omnibus multi-facility), G4 fail-closed quarantine
(NoTextLayer / EncryptedPDF / mixed-scan reading_order / doc_id SHA
collision / ok=False, ocrmypdf rescue), G5 transition cards, flock
--once scanning, and the SEC EDGAR 8-K Exhibit 10.x fetcher.

Run: python3 -m unittest tests.test_watch -v
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

IS = "Consolidated Statements of Operations"


def _html(headers, rows):
    ncol = 1 + len(headers)
    trs = [f'<tr><td colspan="{ncol}">(in millions)</td></tr>',
           "<tr><th>Line item</th>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        trs.append("<tr><td>" + "</td><td>".join(str(c) for c in row) + "</td></tr>")
    return (f"<html><body><h2>{IS}</h2><table>{''.join(trs)}</table>"
            "</body></html>").encode()


HTML24 = _html(("2024", "2023"), [("Revenue", "1,000", "900"),
                                  ("Net income (loss)", "100", "90")])
HTML25_DRIFT = _html(("2024", "2023"), [("Revenue", "1,300", "900"),
                                        ("Net income (loss)", "100", "90")])
HTML_SEED = _html(("2022",), [("Revenue", "500")])

TEXT_SENTENCE = "Only real page with enough words to avoid sparse single doc."


def _pdf_blank():
    import fitz

    doc = fitz.open()
    doc.new_page()
    return doc.tobytes()


def _pdf_text():
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), TEXT_SENTENCE, fontsize=12)
    return doc.tobytes()


def _pdf_mixed():
    import fitz

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), TEXT_SENTENCE, fontsize=12)
    doc.new_page()  # scanned/blank page: reading_order gets no-text-layer
    return doc.tobytes()


def _pdf_encrypted():
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), TEXT_SENTENCE, fontsize=12)
    buf = io.BytesIO()
    doc.save(buf, encryption=fitz.PDF_ENCRYPT_AES_256,
             user_pw="secret", owner_pw="secret")
    return buf.getvalue()


class WatchBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = Path(self._td.name)
        self.root = self.d / "watch"
        self.dataroom = self.d / "dataroom"
        self.dataroom.mkdir(parents=True)

    def tearDown(self):
        self._td.cleanup()

    def watcher(self, **kw):
        from qleric.watch import FilingWatcher

        kw.setdefault("root", self.root)
        kw.setdefault("dataroom", self.dataroom)
        kw.setdefault("issuer_id", "issuer-1")
        return FilingWatcher(**kw)

    def state_dict(self, w=None):
        from qleric.state import load_state

        return load_state(str((w or self.watcher()).config.state_path)).to_dict()


class TestAtomicWrite(WatchBase):
    def test_state_prev_no_tmp_leftovers(self):
        from qleric.state import new_state
        from qleric.watch import atomic_write_state

        path = self.root / "state.json"
        atomic_write_state(new_state("iss-1"), path)
        self.assertEqual(json.loads(path.read_text())["issuer_id"], "iss-1")
        self.assertFalse((self.root / "state.prev.json").exists())
        atomic_write_state(new_state("iss-2"), path)
        self.assertEqual(json.loads(path.read_text())["issuer_id"], "iss-2")
        self.assertEqual(
            json.loads((self.root / "state.prev.json").read_text())["issuer_id"],
            "iss-1")
        self.assertEqual(list(self.root.rglob("*.tmp.*")), [])


class TestApplyAndPins(WatchBase):
    def test_scan_applies_archive_pins_verify(self):
        from qleric.state import load_state
        from qleric.watch import sha256_bytes, verify_state_pins

        (self.dataroom / "fy24.html").write_bytes(HTML24)
        w = self.watcher()
        res = w.scan_once()
        self.assertTrue(res.ok, res.to_dict())
        self.assertEqual(res.doc_ids, ["fy24"])
        sha = sha256_bytes(HTML24)
        self.assertEqual(len(sha), 64)
        self.assertEqual((self.root / "archive" / f"{sha}.html").read_bytes(), HTML24)
        state = load_state(str(self.root / "state.json"))
        self.assertEqual(len(state.filings), 1)
        self.assertEqual(state.filings[0]["sha256"], sha)
        self.assertEqual(state.filings[0]["path"], f"archive/{sha}.html")
        pv = verify_state_pins(state, base_dir=self.root)
        self.assertTrue(pv["ok"], pv)
        self.assertEqual(pv["checked"], 1)

    def test_rescan_skips_idempotently_state_unchanged(self):
        (self.dataroom / "fy24.html").write_bytes(HTML24)
        w = self.watcher()
        self.assertTrue(w.scan_once().ok)
        before = (self.root / "state.json").read_bytes()
        res = w.scan_once()
        self.assertTrue(res.ok, res.to_dict())
        self.assertEqual(res.applied, [])
        self.assertEqual([s["reason"] for s in res.skipped], ["already_applied"])
        self.assertEqual((self.root / "state.json").read_bytes(), before)
        ledger = json.loads((self.root / "ledger.json").read_text())
        self.assertEqual(len(ledger["entries"]), 1)
        self.assertEqual(len(list((self.root / "cards").glob("*.json"))), 1)

    def test_txt_applies_hidden_and_unsupported_ignored(self):
        (self.dataroom / "note.txt").write_text("plain text filing body\n")
        (self.dataroom / ".hidden.html").write_bytes(HTML24)
        (self.dataroom / "readme.md").write_bytes(HTML24)
        (self.dataroom / "statement.html").write_bytes(HTML_SEED)
        res = self.watcher().scan_once()
        self.assertTrue(res.ok, res.to_dict())
        self.assertEqual(sorted(res.doc_ids), ["note", "statement"])

    def test_pin_tamper_aborts_next_scan(self):
        from qleric.watch import sha256_bytes

        (self.dataroom / "fy24.html").write_bytes(HTML24)
        w = self.watcher()
        self.assertTrue(w.scan_once().ok)
        archive = self.root / "archive" / f"{sha256_bytes(HTML24)}.html"
        archive.write_bytes(b"tampered")
        (self.dataroom / "fy25.html").write_bytes(HTML25_DRIFT)
        res = w.scan_once()
        self.assertFalse(res.ok)
        self.assertEqual(res.applied, [])
        self.assertTrue(any("pin verification failed" in e for e in res.errors),
                        res.errors)
        self.assertEqual(len(self.state_dict(w)["filings"]), 1)

    def test_prev_recovery_flagged(self):
        (self.dataroom / "fy24.html").write_bytes(HTML24)
        w = self.watcher()
        self.assertTrue(w.scan_once().ok)
        (self.dataroom / "fy25.html").write_bytes(HTML25_DRIFT)
        self.assertTrue(w.scan_once().ok)
        self.assertTrue((self.root / "state.prev.json").exists())
        for p in self.dataroom.iterdir():
            p.unlink()
        (self.root / "state.json").write_text("not json")
        res = w.scan_once()
        self.assertTrue(res.ok, res.to_dict())
        self.assertTrue(res.recovered_from_prev)
        self.assertTrue(res.warnings)


class TestCards(WatchBase):
    def test_transition_card_json_and_markdown_with_findings(self):
        from qleric.watch import sha256_bytes

        w = self.watcher()
        self.assertTrue(w.ingest_bytes("fy24", HTML24, "html").ok)
        res = w.ingest_bytes("fy25", HTML25_DRIFT, "html")
        self.assertTrue(res.ok, res.to_dict())
        self.assertTrue(any(f.get("kind") == "SILENT_DRIFT" for f in res.findings),
                        res.findings)
        cards = sorted((self.root / "cards").glob("*.json"))
        mds = sorted((self.root / "cards").glob("*.md"))
        self.assertEqual(len(cards), 2)
        self.assertEqual(len(mds), 2)
        card = json.loads(cards[-1].read_text())
        self.assertEqual(card["card_type"], "state_transition")
        self.assertEqual(card["issuer_id"], "issuer-1")
        self.assertEqual(card["prior_sha"], sha256_bytes(HTML24))
        self.assertEqual(card["new_sha"], sha256_bytes(HTML25_DRIFT))
        self.assertEqual(card["head_sha_after"], sha256_bytes(HTML25_DRIFT))
        self.assertEqual(card["doc_ids"], ["fy25"])
        self.assertTrue(card["pin_verification"]["ok"])
        md = mds[-1].read_text()
        self.assertIn("fy25", md)
        self.assertIn(sha256_bytes(HTML25_DRIFT), md)
        self.assertIn("SILENT_DRIFT", md)

    def test_cards_can_be_disabled_or_json_only(self):
        w = self.watcher(emit_cards=False)
        self.assertTrue(w.ingest_bytes("fy24", HTML24, "html").ok)
        self.assertFalse((self.root / "cards").exists())

        root2 = self.d / "watch2"
        dataroom2 = self.d / "dataroom2"
        dataroom2.mkdir()
        w2 = self.watcher(root=root2, dataroom=dataroom2,
                          card_formats=("json",))
        self.assertTrue(w2.ingest_bytes("fy24", HTML24, "html").ok)
        self.assertEqual(len(list((root2 / "cards").glob("*.json"))), 1)
        self.assertEqual(list((root2 / "cards").glob("*.md")), [])


class TestCollisionsAndLedger(WatchBase):
    def test_cross_run_doc_id_collision_quarantined(self):
        from qleric.watch import sha256_bytes

        w = self.watcher()
        self.assertTrue(w.ingest_bytes("doc-a", HTML24, "html").ok)
        res = w.ingest_bytes("doc-a", HTML25_DRIFT, "html")
        self.assertFalse(res.ok)
        self.assertEqual([q["reason"] for q in res.quarantined],
                         ["doc_id_sha_collision"])
        q = res.quarantined[0]
        self.assertEqual(q["sha256"], sha256_bytes(HTML25_DRIFT))
        self.assertTrue(Path(q["quarantine_path"]).exists())
        sidecar = json.loads((self.root / "quarantine"
                              / f"{q['sha256']}.json").read_text())
        self.assertEqual(sidecar["reason"], "doc_id_sha_collision")
        filings = self.state_dict(w)["filings"]
        self.assertEqual([f["sha256"] for f in filings], [sha256_bytes(HTML24)])

    def test_batch_doc_id_collision_quarantines_both(self):
        (self.dataroom / "a.html").write_bytes(HTML24)
        (self.dataroom / "a.txt").write_text("different body\n")
        res = self.watcher().scan_once()
        self.assertFalse(res.ok)
        self.assertEqual(res.applied, [])
        self.assertEqual([q["reason"] for q in res.quarantined],
                         ["doc_id_sha_collision", "doc_id_sha_collision"])
        self.assertFalse((self.root / "state.json").exists())

    def test_allow_replacement_records_prior_pair(self):
        from qleric.watch import sha256_bytes

        w = self.watcher(allow_doc_id_replacement=True)
        self.assertTrue(w.ingest_bytes("doc-a", HTML24, "html").ok)
        self.assertTrue(w.ingest_bytes("doc-a", HTML25_DRIFT, "html").ok)
        ledger = json.loads((self.root / "ledger.json").read_text())["entries"]
        self.assertEqual(len(ledger), 2)
        self.assertEqual(ledger[1]["new_sha"], sha256_bytes(HTML25_DRIFT))
        self.assertEqual(ledger[1]["prior_sha"], sha256_bytes(HTML24))
        self.assertEqual(ledger[1]["prior_doc_sha"], sha256_bytes(HTML24))
        filings = self.state_dict(w)["filings"]
        self.assertEqual([f["sha256"] for f in filings],
                         [sha256_bytes(HTML25_DRIFT)])

    def test_omnibus_multi_facility_shared_ledger(self):
        from qleric.watch import ledger_contains, sha256_bytes

        wa = self.watcher(issuer_id="facility-a", state_name="a.json")
        wb = self.watcher(issuer_id="facility-b", state_name="b.json")
        self.assertTrue(wb.ingest_bytes("seed", HTML_SEED, "html").ok)
        omni = sha256_bytes(HTML24)
        ra = wa.ingest_bytes("omnibus", HTML24, "html")
        rb = wb.ingest_bytes("omnibus", HTML24, "html")
        self.assertTrue(ra.ok, ra.to_dict())
        self.assertTrue(rb.ok, rb.to_dict())  # not skipped despite facility A
        ledger = json.loads((self.root / "ledger.json").read_text())
        entries = [e for e in ledger["entries"] if e["doc_id"] == "omnibus"]
        self.assertEqual(len(entries), 2)
        self.assertEqual({e["new_sha"] for e in entries}, {omni})
        self.assertEqual({e["prior_sha"] for e in entries},
                         {sha256_bytes(b""), sha256_bytes(HTML_SEED)})
        self.assertTrue(ledger_contains(
            ledger, "facility-a", omni, sha256_bytes(b"")))
        self.assertTrue(ledger_contains(
            ledger, "facility-b", omni, sha256_bytes(HTML_SEED)))
        self.assertFalse(ledger_contains(
            ledger, "facility-b", omni, sha256_bytes(b"")))

    def test_ledger_divergence_after_state_restore_quarantined(self):
        w = self.watcher()
        self.assertTrue(w.ingest_bytes("doc-1", HTML24, "html").ok)
        self.assertTrue(w.ingest_bytes("doc-2", HTML_SEED, "html").ok)
        # Simulate a restored backup: state at doc-1, ledger already at doc-2.
        (self.root / "state.json").write_bytes(
            (self.root / "state.prev.json").read_bytes())
        res = w.ingest_bytes("doc-2", HTML_SEED, "html")
        self.assertFalse(res.ok)
        self.assertEqual([q["reason"] for q in res.quarantined],
                         ["ledger_state_divergence"])


class TestQuarantine(WatchBase):
    def test_no_text_layer_blank_pdf(self):
        res = self.watcher().ingest_bytes("scan", _pdf_blank(), "pdf")
        self.assertFalse(res.ok)
        self.assertEqual([q["reason"] for q in res.quarantined], ["no-text-layer"])
        self.assertFalse((self.root / "state.json").exists())
        self.assertTrue(Path(res.quarantined[0]["quarantine_path"]).exists())

    def test_encrypted_pdf(self):
        res = self.watcher().ingest_bytes("locked", _pdf_encrypted(), "pdf")
        self.assertFalse(res.ok)
        self.assertEqual([q["reason"] for q in res.quarantined], ["encrypted_pdf"])
        self.assertFalse((self.root / "state.json").exists())

    def test_mixed_scan_reading_order_trap(self):
        res = self.watcher().ingest_bytes("mixed", _pdf_mixed(), "pdf")
        self.assertFalse(res.ok, res.to_dict())
        self.assertEqual([q["reason"] for q in res.quarantined], ["no-text-layer"])
        self.assertIn("reading_order", res.quarantined[0]["detail"])
        self.assertFalse((self.root / "state.json").exists())

    def test_reading_order_unit(self):
        from qleric.watch import doc_quarantine_reason, reading_order_of

        bad = SimpleNamespace(
            meta={"ingest": {"reading_order": ["legacy", "no-text-layer"]}})
        good = SimpleNamespace(
            meta={"ingest": {"reading_order": ["columns-2"]}})
        self.assertEqual(doc_quarantine_reason(bad), "no-text-layer")
        self.assertIsNone(doc_quarantine_reason(good))
        self.assertEqual(reading_order_of(good), ["columns-2"])
        self.assertEqual(reading_order_of(SimpleNamespace()), [])

    def test_ok_false_apply_quarantined_no_state(self):
        w = self.watcher(program={"bogus": True})
        res = w.ingest_bytes("fy24", HTML24, "html")
        self.assertFalse(res.ok)
        self.assertEqual([q["reason"] for q in res.quarantined], ["apply_failed"])
        self.assertTrue(res.errors)
        self.assertFalse((self.root / "state.json").exists())

    def test_ocr_rescue_pins_rewritten_bytes_and_rescan_skips(self):
        from qleric.state import load_state
        from qleric.watch import sha256_bytes, verify_state_pins

        blank, text_pdf = _pdf_blank(), _pdf_text()
        calls = []

        def runner(argv):
            calls.append(list(argv))
            Path(argv[-1]).write_bytes(text_pdf)
            return 0

        w = self.watcher(ocr_enabled=True, ocrmypdf_runner=runner,
                         ocrmypdf_executable="ocrmypdf-test")
        res = w.ingest_bytes("scan", blank, "pdf")
        self.assertTrue(res.ok, res.to_dict())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:3], ["ocrmypdf-test", "--deskew", "--skip-text"])
        state = load_state(str(self.root / "state.json"))
        rec = state.filings[0]
        self.assertEqual(rec["sha256"], sha256_bytes(text_pdf))
        self.assertEqual(rec["orig_sha256"], sha256_bytes(blank))
        self.assertTrue(rec["ocr_applied"])
        self.assertTrue(verify_state_pins(state, base_dir=self.root)["ok"])
        self.assertTrue(
            (self.root / "archive" / f"{sha256_bytes(blank)}.pdf").exists())
        again = w.ingest_bytes("scan", blank, "pdf")
        self.assertTrue(again.ok, again.to_dict())
        self.assertEqual([s["reason"] for s in again.skipped], ["already_applied"])
        self.assertEqual(len(calls), 1)  # no nondeterministic re-OCR

    def test_ocr_disabled_never_invokes_runner(self):
        calls = []

        def runner(argv):
            calls.append(argv)
            Path(argv[-1]).write_bytes(_pdf_text())
            return 0

        w = self.watcher(ocrmypdf_runner=runner)  # ocr_enabled defaults False
        res = w.ingest_bytes("scan", _pdf_blank(), "pdf")
        self.assertFalse(res.ok)
        self.assertEqual(calls, [])

    def test_ocrmypdf_prepass_units(self):
        from qleric.watch import ocrmypdf_prepass

        out = _pdf_text()
        calls = []

        def runner(argv):
            calls.append(list(argv))
            Path(argv[-1]).write_bytes(out)
            return 0

        self.assertIsNone(ocrmypdf_prepass(b"x", enabled=False, runner=runner))
        self.assertIsNone(ocrmypdf_prepass(
            b"x", enabled=True, which=lambda _exe: None))
        self.assertIsNone(ocrmypdf_prepass(
            b"x", enabled=True, runner=lambda _argv: 3))
        got = ocrmypdf_prepass(b"%PDF-fake", enabled=True, runner=runner)
        self.assertEqual(got, out)
        self.assertEqual(calls[-1][1:3], ["--deskew", "--skip-text"])


class TestFlockAndCli(WatchBase):
    def test_flock_once_blocks_second_watcher(self):
        try:
            import fcntl
        except ImportError:
            self.skipTest("fcntl unavailable")
        (self.dataroom / "fy24.html").write_bytes(HTML24)
        lock_path = self.root / ".watch.lock"
        self.root.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            res = self.watcher().scan_once()
            self.assertTrue(res.locked)
            self.assertFalse(res.ok)
            self.assertFalse((self.root / "state.json").exists())
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        self.assertTrue(self.watcher().scan_once().ok)

    def test_cli_once_and_locked_exit_codes(self):
        from qleric.watch import main

        (self.dataroom / "fy24.html").write_bytes(HTML24)
        argv = ["--once", "--dataroom", str(self.dataroom),
                "--root", str(self.root), "--issuer-id", "cli-iss"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(argv)
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(json.loads(buf.getvalue())["ok"])

        try:
            import fcntl
        except ImportError:
            self.skipTest("fcntl unavailable")
        fd = os.open(self.root / ".watch.lock", os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(argv)
            self.assertEqual(rc, 1)
            self.assertTrue(json.loads(buf.getvalue())["locked"])
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


class TestEdgar(WatchBase):
    def test_urls_and_exhibit_regex(self):
        from qleric.watch import (edgar_archive_url, exhibit10_number,
                                  filing_index_url, submissions_url)

        self.assertEqual(submissions_url(320193),
                         "https://data.sec.gov/submissions/CIK0000320193.json")
        self.assertEqual(
            filing_index_url(320193, "0000320193-24-000123"),
            "https://www.sec.gov/Archives/edgar/data/320193/"
            "000032019324000123/index.json")
        self.assertEqual(
            edgar_archive_url(320193, "0000320193-24-000123", "ex101.htm"),
            "https://www.sec.gov/Archives/edgar/data/320193/"
            "000032019324000123/ex101.htm")
        self.assertEqual(exhibit10_number("ex101.htm"), "10.1")
        self.assertEqual(exhibit10_number("EX-10.2"), "10.2")
        self.assertEqual(exhibit10_number("exhibit10.htm"), "10")
        self.assertIsNone(exhibit10_number("8k.htm"))
        self.assertIsNone(exhibit10_number("context101.htm"))

    def _fake_opener(self, seen):
        acc = "0000320193-24-000123"
        base = f"https://www.sec.gov/Archives/edgar/data/320193/{acc.replace('-', '')}"
        payloads = {
            "https://data.sec.gov/submissions/CIK0000320193.json": json.dumps({
                "cik": 320193, "name": "FakeCo",
                "filings": {"recent": {
                    "accessionNumber": [acc, "0000320193-24-000999"],
                    "filingDate": ["2024-05-01", "2024-02-01"],
                    "form": ["8-K", "10-K"],
                    "primaryDocument": ["8k.htm", "10k.htm"],
                }}}).encode(),
            f"{base}/index.json": json.dumps({"directory": {"item": [
                {"name": "8k.htm", "type": "8-K"},
                {"name": "ex101.htm", "type": "EX-10.1"},
                {"name": "ex102.htm", "type": "EX-10.2"},
            ]}}).encode(),
            f"{base}/ex101.htm": _html(("2024",), [("Revenue", "1,000")]),
            f"{base}/ex102.htm": _html(("2024",), [("Net income (loss)", "42")]),
        }

        def opener(url, headers):
            seen.append((url, dict(headers)))
            if url not in payloads:
                raise AssertionError(f"unexpected URL {url}")
            return payloads[url]

        return opener

    def test_fetch_exhibits_with_fake_opener(self):
        from qleric.watch import fetch_edgar_exhibit10

        seen = []
        docs = fetch_edgar_exhibit10(320193, opener=self._fake_opener(seen),
                                     user_agent="watch-test agent@example.com")
        self.assertEqual([d.filename for d in docs], ["ex101.htm", "ex102.htm"])
        self.assertEqual([d.exhibit for d in docs], ["10.1", "10.2"])
        self.assertTrue(all(d.ext == "htm" for d in docs))
        self.assertTrue(all(h["User-Agent"] == "watch-test agent@example.com"
                            for _u, h in seen))
        self.assertEqual(
            fetch_edgar_exhibit10(320193, opener=self._fake_opener([]), limit=0),
            [])

    def test_watcher_ingests_edgar_exhibits(self):
        from qleric.state import load_state
        from qleric.watch import verify_state_pins

        w = self.watcher(cik=320193, edgar_enabled=True,
                         opener=self._fake_opener([]))
        res = w.scan_once()
        self.assertTrue(res.ok, res.to_dict())
        self.assertEqual(len(res.applied), 2)
        self.assertTrue(all(a["doc_id"].startswith("000032019324000123-ex10")
                            for a in res.applied))
        state = load_state(str(self.root / "state.json"))
        self.assertEqual(len(state.filings), 2)
        self.assertTrue(verify_state_pins(state, base_dir=self.root)["ok"])


class TestConfigAndDiscovery(WatchBase):
    def test_config_validation(self):
        from qleric.watch import WatchConfig

        with self.assertRaises(ValueError):
            WatchConfig(state_name="../x.json")
        with self.assertRaises(ValueError):
            WatchConfig(extensions=())
        with self.assertRaises(ValueError):
            WatchConfig(card_formats=("pdf",))
        with self.assertRaises(ValueError):
            WatchConfig(cik=0)

    def test_constructor_forms(self):
        from qleric.watch import FilingWatcher, WatchConfig

        self.assertEqual(FilingWatcher(self.root, self.dataroom,
                                       issuer_id="pos").issuer_id, "pos")
        self.assertEqual(FilingWatcher(
            WatchConfig(root=self.root, issuer_id="cfg")).issuer_id, "cfg")
        self.assertEqual(FilingWatcher(
            {"root": str(self.root), "issuer_id": "dct"}).issuer_id, "dct")

    def test_discover_excludes_watcher_outputs(self):
        from qleric.watch import discover_dataroom_files

        (self.dataroom / "real.html").write_bytes(HTML24)
        (self.dataroom / "archive").mkdir()
        (self.dataroom / "archive" / "junk.html").write_bytes(HTML24)
        (self.dataroom / "cards").mkdir()
        (self.dataroom / "cards" / "junk.html").write_bytes(HTML24)
        (self.dataroom / ".hidden").mkdir()
        (self.dataroom / ".hidden" / "junk.html").write_bytes(HTML24)
        found = [p.name for p in discover_dataroom_files(self.dataroom)]
        self.assertEqual(found, ["real.html"])

    def test_import_drags_no_heavy_tiers(self):
        code = ("import sys; import qleric.watch; "
                "bad = [m for m in ('fitz', 'qleric.surface', 'qleric.program') "
                "if m in sys.modules]; "
                "print(','.join(bad)); raise SystemExit(1 if bad else 0)")
        proc = subprocess.run([sys.executable, "-c", code],
                              cwd=str(Path(__file__).resolve().parents[1]),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
