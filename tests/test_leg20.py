"""Hermetic $0 tests for Phase 6 Leg 20: MCP v2, CLI v2, and HTTP API v2."""
from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path

import docx as python_docx
import fitz
import pytest

import api as api_module
from qleric import cli, mcp
from qleric.documents import parse


def _make_pdf(path: Path) -> Path:
    doc = fitz.open()
    p1 = doc.new_page()
    y = 60
    lines_p1 = [
        "1. Commercial Invoice Summary",
        "Invoice Number: INV-2026-88",
        "Vendor Name: Acme Robotics LLC",
        "Issue Date: 2026-03-01",
        "Subtotal: $1,000.00",
        "Tax: $80.00",
        "Total Due: $1,080.00",
        "",
        "Line Items",
    ]
    for ln in lines_p1:
        if ln:
            p1.insert_text((50, y), ln, fontsize=11)
        y += 18

    # Draw a clean bordered 2x3 table on page 1 so PDF table extraction detects it
    x0, y0 = 50, y + 6
    col_w = [180, 120, 120]
    row_h = 22
    rows = [
        ["Item", "Qty", "Amount"],
        ["Sensor Module", "2", "$500.00"],
        ["Controller Unit", "1", "$580.00"],
    ]
    for r_idx, row in enumerate(rows):
        cx = x0
        cy = y0 + r_idx * row_h
        for c_idx, cell in enumerate(row):
            rect = fitz.Rect(cx, cy, cx + col_w[c_idx], cy + row_h)
            p1.draw_rect(rect, color=(0, 0, 0), width=0.8)
            p1.insert_text((cx + 6, cy + 15), cell, fontsize=10)
            cx += col_w[c_idx]

    p2 = doc.new_page()
    p2_lines = [
        "2. Governing Law",
        "This Agreement shall be governed by Delaware law.",
        "3. Payment Overrides",
        "Notwithstanding Section 2, Net 30 payment terms prevail except as set forth in Schedule A.",
    ]
    y2 = 60
    for ln in p2_lines:
        p2.insert_text((50, y2), ln, fontsize=11)
        y2 += 22

    doc.save(str(path))
    doc.close()
    return path


def _make_html(path: Path) -> Path:
    html = """<!doctype html>
<html>
<head><title>Invoice HTML</title></head>
<body>
  <h1>1. Invoice Details</h1>
  <p>Invoice Number: INV-HTML-99</p>
  <p>Subtotal: $200.00</p>
  <p>Tax: $50.00</p>
  <p>Total Due: $250.00</p>
  <table>
    <tr><th>Item</th><th>Qty</th><th>Amount</th></tr>
    <tr><td>Widget Pro</td><td>2</td><td>$200.00</td></tr>
    <tr><td>Shipping</td><td>1</td><td>$50.00</td></tr>
  </table>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


def _make_txt(path: Path) -> Path:
    path.write_text(
        "1. Scope\n"
        "Invoice Number: INV-TXT-77\n"
        "Subtotal: $450.00\n"
        "Tax: $50.00\n"
        "Total Due: $500.00\n\n"
        "2. Overrides\n"
        "Notwithstanding Section 1, Seller may invoice electronically under Exhibit B.\n",
        encoding="utf-8",
    )
    return path


def _make_docx(path: Path) -> Path:
    d = python_docx.Document()
    d.add_heading("1. Invoice Statement", level=1)
    d.add_paragraph("Invoice Number: INV-DOCX-55")
    d.add_paragraph("Subtotal: $300.00")
    d.add_paragraph("Tax: $30.00")
    d.add_paragraph("Total Due: $330.00")
    tbl = d.add_table(rows=2, cols=3)
    headers = ["Item", "Qty", "Amount"]
    row1 = ["Adapter", "3", "$330.00"]
    for i, val in enumerate(headers):
        tbl.rows[0].cells[i].text = val
    for i, val in enumerate(row1):
        tbl.rows[1].cells[i].text = val
    d.save(str(path))
    return path


def _invoice_schema(path: Path | None = None) -> dict:
    spec = {
        "schema_version": "1.0",
        "domain_id": "invoice_check",
        "fields": [
            {"name": "invoice_number", "type": "id",
             "anchors": ["Invoice Number"], "normalize": r"Invoice Number:\s*(INV-[A-Z0-9-]+)"},
            {"name": "subtotal", "type": "money", "anchors": ["Subtotal"]},
            {"name": "tax", "type": "money", "anchors": ["Tax"]},
            {"name": "total_due", "type": "money", "anchors": ["Total Due"]},
        ],
        "invariants": [
            ["sum_eq", ["subtotal", "tax"], "total_due", 0.01],
        ],
    }
    if path is not None:
        path.write_text(json.dumps(spec), encoding="utf-8")
    return spec


class TestMcpV2:
    def test_tools_schema_lists_all_12_tools(self):
        names = {t["name"] for t in mcp.TOOLS}
        assert names == {
            "read_pages",
            "find_quote",
            "annotate",
            "parse_ir",
            "extract_tables",
            "extract_verified",
            "verify_proof_bundle",
            "build_dependency_graph",
            "resolve_corpus",
            "reconcile_corpus_tables",
            "verify_corpus_proof_bundle",
            "certify_claims",
        }
        assert len(mcp.TOOLS) == 12
        certify_tool = next(t for t in mcp.TOOLS if t["name"] == "certify_claims")
        assert certify_tool["inputSchema"]["required"] == ["paths"]
        for t in mcp.TOOLS:
            assert t["inputSchema"]["type"] == "object"

    def test_stdio_serve_initialize_list_and_call(self, tmp_path: Path, monkeypatch):
        pdf = _make_pdf(tmp_path / "sample.pdf")
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "read_pages", "arguments": {"path": str(pdf), "pages": [1]}}},
            {"jsonrpc": "2.0", "id": 4, "method": "ping", "params": {}},
        ]
        stdin = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
        stdout = io.StringIO()
        monkeypatch.setattr(mcp.sys, "stdin", stdin)
        monkeypatch.setattr(mcp.sys, "stdout", stdout)
        mcp.serve()

        replies = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
        assert [r["id"] for r in replies] == [1, 2, 3, 4]
        assert replies[0]["result"]["serverInfo"] == {"name": "qleric", "version": "2.0.0"}
        assert len(replies[1]["result"]["tools"]) == 12
        payload = json.loads(replies[2]["result"]["content"][0]["text"])
        assert payload["format"] == "PDF"
        assert [p["number"] for p in payload["pages"]] == [1]
        assert "INV-2026-88" in payload["pages"][0]["text"]
        assert "unknown method" in replies[3]["error"]["message"]

    def test_legacy_3_tools_and_formats(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "legacy.pdf")
        html = _make_html(tmp_path / "legacy.html")
        txt = _make_txt(tmp_path / "legacy.txt")
        docx_p = _make_docx(tmp_path / "legacy.docx")

        for p, want_fmt in [(pdf, "PDF"), (html, "HTML"), (txt, "TXT"), (docx_p, "DOCX")]:
            res = mcp.call("read_pages", {"path": str(p)})
            assert res["format"] == want_fmt
            assert len(res["pages"]) >= 1

        hit = mcp.call("find_quote", {"path": str(pdf), "verbatim": "INV-2026-88"})
        assert hit["found"] is True
        assert hit["page_number"] == 1
        assert hit.get("bbox")
        miss = mcp.call("find_quote", {"path": str(pdf), "verbatim": "DOES_NOT_EXIST_999"})
        assert miss == {"found": False}

        ann = mcp.call("annotate", {
            "path": str(pdf),
            "hits": [{"page_number": 1, "quote": "INV-2026-88"}],
        })
        assert ann["hits"] == 1
        assert Path(ann["output"]).exists()

    def test_parse_ir_and_extract_tables(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "ir.pdf")
        html = _make_html(tmp_path / "ir.html")

        ir_full = mcp.call("parse_ir", {"path": str(pdf)})
        assert ir_full["format"] == "PDF"
        assert ir_full["page_count"] == 2
        assert any(n["page_number"] == 2 for n in ir_full["nodes"])

        ir_p1 = mcp.call("parse_ir", {"path": str(pdf), "pages": [1]})
        assert ir_p1["nodes"]
        assert all(n["page_number"] == 1 for n in ir_p1["nodes"])

        md = mcp.call("parse_ir", {"path": str(pdf), "format": "markdown", "citations": True})
        assert "[p.1" in md["markdown"]
        md_p2 = mcp.call("parse_ir", {"path": str(pdf), "format": "markdown", "pages": [2], "citations": False})
        assert "Delaware" in md_p2["markdown"]
        assert "INV-2026-88" not in md_p2["markdown"]

        tbl_html = mcp.call("extract_tables", {"path": str(html)})
        assert tbl_html["format"] == "HTML"
        assert tbl_html["count"] >= 1
        tbl_pdf_p2 = mcp.call("extract_tables", {"path": str(pdf), "pages": [2]})
        assert tbl_pdf_p2["count"] == 0

    def test_extract_verified_verify_proof_and_graph(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "verify.pdf")
        schema_path = tmp_path / "schema.json"
        _invoice_schema(schema_path)

        res = mcp.call("extract_verified", {
            "path": str(pdf),
            "schema": str(schema_path),
            "reconcile": True,
            "include_proof": True,
        })
        assert res["meta"]["cost"]["cost_usd"] == 0.0
        assert res["fields"]["invoice_number"]["value"] == "INV-2026-88"
        assert res["fields"]["invoice_number"]["grounded"] is True
        assert res["meta"]["decision"] in ("VERIFIED", "VERIFIED_FAST")
        assert "proof" in res

        # max_chars truncation + export_proof_path + doc_path/bundle_path aliases
        md_trim = mcp.call("parse_ir", {"path": str(pdf), "format": "markdown", "max_chars": 20})
        assert len(md_trim["markdown"]) <= 20

        exp_path = tmp_path / "exported_proof.json"
        res_full = mcp.call("extract_verified", {
            "path": str(pdf),
            "schema": {**_invoice_schema(), "policy": {"coverage": "full", "reconcile": True}},
            "export_proof_path": str(exp_path),
        })
        assert res_full["meta"]["coverage"]["mode"] == "full"
        assert res_full["meta"]["cost"]["cost_usd"] == 0.0
        assert res_full["proof_path"] == str(exp_path) and exp_path.exists()
        assert mcp.call("verify_proof_bundle", {
            "doc_path": str(pdf), "bundle_path": str(exp_path),
        })["ok"] is True

        with pytest.raises(ValueError):
            mcp.call("extract_verified", {"path": str(pdf), "pack": "invoice", "coverage": "exhaustive"})

        ver_ok = mcp.call("verify_proof_bundle", {"path": str(pdf), "bundle": res["proof"]})
        assert ver_ok["ok"] is True

        tampered = copy.deepcopy(res["proof"])
        tampered["fields"]["invoice_number"]["value"] = "INV-TAMPERED-00"
        ver_bad = mcp.call("verify_proof_bundle", {"path": str(pdf), "bundle": tampered})
        assert ver_bad["ok"] is False

        graph = mcp.call("build_dependency_graph", {"path": str(pdf), "include_outgoing": True})
        assert graph["total_sections"] >= 2
        assert graph["edges_count"] >= 1
        assert any(g["ref_kind"] == "schedule" for g in graph["external_gaps"])
        assert "outgoing" in graph

    def test_resolve_verify_corpus_tools(self, tmp_path: Path):
        b = tmp_path / "cb_base.txt"
        a = tmp_path / "cb_amd1.txt"
        b.write_text("Master Agreement\nMonthly Fee: $1,000.00\n", encoding="utf-8")
        a.write_text("FIRST AMENDMENT\nDated Jun 1, 2024\nMonthly Fee: $1,250.00\n", encoding="utf-8")
        schema = {"schema_version": "1.0", "domain_id": "t", "fields": [{"name": "monthly_fee", "type": "money", "anchors": ["Monthly Fee"]}]}
        sp = tmp_path / "cs.json"
        sp.write_text(json.dumps(schema), encoding="utf-8")
        out = mcp.call("resolve_corpus", {"paths": [str(b), str(a)], "roles": ["base", "amend"], "schema": str(sp), "coverage": "full", "reconcile": True, "include_proof": True})
        assert "1,250" in str(out["fields"]["monthly_fee"]["value"])
        assert mcp.call("verify_corpus_proof_bundle", {"paths": [str(b), str(a)], "bundle": out["proof"]})["ok"] is True
        tamp = copy.deepcopy(out["proof"])
        tamp["corpus_sha256"] = "f" * 64
        assert mcp.call("verify_corpus_proof_bundle", {"paths": [str(b), str(a)], "bundle": tamp})["ok"] is False
        assert "decision" in mcp.call("reconcile_corpus_tables", {"paths": [str(b), str(a)]})
        vis = mcp.call("extract_verified", {"path": str(b), "schema": str(sp), "visual": False})
        assert vis["fields"]["monthly_fee"]["grounded"] is True


class TestCliV2:
    def test_smoke_succeeds(self):
        assert cli.main(["--smoke"]) == 0

    def test_legacy_invocation_and_model_override(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "cli_legacy.pdf")
        out_json = tmp_path / "legacy_out.json"
        prev_model = os.environ.get("MODEL")
        rc = cli.main([
            str(pdf),
            "--pack", "invoice",
            "--annotate",
            "--model", "qleric-test-model",
            "-o", str(out_json),
        ])
        assert rc == 0
        assert os.environ.get("MODEL") == prev_model
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["meta"]["cost"]["cost_usd"] == 0.0
        assert (tmp_path / "legacy_out.annotated.pdf").exists()

    def test_extract_verify_ir_tables_subcommands(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "cli_v2.pdf")
        html = _make_html(tmp_path / "cli_v2.html")
        txt = _make_txt(tmp_path / "cli_v2.txt")
        docx_p = _make_docx(tmp_path / "cli_v2.docx")
        schema_path = tmp_path / "schema.json"
        _invoice_schema(schema_path)

        out_json = tmp_path / "extract.json"
        proof_json = tmp_path / "proof.json"
        ir_json = tmp_path / "ir.json"
        tables_json = tmp_path / "tables.json"

        rc = cli.main([
            "extract", str(pdf),
            "--schema", str(schema_path),
            "--keyless",
            "--reconcile",
            "--coverage", "fast",
            "--min-confidence", "low",
            "--max-cost", "0.05",
            "--proof", str(proof_json),
            "--ir", str(ir_json),
            "--tables", str(tables_json),
            "-o", str(out_json),
        ])
        assert rc == 0
        extracted = json.loads(out_json.read_text(encoding="utf-8"))
        assert extracted["fields"]["total_due"]["grounded"] is True
        assert "1,080.00" in str(extracted["fields"]["total_due"]["value"])
        assert proof_json.exists()
        assert json.loads(ir_json.read_text(encoding="utf-8"))["page_count"] == 2
        assert isinstance(json.loads(tables_json.read_text(encoding="utf-8")), list)

        # verify exit codes: 0 clean (both orders), 1 failed proof, 2 bad input
        verify_out = tmp_path / "verify_ok.json"
        assert cli.main(["verify", str(pdf), str(proof_json), "-o", str(verify_out)]) == 0
        assert json.loads(verify_out.read_text(encoding="utf-8"))["ok"] is True
        assert cli.main(["verify", str(proof_json), str(pdf)]) == 0

        # Schema policy inheritance + explicit override + coverage=full + invalid choices
        pol_schema = tmp_path / "pol_schema.json"
        pol_schema.write_text(
            json.dumps({**_invoice_schema(), "policy": {"coverage": "full", "reconcile": True}}),
            encoding="utf-8",
        )
        pol_out = tmp_path / "pol_out.json"
        assert cli.main(["extract", str(pdf), "--schema", str(pol_schema), "--keyless", "-o", str(pol_out)]) == 0
        pol_data = json.loads(pol_out.read_text(encoding="utf-8"))
        assert pol_data["meta"]["coverage"]["mode"] == "full"
        assert pol_data["meta"]["cost"]["cost_usd"] == 0.0

        ovr_out = tmp_path / "ovr_out.json"
        assert cli.main([
            "extract", str(pdf), "--schema", str(pol_schema),
            "--keyless", "--coverage", "fast", "-o", str(ovr_out),
        ]) == 0
        assert json.loads(ovr_out.read_text(encoding="utf-8"))["meta"]["coverage"]["mode"] == "fast"
        with pytest.raises(SystemExit):
            cli.main(["extract", str(pdf), "--coverage", "exhaustive"])
        with pytest.raises(SystemExit):
            cli.main(["extract", str(pdf), "--min-confidence", "medium"])

        tampered = json.loads(proof_json.read_text(encoding="utf-8"))
        tampered["fields"]["total_due"]["value"] = 999999.0
        bad_proof = tmp_path / "bad_proof.json"
        bad_proof.write_text(json.dumps(tampered), encoding="utf-8")
        assert cli.main(["verify", str(pdf), str(bad_proof)]) == 1
        assert cli.main(["verify", str(tmp_path / "missing.pdf"), str(proof_json)]) == 2

        # ir + tables across multiple formats
        md_out = tmp_path / "doc.md"
        assert cli.main(["ir", str(html), "--markdown", "--no-citations", "-o", str(md_out)]) == 0
        assert "Invoice Details" in md_out.read_text(encoding="utf-8")
        assert "[p." not in md_out.read_text(encoding="utf-8")

        html_tbl = tmp_path / "html_tbl.json"
        assert cli.main(["tables", str(html), "-o", str(html_tbl)]) == 0
        assert len(json.loads(html_tbl.read_text(encoding="utf-8"))) >= 1

        for p in (txt, docx_p):
            out_p = tmp_path / f"{p.stem}.json"
            assert cli.main(["extract", str(p), "--schema", str(schema_path), "--keyless", "-o", str(out_p)]) == 0
            assert json.loads(out_p.read_text(encoding="utf-8"))["meta"]["cost"]["cost_usd"] == 0.0

    def test_resolve_verify_corpus_exit_codes(self, tmp_path: Path):
        b = tmp_path / "cc_base.txt"
        a = tmp_path / "cc_amd1.txt"
        b.write_text("Master Agreement\nMonthly Fee: $1,000.00\n", encoding="utf-8")
        a.write_text("FIRST AMENDMENT\nDated Jun 1, 2024\nMonthly Fee: $1,250.00\n", encoding="utf-8")
        schema = {"schema_version": "1.0", "domain_id": "t", "fields": [{"name": "monthly_fee", "type": "money", "anchors": ["Monthly Fee"]}]}
        sp = tmp_path / "cs.json"
        sp.write_text(json.dumps(schema), encoding="utf-8")
        out_p, proof_p = tmp_path / "c_out.json", tmp_path / "c_proof.json"
        assert cli.main(["resolve", str(b), str(a), "--schema", str(sp), "--roles", "base", "amend", "--coverage", "full", "--reconcile", "--proof", str(proof_p), "-o", str(out_p)]) == 0
        assert "1,250" in str(json.loads(out_p.read_text(encoding="utf-8"))["fields"]["monthly_fee"]["value"])
        assert cli.main(["verify-corpus", str(proof_p), str(b), str(a)]) == 0
        tamp = json.loads(proof_p.read_text(encoding="utf-8"))
        tamp["corpus_sha256"] = "f" * 64
        bad_p = tmp_path / "c_bad.json"
        bad_p.write_text(json.dumps(tamp), encoding="utf-8")
        assert cli.main(["verify-corpus", str(bad_p), str(b), str(a)]) == 1
        voff, von = tmp_path / "voff.json", tmp_path / "von.json"
        assert cli.main(["extract", str(b), "--schema", str(sp), "--keyless", "-o", str(voff)]) == 0
        assert cli.main(["extract", str(b), "--schema", str(sp), "--keyless", "--visual", "-o", str(von)]) == 0
        assert json.loads(von.read_text(encoding="utf-8"))["meta"]["cost"]["cost_usd"] == 0.0


class TestHttpApiV2:
    def test_health_and_multi_format_analyze(self, tmp_path: Path):
        pdf = _make_pdf(tmp_path / "api.pdf")
        html = _make_html(tmp_path / "api.html")
        txt = _make_txt(tmp_path / "api.txt")
        docx_p = _make_docx(tmp_path / "api.docx")
        schema_str = json.dumps(_invoice_schema())

        client = api_module.app.test_client()
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.get_json()
        assert hd["version"] == "2.0.0"
        assert {"financial", "invoice", "contract", "pii", "resume"} <= set(hd["packs"])
        assert {"pdf", "docx", "html", "txt"} <= set(hd["formats"])

        for fpath in (pdf, html, txt, docx_p):
            r = client.post("/analyze", data={
                "file": (fpath.open("rb"), fpath.name),
                "schema": schema_str,
                "reconcile": "true",
                "proof": "true",
                "annotate": "true" if fpath.suffix == ".pdf" else "false",
            }, content_type="multipart/form-data")
            assert r.status_code == 200
            body = r.get_json()
            assert body["meta"]["cost"]["cost_usd"] == 0.0
            assert body["fields"]["invoice_number"]["grounded"] is True
            assert "proof" in body
            if fpath.suffix == ".pdf":
                assert "annotated_pdf_base64" in body

        # financial pack route check
        r_fin = client.post("/analyze", data={
            "file": (pdf.open("rb"), "api.pdf"),
            "pack": "financial",
        }, content_type="multipart/form-data")
        assert r_fin.status_code == 200

    def test_verify_ir_tables_and_auth(self, tmp_path: Path, monkeypatch):
        pdf = _make_pdf(tmp_path / "api_v.pdf")
        html = _make_html(tmp_path / "api_v.html")
        schema_str = json.dumps(_invoice_schema())
        client = api_module.app.test_client()

        r_ext = client.post("/analyze", data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "schema": schema_str,
            "proof": "true",
        }, content_type="multipart/form-data")
        bundle = r_ext.get_json()["proof"]

        r_ver_ok = client.post("/verify", data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "proof": json.dumps(bundle),
        }, content_type="multipart/form-data")
        assert r_ver_ok.status_code == 200
        assert r_ver_ok.get_json()["ok"] is True

        tampered = copy.deepcopy(bundle)
        tampered["fields"]["invoice_number"]["value"] = "INV-FAKE"
        r_ver_bad = client.post("/verify", data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "proof": (io.BytesIO(json.dumps(tampered).encode("utf-8")), "proof.json"),
        }, content_type="multipart/form-data")
        assert r_ver_bad.status_code == 200
        assert r_ver_bad.get_json()["ok"] is False

        r_ir = client.post("/ir", data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "format": "markdown",
            "citations": "true",
        }, content_type="multipart/form-data")
        assert r_ir.status_code == 200
        assert "[p.1" in r_ir.get_json()["markdown"]

        r_tbl = client.post("/tables", data={
            "file": (html.open("rb"), "api_v.html"),
        }, content_type="multipart/form-data")
        assert r_tbl.status_code == 200
        assert r_tbl.get_json()["count"] >= 1

        # Auth + error status codes
        monkeypatch.setenv("API_TOKEN", "tok-leg20")
        for ep in ("/analyze", "/verify", "/ir", "/tables"):
            assert client.post(ep).status_code == 401

        hdr = {"Authorization": "Bearer tok-leg20"}
        assert client.post("/analyze", headers=hdr, data={
            "file": (io.BytesIO(b"x"), "bad.xyz"),
        }, content_type="multipart/form-data").status_code == 400
        # coverage=full, policy preservation, and invalid coverage/min_confidence 400 checks
        pol_schema_str = json.dumps({**_invoice_schema(), "policy": {"coverage": "full", "reconcile": True}})
        r_pol = client.post("/analyze", headers=hdr, data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "schema": pol_schema_str,
        }, content_type="multipart/form-data")
        assert r_pol.status_code == 200
        assert r_pol.get_json()["meta"]["coverage"]["mode"] == "full"

        r_ovr = client.post("/analyze", headers=hdr, data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "schema": pol_schema_str,
            "coverage": "fast",
        }, content_type="multipart/form-data")
        assert r_ovr.status_code == 200
        assert r_ovr.get_json()["meta"]["coverage"]["mode"] == "fast"

        assert client.post("/analyze", headers=hdr, data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "coverage": "exhaustive",
        }, content_type="multipart/form-data").status_code == 400
        assert client.post("/analyze", headers=hdr, data={
            "file": (pdf.open("rb"), "api_v.pdf"),
            "min_confidence": "medium",
        }, content_type="multipart/form-data").status_code == 400
        assert client.post("/verify", headers=hdr, data={
            "file": (pdf.open("rb"), "api_v.pdf"),
        }, content_type="multipart/form-data").status_code == 400

    def test_resolve_verify_corpus_endpoints(self, tmp_path: Path, monkeypatch):
        b = tmp_path / "ca_base.txt"
        a = tmp_path / "ca_amd1.txt"
        b.write_text("Master Agreement\nMonthly Fee: $1,000.00\n", encoding="utf-8")
        a.write_text("FIRST AMENDMENT\nDated Jun 1, 2024\nMonthly Fee: $1,250.00\n", encoding="utf-8")
        schema_str = json.dumps({"schema_version": "1.0", "domain_id": "t", "fields": [{"name": "monthly_fee", "type": "money", "anchors": ["Monthly Fee"]}]})
        client = api_module.app.test_client()
        r = client.post("/resolve", data={"files": [(b.open("rb"), b.name), (a.open("rb"), a.name)], "schema": schema_str, "coverage": "full", "reconcile": "true", "corpus_proof": "true"}, content_type="multipart/form-data")
        assert r.status_code == 200
        body = r.get_json()
        assert "1,250" in str(body["fields"]["monthly_fee"]["value"])
        rv = client.post("/verify-corpus", data={"files": [(b.open("rb"), b.name), (a.open("rb"), a.name)], "proof": json.dumps(body["corpus_proof"])}, content_type="multipart/form-data")
        assert rv.status_code == 200 and rv.get_json()["ok"] is True
        tamp = copy.deepcopy(body["corpus_proof"])
        tamp["corpus_sha256"] = "f" * 64
        rt = client.post("/verify-corpus", data={"files": [(b.open("rb"), b.name), (a.open("rb"), a.name)], "proof": json.dumps(tamp)}, content_type="multipart/form-data")
        assert rt.status_code == 200 and rt.get_json()["ok"] is False
        rv0 = client.post("/analyze", data={"file": (b.open("rb"), b.name), "schema": schema_str, "visual": "false"}, content_type="multipart/form-data")
        assert rv0.status_code == 200 and rv0.get_json()["meta"]["cost"]["cost_usd"] == 0.0
        monkeypatch.setenv("API_TOKEN", "tok-leg20c")
        assert client.post("/resolve").status_code == 401
        assert client.post("/verify-corpus").status_code == 401


class TestCertifyEntrypointStrikethrough:
    def test_cli_mcp_api_detect_vector_strikethrough(self, tmp_path: Path, capsys):
        doc = fitz.open()
        pg = doc.new_page()
        pg.insert_text((72, 100), "Old price $100 per unit")
        pg.insert_text((72, 130), "New price $200 per unit")
        for w in pg.get_text("words"):
            if "$100" in w[4]:
                _, y0, _, y1 = w[:4]
                pg.draw_line((70, 0.5 * (y0 + y1)), (250, 0.5 * (y0 + y1)), width=1.0)
                break
        raw = doc.tobytes()
        doc.close()
        pdf = tmp_path / "struck.pdf"
        pdf.write_bytes(raw)
        claims = [{"claim_id": "c", "field": "price", "value": "$100",
                   "verbatim": "Old price $100 per unit"}]
        claims_path = tmp_path / "claims.json"
        claims_path.write_text(json.dumps(claims), encoding="utf-8")

        assert cli.main(["certify", str(claims_path), str(pdf)]) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["results"][0]["code"] == "REJECTED_STRUCK_TEXT"

        rep = mcp.call("certify_claims", {"paths": [str(pdf)], "claims": claims})
        assert rep["results"][0]["code"] == "REJECTED_STRUCK_TEXT"
        rep2 = mcp.call("certify_claims", {"paths": [str(pdf)], "claims_path": str(claims_path)})
        assert rep2["results"][0]["code"] == "REJECTED_STRUCK_TEXT"

        client = api_module.app.test_client()
        r = client.post("/certify", data={
            "files": (io.BytesIO(raw), "struck.pdf"),
            "claims": json.dumps(claims),
        }, content_type="multipart/form-data")
        assert r.status_code == 200
        assert r.get_json()["results"][0]["code"] == "REJECTED_STRUCK_TEXT"
