"""Leg 20 benchmark suite (AGENT_SURFACE_SUITE): MCP v2, CLI v2, and HTTP API v2 parity at $0.

Run: python3 -u evals/eval_leg20.py
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import docx as python_docx
import fitz

import api as api_module
from qleric import cli, mcp
from qleric.schema import compile_schema

SCHEMA_SPEC = {
    "schema_version": "1.0",
    "domain_id": "leg20_eval_invoice",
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

CORPUS_SCHEMA = {
    "schema_version": "1.0",
    "domain_id": "leg20_eval_corpus_fee",
    "fields": [
        {"name": "monthly_fee", "type": "money", "anchors": ["Monthly Fee"]},
    ],
}


def _render_fixtures(root: Path) -> list[dict]:
    samples: list[dict] = []
    for idx in range(6):
        inv_id = f"INV-2026-{100 + idx}"
        sub = 500 + idx * 100
        tax = 50 + idx * 10
        tot = sub + tax
        lines = [
            f"1. Commercial Invoice #{idx + 1}",
            f"Invoice Number: {inv_id}",
            f"Subtotal: ${sub:,.2f}",
            f"Tax: ${tax:,.2f}",
            f"Total Due: ${tot:,.2f}",
            "",
            "2. Governing Terms",
            "Notwithstanding Section 1, Net 30 applies except as provided in Schedule A.",
        ]

        # PDF
        pdf_p = root / f"doc_{idx}.pdf"
        d = fitz.open()
        p = d.new_page()
        y = 60
        for ln in lines:
            if ln:
                p.insert_text((50, y), ln, fontsize=11)
            y += 18
        rx, ry = 50, y + 6
        cols = [180, 120, 120]
        rows = [["Item", "Qty", "Amount"], ["Service Unit", "1", f"${tot:,.2f}"]]
        for r_i, row in enumerate(rows):
            cx = rx
            for c_i, cell in enumerate(row):
                p.draw_rect(fitz.Rect(cx, ry + r_i * 22, cx + cols[c_i], ry + (r_i + 1) * 22))
                p.insert_text((cx + 6, ry + r_i * 22 + 15), cell, fontsize=10)
                cx += cols[c_i]
        d.save(str(pdf_p))
        d.close()

        # HTML
        html_p = root / f"doc_{idx}.html"
        html_p.write_text(
            "<html><body><h1>1. Invoice</h1>"
            f"<p>Invoice Number: {inv_id}</p>"
            f"<p>Subtotal: ${sub:,.2f}</p>"
            f"<p>Tax: ${tax:,.2f}</p>"
            f"<p>Total Due: ${tot:,.2f}</p>"
            f"<table><tr><th>Item</th><th>Amount</th></tr><tr><td>Plan</td><td>${tot:,.2f}</td></tr></table>"
            "<p>Notwithstanding Section 1, Schedule A governs delivery.</p>"
            "</body></html>",
            encoding="utf-8",
        )

        # DOCX
        docx_p = root / f"doc_{idx}.docx"
        dd = python_docx.Document()
        for ln in lines:
            if ln:
                dd.add_paragraph(ln)
        t = dd.add_table(rows=2, cols=2)
        t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Item", "Amount"
        t.rows[1].cells[0].text, t.rows[1].cells[1].text = "Plan", f"${tot:,.2f}"
        dd.save(str(docx_p))

        # TXT
        txt_p = root / f"doc_{idx}.txt"
        txt_p.write_text("\n".join(lines), encoding="utf-8")

        for fmt, fp in (("pdf", pdf_p), ("html", html_p), ("docx", docx_p), ("txt", txt_p)):
            samples.append({"format": fmt, "path": fp, "inv_id": inv_id, "tot": f"{tot:,.2f}"})
    return samples


def run_eval() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        schema_p = root / "schema.json"
        schema_p.write_text(json.dumps(SCHEMA_SPEC), encoding="utf-8")
        compile_schema(SCHEMA_SPEC)
        samples = _render_fixtures(root)  # 24 docs across 4 formats

        mcp_tools_ok: set[str] = set()
        fg = 0
        false_cert = 0
        tamper_rejected = 0
        tamper_total = 0
        surface_hits = 0
        surface_total = 0
        client = api_module.app.test_client()

        # Verify health v2
        h = client.get("/health")
        assert h.status_code == 200 and h.get_json().get("version") == "2.0.0"

        for i, s in enumerate(samples):
            fp: Path = s["path"]
            inv_id = s["inv_id"]
            fmt = s["format"]

            # 1. MCP surface across all 24 docs
            rp = mcp.call("read_pages", {"path": str(fp)})
            if rp.get("pages"):
                mcp_tools_ok.add("read_pages")
            fq = mcp.call("find_quote", {"path": str(fp), "verbatim": inv_id})
            if fq.get("found"):
                mcp_tools_ok.add("find_quote")
            ir_r = mcp.call("parse_ir", {"path": str(fp), "format": "json"})
            if ir_r.get("nodes"):
                mcp_tools_ok.add("parse_ir")
            if fmt in ("pdf", "html", "docx"):
                tb = mcp.call("extract_tables", {"path": str(fp)})
                if tb.get("count", 0) >= 1:
                    mcp_tools_ok.add("extract_tables")
            gr = mcp.call("build_dependency_graph", {"path": str(fp)})
            if gr.get("edges_count", 0) >= 1 or gr.get("external_gaps"):
                mcp_tools_ok.add("build_dependency_graph")
            cov_mode = "full" if (i % 2 == 1) else "fast"
            ext_m = mcp.call("extract_verified", {
                "path": str(fp),
                "schema": str(schema_p),
                "coverage": cov_mode,
                "reconcile": True,
                "include_proof": True,
            })
            assert ext_m["meta"]["coverage"]["mode"] == cov_mode
            mcp_tools_ok.add("extract_verified")
            surface_total += 1
            f_inv = ext_m["fields"]["invoice_number"]
            if f_inv.get("grounded") and f_inv.get("value") == inv_id:
                surface_hits += 1
            elif f_inv.get("grounded"):
                fg += 1

            ver_ok = mcp.call("verify_proof_bundle", {"path": str(fp), "bundle": ext_m["proof"]})
            if ver_ok.get("ok"):
                mcp_tools_ok.add("verify_proof_bundle")
            else:
                false_cert += 1

            tampered = copy.deepcopy(ext_m["proof"])
            tampered["fields"]["invoice_number"]["value"] = "INV-TAMPERED"
            ver_bad = mcp.call("verify_proof_bundle", {"path": str(fp), "bundle": tampered})
            tamper_total += 1
            if not ver_bad.get("ok"):
                tamper_rejected += 1
            else:
                false_cert += 1

            if fmt == "pdf" and i == 0:
                ann = mcp.call("annotate", {
                    "path": str(fp),
                    "hits": [{"page_number": 1, "quote": inv_id}],
                })
                if Path(ann["output"]).exists():
                    mcp_tools_ok.add("annotate")

            # 2. CLI v2 parity across all 24 docs
            cli_out = root / f"cli_{i}.json"
            cli_proof = root / f"cli_proof_{i}.json"
            rc_ext = cli.main([
                "extract", str(fp),
                "--schema", str(schema_p),
                "--keyless", "--reconcile",
                "--coverage", cov_mode,
                "--proof", str(cli_proof),
                "-o", str(cli_out),
            ])
            surface_total += 1
            cli_data = json.loads(cli_out.read_text(encoding="utf-8"))
            if cli_data["meta"]["cost"]["cost_usd"] != 0:
                false_cert += 1
            if rc_ext == 0 and cli_data["fields"]["invoice_number"].get("value") == inv_id:
                surface_hits += 1
            elif cli_data["fields"]["invoice_number"].get("grounded"):
                fg += 1
            tamper_total += 1
            rc_v_ok = cli.main(["verify", str(fp), str(cli_proof), "-o", str(root / f"v_{i}.json")])
            if rc_v_ok != 0:
                false_cert += 1
            tamp_p = root / f"tamp_{i}.json"
            tamp_p.write_text(json.dumps(tampered), encoding="utf-8")
            if cli.main(["verify", str(fp), str(tamp_p), "-o", str(root / f"vt_{i}.json")]) == 1:
                tamper_rejected += 1
            else:
                false_cert += 1

            # 3. HTTP API v2 parity across all 24 docs
            r_api = client.post("/analyze", data={
                "file": (fp.open("rb"), fp.name),
                "schema": json.dumps(SCHEMA_SPEC),
                "coverage": cov_mode,
                "reconcile": "true",
                "proof": "true",
            }, content_type="multipart/form-data")
            surface_total += 1
            api_data = r_api.get_json()
            if r_api.status_code == 200 and api_data["fields"]["invoice_number"].get("value") == inv_id:
                surface_hits += 1
            elif r_api.status_code == 200 and api_data["fields"]["invoice_number"].get("grounded"):
                fg += 1

            r_ver_t = client.post("/verify", data={
                "file": (fp.open("rb"), fp.name),
                "proof": json.dumps(tampered),
            }, content_type="multipart/form-data")
            tamper_total += 1
            if r_ver_t.status_code == 200 and r_ver_t.get_json().get("ok") is False:
                tamper_rejected += 1
            else:
                false_cert += 1

        # v2.1 multi-doc deal-room parity: 4 corpora x 3 surfaces ($0)
        import re as _re
        corpus_schema_p = root / "corpus_schema.json"
        corpus_schema_p.write_text(json.dumps(CORPUS_SCHEMA), encoding="utf-8")
        for k in range(4):
            v0, v1, v2 = 1000 + k * 50, 1250 + k * 50, 1500 + k * 50
            want_digits = f"{v2}00"
            cbase = root / f"c{k}_base.txt"
            camd1 = root / f"c{k}_amd1.txt"
            camd2 = root / f"c{k}_amd2.txt"
            cbase.write_text(f"Master Agreement #{k}\nDated Jan 10, 2024\nMonthly Fee: ${v0:,}.00\n", encoding="utf-8")
            camd1.write_text(f"FIRST AMENDMENT\nDated Jun 1, 2024\nMonthly Fee: ${v1:,}.00\n", encoding="utf-8")
            camd2.write_text(f"SECOND AMENDMENT\nDated Nov 1, 2024\nMonthly Fee: ${v2:,}.00\n", encoding="utf-8")
            cpaths = [str(cbase), str(camd1), str(camd2)]
            croles = ["base", "amend", "amend"]

            def _fee_ok(val):
                return val is not None and _re.sub(r"\D", "", str(val)) == want_digits

            # MCP resolve_corpus + verify_corpus_proof_bundle + tamper
            m_res = mcp.call("resolve_corpus", {"paths": cpaths, "roles": croles, "schema": str(corpus_schema_p), "coverage": "full", "reconcile": True, "include_proof": True})
            mcp_tools_ok.add("resolve_corpus")
            surface_total += 1
            m_fee = (m_res.get("fields") or {}).get("monthly_fee") or {}
            if m_fee.get("grounded") and _fee_ok(m_fee.get("value")):
                surface_hits += 1
            elif m_fee.get("grounded"):
                fg += 1
            m_ver = mcp.call("verify_corpus_proof_bundle", {"paths": cpaths, "bundle": m_res["proof"]})
            if m_ver.get("ok"):
                mcp_tools_ok.add("verify_corpus_proof_bundle")
            else:
                false_cert += 1
            m_tamp = copy.deepcopy(m_res["proof"])
            m_tamp["corpus_sha256"] = "f" * 64
            tamper_total += 1
            if not mcp.call("verify_corpus_proof_bundle", {"paths": cpaths, "bundle": m_tamp}).get("ok"):
                tamper_rejected += 1
            else:
                false_cert += 1
            m_rec = mcp.call("reconcile_corpus_tables", {"paths": cpaths, "roles": croles})
            if isinstance(m_rec, dict) and "decision" in m_rec:
                mcp_tools_ok.add("reconcile_corpus_tables")

            # CLI resolve --proof + verify-corpus + tampered exit codes
            cli_c_out, cli_c_proof = root / f"cc_{k}.json", root / f"cc_proof_{k}.json"
            rc_res = cli.main(["resolve", *cpaths, "--schema", str(corpus_schema_p), "--roles", *croles, "--coverage", "full", "--reconcile", "--proof", str(cli_c_proof), "-o", str(cli_c_out)])
            surface_total += 1
            cli_c = json.loads(cli_c_out.read_text(encoding="utf-8"))
            c_fee = cli_c["fields"]["monthly_fee"]
            if rc_res == 0 and c_fee.get("grounded") and _fee_ok(c_fee.get("value")):
                surface_hits += 1
            elif c_fee.get("grounded"):
                fg += 1
            if cli.main(["verify-corpus", str(cli_c_proof), *cpaths, "-o", str(root / f"cv_{k}.json")]) != 0:
                false_cert += 1
            tamper_total += 1
            tamp_c = root / f"ctamp_{k}.json"
            tamp_c.write_text(json.dumps(m_tamp), encoding="utf-8")
            if cli.main(["verify-corpus", str(tamp_c), *cpaths, "-o", str(root / f"cvt_{k}.json")]) == 1:
                tamper_rejected += 1
            else:
                false_cert += 1

            # HTTP API /resolve + /verify-corpus + tamper
            with cbase.open("rb") as f0, camd1.open("rb") as f1, camd2.open("rb") as f2:
                r_res = client.post("/resolve", data={"files": [(f0, cbase.name), (f1, camd1.name), (f2, camd2.name)], "schema": json.dumps(CORPUS_SCHEMA), "roles": json.dumps(croles), "coverage": "full", "reconcile": "true", "corpus_proof": "true"}, content_type="multipart/form-data")
            surface_total += 1
            a_res = r_res.get_json()
            a_fee = (a_res.get("fields") or {}).get("monthly_fee") or {}
            if r_res.status_code == 200 and a_fee.get("grounded") and _fee_ok(a_fee.get("value")):
                surface_hits += 1
            elif r_res.status_code == 200 and a_fee.get("grounded"):
                fg += 1
            with cbase.open("rb") as f0, camd1.open("rb") as f1, camd2.open("rb") as f2:
                r_vok = client.post("/verify-corpus", data={"files": [(f0, cbase.name), (f1, camd1.name), (f2, camd2.name)], "proof": json.dumps(a_res["corpus_proof"])}, content_type="multipart/form-data")
            if not (r_vok.status_code == 200 and r_vok.get_json().get("ok") is True):
                false_cert += 1
            tamper_total += 1
            with cbase.open("rb") as f0, camd1.open("rb") as f1, camd2.open("rb") as f2:
                r_vt = client.post("/verify-corpus", data={"files": [(f0, cbase.name), (f1, camd1.name), (f2, camd2.name)], "proof": json.dumps(m_tamp)}, content_type="multipart/form-data")
            if r_vt.status_code == 200 and r_vt.get_json().get("ok") is False:
                tamper_rejected += 1
            else:
                false_cert += 1

        # v2.1 certify_claims parity: grounded certifies, hallucinated rejects, all 3 surfaces ($0)
        _cdoc = root / "certify.txt"
        _cdoc.write_text(
            "Section 8 Termination Fee. The Company shall pay a termination fee of $50,000,000 upon Change of Control.\n",
            encoding="utf-8",
        )
        _c_ok = [{"claim_id": "cert-ok", "field": "fee", "value": "$50,000,000",
                  "verbatim": "The Company shall pay a termination fee of $50,000,000 upon Change of Control."}]
        _c_bad = [{"claim_id": "cert-bad", "field": "fee", "value": "x",
                   "verbatim": "The moon is made entirely of green cheese futures."}]
        _c_ok_p, _c_bad_p = root / "claims_ok.json", root / "claims_bad.json"
        _c_ok_p.write_text(json.dumps(_c_ok), encoding="utf-8")
        _c_bad_p.write_text(json.dumps(_c_bad), encoding="utf-8")
        _m_ok = mcp.call("certify_claims", {"paths": [str(_cdoc)], "claims": _c_ok})
        _m_bad = mcp.call("certify_claims", {"paths": [str(_cdoc)], "claims": _c_bad})
        if _m_ok.get("ok") is True and _m_ok.get("cost_usd") == 0.0 and _m_bad.get("ok") is False:
            mcp_tools_ok.add("certify_claims")
        for _rep, _want in ((_m_ok, True), (_m_bad, False)):
            surface_total += 1
            if _rep.get("ok") is _want and _rep.get("cost_usd") == 0.0:
                surface_hits += 1
            else:
                false_cert += 1
        for _cp, _want, _tag in ((_c_ok_p, True, "ok"), (_c_bad_p, False, "bad")):
            _cout = root / f"certify_{_tag}.json"
            _rc = cli.main(["certify", str(_cp), str(_cdoc), "-o", str(_cout)])
            surface_total += 1
            _crep = json.loads(_cout.read_text(encoding="utf-8"))
            if (_rc == 0) is _want and _crep.get("ok") is _want and _crep.get("cost_usd") == 0.0:
                surface_hits += 1
            else:
                false_cert += 1
        for _claims, _want in ((_c_ok, True), (_c_bad, False)):
            with _cdoc.open("rb") as _f:
                _r = client.post("/certify", data={"files": (_f, _cdoc.name), "claims": json.dumps(_claims)},
                                 content_type="multipart/form-data")
            surface_total += 1
            _arep = _r.get_json()
            if _r.status_code == 200 and _arep.get("ok") is _want and _arep.get("cost_usd") == 0.0:
                surface_hits += 1
            else:
                false_cert += 1
        # v2.1 --visual defaults: $0 0-diff on text docs across all surfaces
        _vdoc = root / "visual_default.txt"
        _vdoc.write_text("Invoice Number: INV-VIS-1\nSubtotal: $100.00\nTax: $10.00\nTotal Due: $110.00\n", encoding="utf-8")
        _voff, _von = root / "voff.json", root / "von.json"
        cli.main(["extract", str(_vdoc), "--schema", str(schema_p), "--keyless", "-o", str(_voff)])
        cli.main(["extract", str(_vdoc), "--schema", str(schema_p), "--keyless", "--visual", "--visual-model", "none", "--max-visual-crops", "3", "-o", str(_von)])
        _doff, _don = json.loads(_voff.read_text(encoding="utf-8")), json.loads(_von.read_text(encoding="utf-8"))
        if _doff["fields"]["invoice_number"].get("value") != _don["fields"]["invoice_number"].get("value") or _don["meta"]["cost"]["cost_usd"] != 0:
            false_cert += 1
        _moff = mcp.call("extract_verified", {"path": str(_vdoc), "schema": str(schema_p)})
        _mon = mcp.call("extract_verified", {"path": str(_vdoc), "schema": str(schema_p), "visual": True, "visual_model": "none", "max_visual_crops": 3})
        if _moff["fields"]["invoice_number"].get("value") != _mon["fields"]["invoice_number"].get("value"):
            false_cert += 1
        _ra_off = client.post("/analyze", data={"file": (_vdoc.open("rb"), _vdoc.name), "schema": json.dumps(SCHEMA_SPEC)}, content_type="multipart/form-data")
        _ra_on = client.post("/analyze", data={"file": (_vdoc.open("rb"), _vdoc.name), "schema": json.dumps(SCHEMA_SPEC), "visual": "true", "visual_model": "none"}, content_type="multipart/form-data")
        if _ra_off.get_json()["fields"]["invoice_number"].get("value") != _ra_on.get_json()["fields"]["invoice_number"].get("value"):
            false_cert += 1

        # MCP stdio JSON-RPC initialize check
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"
        )
        stdout = io.StringIO()
        orig_in, orig_out = mcp.sys.stdin, mcp.sys.stdout
        try:
            mcp.sys.stdin, mcp.sys.stdout = stdin, stdout
            mcp.serve()
        finally:
            mcp.sys.stdin, mcp.sys.stdout = orig_in, orig_out
        rpc_lines = [json.loads(ln) for ln in stdout.getvalue().strip().splitlines()]
        assert rpc_lines[0]["result"]["serverInfo"]["version"] == "2.0.0"
        assert len(rpc_lines[1]["result"]["tools"]) == 12
        assert "certify_claims" in {t["name"] for t in rpc_lines[1]["result"]["tools"]}

    elapsed = time.perf_counter() - t0
    parity = surface_hits / surface_total if surface_total else 0.0
    tamper_rate = tamper_rejected / tamper_total if tamper_total else 0.0
    print(f"=== AGENT_SURFACE_SUITE v2.1 ($0, 24 docs + 4 corpora x 3 surfaces + certify 3x2, {elapsed:.2f}s) ===")
    print(
        f"  mcp_tools={len(mcp_tools_ok)}/12 parity={surface_hits}/{surface_total} ({parity:.3f}) "
        f"tamper_reject={tamper_rejected}/{tamper_total} ({tamper_rate:.3f}) fg={fg} false_cert={false_cert}"
    )
    ok = (
        len(mcp_tools_ok) == 12
        and parity == 1.0
        and tamper_rate == 1.0
        and fg == 0
        and false_cert == 0
    )
    print(f"EXIT-CRITERION {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_eval())
