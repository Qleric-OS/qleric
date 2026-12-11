"""Leg 38 MA_DATAROOM_SHOWCASE ($0, artifacts written under artifacts/).

Assembles a real SEC-filing data room (CUAD_v1 manifest amendment chains +
long-filing PDFs + additional CUAD contracts, sha-verified where the
manifest covers them; in-repo amend/renew PDFs as sandbox fallback) at
>= 1,000 pages, runs 20 diligence predicates (party-scoped absence /
thresholded / enumeration / unique, explicit as-of dates), and exports
20 qleric-proof/v1 certificates + offline HTML reports + a
"Find a Counterexample" replay guide under artifacts/ma_dataroom_showcase/.

Verdict variety is a hard gate, not a hope: the 20 predicates span
genuine absent verdicts (room-wide ABSENT_CONDITIONAL with itemized
holes + witnesses, and a hole-free chain-scoped ABSENT_CERTIFIED),
$1M-vs-$50M threshold pairs that move units from operative hits to
BELOW_AST_THRESHOLD witnesses, and multi-doc amendment enumerations
(operative units spanning base + amendment documents). Every
absence-mode certificate additionally carries a threat_model_report
(Leg 35 mutation suite over a shadow clone of its corpus; gate must
pass on ABSENT_CERTIFIED — 0 failed declared classes — and the eval
asserts zero shadow-to-live leakage via check_isolation).
Chain-scoped predicates certify against their named agreement chain
(base + amendments) only; per-cert corpus scope is recorded in the
manifest and REPLAY.md lists the matching per-cert `qleric audit`
command.

Hard exit criteria (.agents/v4-draft.md Leg 38):
  * 20/20 certificates replay offline at $0 via `qleric audit`
    (in-process verify_cert_bundle for all 20; CLI subprocess on a
    representative subset — REPLAY.md lists the command for every cert).
  * 0 ungrounded operative claims (normalized excerpts must locate in
    their cited document; sections by >=90% token containment),
    0 unitemized holes (hole count == itemized refs),
    0 dropped near-misses (witness count == RULED_OUT_WITNESS units).
  * cost_ratio <= 0.25 on the >= 1,000pp room and empirical held-out
    counterexample rate aligned to published bounds (violations <= 5%).

Corpus construction note: txt-sourced filings are rendered to per-page
PDFs (PyMuPDF) under artifacts/.../docs/ and every doc is then loaded
through the same `_load_doc` path the CLI uses, so corpus digests replay
byte-identically. PDF-sourced filings are referenced in place under
CUAD_DIR.

Run: python3 -u evals/eval_showcase_dataroom.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qleric.certify.calibrate import audit_residual_boundary  # noqa: E402
from qleric.certify.eliminate import RULED_OUT_WITNESS, UNCERTIFIED_HOLE, partition_corpus  # noqa: E402
from qleric.certify.mutate import MUTATION_GATE_PASSED, check_isolation, mutate_corpus, run_threat_model  # noqa: E402
from qleric.certify.readers import AliasGraphReader, DeterministicParaphraseReader  # noqa: E402
from qleric.cli import _load_doc  # noqa: E402
from qleric.verify import build_cert_bundle, verify_cert_bundle, write_audit_html  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "artifacts" / "ma_dataroom_showcase"
TARGET_PAGES = 1050

_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def _slug(s: str, fallback: str) -> str:
    out = _SLUG_RE.sub("_", str(s)).strip("_")[:40]
    return out or fallback


def _chunk_txt(full: str, target: int = 3000) -> list[str]:
    pages: list[str] = []
    pos = 0
    while pos < len(full):
        end = min(len(full), pos + target)
        if end < len(full):
            nl = full.rfind("\n", pos + target // 2, end)
            if nl > pos:
                end = nl + 1
        pages.append(full[pos:end])
        pos = end
    return pages or [""]


def _write_pdf(texts: list[str], path: Path) -> None:
    import fitz
    doc = fitz.open()
    for text in texts:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(36, 36, 576, 756), text,
                            fontsize=7, fontname="helv")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()


def _assemble_room() -> tuple[list, list, str]:
    """Returns (cli_files [(doc_id, path, role)], docs_tuples, source_note)."""
    docs_dir = OUT / "docs"
    files: list[tuple[str, Path, str]] = []
    used_ids: set[str] = set()
    used_basenames: set[str] = set()
    total_pages = 0
    n = 0

    def fresh_id(base: str) -> str:
        nonlocal n
        n += 1
        cand = f"{base}_{n:02d}"
        while cand in used_ids:
            n += 1
            cand = f"{base}_{n:02d}"
        used_ids.add(cand)
        return cand

    def add_txt(doc_id_base: str, full_text: str, role: str) -> None:
        nonlocal total_pages
        texts = _chunk_txt(full_text)
        did = fresh_id(_slug(doc_id_base, "doc"))
        path = docs_dir / f"{did}.pdf"
        _write_pdf(texts, path)
        files.append((did, path, role))
        used_basenames.add(did)
        total_pages += len(texts)

    def add_pdf(doc_id_base: str, path: Path, role: str) -> None:
        nonlocal total_pages
        from qleric.ingest.api import parse
        doc = parse(path.read_bytes(), "pdf")
        did = fresh_id(_slug(doc_id_base, "doc"))
        files.append((did, path, role))
        total_pages += len(doc.pages or [])

    man_p = REPO / "evals/real_filing_audit_manifest.json"
    cuad = Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1")))
    note = ""
    try:
        if not man_p.is_file() or not cuad.is_dir():
            raise OSError(f"CUAD SKIP ({cuad} not found)")
        man = json.loads(man_p.read_text(encoding="utf-8"))

        def verified(rel: str, sha: str) -> bytes:
            raw = (cuad / rel).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == sha, f"CUAD sha mismatch {rel}"
            return raw

        for ch in man.get("amendment_chains", []):
            for dm in ch["docs"]:
                used_basenames.add(Path(dm["rel_path"]).name)
                raw = verified(dm["rel_path"], dm["sha256"])
                label = f"{ch['chain_id']}_{dm['doc_id']}"
                if dm.get("format") == "pdf":
                    p = docs_dir / f"{_slug(label, 'chain')}.pdf"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(raw)
                    add_pdf(label, p, dm.get("role") or "base")
                else:
                    add_txt(label, raw.decode("utf-8", "replace"), dm.get("role") or "base")
        for rec in man.get("long_filings", []):
            if total_pages >= TARGET_PAGES:
                break
            used_basenames.add(Path(rec["rel_path"]).name)
            verified(rec["rel_path"], rec["sha256"])  # sha gate; file read in place below
            add_pdf(f"long_{rec['doc_id']}", cuad / rec["rel_path"], "base")
        txtdir = cuad / "full_contract_txt"
        if total_pages < TARGET_PAGES and txtdir.is_dir():
            for t in sorted(txtdir.glob("*.txt")):
                if total_pages >= TARGET_PAGES:
                    break
                if t.name in used_basenames:
                    continue
                add_txt(f"extra_{t.stem[:28]}",
                        t.read_text(encoding="utf-8", errors="replace"), "filing")
        note = f"CUAD real SEC filings ({cuad})"
    except (OSError, AssertionError, KeyError, ValueError) as e:
        files, total_pages = [], 0
        note = f"CUAD SKIP ({e!r}); in-repo sample PDFs fallback"
    if total_pages < TARGET_PAGES:
        # Sandbox fallback: in-repo amend/renew sample PDFs (real filings).
        rows = (("samples/amend_corpus/amend_corpus.jsonl", ("amd_000", "amd_001", "amd_110")),
                ("samples/renew_corpus/renew_corpus.jsonl", ("rnw_000", "rnw_320")))
        for jsonl_rel, row_ids in rows:
            table = {}
            for line in (REPO / jsonl_rel).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    table[r["id"]] = r
            for rid in row_ids:
                if total_pages >= TARGET_PAGES:
                    break
                for d in table[rid]["docs"]:
                    if total_pages >= TARGET_PAGES:
                        break
                    add_pdf(f"{rid}_{d['role']}", REPO / d["pdf"], d["role"])
    # Load every doc through the CLI parser so replay digests match.
    docs_tuples = []
    for did, path, role in files:
        _data, _ext, doc = _load_doc(str(path), None, detect_strikethroughs=True)
        docs_tuples.append((did, doc, role))
    return files, docs_tuples, note


def _spec(pid: str, statement: str, mode: str, entities, scope,
          as_of: str = "2026-06-30", threshold=None) -> dict:
    s = {"predicate_id": pid, "statement": statement, "polarity_mode": mode,
         "target_entities": entities, "deontic_scope": scope, "as_of_date": as_of}
    if threshold is not None:
        s["threshold_ast"] = {"op": "gt", "args": [{"field": "amount"}, {"const": threshold}]}
    return s


# Party-scoped roster (review #3): the previous generic-"Company"
# predicates matched ~2,000 operative units each (alias-boost flood,
# review #1), collapsing every verdict to PRESENT_WITH_HOLES. Each
# predicate below names the party/concept a diligence lawyer would
# actually ask about, so operative sets are pinpoint and verdicts span
# ABSENT_CONDITIONAL / ABSENT_CERTIFIED / PRESENT[_WITH_HOLES].
# Chain-scoped entries certify against their named agreement chain
# (base + amendments) only — that scoping is recorded per cert.
def _pred(spec: dict, scope: str = "room") -> tuple[dict, str]:
    return spec, scope


PREDICATES = [
    _pred(_spec("tenant_noncompete_absent",
          "No operative clause prohibits competitive activity by the Tenant as of the cutoff date",
          "absence", ["Tenant"], ["non-compete", "competitive"])),
    _pred(_spec("franchisee_noncompete_absent",
          "No operative clause prohibits competitive activity by the Franchisee as of the cutoff date",
          "absence", ["Franchisee"], ["non-compete", "competitive"])),
    _pred(_spec("guarantor_cap_absent",
          "No operative clause caps indemnification liability of the Guarantor above the threshold as of the cutoff date",
          "absence", ["Guarantor"], ["indemnification", "liability"], threshold="$10M")),
    _pred(_spec("lender_mfn_absent",
          "No operative clause imposes a most-favored pricing covenant on the Lender as of the cutoff date",
          "absence", ["Lender"], ["most favored", "pricing"])),
    _pred(_spec("tenant_exclusivity_absent",
          "No operative clause grants exclusivity rights to the Tenant as of the cutoff date",
          "absence", ["Tenant"], ["exclusivity", "exclusive"])),
    _pred(_spec("fed_rent_absent",
          "No operative clause requires the Tenant to pay rent in the Services Agreement chain as of the cutoff date",
          "absence", ["Tenant"], ["rent", "pay"]), scope="FEDERATED_SERVICES"),
    _pred(_spec("cargill_milestone_gt_1m",
          "The milestone amount stated exceeds the threshold for Cargill as of the cutoff date",
          "enumeration", ["Cargill"], ["milestone", "payment"], threshold="$1M")),
    _pred(_spec("cargill_milestone_gt_50m",
          "The milestone amount stated exceeds the threshold for Cargill as of the cutoff date",
          "enumeration", ["Cargill"], ["milestone", "payment"], threshold="$50M")),
    _pred(_spec("netgear_fee_gt_1m",
          "The fee amount stated exceeds the threshold for NETGEAR as of the cutoff date",
          "enumeration", ["NETGEAR"], ["fee", "price"], threshold="$1M")),
    _pred(_spec("lender_fee_gt_1m",
          "The pay amount stated exceeds the threshold for Lender as of the cutoff date",
          "enumeration", ["Lender"], ["pay", "fee"], threshold="$1M")),
    _pred(_spec("lender_fee_gt_50m",
          "The pay amount stated exceeds the threshold for Lender as of the cutoff date",
          "enumeration", ["Lender"], ["pay", "fee"], threshold="$50M")),
    _pred(_spec("coc_clauses_enum",
          "Enumerate each operative clause that restricts assignment upon Change of Control as of the cutoff date",
          "enumeration", ["Change of Control"], ["assignment", "restriction"])),
    _pred(_spec("guarantor_obligations_enum",
          "Enumerate each operative clause making the Guarantor responsible for performance by Affiliates as of the cutoff date",
          "enumeration", ["Guarantor"], ["guarantor", "performance"])),
    _pred(_spec("fed_admin_enum",
          "Enumerate each operative clause describing administration and risk management services by the Adviser as of the cutoff date",
          "enumeration", ["Adviser"], ["administration", "risk management"], as_of="2009-02-01")),
    _pred(_spec("netgear_exclusivity_enum",
          "Enumerate each clause appointing the Distributor as the only distributor in the Territory as of the cutoff date",
          "enumeration", ["Distributor"], ["exclusiv", "only distributor"]),
          scope="NETGEAR_DISTRIBUTOR"),
    _pred(_spec("bioamber_exclusivity_enum",
          "Enumerate each clause granting an exclusive license by Bioamber as of the cutoff date",
          "enumeration", ["Bioamber"], ["exclusive", "license"]), scope="BIOAMBER_DEVELOPMENT"),
    _pred(_spec("tenant_rent_payments_enum",
          "Enumerate each rent payment obligation of the Tenant as of the cutoff date",
          "enumeration", ["Tenant"], ["rent", "pay"])),
    _pred(_spec("fed_admin_chain_enum",
          "Enumerate each operative clause describing administration and risk management services by the Adviser in the Services Agreement chain as of the cutoff date",
          "enumeration", ["Adviser"], ["administration", "risk management"], as_of="2009-02-01"),
          scope="FEDERATED_SERVICES"),
    _pred(_spec("guarantor_unique",
          "The Guarantor shall remain responsible for the performance of its Affiliates as of the cutoff date",
          "unique", ["Guarantor"], ["guarantor", "performance"])),
    _pred(_spec("licensee_governing_law_unique",
          "The governing law clause identifies the jurisdiction for the Licensee as of the cutoff date",
          "unique", ["Licensee"], ["governing law"])),
]

CLI_IDX = (0, 5, 6, 14)

# Shadow-corpus threat stack for absence certs: alias closure (default)
# plus a deterministic paraphrase lexicon so the zero-overlap
# paraphrase_shift needle is recoverable at $0. The live cert partition
# stays on the default stack (verify_cert_bundle replays with defaults);
# run_threat_model is therefore called without live_docs and the eval
# asserts isolation separately via check_isolation.
_THREAT_READERS = (AliasGraphReader(), DeterministicParaphraseReader(
    synonym_groups=[
        ["transfer", "transferred", "delegation", "delegated", "successor", "take over"],
        ["consent"],
    ], min_groups=2))


def _corpus_for(scope: str, docs: list) -> list:
    """Cert corpus for one predicate: room, or the named doc_id-prefix chain."""
    if scope == "room":
        return docs
    sub = [t for t in docs if str(t[0]).startswith(scope)]
    return sub or docs  # sandbox fallback room has no CUAD chain ids

def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)

def _shell_path(p: Path | str) -> str:
    """Shell-safe REPLAY token for *p*.

    REPO-relative paths are `shlex.quote`d. Absolute paths under the CUAD
    root (env ``CUAD_DIR``, else ``~/Desktop/CUAD_v1``) become
    ``"${CUAD_DIR:-$HOME/Desktop/CUAD_v1}"/<quoted rel>``: the double-quoted
    prefix still expands in bash/zsh while spaces/parens in the suffix are
    quoted. A ``/CUAD_v1/`` segment anywhere is treated the same, so a guide
    regenerated from a manifest written on another machine does not leak
    that machine's home directory.
    """
    raw = _rel(Path(p))
    if not Path(raw).is_absolute():
        return shlex.quote(raw)
    roots = (Path(os.getenv("CUAD_DIR", os.path.expanduser("~/Desktop/CUAD_v1"))),
             Path(os.path.expanduser("~/Desktop/CUAD_v1")))
    prefix = '"${CUAD_DIR:-$HOME/Desktop/CUAD_v1}"'
    for root in roots:
        try:
            rel = Path(raw).relative_to(root)
        except ValueError:
            continue
        return prefix if str(rel) == "." else prefix + shlex.quote("/" + rel.as_posix())
    marker = "/CUAD_v1/"
    i = raw.find(marker)
    if i >= 0:
        return prefix + shlex.quote(raw[i + len("/CUAD_v1"):])
    return prefix if raw.endswith("/CUAD_v1") else shlex.quote(raw)



def _oracle_for(spec: dict):
    entities = [str(e).lower() for e in spec.get("target_entities") or []]
    scope = [str(s).lower() for s in spec.get("deontic_scope") or []]

    def adjudicate(unit) -> bool:
        inner = getattr(unit, "unit", unit)
        text = str(getattr(inner, "text", "") or "").lower() \
            if not isinstance(unit, dict) else str(unit.get("text", "") or "").lower()
        return any(e in text for e in entities) and any(s in text for s in scope)
    return adjudicate


def _held_out_rate(partition, cert: dict, oracle) -> tuple[float, float]:
    residual = cert.get("residual_audit") or {}
    sampled = {(str(u.get("doc_id")), str(u.get("kind")), str(u.get("unit_id")))
               for u in residual.get("sampled_units") or []}
    unsampled = [u for u in partition.residual_queue
                 if (u.unit.doc_id, u.unit.kind, u.unit.unit_id) not in sampled]
    if not unsampled:
        return 0.0, float(residual.get("upper_bound_95") or 0.0)
    hits = sum(1 for u in unsampled if oracle(u))
    return hits / len(unsampled), float(residual.get("upper_bound_95") or 0.0)


def main() -> int:
    t0 = time.perf_counter()
    fails: list[str] = []
    files, docs, source_note = _assemble_room()
    total_pages = sum(len(doc.pages or []) for _d, doc, _r in docs)
    docs_by_id = {d: doc for d, doc, _r in docs}
    doc_norm = {d: " ".join((doc_text or "").split())
                for d, doc_text in ((d, "\n".join(p.text or "" for p in doc.pages or []))
                                    for d, doc, _r in docs)}
    doc_tokens = {d: set(t.split()) for d, t in doc_norm.items()}
    (OUT / "certs").mkdir(parents=True, exist_ok=True)
    (OUT / "reports").mkdir(parents=True, exist_ok=True)

    replay_ok = cli_ok = 0
    ungrounded = dropped_near_miss = unitemized_holes = 0
    bound_violations = 0
    cost_ratios: list[float] = []
    manifest_certs = []
    verdicts: list[str] = []
    pair_metrics: dict[str, dict[str, int]] = {}
    absence_threat_missing = 0
    certified_threat_failed_classes = 0
    threat_isolation_failures = 0
    amendment_evidence = False
    superseded_witness_total = 0
    file_by_id = {d: (p, r) for d, p, r in files}
    for i, (spec, scope) in enumerate(PREDICATES):
        pid = spec["predicate_id"]
        corpus = _corpus_for(scope, docs)
        corpus_ids = [str(d) for d, _doc, _r in corpus]
        oracle = _oracle_for(spec)
        part = partition_corpus(corpus, spec)
        rep = audit_residual_boundary(part, spec, oracle, budget=40, seed=i,
                                      frontier_cost_per_unit=1.0, local_cost_per_unit=0.01)
        threat_report = mutation_run = None
        if spec["polarity_mode"] == "absence":
            mutation_run = mutate_corpus(corpus, spec, seed=i)
            threat_report = run_threat_model(mutation_run, spec, readers=_THREAT_READERS)
            if not check_isolation(mutation_run, corpus):
                threat_isolation_failures += 1
                fails.append(f"{pid}: shadow-to-live leakage (check_isolation)")
        cert = build_cert_bundle(corpus, spec, partition=part, residual_audit=rep,
                                 threat_report=threat_report, mutation_run=mutation_run)
        cert_rel = f"certs/cert_{i:02d}_{pid}.json"
        rep_rel = f"reports/cert_{i:02d}_{pid}.html"
        (OUT / cert_rel).write_text(json.dumps(cert, indent=1), encoding="utf-8")
        write_audit_html(cert, OUT / rep_rel)
        cost_ratios.append(float(rep.cost_ratio))
        counts = cert["coverage_summary"]["counts"]
        wit_reasons = Counter(str(w.get("reason") or "") for w in cert["exclusion_witnesses"])
        superseded_witness_total += int(wit_reasons.get("SUPERSEDED_BY_AMENDMENT") or 0)
        pair_metrics[pid] = {"operative": int(counts.get("OPERATIVE_POSITIVE") or 0),
                             "below": int(wit_reasons.get("BELOW_AST_THRESHOLD") or 0)}
        verdicts.append(str(cert["verdict"]))
        threat_d = cert.get("threat_model_report")
        if spec["polarity_mode"] == "absence" and not isinstance(threat_d, dict):
            absence_threat_missing += 1
        if cert["verdict"] == "ABSENT_CERTIFIED":
            failed = [c for c in (threat_d or {}).get("classes") or []
                      if isinstance(c, dict) and c.get("status") == "FAIL"]
            if not isinstance(threat_d, dict) \
                    or threat_d.get("status") != MUTATION_GATE_PASSED:
                certified_threat_failed_classes += 1
            certified_threat_failed_classes += len(failed)
        op_docs = {str(u.get("doc_id") or "") for u in cert["operative_units"]}
        op_roles = {str(file_by_id.get(d, (None, ""))[1]) for d in op_docs}
        if spec["polarity_mode"] == "enumeration" and len(op_docs) >= 2 \
                and any(r.startswith("amend") for r in op_roles):
            amendment_evidence = True
        manifest_certs.append({
            "index": i, "predicate_id": pid, "mode": spec["polarity_mode"],
            "cert": cert_rel, "report": rep_rel, "verdict": cert["verdict"],
            "scope": scope, "doc_ids": corpus_ids,
            "operative": int(counts.get("OPERATIVE_POSITIVE") or 0),
            "below_ast_threshold_witnesses": int(wit_reasons.get("BELOW_AST_THRESHOLD") or 0),
            "superseded_witnesses": int(wit_reasons.get("SUPERSEDED_BY_AMENDMENT") or 0),
            "holes": len(cert["unverified_holes"]),
            "threat_model_status": (threat_d or {}).get("status") if isinstance(threat_d, dict) else None,
            "partition_sha256": cert["partition_sha256"],
            "cost_ratio": round(float(rep.cost_ratio), 6),
            "upper_bound_95": round(float(rep.upper_bound_95), 6),
        })
        # In-process independent replay against this cert's corpus scope.
        v = verify_cert_bundle(cert, corpus)
        replay_ok += int(bool(v["ok"]))
        if not v["ok"]:
            fails.append(f"{pid}: in-process replay failed {v['errors'][:2]}")
        # CLI replay (same verifier, subprocess-isolated) on a representative
        # subset; in-process verify above covers all 20, REPLAY.md lists the
        # audit command for every certificate.
        if i in CLI_IDX:
            cfiles = [file_by_id[d] for d in corpus_ids if d in file_by_id]
            argv = [sys.executable, "-m", "qleric.cli", "audit", str(OUT / cert_rel),
                    *[str(p) for p, _r in cfiles],
                    "--doc-ids", *[d for d in corpus_ids if d in file_by_id],
                    "--roles", *[r for _p, r in cfiles]]
            p = subprocess.run(argv, cwd=str(REPO), capture_output=True, text=True, timeout=300)
            cli_ok += int(p.returncode == 0)
            if p.returncode != 0:
                fails.append(f"{pid}: CLI audit rc={p.returncode} {p.stdout[-200:]}")
        # Grounding: normalized excerpt must locate in its cited document.
        # Page units: full normalized excerpt substring of the doc text.
        # Section units: graph slices interleave page-break artifacts
        # (footers/redaction markers), so require >=90% token containment.
        for u in cert["operative_units"]:
            if u["kind"] not in ("page", "section"):
                continue
            excerpt = " ".join(str(u.get("text") or "").split())
            if u["doc_id"] not in doc_norm:
                ungrounded += 1
            elif u["kind"] == "page":
                if excerpt not in doc_norm[u["doc_id"]]:
                    ungrounded += 1
            else:
                toks = excerpt.split()
                contained = sum(1 for t in toks if t in doc_tokens[u["doc_id"]])
                if not toks or contained / len(toks) < 0.90:
                    ungrounded += 1
        # Itemization + dropped near-misses.
        unitemized_holes += abs(len(cert["unverified_holes"])
                                - int(counts.get(UNCERTIFIED_HOLE) or 0))
        dropped_near_miss += abs(len(cert["exclusion_witnesses"])
                                 - int(counts.get(RULED_OUT_WITNESS) or 0))
        emp, claimed = _held_out_rate(part, cert, oracle)
        bound_violations += int(emp > claimed + 1e-9)

    manifest = {
        "showcase": "MA_DATAROOM_SHOWCASE",
        "source": source_note,
        "total_pages": total_pages,
        "documents": [{"doc_id": d, "file": _rel(p), "role": r,
                       "pages": len(doc.pages or [])}
                      for (d, p, r), (_d2, doc, _r2) in zip(files, docs)],
        "corpus_sha256": manifest_certs and cert_last_sha(cert) or None,
        "predicates": [s for s, _scope in PREDICATES],
        "certificates": manifest_certs,
        "cost_ratio_max": round(max(cost_ratios, default=1.0), 6),
        "bound_violations": bound_violations,
    }
    (OUT / "showcase_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    _write_replay_guide(manifest_certs, files)

    wall = time.perf_counter() - t0
    specs_only = [s for s, _scope in PREDICATES]
    n_abs = sum(1 for s in specs_only if s["polarity_mode"] == "absence")
    n_thr = sum(1 for s in specs_only if s.get("threshold_ast"))
    n_enum = sum(1 for s in specs_only if s["polarity_mode"] == "enumeration")
    max_cost = max(cost_ratios) if cost_ratios else 1.0
    verdict_set = set(verdicts)
    pair_sep_ok = True
    pair_detail: list[str] = []
    for lo, hi in (("cargill_milestone_gt_1m", "cargill_milestone_gt_50m"),
                   ("lender_fee_gt_1m", "lender_fee_gt_50m")):
        m_lo = pair_metrics.get(lo) or {}
        m_hi = pair_metrics.get(hi) or {}
        ok = (int(m_lo.get("below") or 0) > 0
              and int(m_hi.get("below") or 0) > int(m_lo.get("below") or 0)
              and int(m_hi.get("operative") or 0) <= int(m_lo.get("operative") or 0))
        pair_sep_ok = pair_sep_ok and ok
        pair_detail.append(
            f"{lo.split('_')[0]} below {m_lo.get('below')}->{m_hi.get('below')}"
            f" operative {m_lo.get('operative')}->{m_hi.get('operative')}")
    gates = [
        ("substrate>=1000pp", total_pages >= 1000 and len(PREDICATES) == 20
         and n_abs >= 6 and n_thr >= 4 and n_enum >= 4,
         f"pages={total_pages} docs={len(docs)} absence={n_abs} threshold={n_thr} enum={n_enum} ({source_note})"),
        ("replay 20/20", replay_ok == 20 and cli_ok == len(CLI_IDX),
         f"in-process={replay_ok}/20 cli-subset={cli_ok}/{len(CLI_IDX)}"),
        ("ungrounded=0", ungrounded == 0,
         f"ungrounded={ungrounded}"),
        ("itemized holes/misses=0", unitemized_holes == 0 and dropped_near_miss == 0,
         f"unitemized_holes={unitemized_holes} dropped_near_miss={dropped_near_miss}"),
        ("cost<=0.25", max_cost <= 0.25, f"max_cost_ratio={max_cost:.4f}"),
        ("bounds aligned<=5%", bound_violations <= 1,
         f"violations={bound_violations}/20"),
        ("verdict variety",
         {"ABSENT_CONDITIONAL", "ABSENT_CERTIFIED", "PRESENT_WITH_HOLES"} <= verdict_set
         and verdicts.count("ABSENT_CONDITIONAL") >= 2,
         f"verdict_counts={ {v: verdicts.count(v) for v in sorted(verdict_set)} }"),
        ("absence threat reports",
         absence_threat_missing == 0 and certified_threat_failed_classes == 0
         and threat_isolation_failures == 0,
         f"missing={absence_threat_missing} certified_failed_classes={certified_threat_failed_classes}"
         f" isolation_failures={threat_isolation_failures}"),
        ("threshold separation", pair_sep_ok, "; ".join(pair_detail)),
        ("amendment enumerations",
         amendment_evidence and superseded_witness_total > 0,
         f"amendment_spanning_enum={amendment_evidence} superseded_witnesses={superseded_witness_total}"),
    ]
    all_ok = all(ok for _n, ok, _d in gates)
    print(f"MA_DATAROOM_SHOWCASE pages={total_pages} docs={len(docs)} certs=20 wall={wall:.1f}s")
    for name, ok, detail in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {name:<24} {detail}")
    for f in fails[:10]:
        print("  FAIL:", f)
    verdict = "PASS" if (all_ok and not fails) else "FAIL"
    print(f"EXIT-CRITERION {verdict}")
    return 0 if verdict == "PASS" else 1


def cert_last_sha(cert: dict) -> str:
    return str(cert.get("corpus_sha256") or "")


def _write_replay_guide(certs: list[dict], files: list) -> None:
    by_id = {str(d): (p, r) for d, p, r in files}
    lines = [
        "# Find a Counterexample — replay this showcase at $0",
        "",
        "Every certificate below independently replays offline. To hunt for a",
        "counterexample: run `qleric audit` on a certificate against its",
        "recorded corpus scope (full data room, or one agreement chain for",
        "chain-scoped certs); flip any claim (delete a witness, hide a hole,",
        "widen a bound); re-run — rejection must be deterministic. An",
        "accepted edit that the documents contradict is a counterexample:",
        "file it against the cert.",
        "",
        "CUAD documents are referenced as `${CUAD_DIR:-$HOME/Desktop/CUAD_v1}/...`;",
        "export `CUAD_DIR` first if your CUAD_v1 checkout lives elsewhere.",
        "",
        "```bash",
    ]
    for c in certs:
        ids = [d for d in (c.get("doc_ids") or []) if d in by_id] \
            or [str(d) for d, _p, _r in files]
        doc_args = " ".join(_shell_path(by_id[d][0]) for d in ids)
        id_args = " ".join(shlex.quote(str(d)) for d in ids)
        role_args = " ".join(shlex.quote(str(by_id[d][1])) for d in ids)
        cert_arg = shlex.quote(f"artifacts/ma_dataroom_showcase/{c['cert']}")
        lines.append(f"qleric audit {cert_arg} {doc_args} "
                     f"--doc-ids {id_args} --roles {role_args}")
    lines += ["```", ""]
    (OUT / "REPLAY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
