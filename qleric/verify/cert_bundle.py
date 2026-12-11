"""Leg 37.1: unified ``qleric-proof/v1`` completeness certificate bundle.

Freezes one canonical JSON schema carrying v4 completeness records
(``predicate_spec``, ``coverage_summary``, ``unverified_holes``,
``exclusion_witnesses``, ``threat_model_report``, ``residual_audit``,
``verdict``, ``corpus_sha256``) plus wrapped backward-compatible legacy
proofs (v1 extraction, v2 corpus, repair traces). Verification is offline
at $0 and layered:

* schema validation (fail-closed, incl. ``ABSENT_CERTIFIED`` consistency);
* ``bundle_sha256`` tamper lock over the canonical payload;
* internal consistency: threat-gate status recomputed from class rows,
  residual Clopper-Pearson bound / Horvitz-Thompson inputs recomputed
  from strata + sampled units (Bonferroni split mirrored from Leg 36.2);
* document replay when docs are supplied: corpus digest, full
  ``partition_corpus`` replay (partition sha, witness set, hole set,
  operative set), mutation-run replay (deterministic seed -> run sha +
  needles), and legacy proof replay via the v1/v2/repair verifiers.
  Recomputing ``bundle_sha256`` after an edit therefore still fails:
  witnesses/holes are re-derived from the documents, not trusted;
* optional Leg 39 ``program_trace`` block (compositional rule program
  evaluation): schema + trace-sha validation always, plus offline
  ``replay_program_trace`` re-execution (from trace inputs, caller
  facts, and/or docs grounding) even when no docs are supplied;
* optional Leg 40.3 ``table_reconciliation`` / ``firewall_verdicts``
  blocks (multi-filing table restatements; external-claim firewall
  verdicts): block-sha + internal-consistency validation always, plus
  full re-execution replay (``reconcile_tables`` / ``certify_external``
  from stored options, claims, and supplied docs) when docs are given.
  Both blocks are optional and absent in pre-40.3 bundles, which keep
  verifying unchanged under ``qleric-proof/v1``.

Assumption: partition replay uses the partitioner's default reader stack
(``AliasGraphReader``), matching how bundles are built by default.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from typing import Any, Mapping, Sequence

from ..certify.calibrate import _residual_units, clopper_pearson_upper
from ..certify.eliminate import (
    CLASSIFICATIONS,
    OPERATIVE_POSITIVE,
    ExclusionWitness,
    partition_corpus,
)
from ..certify.mutate import (
    MUTATION_GATE_FAILED,
    MUTATION_GATE_PASSED,
    THREAT_CLASSES,
    mutate_corpus,
)
from ..certify.logic import (
    ProgramTrace,
    evaluate_program,
    replay_program_trace,
    validate_program_trace,
)
from ..certify.predicate import PredicateSpec, compile_predicate, validate_predicate
from ..firewall import (
    build_firewall_verdicts_block,
    certify_external,
    firewall_verdicts_sha256,
    replay_firewall_verdicts,
    validate_firewall_verdicts,
)
from ..tables.reconcile import (
    build_table_reconciliation_block,
    replay_table_reconciliation,
    table_reconciliation_sha256,
    validate_table_reconciliation,
)
from ..certify.readers import normalize_corpus
from .corpus_proof import corpus_digest, verify_corpus_proof
from .proof import _json_safe, doc_digest, verify_proof

CERT_PROOF_VERSION = "qleric-proof/v1"
CERT_BUNDLE_VERSION = "1.0"

VERDICTS = frozenset({
    "ABSENT_CERTIFIED", "ABSENT_CONDITIONAL", "ABSENT_PENDING_RESIDUAL_AUDIT",
    "PRESENT", "PRESENT_WITH_HOLES", "MUTATION_GATE_FAILED", "UNCALIBRATED_RESIDUAL",
})
LEGACY_KINDS = frozenset({"extraction", "corpus", "repair"})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WITNESS_KEYS = ("reason", "doc_id", "unit_kind", "unit_id", "page_number", "evidence")
_REF_KEYS = ("doc_id", "kind", "unit_id", "page_number")

__all__ = [
    "CERT_PROOF_VERSION", "CERT_BUNDLE_VERSION", "VERDICTS", "LEGACY_KINDS",
    "build_cert_bundle", "validate_cert_bundle", "verify_cert_bundle",
    "cert_bundle_sha256", "wrap_legacy_proof", "replay_program_trace",
    "build_table_reconciliation_block", "validate_table_reconciliation",
    "replay_table_reconciliation", "table_reconciliation_sha256",
    "build_firewall_verdicts_block", "validate_firewall_verdicts",
    "replay_firewall_verdicts", "firewall_verdicts_sha256",
]


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX64_RE.match(v.strip().lower()))


def cert_bundle_sha256(bundle: Mapping[str, Any]) -> str:
    """Canonical payload digest (everything except ``bundle_sha256``)."""
    payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def wrap_legacy_proof(proof: Mapping[str, Any]) -> dict[str, Any]:
    """Wrap a v1/v2/repair proof dict as ``{kind, proof}`` (idempotent)."""
    if not isinstance(proof, Mapping):
        raise ValueError("legacy proof must be a JSON object")
    if str(proof.get("kind") or "") in LEGACY_KINDS and isinstance(proof.get("proof"), Mapping):
        return {"kind": str(proof["kind"]), "proof": _json_safe(copy.deepcopy(dict(proof["proof"])))}
    body = _json_safe(copy.deepcopy(dict(proof)))
    if "doc_sha256" in body:
        kind = "extraction"
    elif "manifest" in body and "corpus_sha256" in body:
        kind = "corpus"
    elif "repair_trace" in body:
        kind = "repair"
    else:
        raise ValueError(f"unrecognized legacy proof shape: keys={sorted(body)[:8]}")
    return {"kind": kind, "proof": body}


def _spec_dict(spec: Any) -> dict[str, Any]:
    if isinstance(spec, PredicateSpec):
        return spec.to_dict()
    compile_predicate(spec)  # fail closed on invalid specs
    return _json_safe(dict(spec))


def _derive_verdict(partition: Any, threat: Mapping[str, Any] | None,
                    residual_audit: Any) -> str:
    base = str(getattr(partition, "absence_disposition", "") or "")
    if base == "ABSENT_ELIGIBLE":
        if threat is not None and str(threat.get("status")) != MUTATION_GATE_PASSED:
            return MUTATION_GATE_FAILED
        return "ABSENT_CERTIFIED"
    if base in VERDICTS:
        return base
    return "ABSENT_CONDITIONAL"


def _ordered_norm_entries(norm: Sequence[Mapping[str, Any]],
                          doc_ids: Sequence[str]) -> list[tuple[str, Any, str]]:
    by_id = {str(e["doc_id"]): e for e in norm}
    missing = [d for d in doc_ids if str(d) not in by_id]
    if missing:
        raise ValueError(f"doc_ids not present in build corpus: {missing!r}")
    return [(str(d), by_id[str(d)]["doc"], str(by_id[str(d)]["role"]))
            for d in doc_ids]


def build_cert_bundle(docs: Any, spec: Any, *, partition: Any = None,
                      threat_report: Any = None, mutation_run: Any = None,
                      residual_audit: Any = None,
                      legacy_proofs: Sequence[Any] = (),
                      program_trace: Any = None,
                      rule_program: Any = None, program_facts: Any = None,
                      program_items: Any = None, program_holes: Any = None,
                      program_struck_spans: Any = None,
                      program_tables_reconciliation: Any = None,
                      program_temporal_rules: Any = None,
                      program_valid_as_of: str | None = None,
                      program_filed_as_of: str | None = None,
                      table_reconciliation: Any = None,
                      table_tol: float = 0.01,
                      table_rel_tol: float = 1e-4,
                      table_align_renamed: bool = False,
                      firewall_verdicts: Any = None,
                      firewall_claims: Any = None,
                      firewall_predicate: Any = None,
                      firewall_schema: Any = None,
                      firewall_absence_evidence: Any = None,
                      firewall_tables_reconciliation: Any = None,
                      firewall_rule_program: Any = None,
                      firewall_basket_items: Any = None,
                      firewall_items: Any = None,
                      firewall_heal_crops: Any = None,
                      firewall_valid_as_of: str | None = None,
                      firewall_as_of: str | None = None,
                      firewall_filed_as_of: str | None = None,
                      table_filed_as_of: Any = None,
                      verdict: str | None = None) -> dict[str, Any]:
    """Assemble a canonical ``qleric-proof/v1`` bundle (hash-locked last)."""
    spec_d = _spec_dict(spec)
    compiled = compile_predicate(spec_d)
    part = partition if partition is not None else partition_corpus(docs, compiled)
    norm = normalize_corpus(docs)
    corpus_sha = corpus_digest([(e["doc_id"], e["role"], doc_digest(e["doc"]))
                                 for e in norm])
    counts = {str(k): int(v) for k, v in part.counts.items()}
    page_units = sum(1 for u in part.units if u.unit.kind == "page")
    coverage = {
        "counts": counts,
        "total_units": len(part.units),
        "total_pages": page_units,
        "residual_total": len(part.residual_queue),
        "hole_total": len(part.holes),
        "shrinkage_ratio": round(float(part.shrinkage_ratio), 6),
    }
    threat_d = threat_report.to_dict() if threat_report is not None else None
    mutation_d = None
    if mutation_run is not None:
        if threat_d is not None and \
                str(threat_d.get("mutation_run_sha256") or "") != str(mutation_run.mutation_run_sha256):
            raise ValueError("mutation_run does not match threat_report run sha")
        mutation_d = {
            "seed": int(mutation_run.seed),
            "mutation_run_sha256": str(mutation_run.mutation_run_sha256),
            "live_sha256s": {str(k): str(v) for k, v in (mutation_run.live_sha256s or {}).items()},
            "needles": [n.to_dict() for n in mutation_run.needles],
        }
    residual_d = None
    if residual_audit is not None:
        residual_d = _json_safe(residual_audit.to_dict())
        if str(residual_d.get("predicate_id") or "") not in ("", compiled.predicate_id):
            raise ValueError("residual_audit predicate_id mismatch")
    trace_d: dict[str, Any] | None = None
    if program_trace is not None:
        trace_d = program_trace.to_dict() if isinstance(program_trace, ProgramTrace) \
            else _json_safe(dict(program_trace))
        trace_errs = validate_program_trace(trace_d)
        if trace_errs:
            raise ValueError(f"program_trace invalid: {trace_errs}")
        rep = replay_program_trace(trace_d)
        if not rep.get("ok"):
            raise ValueError(f"program_trace replay failed: {rep.get('errors')}")
    elif rule_program is not None:
        trace_d = evaluate_program(
            rule_program, program_facts, items=program_items, holes=program_holes,
            struck_spans=program_struck_spans,
            tables_reconciliation=program_tables_reconciliation,
            temporal_rules=program_temporal_rules,
            valid_as_of=program_valid_as_of, filed_as_of=program_filed_as_of,
        ).to_dict()
    table_d: dict[str, Any] | None = None
    if table_reconciliation is not None:
        if isinstance(table_reconciliation, Mapping) \
                and "reconciliation_sha256" in table_reconciliation:
            table_d = _json_safe(dict(table_reconciliation))
            table_errs = validate_table_reconciliation(table_d)
            if table_errs:
                raise ValueError(f"table_reconciliation invalid: {table_errs}")
        else:
            raw_t = table_reconciliation.to_dict() \
                if hasattr(table_reconciliation, "to_dict") else dict(table_reconciliation)
            roles_by_id = {e["doc_id"]: e["role"] for e in norm}
            table_d = build_table_reconciliation_block(
                raw_t, tol=table_tol, rel_tol=table_rel_tol,
                align_renamed=table_align_renamed,
                filed_as_of=table_filed_as_of,
                roles=[roles_by_id.get(str(d))
                       for d in (raw_t.get("doc_ids") or [])] or None)
        rep_t = replay_table_reconciliation(
            table_d,
            _ordered_norm_entries(norm, [str(d) for d in table_d.get("doc_ids") or []]))
        if not rep_t.get("ok"):
            raise ValueError(f"table_reconciliation replay failed: {rep_t.get('errors')}")
    fw_d: dict[str, Any] | None = None
    if firewall_verdicts is not None or firewall_claims is not None:
        eff_fw_pred = firewall_predicate if firewall_predicate is not None else spec_d
        if isinstance(firewall_verdicts, Mapping) and "firewall_sha256" in firewall_verdicts:
            fw_d = _json_safe(dict(firewall_verdicts))
            fw_errs = validate_firewall_verdicts(fw_d)
            if fw_errs:
                raise ValueError(f"firewall_verdicts invalid: {fw_errs}")
        else:
            if firewall_claims is None:
                raise ValueError("firewall_claims is required to store a "
                                 "replay-verified firewall_verdicts block")
            if firewall_verdicts is not None:
                fw_result = firewall_verdicts.to_dict() \
                    if hasattr(firewall_verdicts, "to_dict") else dict(firewall_verdicts)
            else:
                fw_result = certify_external(
                    [(e["doc_id"], e["doc"], e["role"]) for e in norm],
                    firewall_claims, predicate=eff_fw_pred,
                    schema=firewall_schema, absence_evidence=firewall_absence_evidence,
                    tables_reconciliation=firewall_tables_reconciliation,
                    rule_program=firewall_rule_program,
                    basket_items=firewall_basket_items, items=firewall_items,
                    heal_crops=firewall_heal_crops,
                    valid_as_of=firewall_valid_as_of, as_of=firewall_as_of,
                    filed_as_of=firewall_filed_as_of)
            fw_d = build_firewall_verdicts_block(
                fw_result, firewall_claims, predicate=eff_fw_pred,
                schema=firewall_schema, absence_evidence=firewall_absence_evidence,
                tables_reconciliation=firewall_tables_reconciliation,
                rule_program=firewall_rule_program,
                basket_items=firewall_basket_items, items=firewall_items,
                heal_crops=firewall_heal_crops,
                valid_as_of=firewall_valid_as_of, as_of=firewall_as_of,
                filed_as_of=firewall_filed_as_of)
        rep_fw = replay_firewall_verdicts(
            fw_d,
            _ordered_norm_entries(
                norm, [str(c.get("doc_id") or "") for c in fw_d.get("corpus") or []]))
        if not rep_fw.get("ok"):
            raise ValueError(f"firewall_verdicts replay failed: {rep_fw.get('errors')}")
    bundle: dict[str, Any] = {
        "proof_version": CERT_PROOF_VERSION,
        "bundle_version": CERT_BUNDLE_VERSION,
        "corpus_sha256": corpus_sha,
        "predicate_spec": spec_d,
        "verdict": verdict or _derive_verdict(part, threat_d, residual_audit),
        "partition_sha256": str(part.partition_sha256 or ""),
        "coverage_summary": coverage,
        "exclusion_witnesses": [w.to_dict() for w in part.witnesses],
        "unverified_holes": [
            {"doc_id": u.unit.doc_id, "kind": u.unit.kind, "unit_id": u.unit.unit_id,
             "page_number": u.unit.page_number, "reason": u.reason}
            for u in part.holes
        ],
        "operative_units": [
            {"doc_id": u.unit.doc_id, "kind": u.unit.kind, "unit_id": u.unit.unit_id,
             "page_number": u.unit.page_number, "text": (u.unit.text or "")[:200]}
            for u in part.units if u.classification == OPERATIVE_POSITIVE
        ],
        "threat_model_report": threat_d,
        "mutation": mutation_d,
        "residual_audit": residual_d,
        "legacy_proofs": [wrap_legacy_proof(p) for p in legacy_proofs],
    }
    if trace_d is not None:
        bundle["program_trace"] = trace_d
    if table_d is not None:
        bundle["table_reconciliation"] = table_d
    if fw_d is not None:
        bundle["firewall_verdicts"] = fw_d
    bundle["bundle_sha256"] = cert_bundle_sha256(bundle)
    return bundle


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def _witness_id_of(w: Mapping[str, Any]) -> str:
    canon = {k: w.get(k) for k in _WITNESS_KEYS}
    canon["evidence"] = dict(canon.get("evidence") or {})
    return ExclusionWitness(
        reason=str(canon["reason"] or ""), doc_id=str(canon["doc_id"] or ""),
        unit_kind=str(canon["unit_kind"] or ""), unit_id=str(canon["unit_id"] or ""),
        page_number=int(canon["page_number"] or 0),
        evidence=canon["evidence"]).witness_id


def validate_cert_bundle(bundle: Any) -> list[str]:
    """Fail-closed schema validation; returns error strings ([] == valid)."""
    errs: list[str] = []
    if not isinstance(bundle, Mapping):
        return ["bundle must be a JSON object"]
    if bundle.get("proof_version") != CERT_PROOF_VERSION:
        errs.append(f"proof_version must be {CERT_PROOF_VERSION!r}")
    if not _is_hex64(bundle.get("corpus_sha256")):
        errs.append("corpus_sha256 must be 64-hex")
    if not _is_hex64(bundle.get("bundle_sha256")):
        errs.append("bundle_sha256 must be 64-hex")
    spec = bundle.get("predicate_spec")
    if not isinstance(spec, Mapping):
        errs.append("predicate_spec must be an object")
    else:
        v = validate_predicate(dict(spec))
        if not v.get("ok"):
            errs.append(f"predicate_spec invalid: {v.get('reason')}")
    verdict = str(bundle.get("verdict") or "")
    if verdict not in VERDICTS:
        errs.append(f"verdict {verdict!r} not in {sorted(VERDICTS)}")
    cov = bundle.get("coverage_summary")
    if not isinstance(cov, Mapping) or not isinstance(cov.get("counts"), Mapping):
        errs.append("coverage_summary.counts must be an object")
        cov = {}
    for c in (cov.get("counts") or {}):
        if c not in CLASSIFICATIONS:
            errs.append(f"coverage_summary unknown classification {c!r}")
    witnesses = bundle.get("exclusion_witnesses")
    if not isinstance(witnesses, list):
        errs.append("exclusion_witnesses must be a list")
        witnesses = []
    for i, w in enumerate(witnesses):
        if not isinstance(w, Mapping) or any(k not in w for k in _WITNESS_KEYS):
            errs.append(f"exclusion_witnesses[{i}] missing canonical keys")
            continue
        try:
            if str(w.get("witness_id") or "") != _witness_id_of(w):
                errs.append(f"exclusion_witnesses[{i}] witness_id mismatch")
        except (TypeError, ValueError) as e:
            errs.append(f"exclusion_witnesses[{i}] invalid: {e}")
    holes = bundle.get("unverified_holes")
    if not isinstance(holes, list) or any(
            not isinstance(h, Mapping) or any(k not in h for k in (*_REF_KEYS, "reason"))
            for h in (holes or [])):
        errs.append("unverified_holes must be a list of unit refs with reason")
        holes = holes if isinstance(holes, list) else []
    operative = bundle.get("operative_units")
    if operative is not None and (not isinstance(operative, list) or any(
            not isinstance(u, Mapping) or any(k not in u for k in _REF_KEYS)
            for u in operative)):
        errs.append("operative_units must be a list of unit refs")
    threat = bundle.get("threat_model_report")
    if threat is not None:
        if not isinstance(threat, Mapping) or str(threat.get("status") or "") not in (
                MUTATION_GATE_PASSED, MUTATION_GATE_FAILED):
            errs.append("threat_model_report.status invalid")
        for i, c in enumerate((threat or {}).get("classes") or []):
            if not isinstance(c, Mapping) or str(c.get("threat_class") or "") not in THREAT_CLASSES:
                errs.append(f"threat class[{i}] unknown threat_class")
            elif not (0 <= int(c.get("recovered") or 0) <= int(c.get("injected") or 0)) \
                    or str(c.get("status") or "") not in ("PASS", "FAIL"):
                errs.append(f"threat class[{i}] counts/status invalid")
    residual = bundle.get("residual_audit")
    if residual is not None:
        if not isinstance(residual, Mapping):
            errs.append("residual_audit must be an object or null")
        else:
            for k in ("upper_bound_95", "total_units", "residual_total",
                      "audited_total", "hits_total", "strata", "sampled_units"):
                if k not in residual:
                    errs.append(f"residual_audit missing {k}")
    legacy = bundle.get("legacy_proofs")
    if legacy is not None:
        if not isinstance(legacy, list):
            errs.append("legacy_proofs must be a list")
        else:
            for i, lp in enumerate(legacy):
                if not isinstance(lp, Mapping) or str(lp.get("kind") or "") not in LEGACY_KINDS \
                        or not isinstance(lp.get("proof"), Mapping):
                    errs.append(f"legacy_proofs[{i}] invalid wrapper")
    program_trace = bundle.get("program_trace")
    if program_trace is not None:
        if not isinstance(program_trace, Mapping):
            errs.append("program_trace must be an object or null")
        else:
            for e in validate_program_trace(dict(program_trace)):
                errs.append(f"program_trace: {e}")
    table_rec = bundle.get("table_reconciliation")
    if table_rec is not None:
        if not isinstance(table_rec, Mapping):
            errs.append("table_reconciliation must be an object or null")
        else:
            for e in validate_table_reconciliation(dict(table_rec)):
                errs.append(f"table_reconciliation: {e}")
    fw_block = bundle.get("firewall_verdicts")
    if fw_block is not None:
        if not isinstance(fw_block, Mapping):
            errs.append("firewall_verdicts must be an object or null")
        else:
            for e in validate_firewall_verdicts(dict(fw_block)):
                errs.append(f"firewall_verdicts: {e}")
    if verdict.startswith("ABSENT_"):
        if int((cov.get("counts") or {}).get("OPERATIVE_POSITIVE") or 0) > 0:
            errs.append(f"{verdict} with OPERATIVE_POSITIVE units present")
        if isinstance(operative, list) and operative:
            errs.append(f"{verdict} with operative_units present")
        if verdict == "ABSENT_CERTIFIED":
            if holes:
                errs.append("ABSENT_CERTIFIED with unverified holes present")
            if isinstance(threat, Mapping) and str(threat.get("status") or "") == MUTATION_GATE_FAILED:
                errs.append("ABSENT_CERTIFIED blocked by failed threat-model gate")
            resid_n = int((cov.get("counts") or {}).get("RESIDUAL_BOUNDARY") or 0)
            if resid_n > 0:
                if not isinstance(residual, Mapping):
                    errs.append("ABSENT_CERTIFIED with unaudited residual queue")
                elif int(residual.get("audited_total") or 0) <= 0:
                    errs.append("ABSENT_CERTIFIED without residual audit sample")
    return errs


# ---------------------------------------------------------------------------
# Internal consistency (no documents needed)
# ---------------------------------------------------------------------------

def _threat_errors(bundle: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    threat = bundle.get("threat_model_report")
    if not isinstance(threat, Mapping):
        return errs
    threshold = float(threat.get("threshold") or 0.0)
    inj = rec = 0
    all_pass = True
    for c in threat.get("classes") or []:
        ci, cr = int(c.get("injected") or 0), int(c.get("recovered") or 0)
        inj += ci
        rec += cr
        rate = cr / ci if ci else 0.0
        if abs(float(c.get("rate") or 0.0) - rate) > 2e-6:
            errs.append(f"threat class {c.get('threat_class')}: rate mismatch")
        want = "PASS" if ci > 0 and rate >= threshold else "FAIL"
        if str(c.get("status") or "") != want:
            errs.append(f"threat class {c.get('threat_class')}: status "
                        f"{c.get('status')} != recomputed {want}")
        if ci > 0 and want != "PASS":
            all_pass = False
    if int(threat.get("injected") or 0) != inj or int(threat.get("recovered") or 0) != rec:
        errs.append("threat totals != sum of class rows")
    leakage = threat.get("leakage") or []
    want_status = MUTATION_GATE_PASSED if (all_pass and inj > 0 and not leakage) \
        else MUTATION_GATE_FAILED
    if str(threat.get("status") or "") != want_status:
        errs.append(f"threat status != recomputed {want_status}")
    return errs


def _residual_errors(bundle: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    residual = bundle.get("residual_audit")
    if not isinstance(residual, Mapping):
        return errs
    strata = [s for s in (residual.get("strata") or []) if isinstance(s, Mapping)]
    residual_total = int(residual.get("residual_total") or 0)
    confidence = float(residual.get("confidence") or 0.95)
    alpha = 1.0 - confidence
    uncertain = [s for s in strata
                 if int(s.get("population") or 0) > 0
                 and int(s.get("sampled") or 0) < int(s.get("population") or 0)]
    alpha_h = alpha / len(uncertain) if uncertain else alpha
    bound_raw = 0.0
    unseen_raw = 0.0
    for s in strata:
        pop, samp, hits = (int(s.get("population") or 0), int(s.get("sampled") or 0),
                           int(s.get("hits") or 0))
        census = pop > 0 and samp >= pop
        if pop == 0:
            cp = 0.0
        elif census:
            cp = hits / pop
        elif samp == 0:
            cp = 1.0
        else:
            cp = clopper_pearson_upper(hits, samp, 1.0 - alpha_h)
        # Stored cp_upper_95 is the raw CP upper (StratumResult.cp_upper);
        # the finite-population cap applies to aggregation only
        # (cp_eff in calibrate.audit_residual_boundary).
        if abs(float(s.get("cp_upper_95", s.get("cp_upper")) or 0.0) - cp) > 2e-6:
            errs.append(f"residual stratum {s.get('stratum')}: cp_upper mismatch")
        unsampled = max(0, pop - samp)
        cp_eff = min(cp, (hits + unsampled) / pop) if pop and not census else cp
        unseen_raw += min(float(unsampled), max(0.0, cp_eff * pop - hits))
        if residual_total:
            bound_raw += (pop / residual_total) * cp_eff
    bound_raw = min(1.0, max(0.0, bound_raw))
    upper = max(bound_raw, float(residual.get("epsilon_human") or 0.0))
    if abs(float(residual.get("upper_bound_95_raw") or 0.0) - bound_raw) > 2e-6:
        errs.append("residual upper_bound_95_raw mismatch")
    if abs(float(residual.get("upper_bound_95") or 0.0) - upper) > 2e-6:
        errs.append("residual upper_bound_95 mismatch")
    hits_total = sum(int(s.get("hits") or 0) for s in strata)
    audited_total = sum(int(s.get("sampled") or 0) for s in strata)
    if int(residual.get("hits_total") or 0) != hits_total:
        errs.append("residual hits_total != sum of stratum hits")
    if int(residual.get("audited_total") or 0) != audited_total:
        errs.append("residual audited_total != sum of stratum samples")
    sampled_units = [u for u in (residual.get("sampled_units") or []) if isinstance(u, Mapping)]
    if len(sampled_units) != audited_total:
        errs.append("residual sampled_units length != audited_total")
    per_stratum: dict[str, list[int]] = {}
    for u in sampled_units:
        slot = per_stratum.setdefault(str(u.get("stratum") or ""), [0, 0])
        slot[0] += 1
        slot[1] += int(bool(u.get("operative")))
    for s in strata:
        slot = per_stratum.get(str(s.get("stratum") or ""), [0, 0])
        if slot[0] != int(s.get("sampled") or 0) or slot[1] != int(s.get("hits") or 0):
            errs.append(f"residual stratum {s.get('stratum')}: sampled_units mismatch")
    unseen = max(0.0, upper * residual_total - hits_total)
    if abs(float(residual.get("unseen_miss_upper_count") or 0.0) - unseen) > 1e-4:
        errs.append("residual unseen_miss_upper_count mismatch")
    unseen_raw = min(max(0.0, unseen_raw), float(max(0, residual_total - audited_total)))
    if abs(float(residual.get("unseen_miss_upper_count_raw") or 0.0) - unseen_raw) > 1e-4:
        errs.append("residual unseen_miss_upper_count_raw mismatch")
    total_units = int(residual.get("total_units") or 0)
    want_red = (total_units / max(1, residual_total)) if total_units else 1.0
    if abs(float(residual.get("audit_reduction_x") or 0.0) - want_red) > 2e-6:
        errs.append("residual audit_reduction_x mismatch")
    brute = float(residual.get("brute_force_frontier_full_read_cost") or 0.0)
    want_cost = (float(residual.get("total_cert_cost") or 0.0) / brute) if brute > 0 else 0.0
    if abs(float(residual.get("cost_ratio") or 0.0) - want_cost) > 2e-6:
        errs.append("residual cost_ratio mismatch")
    return errs


# ---------------------------------------------------------------------------
# Full verification
# ---------------------------------------------------------------------------

def _refs(units: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"doc_id": u.unit.doc_id, "kind": u.unit.kind, "unit_id": u.unit.unit_id,
             "page_number": u.unit.page_number} for u in units]


def _legacy_errors(bundle: Mapping[str, Any], norm: list[dict]) -> list[str]:
    errs: list[str] = []
    docs_by_sha = {doc_digest(e["doc"]): e["doc"] for e in norm}
    for i, lp in enumerate(bundle.get("legacy_proofs") or []):
        kind, proof = str(lp.get("kind") or ""), lp.get("proof") or {}
        if kind == "extraction":
            doc = docs_by_sha.get(str(proof.get("doc_sha256") or ""))
            if doc is None:
                errs.append(f"legacy_proofs[{i}]: doc_sha256 matches no corpus doc")
            elif not verify_proof(proof, doc).get("ok"):
                errs.append(f"legacy_proofs[{i}]: extraction proof replay failed")
        elif kind == "corpus":
            items = [(e["doc_id"], e["doc"], e["role"]) for e in norm]
            if not verify_corpus_proof(proof, items).get("ok"):
                errs.append(f"legacy_proofs[{i}]: corpus proof replay failed")
        elif kind == "repair":
            if not norm:
                errs.append(f"legacy_proofs[{i}]: repair proof needs documents")
                continue
            from ..heal import verify_repair_trace
            ok, terrs = verify_repair_trace(proof.get("repair_trace") or [],
                                            proof.get("fields") or {}, norm[0]["doc"])
            if not ok:
                errs.append(f"legacy_proofs[{i}]: repair replay failed {terrs[:2]}")
    return errs


def verify_cert_bundle(bundle: Any, docs: Any = None, *,
                       program_facts: Any = None, program_items: Any = None,
                       program_tables_reconciliation: Any = None,
                       program_holes: Any = None, program_struck_spans: Any = None,
                       program_temporal_rules: Any = None,
                       program_valid_as_of: str | None = None,
                       program_filed_as_of: str | None = None,
                       firewall_claims: Any = None) -> dict[str, Any]:
    """Verify a ``qleric-proof/v1`` bundle offline at $0.

    ``docs`` accepts the partitioner corpus forms. Without docs, only
    schema + tamper-lock + internal-consistency checks run (reported as
    skipped, never silently passed).
    """
    t0 = time.perf_counter()
    errors: list[str] = []
    checks: dict[str, Any] = {}
    schema_errs = validate_cert_bundle(bundle)
    checks["schema"] = not schema_errs
    errors.extend(schema_errs)
    if not isinstance(bundle, Mapping):
        return {"ok": False, "schema_ok": False, "errors": errors, "checks": checks,
                "proof_version": None, "verdict": None,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    sha_ok = _is_hex64(bundle.get("bundle_sha256")) and \
        str(bundle.get("bundle_sha256")) == cert_bundle_sha256(bundle)
    checks["bundle_sha"] = bool(sha_ok)
    if not sha_ok:
        errors.append("bundle_sha256 mismatch (tamper lock)")
    threat_errs = _threat_errors(bundle)
    checks["threat_internal"] = not threat_errs
    errors.extend(threat_errs)
    resid_errs = _residual_errors(bundle)
    checks["residual_internal"] = not resid_errs
    errors.extend(resid_errs)
    if docs is None:
        checks["corpus"] = checks["partition"] = checks["mutation"] = checks["legacy"] = None
    else:
        norm = normalize_corpus(docs)
        tuples = [(e["doc_id"], e["doc"], e["role"]) for e in norm]
        corpus_sha = corpus_digest([(e["doc_id"], e["role"], doc_digest(e["doc"]))
                                    for e in norm])
        corpus_ok = corpus_sha == str(bundle.get("corpus_sha256") or "")
        checks["corpus"] = corpus_ok
        if not corpus_ok:
            errors.append("corpus_sha256 mismatch")
        part_ok = True
        try:
            replay = partition_corpus(tuples, dict(bundle.get("predicate_spec") or {}))
        except Exception as e:  # fail closed, report deterministic rejection
            replay = None
            part_ok = False
            errors.append(f"partition replay raised {e!r}")
        if replay is not None:
            if str(bundle.get("partition_sha256") or "") != str(replay.partition_sha256 or ""):
                part_ok = False
                errors.append("partition_sha256 mismatch")
            cov = bundle.get("coverage_summary") or {}
            if {str(k): int(v) for k, v in (cov.get("counts") or {}).items()} != \
                    {str(k): int(v) for k, v in replay.counts.items() if v or k in (cov.get("counts") or {})}:
                part_ok = False
                errors.append("coverage counts mismatch")
            stored_w = [{k: w.get(k) for k in (*_WITNESS_KEYS, "witness_id")}
                        for w in (bundle.get("exclusion_witnesses") or [])]
            replay_w = [w.to_dict() for w in replay.witnesses]
            if stored_w != replay_w:
                part_ok = False
                errors.append("exclusion witness set mismatch")
            stored_holes = [{k: h.get(k) for k in _REF_KEYS}
                            for h in (bundle.get("unverified_holes") or [])]
            if stored_holes != _refs(replay.holes):
                part_ok = False
                errors.append("unverified hole set mismatch")
            stored_ops = [{k: u.get(k) for k in _REF_KEYS}
                          for u in (bundle.get("operative_units") or [])]
            if stored_ops != _refs([u for u in replay.units
                                    if u.classification == OPERATIVE_POSITIVE]):
                part_ok = False
                errors.append("operative unit set mismatch")
            want_verdict = _derive_verdict(
                replay,
                bundle.get("threat_model_report")
                if isinstance(bundle.get("threat_model_report"), Mapping) else None,
                bundle.get("residual_audit"))
            if str(bundle.get("verdict") or "") != want_verdict:
                part_ok = False
                errors.append(f"verdict mismatch: stored {bundle.get('verdict')!r} "
                              f"!= recomputed {want_verdict!r}")
            residual = bundle.get("residual_audit")
            if isinstance(residual, Mapping):
                # Audit population is the primary-only (deduped) queue, not
                # the raw residual_queue (page+section overlaps collapse).
                want_resid = len(_residual_units(
                    replay, primary_only=bool(residual.get("primary_only", True))))
                if int(residual.get("residual_total") or 0) != want_resid \
                        or int(residual.get("total_units") or 0) != len(replay.units):
                    part_ok = False
                    errors.append("residual audit totals mismatch vs replay")
            threat = bundle.get("threat_model_report")
            live_sha = str((threat or {}).get("live_partition_sha256") or "") \
                if isinstance(threat, Mapping) else ""
            if live_sha and live_sha != str(replay.partition_sha256 or ""):
                part_ok = False
                errors.append("threat live_partition_sha256 mismatch")
        checks["partition"] = part_ok
        mut_ok = True
        mutation = bundle.get("mutation")
        if isinstance(mutation, Mapping):
            try:
                run2 = mutate_corpus(tuples, dict(bundle.get("predicate_spec") or {}),
                                     seed=int(mutation.get("seed") or 0))
            except Exception as e:
                mut_ok = False
                errors.append(f"mutation replay raised {e!r}")
            else:
                if str(mutation.get("mutation_run_sha256") or "") != run2.mutation_run_sha256:
                    mut_ok = False
                    errors.append("mutation_run_sha256 mismatch")
                if [n.to_dict() for n in run2.needles] != (mutation.get("needles") or []):
                    mut_ok = False
                    errors.append("mutation needles mismatch")
        checks["mutation"] = mut_ok
        legacy_errs = _legacy_errors(bundle, norm)
        checks["legacy"] = not legacy_errs
        errors.extend(legacy_errs)
    program_trace = bundle.get("program_trace") if isinstance(bundle, Mapping) else None
    if isinstance(program_trace, Mapping):
        rep = replay_program_trace(
            dict(program_trace), program_facts,
            items=program_items, tables_reconciliation=program_tables_reconciliation,
            holes=program_holes, struck_spans=program_struck_spans,
            temporal_rules=program_temporal_rules,
            docs=docs,
            valid_as_of=program_valid_as_of,
            filed_as_of=program_filed_as_of)
        checks["program_trace"] = bool(rep.get("ok"))
        if not rep.get("ok"):
            errors.extend(f"program_trace replay failed: {e}"
                          for e in rep.get("errors") or ["unknown replay failure"])
    else:
        checks["program_trace"] = None
    _norm_tuples = None
    if docs is not None:
        try:
            _norm_tuples = [(e["doc_id"], e["doc"], e["role"])
                            for e in normalize_corpus(docs)]
        except Exception:
            _norm_tuples = docs
    table_rec = bundle.get("table_reconciliation") if isinstance(bundle, Mapping) else None
    if isinstance(table_rec, Mapping):
        if docs is None:
            _terrs = validate_table_reconciliation(dict(table_rec))
            checks["table_reconciliation"] = not _terrs
            errors.extend(f"table_reconciliation: {e}" for e in _terrs)
        else:
            _rep_t = replay_table_reconciliation(dict(table_rec), _norm_tuples)
            checks["table_reconciliation"] = bool(_rep_t.get("ok"))
            if not _rep_t.get("ok"):
                errors.extend(f"table_reconciliation replay failed: {e}"
                              for e in _rep_t.get("errors") or ["unknown replay failure"])
    else:
        checks["table_reconciliation"] = None
    fw_block = bundle.get("firewall_verdicts") if isinstance(bundle, Mapping) else None
    if isinstance(fw_block, Mapping):
        if docs is None:
            _ferrs = validate_firewall_verdicts(dict(fw_block))
            checks["firewall_verdicts"] = not _ferrs
            errors.extend(f"firewall_verdicts: {e}" for e in _ferrs)
        else:
            _rep_fw = replay_firewall_verdicts(
                dict(fw_block), _norm_tuples, claims=firewall_claims)
            checks["firewall_verdicts"] = bool(_rep_fw.get("ok"))
            if not _rep_fw.get("ok"):
                errors.extend(f"firewall_verdicts replay failed: {e}"
                              for e in _rep_fw.get("errors") or ["unknown replay failure"])
    else:
        checks["firewall_verdicts"] = None
    ok = all(v is not False for v in checks.values()) and not errors
    return {
        "ok": bool(ok),
        "schema_ok": bool(checks.get("schema")),
        "errors": errors,
        "checks": checks,
        "proof_version": bundle.get("proof_version"),
        "verdict": bundle.get("verdict"),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
