"""Verification spine: reconcile -> invariants -> decision gate -> proof bundles."""
from .gate import (
    ABSTAIN_CERTIFIED,
    DECISIONS,
    NEEDS_REVIEW,
    VERIFIED,
    VERIFIED_FAST,
    scan_field_candidates,
    verify_result,
)
from .corpus_proof import corpus_digest, export_corpus_proof, verify_corpus_proof
from .invariants import check_invariants
from .proof import doc_digest, export_proof, verify_proof
from .cert_bundle import (
    CERT_BUNDLE_VERSION,
    CERT_PROOF_VERSION,
    build_cert_bundle,
    build_firewall_verdicts_block,
    build_table_reconciliation_block,
    cert_bundle_sha256,
    firewall_verdicts_sha256,
    replay_firewall_verdicts,
    replay_program_trace,
    replay_table_reconciliation,
    table_reconciliation_sha256,
    validate_cert_bundle,
    validate_firewall_verdicts,
    validate_table_reconciliation,
    verify_cert_bundle,
    wrap_legacy_proof,
)
from .viewer import export_audit_html, write_audit_html
from .reconcile import reconcile_candidates

__all__ = [
    "ABSTAIN_CERTIFIED",
    "DECISIONS",
    "NEEDS_REVIEW",
    "build_cert_bundle",
    "cert_bundle_sha256",
    "validate_cert_bundle",
    "verify_cert_bundle",
    "replay_program_trace",
    "build_firewall_verdicts_block",
    "build_table_reconciliation_block",
    "firewall_verdicts_sha256",
    "replay_firewall_verdicts",
    "replay_table_reconciliation",
    "table_reconciliation_sha256",
    "validate_firewall_verdicts",
    "validate_table_reconciliation",
    "wrap_legacy_proof",
    "export_audit_html",
    "write_audit_html",
    "CERT_BUNDLE_VERSION",
    "CERT_PROOF_VERSION",
    "VERIFIED",
    "VERIFIED_FAST",
    "check_invariants",
    "corpus_digest",
    "doc_digest",
    "export_corpus_proof",
    "export_proof",
    "reconcile_candidates",
    "scan_field_candidates",
    "verify_corpus_proof",
    "verify_proof",
    "verify_result",
]
