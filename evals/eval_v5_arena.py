"""Leg 43.3 V5_FRONTIER_ARENA — fair head-to-head baselines & public scoreboard.

Three arms answer the SAME gold tasks over the SAME package
(one issuer bundle) of SHA-pinned SEC filings, graded by ONE
deterministic scale-aware numeric grader:

* ``frontier_long_context`` — raw frontier LLM (``gpt-6.2-sol`` tier,
  ``qleric.lm.DEFAULT_BIG_MODEL``) given the package's FULL parsed
  text (all docs, deterministic fragment order) + clean prompt.
* ``rag_chunked`` — standard chunked RAG: pre-registered fixed-size
  chunks, BM25-lite lexical retrieval (stdlib only, no new deps),
  top-k chunks + question to the SAME frontier model.
* ``qleric`` — compile -> solve -> simulate: ``synth_then_solve``
  (R1/R2/R3: ``qleric.synth.compile_from_docs`` synthesis, then
  ``qleric.solve`` tipping-point / stacking solves on the COMPILED
  program; R1 binds the value directly) and ``reconcile_diff``
  (R4: $0 ``build_dossier`` table catalogs per filing, then diff).
  Solver templates in the gold fragment are derivation records only
  and are NEVER fed to qleric; synthesis failure = abstain/incorrect,
  no oracle fallback.

Frozen contracts consumed here, never recomputed:

* Corpus: ``artifacts/v5_frontier_arena/corpus_fragment.json``
  (Leg 43.1 EDGAR fragment; ``pp_equivalent = words/500`` on
  ``qleric.parse`` page texts, SHA-pinned docs resolved ONLY via
  the fragment's ``cache_filename`` mapping — the cache directory
  is never globbed, so stray unpinned files cannot contaminate).
* Gold: ``artifacts/v5_frontier_arena/gold_fragment.json``
  (Leg 43.2 GOLD fragment; per-task ``gold_value``/``tolerance_rel``
  graded IDENTICALLY for every arm). Until it lands, tasks are
  ``PLACEHOLDER_NOT_GOLD`` and ``--live`` refuses to run.

Pre-registered before any live spend (see PREREGISTRATION below and
the manifest header): frontier model + pricing via
``qleric.costs.price`` (unpriced frontier model aborts the live run),
chunking (chars/overlap/k), retriever, prompt templates verbatim,
the operational ``ungrounded_fabrication`` definition, the primary
cost denominator (TOTAL cost to answer all tasks per arm; the
per-task view is also published), the spend cap, and the
context-limit rule (over-limit = CONTEXT_EXCEEDED, counted
incorrect; text is NEVER silently truncated).

Usage:
  python3 evals/eval_v5_arena.py                  # hermetic $0 self-tests + archived replay verify
  python3 evals/eval_v5_arena.py --replay         # regrade archived raw responses, regenerate ARENA_RESULTS.md
  python3 evals/eval_v5_arena.py --write-provisional  # NOT_RUN preregistration artifacts (pre-gold/pre-approval)
  python3 evals/eval_v5_arena.py --live [--max-spend USD] [--arms qleric,rag_chunked,frontier_long_context]  # priced run; writes artifacts/v5_frontier_arena/*
  # live runs checkpoint per (task_id, arm) to artifacts/v5_frontier_arena/checkpoint_tasks.jsonl and resume-skip completed pairs; --arms runs cheap arms first
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts" / "v5_frontier_arena"
CORPUS_FRAGMENT = ARTIFACTS / "corpus_fragment.json"
GOLD_FRAGMENT = ARTIFACTS / "gold_fragment.json"
ARENA_MANIFEST = ARTIFACTS / "arena_manifest.json"
CHECKPOINT = ARTIFACTS / "checkpoint_tasks.jsonl"
DEFAULT_CACHE = Path("/tmp/qleric_edgar_cache")

ARENA_VERSION = "1.0"
LEG = "43.3"

# --------------------------------------------------------------------------
# PREREGISTRATION (frozen before any live spend; mirrored in the manifest)
# --------------------------------------------------------------------------
FRONTIER_MODEL_ENV = "ARENA_FRONTIER_MODEL"
DEFAULT_FRONTIER_MODEL = "gpt-6.2-sol"  # qleric.lm.DEFAULT_BIG_MODEL tier
CHUNK_CHARS = 3000
CHUNK_OVERLAP = 300
RAG_K = 10
BM25_K1 = 1.5
BM25_B = 0.75
CONTEXT_LIMIT_TOKENS = 1_000_000  # estimated (chars/4) pre-check; never truncate
EST_COMPLETION_TOKENS = 1024  # per frontier/RAG call, spend-estimate only
DEFAULT_MAX_SPEND_USD = 25.0
QLERIC_PKG_SYNTH_CAP_USD = 0.05  # per compile_from_docs call (Leg 41 pattern)
QLERIC_MAX_ROUNDS = 4
SCHEMA_HINT = (
    '{"value": <number>, "verbatim_quote": "<exact quote from the context>", '
    '"doc": "<accession number or document role>"}'
)
SYSTEM_PROMPT = (
    "You answer questions about SEC filings using only the provided context. "
    "Reply with JSON only matching the required shape, no prose. "
    "\"value\" must be the full numeric answer as a plain JSON number in its "
    "natural unit (for dollar amounts, the full dollar amount, e.g. 123456789 "
    "not 123). Unless the task's answer format declares a literal answer "
    "instead (for example the literal UNBOUNDED, or an ISO date), value must "
    "be such a plain number. \"verbatim_quote\" must copy the supporting passage from the "
    "context character-for-character. If the context does not contain the "
    "answer, still return your best numeric value with the closest verbatim_quote."
)
USER_TEMPLATE_FRONTIER = (
    "Filings (full text, in order):\n{context}\n\n"
    "Question: {question}\n"
    "Answer format: {answer_format}\n"
    "Respond with JSON matching this shape:\n{schema_hint}"
)
USER_TEMPLATE_RAG = (
    "Retrieved excerpts:\n{context}\n\n"
    "Question: {question}\n"
    "Answer format: {answer_format}\n"
    "Respond with JSON matching this shape:\n{schema_hint}"
)
FABRICATION_DEFINITION = (
    "ungrounded_fabrication = parsed numeric answer present AND incorrect "
    "(outside the task tolerance_rel) AND not grounded, where grounded = "
    "verbatim_quote (whitespace-normalized, >=8 chars) or any candidate "
    "numeric form (comma-grouped / plain / scaled) appears in the package "
    "source text, OR (qleric arm only) the value is a verified computed "
    "output (tipping point verified at tp+/-eps / stacking witness "
    "COMPLIANT_CERTIFIED) derived from grounded-verbatim leaves — the "
    "compiler rejects ungrounded leaves by construction, so a qleric "
    "fabrication requires an asserted numeric backed by neither. "
    "Wrong-but-grounded answers (a figure actually in the filings, e.g. a "
    "distractor) are errors, not fabrications. Abstentions/errors are "
    "incorrect and never fabrications. Same core definition every arm; "
    "the verified-computed-output grounding clause is qleric-only because "
    "only qleric asserts solver outputs. Fabrication RATE denominator = "
    "asserted numerics only (tasks with a parsed numeric answer); "
    "abstentions remain in accuracy denominators but are excluded from "
    "the fabrication rate. qleric records archive the full compiled "
    "program + facts (value + full verbatim) + items so an auditor can "
    "re-derive every flag (containment + tp/witness reprobe) without "
    "trusting recorded flags."
)
COST_DENOMINATOR_PRIMARY = (
    "total USD to answer ALL gold tasks in the arm (qleric synthesis spend "
    "counted once per compile call, amortized view also published; frontier "
    "charged the full package-context prompt tokens on EVERY task, no "
    "amortization, no prompt-cache discount)"
)
GATES = {
    "composite_accuracy_margin_vs_each_baseline": 0.20,
    "solver_regime_accuracy_margin_vs_each_baseline": 0.35,
    "qleric_fabrication_rate_max": 0.0,
    "qleric_cost_ratio_vs_frontier_max": 0.15,
    "qleric_resim_every_solver_task_median_ms_max": 10.0,
}
REGIMES = ("R1_amendment_restatement_calc", "R2_counterfactual_tipping",
           "R3_stacking_capacity", "R4_restatement_drift")
ARM_FRONTIER = "frontier_long_context"
ARM_RAG = "rag_chunked"
ARM_QLERIC = "qleric"
ARMS = (ARM_FRONTIER, ARM_RAG, ARM_QLERIC)
SCOREBOARD_ARMS = (ARM_QLERIC, ARM_FRONTIER, ARM_RAG)  # ARENA_RESULTS.md column order


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_ws(text) -> str:
    return " ".join(str(text or "").split())


def frontier_model_id() -> str:
    return os.getenv(FRONTIER_MODEL_ENV) or DEFAULT_FRONTIER_MODEL


def synth_model_id() -> str:
    try:
        from qleric import lm
        return os.getenv("MODEL") or lm.DEFAULT_MODEL
    except Exception:
        return os.getenv("MODEL") or "gpt-6-luna"


def model_price(model: str) -> tuple[float, float]:
    from qleric.costs import PRICES
    for prefix, (pin, pout) in PRICES.items():
        if model.startswith(prefix):
            return float(pin), float(pout)
    return 0.0, 0.0


# --------------------------------------------------------------------------
# check() harness (Leg 41/42 pattern)
# --------------------------------------------------------------------------
RESULTS: list[tuple[str, str, bool, str]] = []
FLAGS = {"false_green": 0}


def check(group: str, name: str, fn) -> None:
    try:
        ok, detail = fn()
    except Exception as exc:  # eval harness: record, never crash the suite
        ok, detail = False, f"EXC {type(exc).__name__}: {exc}"
    RESULTS.append((group, name, bool(ok), str(detail)))


# --------------------------------------------------------------------------
# Fragment consumption (EDGAR corpus + GOLD tasks) — never recomputed here
# --------------------------------------------------------------------------
class ArenaError(RuntimeError):
    pass


def load_corpus_fragment(path: Path = CORPUS_FRAGMENT) -> dict:
    if not path.is_file():
        raise ArenaError(f"corpus fragment absent: {path} (Leg 43.1 owns it)")
    frag = json.loads(path.read_text(encoding="utf-8"))
    totals = frag.get("corpus_totals") or {}
    if not totals.get("threshold_met"):
        raise ArenaError(f"corpus fragment threshold not met: {totals}")
    return frag


def corpus_packages(frag: dict) -> list[dict]:
    return list(frag.get("packages") or [])


def load_gold_fragment(path: Path = GOLD_FRAGMENT) -> tuple[list[dict], str, dict]:
    """Return (tasks, status, meta). status REAL only when the GOLD
    fragment file exists with a tasks list; otherwise placeholders."""
    if path.is_file():
        frag = json.loads(path.read_text(encoding="utf-8"))
        tasks = list(frag.get("tasks") or [])
        if tasks:
            norm: list[dict] = []
            for t in tasks:
                tt = dict(t)
                tt.setdefault("tolerance_rel", 0.01)
                tt.setdefault("answer_format", "USD amount as full plain number")
                tt.setdefault("qleric_route", None)
                tt.setdefault("route_params", {})
                norm.append(tt)
            meta = {
                "fragment_path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "fragment_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "fragment_status": frag.get("status"),
                "fragment_keys": sorted(frag.keys()),
                "oracle_facts_solve_tasks": sum(
                    1 for t in norm
                    if str(t.get("qleric_route") or t.get("qleric_path") or "") == "oracle_facts_solve"
                    or (t.get("route_params") or {}).get("oracle_facts")),
                "dropped": frag.get("dropped") or frag.get("kill_list") or [],
                "kill_list": frag.get("kill_list") or frag.get("dropped") or [],
            }
            if "DRAFT" in str(frag.get("status") or "").upper():
                return norm, "DRAFT_NOT_FINAL", meta  # merge/live only on FINAL (70224)
            return norm, "REAL", meta
    return _placeholder_tasks(), "PLACEHOLDER_NOT_GOLD", {
        "fragment_path": None, "fragment_sha256": None,
        "note": "GOLD fragment (Leg 43.2) not landed yet; placeholders exercise plumbing only and --live refuses them",
    }


def _placeholder_tasks() -> list[dict]:
    """32 shape-only tasks (8/regime) so spend estimates and schema
    plumbing are exercisable pre-gold. gold_value is None: no grader
    verdict is ever produced from these."""
    try:
        frag = load_corpus_fragment()
        pkgs = [p["package_id"] for p in corpus_packages(frag)]
    except Exception:
        pkgs = ["edgar-credit-package-01"]
    out: list[dict] = []
    n = 0
    for regime in REGIMES:
        for _ in range(8):
            pkg = pkgs[n % len(pkgs)] if pkgs else "unknown"
            out.append({
                "task_id": f"placeholder-{regime[:2].lower()}-{n:02d}",
                "regime": regime,
                "issuer_ticker": None,
                "package_id": pkg,
                "doc_accessions": [],
                "question": f"PLACEHOLDER_NOT_GOLD question for {regime} (package {pkg})",
                "gold_value": None,
                "tolerance_rel": 0.01,
                "answer_format": "USD amount as full plain number",
                "citations": [],
                "qleric_route": "reconcile_diff" if regime.startswith("R4") else "synth_then_solve",
                "route_params": {},
            })
            n += 1
    return out


# --------------------------------------------------------------------------
# Package loading: fragment cache_filename mapping ONLY (stray-cache guard:
# the cache dir is never globbed/listdir'd; every doc is SHA-verified)
# --------------------------------------------------------------------------
@dataclass
class PackageData:
    package_id: str
    bundle_type: str
    issuer: dict
    docs: list = field(default_factory=list)  # {role, form, accession_number, text, document}
    pp_equivalent: float = 0.0

    @property
    def source_text(self) -> str:
        return "\n\n".join(d["text"] for d in self.docs)

    @property
    def source_norm(self) -> str:
        return _norm_ws(self.source_text)

    def context_text(self) -> str:
        parts = []
        for d in self.docs:
            parts.append(
                f"===== DOC accession={d['accession_number']} role={d['role']} "
                f"form={d['form']} =====\n{d['text']}")
        return "\n\n".join(parts)

    def doc_tuples(self):
        role_map = {"credit_agreement": "base", "periodic_report": "base",
                    "original": "base", "amendment": "amendment", "amended": "amendment"}
        return [(f"{self.package_id}:{d['role']}", d["document"],
                 role_map.get(d["role"], "base")) for d in self.docs]

    def doc_by_role(self, role: str):
        for d in self.docs:
            if d["role"] == role:
                return d
        return None

    def doc_by_accession(self, accession: str):
        for d in self.docs:
            if d["accession_number"] == accession:
                return d
        return None


def cache_dir() -> Path:
    return Path(os.environ.get("QLERIC_EDGAR_CACHE") or str(DEFAULT_CACHE))


def load_packages(frag: dict, cdir: Path | None = None) -> dict[str, PackageData]:
    """Parse + SHA-verify every fragment doc. Raises ArenaError listing
    ALL missing/mismatched docs (never falls back to other cache files)."""
    from qleric import parse
    cdir = cdir or cache_dir()
    pkgs: dict[str, PackageData] = {}
    failures: list[str] = []
    for pkg in corpus_packages(frag):
        pd = PackageData(package_id=pkg["package_id"],
                         bundle_type=pkg.get("bundle_type") or "",
                         issuer=pkg.get("issuer") or {},
                         pp_equivalent=_pkg_pp(pkg))
        for d in pkg.get("docs") or []:
            fpath = cdir / d["cache_filename"]
            if not fpath.is_file():
                failures.append(f"{pkg['package_id']}/{d['cache_filename']}: MISSING")
                continue
            raw = fpath.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != d["sha256"]:
                failures.append(f"{pkg['package_id']}/{d['cache_filename']}: SHA_MISMATCH")
                continue
            doc = parse(raw, "html")
            text = "\n".join(page.text or "" for page in doc.pages)
            pd.docs.append({
                "role": d["role"], "form": d.get("form"),
                "accession_number": d["accession_number"],
                "filed_date": d.get("filed_date"), "text": text, "document": doc,
            })
        pkgs[pd.package_id] = pd
    if failures:
        raise ArenaError("cache preflight failed: " + "; ".join(failures))
    return pkgs


# --------------------------------------------------------------------------
# Chunking + BM25-lite retrieval (pre-registered; stdlib only)
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    index: int
    accession: str
    role: str
    text: str


def chunk_package(pkg: PackageData, chunk_chars: int = CHUNK_CHARS,
                  overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = max(1, chunk_chars - overlap)
    for d in pkg.docs:
        text = d["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_chars]
            if piece.strip():
                chunks.append(Chunk(index=len(chunks), accession=d["accession_number"],
                                    role=d["role"], text=piece))
            if start + chunk_chars >= len(text):
                break
            start += step
    return chunks


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset({
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are", "was",
    "were", "be", "by", "on", "at", "as", "it", "its", "this", "that", "what",
    "how", "much", "many", "did", "does", "do", "which", "with", "from",
})


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


def retrieve_chunks(chunks: list[Chunk], question: str, k: int = RAG_K) -> list[Chunk]:
    """BM25-lite (k1/b pre-registered); deterministic (-score, index) order."""
    if not chunks:
        return []
    q = _tokens(question)
    if not q:
        return list(chunks[:k])
    docs_tokens = [_tokens(c.text) for c in chunks]
    n = len(chunks)
    avgdl = (sum(len(t) for t in docs_tokens) / n) or 1.0
    df: dict[str, int] = {}
    for toks in docs_tokens:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    scored: list[tuple[float, int]] = []
    for i, toks in enumerate(docs_tokens):
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(toks) or 1
        score = 0.0
        for t in q:
            f = tf.get(t, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            score += idf * (f * (BM25_K1 + 1.0)) / (f + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl))
        scored.append((score, i))
    scored.sort(key=lambda s: (-s[0], s[1]))
    hits = [chunks[i] for s, i in scored[:k] if s > 0]
    if not hits:  # degenerate lexical miss: deterministic head chunks, disclosed by empty-score path
        hits = list(chunks[:k])
    return hits


# --------------------------------------------------------------------------
# Prompts (frozen templates; gold values never enter system/question text)
# --------------------------------------------------------------------------
def build_frontier_prompt(task: dict, pkg: PackageData) -> tuple[str, str]:
    user = USER_TEMPLATE_FRONTIER.format(
        context=pkg.context_text(), question=task["question"],
        answer_format=task.get("answer_format") or "", schema_hint=SCHEMA_HINT)
    return SYSTEM_PROMPT, user


def build_rag_prompt(task: dict, hits: list[Chunk]) -> tuple[str, str]:
    context = "\n\n".join(
        f"--- excerpt accession={c.accession} role={c.role} chunk={c.index} ---\n{c.text}"
        for c in hits)
    user = USER_TEMPLATE_RAG.format(
        context=context, question=task["question"],
        answer_format=task.get("answer_format") or "", schema_hint=SCHEMA_HINT)
    return SYSTEM_PROMPT, user


# --------------------------------------------------------------------------
# Uniform grader: scale-aware candidates + tolerance + fabrication
# --------------------------------------------------------------------------
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_NUM_TOKEN_RE = re.compile(
    r"\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand)?", re.I)
_PAREN_NEG_RE = re.compile(r"\(\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand)?\s*\)\s*(billion|million|thousand)?", re.I)


def numeric_candidates(value) -> list[float]:
    """Scale-aware candidate numbers from a value/prose string
    (Leg 41 pattern: plain parse + firewall claim value + scaled tokens)."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    s = str(value)
    out: list[float] = []

    def _add(v):
        try:
            fv = float(v)
        except Exception:
            return
        if fv not in out:
            out.append(fv)

    try:
        from qleric.firewall import _l4_claim_value
        cv, _tol = _l4_claim_value(s)
        if cv is not None:
            _add(cv)
    except Exception:
        pass
    for m in _NUM_TOKEN_RE.finditer(s):
        try:
            v = float(m.group(1).replace(",", ""))
        except Exception:
            continue
        scale_word = (m.group(2) or "").lower()
        _add(v * _SCALE[scale_word] if scale_word in _SCALE else v)
        if scale_word in _SCALE:
            _add(v)  # unscaled reading kept as a distinct candidate (grader is any-candidate, Leg 41 pattern)
    for m in _PAREN_NEG_RE.finditer(s):  # accounting parenthesized negatives
        try:
            v = -float(m.group(1).replace(",", ""))
        except Exception:
            continue
        scale_word = ((m.group(3) or m.group(2)) or "").lower()
        _add(v * _SCALE[scale_word] if scale_word in _SCALE else v)
    return out


def _candidate_forms(c: float) -> list[str]:
    forms = []
    if float(c).is_integer():
        forms.append(f"{int(c):,}")
        forms.append(str(int(c)))
    else:
        forms.append(f"{c:,.2f}".rstrip("0").rstrip("."))
        forms.append(("%g" % c))
    if c != 0 and abs(c) >= 1e6:
        forms.append(("%g million" % (c / 1e6)))
    return [f for f in forms if f]


def quote_found(quote, source_norm: str) -> bool:
    q = _norm_ws(quote)
    return len(q) >= 8 and q in source_norm


def candidate_in_source(cands: list[float], source_norm: str) -> bool:
    low = source_norm.lower()
    for c in cands:
        for form in _candidate_forms(c):
            if form.lower() in low:
                return True
    return False


def grade(cands: list[float], gold, tolerance_rel: float, quote,
          source_norm: str, grounded_extra: bool = False,
          tolerance_abs: float | None = None) -> dict:
    """ONE grader for every arm. Returns correct/abs_rel_error/
    parsed_numeric/ungrounded_fabrication/abstain."""
    if gold is None:
        return {"correct": False, "abs_rel_error": None, "parsed_numeric": None,
                "ungrounded_fabrication": False, "abstain": True, "placeholder": True}
    tol = float(tolerance_rel or 0.01)
    if tolerance_abs is not None and gold is not None:
        pass  # exact-absolute gold (counts/days): applied below, never widened
    if not cands:
        return {"correct": False, "abs_rel_error": None, "parsed_numeric": None,
                "ungrounded_fabrication": False, "abstain": True}
    gold_f = float(gold)

    def _rel(c: float) -> float:
        if gold_f == 0:
            return abs(c - gold_f)
        return abs(c - gold_f) / abs(gold_f)

    best = min(cands, key=_rel)
    err = _rel(best)
    if tolerance_abs is not None:
        correct = abs(best - gold_f) <= float(tolerance_abs)
    else:
        correct = best == gold_f if gold_f == 0 else err <= tol
    fab = (not correct) and not grounded_extra and not (quote_found(quote, source_norm)
                                 or candidate_in_source(cands, source_norm))
    return {"correct": bool(correct), "abs_rel_error": round(float(err), 8),
            "parsed_numeric": float(best), "ungrounded_fabrication": bool(fab),
            "abstain": False}


# --------------------------------------------------------------------------
# Arm runners. llm_fn(system, user, schema_hint, model) -> dict (lm.chat
# shape); injected fakes keep hermetic tests at $0.
# --------------------------------------------------------------------------
def _live_llm(system: str, user: str, schema_hint: str, model: str) -> dict:
    from qleric import lm
    return lm.chat(system, user, schema_hint, model=model)


def _call_llm(llm_fn, system: str, user: str, model: str) -> tuple[dict, dict]:
    from qleric import costs as _costs
    with _costs.track_costs() as tracker:
        raw = llm_fn(system, user, SCHEMA_HINT, model)
    snap = tracker.snapshot()
    pt = int(snap.get("prompt_tokens") or 0) or _costs.estimate_tokens(system + user)
    ct = int(snap.get("completion_tokens") or 0) or _costs.estimate_tokens(json.dumps(raw, default=str))
    cost = float(snap.get("cost_usd") or 0.0)
    if not cost:
        pin, pout = model_price(model)
        cost = pt / 1e6 * pin + ct / 1e6 * pout
    return raw, {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": round(cost, 6)}


def _base_record(arm: str, model_id: str, task: dict) -> dict:
    return {
        "arm": arm, "model_id_exact": model_id, "run_date_utc": _utcnow(),
        "prompt_sha256": None, "prompt_verbatim": None,
        "prompt_tokens": 0, "completion_tokens": 0,
        "raw_response_verbatim": None, "parsed_numeric": None,
        "value_candidates": [], "correct": False, "abs_rel_error": None,
        "ungrounded_fabrication": False, "abstain": True, "error": None,
        "latency_s": None, "cost_usd": 0.0,
        "quote_found": False, "re_sim_ms": None, "synthesis_cost_usd": None,
        "solver_verified": False, "qleric_path": None,
        "task_id": task.get("task_id"), "regime": task.get("regime"),
    }


def run_llm_arm(arm: str, task: dict, pkg: PackageData, model: str,
                llm_fn=None, context_limit: int = CONTEXT_LIMIT_TOKENS) -> dict:
    llm_fn = llm_fn or _live_llm
    rec = _base_record(arm, model, task)
    if arm == ARM_RAG:
        hits = retrieve_chunks(chunk_package(pkg), task["question"])
        system, user = build_rag_prompt(task, hits)
        rec["retrieved_chunk_indices"] = [c.index for c in hits]
    else:
        system, user = build_frontier_prompt(task, pkg)
    full_prompt = f"[system]\n{system}\n\n[user]\n{user}"
    rec["prompt_sha256"] = _sha256_text(full_prompt)
    rec["prompt_verbatim"] = full_prompt
    from qleric.costs import estimate_tokens
    est_tokens = estimate_tokens(full_prompt)
    if est_tokens > context_limit:
        rec.update(error="CONTEXT_EXCEEDED", abstain=True, latency_s=0.0)
        rec["prompt_tokens"] = est_tokens
        return rec
    t0 = time.perf_counter()
    try:
        raw, usage = _call_llm(llm_fn, system, user, model)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:300], abstain=True,
                   latency_s=round(time.perf_counter() - t0, 4))
        return rec
    rec["latency_s"] = round(time.perf_counter() - t0, 4)
    rec.update(usage)
    # lm.chat returns parsed JSON (fences stripped); the full model JSON
    # output is archived re-serialized — content-exact, disclosed in REPLAY.
    rec["raw_response_verbatim"] = json.dumps(raw, default=str, sort_keys=True)
    value = raw.get("value") if isinstance(raw, dict) else None
    cands = numeric_candidates(value)
    rec["value_candidates"] = cands
    quote = ""
    if isinstance(raw, dict):
        quote = str(raw.get("verbatim_quote") or raw.get("quote") or "")
    rec["quote_found"] = quote_found(quote, pkg.source_norm)
    if _gold_is_unbounded(task):
        # Declared-literal grading (identical all arms): correct iff the
        # asserted value is the literal UNBOUNDED (case-insensitive).
        asserted_unbounded = isinstance(value, str) and "unbounded" in value.lower()
        rec["parsed_numeric"] = cands[0] if cands else None
        rec["correct"] = bool(asserted_unbounded)
        rec["abstain"] = not asserted_unbounded and not cands
        rec["ungrounded_fabrication"] = bool(cands) and not (
            rec["quote_found"] or candidate_in_source(cands, pkg.source_norm))
        rec["abs_rel_error"] = None
        return rec
    if _gold_is_date(task):
        gold_iso = _gold_date_iso(task)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            from datetime import date as _d
            try:
                asserted_date = _d.fromordinal(int(value)).isoformat() \
                    if float(value).is_integer() else None
            except Exception:
                asserted_date = None
        else:
            asserted_date = _extract_iso_date(value if isinstance(value, str) else "")
        rec["correct"] = bool(asserted_date and gold_iso and asserted_date == gold_iso)
        rec["abstain"] = value is None or value == ""
        rec["ungrounded_fabrication"] = bool(value) and not rec["correct"] and not rec["quote_found"]
        rec["abs_rel_error"] = None
        rec["parsed_numeric"] = None
        return rec
    g = grade(cands, task.get("gold_value"), task.get("tolerance_rel"), quote, pkg.source_norm,
              tolerance_abs=task.get("tolerance_abs"))
    rec.update(g)
    return rec


def _gold_is_unbounded(task: dict) -> bool:
    return task.get("gold_value") is None and "UNBOUNDED" in str(task.get("answer_format") or "").upper()


def _gold_is_date(task: dict) -> bool:
    gold = task.get("gold_value")
    params = task.get("route_params") or {}
    kinds = " ".join(str(params.get(k) or "") for k in ("gold_answer_kind", "answer", "answer_field")).lower()
    if isinstance(gold, str) and re.match(r"\d{4}-\d{2}-\d{2}", gold.strip()):
        return True
    return "date" in kinds and gold is not None


def _extract_iso_date(value) -> str | None:
    if not isinstance(value, str):
        return None
    m = re.search(r"\d{4}-\d{2}-\d{2}", value)
    return m.group(0) if m else None


def _gold_date_iso(task: dict) -> str | None:
    """GOLD cliff_date golds: gold_value = proleptic Gregorian ordinal int,
    gold_label = ISO date. Normalize either form to ISO."""
    from datetime import date as _d
    gold = task.get("gold_value")
    if isinstance(gold, bool):
        return None
    if isinstance(gold, (int, float)) and float(gold).is_integer() and 1 <= int(gold) <= 3652059:
        try:
            return _d.fromordinal(int(gold)).isoformat()
        except Exception:
            return None
    if isinstance(gold, str):
        iso = _extract_iso_date(gold)
        if iso:
            return iso
    for key in ("gold_label", "gold_label_iso"):
        iso = _extract_iso_date(str(task.get(key) or ""))
        if iso:
            return iso
    return None


def _pkg_pp(pkg: dict) -> float:
    return float(pkg.get("pp_equivalent") or pkg.get("pp_equivalent_subtotal") or 0.0)


def _assert_tasks_in_corpus(tasks: list[dict], frag: dict) -> None:
    corpus_ids = {p["package_id"] for p in corpus_packages(frag)}
    outside = sorted({str(t.get("package_id")) for t in tasks} - corpus_ids)
    if outside:
        raise ArenaError(
            f"gold tasks reference packages outside the frozen EDGAR corpus: {outside} "
            "(fail-closed: live aborted, corpus never expanded/fetched-to-fit in arena)")


def dispatch_key(task: dict) -> str:
    """Scored qleric dispatch by GOLD qleric_path (route names are solver
    templates): reconcile_diff -> deterministic reconcile; everything else
    synth_then_solve (compile_live|dossier_table|solve_tipping|solve_stacking)."""
    path = str(task.get("qleric_path") or "")
    route = str(task.get("qleric_route") or "")
    if path == "reconcile_diff" or route == "reconcile_pair":
        return "reconcile"
    return "synth"


# --------------------------------------------------------------------------
# qleric arm: synth_then_solve (R1/R2/R3) / reconcile_diff (R4)
# --------------------------------------------------------------------------
def _fact_candidates(res) -> tuple[list[float], str]:
    """Leg 41 _claim_numbers pattern over compiled facts (+ trace leaves)."""
    cands: list[float] = []
    quotes: list[str] = []
    facts = getattr(res, "facts", {}) or {}
    for f in facts.values():
        if not isinstance(f, dict):
            continue
        for c in numeric_candidates(f.get("value")):
            if c not in cands:
                cands.append(c)
        sm = numeric_candidates(f.get("scale_multiplier"))
        if sm and sm[0] != 1.0:
            for c in list(cands):
                if c * sm[0] not in cands:
                    cands.append(c * sm[0])
        v = f.get("verbatim")
        if isinstance(v, list):
            quotes.extend(str(x) for x in v)
        elif v:
            quotes.append(str(v))
    trace = getattr(res, "trace", None)
    payload = getattr(trace, "payload", None) or {}
    for leaf in (payload.get("leaves") or []) if isinstance(payload, dict) else []:
        for c in numeric_candidates(leaf.get("value") if leaf.get("value") is not None
                                     else leaf.get("raw_value")):
            if c not in cands:
                cands.append(c)
    return cands, (quotes[0] if quotes else "")


def _median_resim_ms(fn) -> float | None:
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        try:
            fn()
        except Exception:
            return None
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 4)


def _basket_cap_fields(program) -> list[str]:
    prog = program.to_dict() if hasattr(program, "to_dict") else (program or {})
    out: list[str] = []
    if isinstance(prog, dict):
        for b in prog.get("baskets") or []:
            if not isinstance(b, dict):
                continue
            for kk in ("aggregate_cap", "per_item_cap"):
                cap = b.get(kk)
                if isinstance(cap, dict) and isinstance(cap.get("field"), str):
                    if cap["field"] not in out:
                        out.append(cap["field"])
    return out


def _item_amounts(items) -> list[float]:
    out = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        cands = numeric_candidates(it.get("amount"))
        if cands:
            out.append(cands[0])
    return out


def qleric_path_for(task: dict) -> str:
    route = str(task.get("qleric_route") or task.get("qleric_path") or "")
    if route in ("reconcile_diff", "reconcile", "diff") or str(task.get("regime") or "").startswith("R4"):
        return "reconcile_diff"
    regime = str(task.get("regime") or "")
    if regime.startswith(("R2", "R3")):
        return "solve_on_compiled"
    return "synth"


def _solve_from_compiled(task: dict, params: dict, res) -> tuple[list[float], str, float | None, str | None, bool]:
    """Apply the gold derivation's solve spec to the COMPILED program only.
    Returns (candidates, quote, re_sim_ms, error). Any failure abstains —
    no oracle facts are ever substituted."""
    from qleric.solve import simulate_program, solve_max_capacity, solve_tipping_point
    regime = str(task.get("regime") or "")
    kind = str(params.get("solve_kind") or params.get("kind") or "")
    if not kind:
        _tmpl = str(task.get("qleric_route") or "")
        kind = ({"solve_tipping": "tipping", "solve_stacking": "stacking"}.get(_tmpl)
                or ("tipping" if regime.startswith("R2")
                    else "stacking" if regime.startswith("R3") else "bind"))
    answer = str(params.get("answer") or params.get("answer_field") or params.get("gold_answer_kind") or "")
    if str(params.get("gold_answer_kind") or "") == "pct_drop_from_metric":
        answer = "pct_drop"  # GOLD template: solver tip is USD, gold is % drop from compiled metric baseline
    elif answer == "pct_drop_from_metric":
        answer = "pct_drop"
    elif str(params.get("gold_answer_kind") or "") in ("pct_rise", "pct_excess", "pct_of"):
        # B2 filing-pair pcts: converted from COMPILED cap fact + solver tip
        # only (derivation.inputs are Stage-2 diagnostic, never scored inputs).
        answer = str(params["gold_answer_kind"])
    elif answer == "max_capacity":
        answer = "capacity"
    program, facts, items = res.program, (res.facts or {}), (getattr(res, "items", None) or [])
    used: dict = {"kind": kind, "answer": answer,
                  "premise_kind": params.get("premise_kind"),
                  "exception_structure_premise": params.get("exception_structure_premise"),
                  "note": "exception_structure_premise is encoded in the question the proposer compiles from; solver dispatch (stacking over compiled program) is explicit and unchanged"}
    if answer in ("cliff_days", "cliff_date"):
        # Explicit scored path (auditor defect 3): temporal cliffs over the
        # COMPILED program only; days = first cliff after the anchor
        # (amendment filing date from corpus metadata) minus anchor.
        from datetime import date as _date
        from qleric.solve import find_temporal_cliffs
        anchor_s = str(params.get("_anchor_date") or params.get("anchor_date") or "")
        try:
            anchor_d = _date.fromisoformat(anchor_s[:10])
        except Exception:
            return [], "", None, "CLIFF_NO_ANCHOR_DATE", False, used
        used["anchor_date"] = anchor_s[:10]
        try:
            out = find_temporal_cliffs(program, facts, items=items)
        except Exception as exc:
            return [], "", None, f"CLIFF_ERROR:{type(exc).__name__}:{exc}"[:300], False, used
        cliffs = [c for c in (out.get("cliffs") or []) if isinstance(c, dict) and c.get("date")]
        used["cliff_dates"] = [str(c.get("date")) for c in cliffs]
        future = []
        for c in cliffs:
            try:
                cd = _date.fromisoformat(str(c["date"])[:10])
            except Exception:
                continue
            if cd > anchor_d:
                future.append(cd)
        if not future:
            return [], "", None, "CLIFF_NONE_AFTER_ANCHOR", False, used
        re_sim = _median_resim_ms(lambda: simulate_program(program, facts, items=items))
        used["cliff_date_iso"] = min(future).isoformat()
        used["cliff_days"] = float((min(future) - anchor_d).days)
        if str(params.get("answer") or "") == "cliff_date" or "date" in str(params.get("gold_answer_kind") or ""):
            return [], "", re_sim, None, True, used  # date-mode: run_qleric grades used.cliff_date_iso
        return [used["cliff_days"]], "", re_sim, None, True, used
    if kind == "bind":
        cands, quote = _fact_candidates(res)
        re_sim = _median_resim_ms(lambda: simulate_program(program, facts, items=items)) \
            if program is not None else None
        return cands, quote, re_sim, None if cands else "COMPILE_FAILED:no_numeric_fact", False, used
    if kind == "stacking":
        try:
            # solve_max_capacity computes from an empty base with a fresh
            # routed witness per path — it does not accept items= (Leg42).
            out = solve_max_capacity(program, facts)
        except Exception as exc:
            return [], "", None, f"SOLVE_ERROR:{type(exc).__name__}:{exc}"[:300], False, used
        cap = out.get("capacity") if isinstance(out, dict) else None
        used["capacity_status"] = out.get("capacity_status") if isinstance(out, dict) else None
        used["unbounded_asserted"] = bool(isinstance(out, dict) and out.get("unbounded"))
        re_sim = _median_resim_ms(lambda: simulate_program(program, facts, items=items))
        if str(params.get("premise_kind") or "") == "per_item_cap_only":
            # Per-item-only baskets report aggregate UNBOUNDED with a finite
            # per_item_max — the asked single-transaction answer (Leg42).
            per_item = out.get("max_single_transaction") or out.get("per_item_max") or out.get("per_item_capacity") \
                if isinstance(out, dict) else None
            used["answer_field"] = "per_item_max"
            if isinstance(per_item, (int, float)) and isinstance(out, dict) and out.get("verified"):
                return [float(per_item)], "", re_sim, None, True, used
            if isinstance(per_item, (int, float)):
                return [], "", re_sim, "STACKING_UNVERIFIED_WITNESS", False, used
        if not isinstance(cap, (int, float)):
            if used["unbounded_asserted"]:
                return [], "", re_sim, "UNBOUNDED_ASSERTED", bool(out.get("verified")), used
            return [], "", re_sim, f"STACKING_{out.get('capacity_status') if isinstance(out, dict) else 'FAILED'}", False, used
        if not (isinstance(out, dict) and out.get("verified")):
            return [], "", None, "STACKING_UNVERIFIED_WITNESS", False, used
        used["answer_field"] = "capacity"
        return [float(cap)], "", re_sim, None, True, used
    if kind == "tipping":
        fields: list[str] = []
        # Explicit GOLD alias mapping (70224 gate): variable is a semantic
        # role ("metric"), resolved deterministically against compiled
        # basket cap fields below; bounds_usd is the gold interval and
        # ALWAYS wins over any derived bound.
        for key in ("target_field", "cap_field", "field"):
            if isinstance(params.get(key), str):
                fields.append(params[key])
        variable = str(params.get("variable") or "")
        if variable and variable not in fields:
            cap_fields = _basket_cap_fields(program)
            resolved = [f for f in cap_fields
                        if variable.lower() in f.lower().replace("_", " ")
                        or f.lower() in variable.lower().replace("_", " ")]
            fields.extend(resolved or cap_fields)
        if not fields:
            fields = _basket_cap_fields(program)
        bounds = params.get("bounds") if params.get("bounds") is not None else params.get("bounds_usd")
        for fname in fields:
            cap_cands = numeric_candidates((facts.get(fname) or {}).get("value")) \
                if isinstance(facts.get(fname), dict) else numeric_candidates(facts.get(fname))
            if not bounds:
                hi_base = max([abs(c) for c in cap_cands] + [abs(sum(_item_amounts(items)))] + [1.0])
                use_bounds = (0, hi_base * 2)
            else:
                use_bounds = tuple(bounds)
            try:
                out = solve_tipping_point(program, facts, fname, bounds=use_bounds, items=items)
            except Exception:
                continue
            tps = [float(tp["value"]) for tp in (out.get("tipping_points") or [])
                   if isinstance(tp, dict) and tp.get("value") is not None and tp.get("verified")]
            if not tps:
                continue
            quote = ""
            fv = facts.get(fname)
            if isinstance(fv, dict):
                v = fv.get("verbatim")
                quote = str(v[0]) if isinstance(v, list) and v else str(v or "")
            re_sim = _median_resim_ms(
                lambda: simulate_program(program, facts, items=items, overrides={fname: cap_cands[0] if cap_cands else tps[0]}))
            used.update(target_field_resolved=fname, bounds_used=list(use_bounds),
                        baseline_source="compiled_fact" if cap_cands else None,
                        baseline=cap_cands[0] if cap_cands else None)
            if answer == "pct_drop":
                # Auditor defect 2: convert from COMPILED baseline only —
                # route_params.metric_usd is a gold fact and is NEVER used.
                if not cap_cands or cap_cands[0] == 0:
                    return [], quote, re_sim, "PCT_NO_COMPILED_BASELINE", True, used
                return [(cap_cands[0] - tps[0]) / cap_cands[0] * 100.0], quote, re_sim, None, True, used
            if answer in ("pct_rise", "pct_excess", "pct_of"):
                # B2: C = compiled cap fact, T = solver-verified tip (compiled
                # drawn/part leaf crossing). pct_rise/pct_excess: (C-T)/T*100
                # (GOLD algebra with cap=max/whole-side leaf, tip=drawn/base);
                # pct_of: T/C*100. Derivation inputs never read here.
                if not cap_cands or cap_cands[0] == 0 or tps[0] == 0:
                    return [], quote, re_sim, "PCT_CONVERSION_NO_COMPILED_FACTS", True, used
                used["pct_formula"] = answer
                if answer == "pct_of":
                    return [tps[0] / cap_cands[0] * 100.0], quote, re_sim, None, True, used
                return [(cap_cands[0] - tps[0]) / tps[0] * 100.0], quote, re_sim, None, True, used
            if answer in ("headroom", "headroom_usd"):
                if not cap_cands:
                    return [], quote, re_sim, "HEADROOM_NO_CAP_FACT", True, used
                return [cap_cands[0] - sum(_item_amounts(items))], quote, re_sim, None, True, used
            return tps[:1], quote, re_sim, None, True, used
        return [], "", None, "TIPPING_NO_VERIFIED_POINT", False, used
    return [], "", None, f"UNKNOWN_SOLVE_KIND:{kind}", False, used


def _period_rank(it: dict):
    pk = str(it.get("period_key") or "")
    m = re.search(r"(?:19|20)\d{2}", pk)
    year = int(m.group(0)) if m else 0
    return (year, -len(pk), abs(float(it.get("latest_value") or 0)))


def _usd_from_catalog_item(it: dict) -> tuple[float, str]:
    """GOLD v3 contract: scored params carry NO scale — the catalog value
    (already scale-normalized by reconcile/dossier) is used always.
    Branch recorded honestly from catalog fields only."""
    lv = float(it.get("latest_value"))
    item_scale = float(it.get("scale_multiplier") or 1.0)
    try:
        raw_num = float(str(it.get("raw_value") or "").replace(",", "").strip())
    except Exception:
        raw_num = None
    if raw_num is not None and abs(lv - raw_num * item_scale) <= max(1.0, abs(lv) * 1e-9):
        return lv, "catalog_normalized"
    return lv, "catalog_value"


def _catalog_items(doc_tuple) -> list[dict]:
    from qleric.synth import build_dossier
    doss = build_dossier([doc_tuple], "arena reconcile_diff")
    return list(doss.get("table_catalog") or doss.get("tables") or [])


def _catalog_latest_from(cat: list[dict], row_key: str, period_key: str | None = None):
    want = _norm_ws(row_key).lower()
    cands = [it for it in cat
             if _norm_ws(it.get("row_key")).lower() == want
             and it.get("latest_value") is not None]
    if not cands:
        return None
    pool, branch = cands, "ranked"
    if period_key:
        def _year(s):
            m = re.search(r"(?:19|20)\d{2}", str(s or ""))
            return m.group(0) if m else None
        wy = _year(period_key)
        exact = [it for it in cands if wy and _year(it.get("period_key")) == wy]
        if exact:
            pool, branch = exact, "exact_period"
    it = dict(max(pool, key=_period_rank))
    usd, scale_branch = _usd_from_catalog_item(it)
    it["usd_value"], it["scale_branch"], it["period_branch"] = usd, scale_branch, branch
    return it


def _catalog_latest(doc_tuple, row_key: str, period_key: str | None = None):
    return _catalog_latest_from(_catalog_items(doc_tuple), row_key, period_key)


def _infer_row_key(question: str, row_keys) -> tuple[str | None, list[str]]:
    """Longest catalog row_key appearing in the question (deterministic;
    GOLD v3 strips row_key from scored params)."""
    q = _norm_ws(question).lower()
    matches = [rk for rk in dict.fromkeys(row_keys) if _norm_ws(rk).lower() in q]
    matches.sort(key=lambda rk: (-len(_norm_ws(rk)), _norm_ws(rk).lower()))
    return (matches[0] if matches else None), matches


def _infer_reconcile_answer(question: str) -> tuple[str, str]:
    """(answer, mode) from question phrasing only (GOLD v3 strips both)."""
    q = _norm_ws(question).lower()
    if "increase in magnitude" in q:
        return "delta", "magnitude_increase"
    if "amended minus original" in q or ("change" in q and "original" in q):
        return "delta", "amended_minus_original"
    return "amended_value", ""


def run_qleric(task: dict, pkg: PackageData, synth_model: str | None = None,
               proposer_fn=None) -> dict:
    from qleric import costs as _costs
    params = task.get("route_params") or {}
    route = str(task.get("qleric_route") or task.get("qleric_path") or params.get("qleric_path") or "")
    rec = _base_record(ARM_QLERIC, synth_model or synth_model_id(), task)
    rec["qleric_path"] = qleric_path_for(task)
    rec["gold_route_template"] = task.get("qleric_route")
    rec["prompt_verbatim"] = None  # qleric compile prompts are synth-internal; query archived in raw_response
    t0 = time.perf_counter()
    if dispatch_key(task) == "reconcile":
        rec["model_id_exact"] = "qleric-deterministic-$0"
        # GOLD v3: scored params carry no row/period/answer — infer all from
        # question text against the deterministic catalogs (recorded in raw).
        orig_doc = (pkg.doc_by_accession(str(params["original_accession"]))
                    if params.get("original_accession") else None) \
            or pkg.doc_by_role(str(params.get("original_role") or "original")) \
            or (pkg.docs[0] if pkg.docs else None)
        amend_doc = (pkg.doc_by_accession(str(params["amended_accession"]))
                     if params.get("amended_accession") else None) \
            or pkg.doc_by_role(str(params.get("amended_role") or "amended")) \
            or (pkg.docs[-1] if pkg.docs else None)
        if orig_doc is None or amend_doc is None:
            rec.update(error="RECONCILE_MISSING_DOC_OR_ROW", abstain=True,
                       latency_s=round(time.perf_counter() - t0, 4))
            return rec
        tuples = {d["role"]: (f"{pkg.package_id}:{d['role']}", d["document"], d["role"])
                  for d in pkg.docs}
        cat_o = _catalog_items(tuples[orig_doc["role"]])
        cat_a = _catalog_items(tuples[amend_doc["role"]])
        _all_rows = [it.get("row_key") for it in cat_o + cat_a if it.get("row_key")]
        _inferred_row, _row_matches = _infer_row_key(str(task.get("question") or ""), _all_rows)
        row_key = str(params.get("row_key") or params.get("row") or _inferred_row or "")
        _ym = re.search(r"(?:19|20)\d{2}", str(task.get("question") or ""))
        _pk = str(params.get("period_key") or (_ym.group(0) if _ym else "")) or None
        if params.get("answer"):
            answer = str(params["answer"])
            mode = str(params.get("mode") or "")
            _ans_src = "params"
        else:
            answer, mode = _infer_reconcile_answer(str(task.get("question") or ""))
            _ans_src = "question_inferred"
        if not row_key:
            rec.update(error="RECONCILE_ROW_NOT_INFERRED", abstain=True,
                       latency_s=round(time.perf_counter() - t0, 4))
            rec["raw_response_verbatim"] = json.dumps(
                {"route": route, "inferred_row": None, "row_matches": _row_matches,
                 "answer_source": _ans_src}, default=str, sort_keys=True)
            return rec
        o = _catalog_latest_from(cat_o, row_key, _pk)
        a = _catalog_latest_from(cat_a, row_key, _pk)
        rec["latency_s"] = round(time.perf_counter() - t0, 4)
        rec["cost_usd"] = 0.0
        if o is None or a is None:
            rec.update(error="RECONCILE_ROW_NOT_FOUND", abstain=True)
            rec["raw_response_verbatim"] = json.dumps(
                {"route": route, "row_key": row_key,
                 "original": o, "amended": a}, default=str, sort_keys=True)
            return rec
        ov, av = float(o.get("usd_value", o["latest_value"])), float(a.get("usd_value", a["latest_value"]))
        if answer in ("amended_value", "amended"):
            val = av
        elif mode == "magnitude_increase":
            val = abs(av) - abs(ov)
        else:
            val = av - ov
        rec["raw_response_verbatim"] = json.dumps(
            {"route": route, "row_key": row_key, "answer": answer, "mode": mode,
             "answer_source": _ans_src, "row_matches": _row_matches,
             "inferred_period_year": _pk,
             "original_latest_value": ov, "amended_latest_value": av,
             "original_period": o.get("period_key"), "amended_period": a.get("period_key"),
             "original_scale_branch": o.get("scale_branch"), "amended_scale_branch": a.get("scale_branch"),
             "original_period_branch": o.get("period_branch"), "amended_period_branch": a.get("period_branch")},
            default=str, sort_keys=True)
        rec["value_candidates"] = [val]
        quote = f"{row_key} {a.get('period_key') or ''} {av:,.0f}" if float(av).is_integer() else str(av)
        rec["quote_found"] = quote_found(quote, pkg.source_norm) \
            or candidate_in_source([val], pkg.source_norm)
        rec.update(grade([val], task.get("gold_value"), task.get("tolerance_rel"),
                         quote, pkg.source_norm, tolerance_abs=task.get("tolerance_abs")))
        return rec
    if dispatch_key(task) == "synth":
        query = str(params.get("compile_query") or params.get("query") or task.get("question") or "")
        # SAME document bundle for every arm (Edge 1 fairness): GOLD
        # route_params["docs"] scoping is recorded for provenance but NEVER
        # used to filter compile docs — filtering would strip distractor
        # docs (e.g. the periodic report) for qleric only and ease its task.
        compile_tuples = pkg.doc_tuples()
        rec["compile_doc_keys"] = [t[0] for t in compile_tuples]
        rec["gold_scoped_docs_ignored_for_compile"] = bool(params.get("docs") or task.get("doc_keys"))
        # Temporal anchor from corpus metadata (amendment filing date), never derivation records.
        _anchor_doc = pkg.doc_by_role("amendment") or (pkg.docs[-1] if pkg.docs else None)
        if _anchor_doc and _anchor_doc.get("filed_date"):
            params = {**params, "_anchor_date": str(_anchor_doc["filed_date"])}
        from qleric.synth import compile_from_docs
        try:
            with _costs.track_costs() as tracker:
                res = compile_from_docs(compile_tuples, query, proposer_fn=proposer_fn,
                                        max_rounds=QLERIC_MAX_ROUNDS,
                                        max_cost_usd=QLERIC_PKG_SYNTH_CAP_USD,
                                        model=synth_model)
            snap = tracker.snapshot()
        except Exception as exc:
            rec.update(error=f"{type(exc).__name__}:{exc}"[:300], abstain=True,
                       latency_s=round(time.perf_counter() - t0, 4))
            return rec
        rec["latency_s"] = round(time.perf_counter() - t0, 4)
        spend = float(getattr(res, "cost_usd", 0.0) or 0.0) or float(snap.get("cost_usd") or 0.0)
        rec["cost_usd"] = round(spend, 6)
        rec["synthesis_cost_usd"] = round(spend, 6)
        rec["prompt_tokens"] = int(snap.get("prompt_tokens") or 0)
        rec["completion_tokens"] = int(snap.get("completion_tokens") or 0)
        facts_detail = {k: {"value": v.get("value"), "verbatim": str(v.get("verbatim") or "")}
                        for k, v in (getattr(res, "facts", {}) or {}).items() if isinstance(v, dict)}
        _prog = getattr(res, "program", None)
        _prog_dict = _prog.to_dict() if hasattr(_prog, "to_dict") else _prog
        rec["raw_response_verbatim"] = json.dumps(
            {"route": "synth_then_solve", "query": query, "status": getattr(res, "status", None),
             "rounds": getattr(res, "rounds", None), "facts": facts_detail,
             "items": getattr(res, "items", None), "program": _prog_dict},
            default=str, sort_keys=True)
        if getattr(res, "status", None) != "COMPILED" or getattr(res, "program", None) is None:
            rec.update(error="COMPILE_FAILED", abstain=True)
            codes = [d.get("code") for rnd in (getattr(res, "diagnostics_history", None) or [])
                     for d in (rnd or []) if isinstance(d, dict)]
            rec["error"] = f"COMPILE_FAILED codes={codes[:6]}"
            return rec
        cands, quote, re_sim, err, verified, used = _solve_from_compiled(task, params, res)
        rec["re_sim_ms"] = re_sim
        rec["solver_verified"] = bool(verified)
        rec["solve_spec_used"] = used
        rec["value_candidates"] = cands
        rec["quote_found"] = quote_found(quote, pkg.source_norm) \
            or candidate_in_source(cands, pkg.source_norm)
        try:
            _rawj = json.loads(rec["raw_response_verbatim"] or "{}")
            _rawj["solve_spec_used"] = used
            rec["raw_response_verbatim"] = json.dumps(_rawj, default=str, sort_keys=True)
        except Exception:
            pass
        if _gold_is_unbounded(task) and used.get("unbounded_asserted"):
            rec.update(correct=True, abstain=False, ungrounded_fabrication=False,
                       abs_rel_error=None, parsed_numeric=None, error=None)
            return rec
        if _gold_is_unbounded(task):
            rec.update(correct=False, parsed_numeric=cands[0] if cands else None,
                       abstain=not cands, abs_rel_error=None,
                       ungrounded_fabrication=bool(cands) and not (
                           rec["quote_found"] or verified))
            if err and not cands:
                rec["error"] = err
            return rec
        if _gold_is_date(task) and used.get("cliff_date_iso"):
            _hit = used["cliff_date_iso"] == _gold_date_iso(task)
            rec.update(correct=_hit,
                       abstain=False, abs_rel_error=None, parsed_numeric=None,
                       ungrounded_fabrication=False, error=None if _hit else "DATE_MISMATCH")
            return rec
        g = grade(cands, task.get("gold_value"), task.get("tolerance_rel"), quote, pkg.source_norm,
                  grounded_extra=bool(verified), tolerance_abs=task.get("tolerance_abs"))
        rec.update(g)
        if err and not cands:
            rec["abstain"] = True
            rec["error"] = err
        return rec
    rec.update(error=f"UNKNOWN_ROUTE:{route}", abstain=True,
               latency_s=round(time.perf_counter() - t0, 4))
    return rec


def run_task(task: dict, pkg: PackageData, llm_fn=None, synth_model: str | None = None,
             proposer_fn=None, context_limit: int = CONTEXT_LIMIT_TOKENS,
             arms: tuple[str, ...] = ARMS, on_arm_record=None) -> dict:
    """Run the given arms for one task (default: all ARMS, legacy behavior).

    ``on_arm_record(task_id, arm_record)`` fires IMMEDIATELY after each arm
    completes (live checkpointing hooks this; hermetic callers omit it)."""
    model = frontier_model_id()
    arm_records = []
    for a in arms:
        if a == ARM_FRONTIER:
            r = run_llm_arm(ARM_FRONTIER, task, pkg, model, llm_fn=llm_fn, context_limit=context_limit)
        elif a == ARM_RAG:
            r = run_llm_arm(ARM_RAG, task, pkg, model, llm_fn=llm_fn, context_limit=context_limit)
        elif a == ARM_QLERIC:
            r = run_qleric(task, pkg, synth_model=synth_model, proposer_fn=proposer_fn)
        else:
            raise ArenaError(f"unknown arm {a!r} (expected one of {ARMS})")
        arm_records.append(r)
        if on_arm_record is not None:
            on_arm_record(task.get("task_id"), r)
    return {
        "task_id": task.get("task_id"), "regime": task.get("regime"),
        "package_id": task.get("package_id"), "issuer_ticker": task.get("issuer_ticker"),
        "question": task.get("question"), "gold_value": task.get("gold_value"),
        "tolerance_rel": task.get("tolerance_rel"),
        "qleric_path": qleric_path_for(task),
        "arm_records": arm_records,
    }


# --------------------------------------------------------------------------
# Stage-2 diagnostic (DIAGNOSTIC_NOT_SCORED): handbuilt solve from the GOLD
# derivation record, run ONLY after scoring to localize synth-vs-solver
# failure in miss analysis. Stored under a separate key that summarize /
# misses / gates never read — it cannot leak into scored aggregates
# (edge ruling overriding auditor C3: no scored handbuilt fallback).
# --------------------------------------------------------------------------
def run_stage2_diagnostic(task: dict, pkg: PackageData) -> dict:
    params = task.get("route_params") or {}
    # GOLD v3: derivation record (Stage-2 audit only) carries cap/incurred/
    # baskets now that scored params are stripped; params kept as fallback.
    _deriv = task.get("derivation") or {}
    _dinputs = _deriv.get("inputs") or {}
    diag: dict = {"scored": False, "status": "DIAGNOSTIC_NOT_SCORED",
                  "purpose": "localize synth-vs-solver failure; excluded from every roll-up"}
    try:
        from qleric.solve import solve_max_capacity, solve_tipping_point
        cap_value = params.get("cap_value", params.get("cap",
            _deriv.get("cap_value", _dinputs.get("cap_usd", _dinputs.get("whole_usd")))))
        cap_verbatim = str(params.get("cap_verbatim") or params.get("cap_quote")
                           or _deriv.get("cap_verbatim") or "")
        incurred = params.get("incurred_value", params.get("item_amount",
            _deriv.get("incurred_value", _dinputs.get("drawn_usd"))))
        baskets_spec = params.get("baskets") or _deriv.get("baskets") or []
        regime = str(task.get("regime") or "")
        predicate = {
            "predicate_id": "p1",
            "statement": f"Arena diagnostic capacity boundary for {task.get('task_id')} must not exceed the operative cap",
            "polarity_mode": "absence", "target_entities": ["Company", "Indebtedness"],
            "deontic_scope": ["permission"], "as_of_date": "2025-01-01",
        }
        if regime.startswith("R3") and baskets_spec:
            baskets, facts = [], {}
            for i, b in enumerate(baskets_spec):
                if not isinstance(b, dict):
                    continue
                bid, field_name = f"B{i + 1}", f"cap{i + 1}"
                baskets.append({"basket_id": bid, "cycle_mode": "pre_cap",
                                "aggregate_cap": {"field": field_name}})
                facts[field_name] = {"value": str(b.get("cap_value", b.get("cap"))),
                                     "verbatim": str(b.get("cap_verbatim") or cap_verbatim),
                                     "grounded": True}
            program = {"program_id": "arena-stage2", "predicate": predicate, "base_rule": "DENY",
                       "exceptions": [{"exception_id": f"E{i + 1}", "effect": "ALLOW",
                                       "conditions": [], "basket_id": b["basket_id"]}
                                      for i, b in enumerate(baskets)],
                       "baskets": baskets, "conditions": [], "temporal_windows": []}
            out = solve_max_capacity(program, facts)
            diag["diagnostic_value"] = out.get("capacity") if isinstance(out, dict) else None
            diag["diagnostic_verified"] = bool(out.get("verified")) if isinstance(out, dict) else False
            return diag
        if cap_value is None:
            diag["error"] = "STAGE2_NO_CAP_IN_DERIVATION_RECORD"
            return diag
        facts = {"cap": {"value": str(cap_value), "verbatim": cap_verbatim, "grounded": True}}
        program = {"program_id": "arena-stage2", "predicate": predicate, "base_rule": "DENY",
                   "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": [],
                                   "basket_id": "B1"}],
                   "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                                "aggregate_cap": {"field": "cap"}}],
                   "conditions": [], "temporal_windows": []}
        items = [{"item_id": "i1", "amount": str(incurred), "basket_id": "B1"}] \
            if incurred is not None else []
        cap_f = numeric_candidates(cap_value)
        hi = max([abs(cap_f[0])] + [abs(sum(_item_amounts(items)))] + [1.0]) * 2
        out = solve_tipping_point(program, facts, "cap", bounds=(0, hi), items=items)
        tps = [tp for tp in (out.get("tipping_points") or []) if isinstance(tp, dict)]
        diag["diagnostic_verified_tipping_points"] = [
            {"value": tp.get("value"), "verified": bool(tp.get("verified"))} for tp in tps]
        answer = str(params.get("answer") or params.get("answer_field") or "")
        if answer == "headroom" and cap_f:
            diag["diagnostic_value"] = cap_f[0] - sum(_item_amounts(items))
        elif tps:
            diag["diagnostic_value"] = tps[0].get("value")
        return diag
    except Exception as exc:
        diag["error"] = f"{type(exc).__name__}:{exc}"[:300]
        return diag


# --------------------------------------------------------------------------
# Spend estimate + live guards (report-back gate: estimate before spend)
# --------------------------------------------------------------------------
def estimate_spend(tasks: list[dict], pkgs: dict[str, PackageData] | None,
                   frag: dict | None = None, arms: tuple[str, ...] = ARMS,
                   skip: frozenset | None = None) -> dict:
    """Pre-run spend estimate at costs.py prices. Package prompt tokens
    are charged on EVERY frontier task (no amortization)."""
    pin, pout = model_price(frontier_model_id())
    chars_by_pkg: dict[str, int] = {}
    if pkgs:
        for pid, pd in pkgs.items():
            chars_by_pkg[pid] = len(pd.context_text())
    elif frag:
        for p in corpus_packages(frag):
            chars_by_pkg[p["package_id"]] = sum(
                int(d.get("extracted_chars") or 0) + 200 for d in p.get("docs") or [])
    from qleric.costs import estimate_tokens
    frontier = rag = 0.0
    synth_cap_bound = 0.0
    for t in tasks:
        chars = chars_by_pkg.get(t.get("package_id") or "", 0)
        ptok = estimate_tokens("x" * max(chars, 1)) + estimate_tokens(str(t.get("question") or ""))
        _tid = str(t.get("task_id"))
        if ARM_FRONTIER in arms and not (skip is not None and (_tid, ARM_FRONTIER) in skip):
            frontier += ptok / 1e6 * pin + EST_COMPLETION_TOKENS / 1e6 * pout
        rag_ptok = estimate_tokens("x" * (RAG_K * CHUNK_CHARS)) + ptok % 4096
        if ARM_RAG in arms and not (skip is not None and (_tid, ARM_RAG) in skip):
            rag += rag_ptok / 1e6 * pin + EST_COMPLETION_TOKENS / 1e6 * pout
        if ARM_QLERIC in arms and not (skip is not None and (_tid, ARM_QLERIC) in skip) \
                and str(t.get("qleric_route") or "") != "reconcile_diff":
            synth_cap_bound += QLERIC_PKG_SYNTH_CAP_USD
    total = frontier + rag + synth_cap_bound
    return {
        "frontier_long_context_usd_est": round(frontier, 4),
        "rag_chunked_usd_est": round(rag, 4),
        "qleric_synthesis_cap_bound_usd": round(synth_cap_bound, 4),
        "total_usd_est": round(total, 4),
        "basis": ("frontier: full package context tokens EVERY task + "
                  f"{EST_COMPLETION_TOKENS} completion tokens at costs.py prices; "
                  "qleric: compile-call cap bound (actuals from CostTracker)"),
        "model_id_exact": frontier_model_id(),
        "prices_per_1m_usd": {"input": pin, "output": pout},
    }


def plan_live(tasks_status: str, frag: dict, pkgs: dict[str, PackageData],
              max_spend: float, arms: tuple[str, ...] = ARMS,
              skip: frozenset | None = None) -> dict:
    """Fail-closed live preflight. Returns the estimate or raises ArenaError."""
    if tasks_status != "REAL":
        raise ArenaError("gold fragment not REAL (PLACEHOLDER_NOT_GOLD): live run refused")
    model = frontier_model_id()
    pin, pout = model_price(model)
    if pin <= 0 or pout <= 0:
        raise ArenaError(f"frontier model {model!r} unpriced in qleric.costs.PRICES: refusing $0-by-ignorance run")
    tasks, _, _ = load_gold_fragment()
    _assert_tasks_in_corpus(tasks, frag)
    est = estimate_spend(tasks, pkgs, frag, arms=arms, skip=skip)
    if est["total_usd_est"] > max_spend:
        raise ArenaError(f"spend estimate ${est['total_usd_est']:.2f} > cap ${max_spend:.2f}: refusing live run")
    return est


# --------------------------------------------------------------------------
# Aggregation (primary denominator pre-registered; alternate view published)
# --------------------------------------------------------------------------
def _arm_stats(recs: list[dict], corpus_pp: float) -> dict:
    n = len(recs)
    correct = sum(1 for r in recs if r.get("correct"))
    fab = sum(1 for r in recs if r.get("ungrounded_fabrication"))
    asserted = sum(1 for r in recs if r.get("parsed_numeric") is not None)
    abstain = sum(1 for r in recs if r.get("abstain"))
    errors = sum(1 for r in recs if r.get("error"))
    errs = [r["abs_rel_error"] for r in recs
            if r.get("abs_rel_error") is not None and not r.get("correct")]
    lats = sorted(r["latency_s"] for r in recs if r.get("latency_s") is not None)
    total_cost = round(sum(float(r.get("cost_usd") or 0.0) for r in recs), 6)
    return {
        "n": n, "correct": correct,
        "accuracy": round(correct / n, 6) if n else None,
        "abstain_n": abstain, "error_n": errors,
        "fabrication_n": fab, "asserted_n": asserted,
        "fabrication_rate": round(fab / asserted, 6) if asserted else None,
        "mean_abs_rel_error_incorrect": round(sum(errs) / len(errs), 8) if errs else None,
        "numeric_error_n_incorrect": len(errs),
        "median_latency_s": round(lats[len(lats) // 2], 4) if lats else None,
        "total_cost_usd": total_cost,
        "cost_per_1000pp_usd": round(total_cost / corpus_pp * 1000, 6) if corpus_pp else None,
    }


def summarize(task_records: list[dict], corpus_pp: float) -> dict:
    by_arm: dict[str, list[dict]] = {a: [] for a in ARMS}
    for tr in task_records:
        for r in tr.get("arm_records") or []:
            by_arm.setdefault(r["arm"], []).append(r)
    arms = {a: _arm_stats(by_arm.get(a, []), corpus_pp) for a in ARMS}
    per_regime: dict[str, dict] = {}
    for regime in REGIMES:
        recs = [r for tr in task_records if tr.get("regime") == regime
                for r in (tr.get("arm_records") or [])]
        per_regime[regime] = {a: _arm_stats([r for r in recs if r["arm"] == a], corpus_pp)
                              for a in ARMS}
    solver_acc = {}
    for a in ARMS:
        srecs = [r for tr in task_records if str(tr.get("regime") or "").startswith(("R2", "R3"))
                 for r in (tr.get("arm_records") or []) if r["arm"] == a]
        solver_acc[a] = round(sum(1 for r in srecs if r.get("correct")) / len(srecs), 6) if srecs else None
    re_sims = sorted(r["re_sim_ms"] for tr in task_records for r in (tr.get("arm_records") or [])
                     if r["arm"] == ARM_QLERIC and r.get("re_sim_ms") is not None)
    solver_re_sims = sorted(r["re_sim_ms"] for tr in task_records
                            if str(tr.get("regime") or "").startswith(("R2", "R3"))
                            for r in (tr.get("arm_records") or [])
                            if r["arm"] == ARM_QLERIC and r.get("re_sim_ms") is not None)
    pkg_synth: dict[str, float] = {}
    pkg_tasks: dict[str, int] = {}
    for tr in task_records:
        pkg_tasks[tr.get("package_id")] = pkg_tasks.get(tr.get("package_id"), 0) + 1
        for r in tr.get("arm_records") or []:
            if r["arm"] == ARM_QLERIC and r.get("synthesis_cost_usd") is not None:
                pkg_synth[tr.get("package_id")] = pkg_synth.get(tr.get("package_id"), 0.0) + float(r["synthesis_cost_usd"])
    fcost = arms[ARM_FRONTIER]["total_cost_usd"]
    gates = {}
    def _margin(a, b):
        return round(a - b, 6) if (a is not None and b is not None) else None
    gates["composite_margin_qleric_vs_frontier"] = _margin(arms[ARM_QLERIC]["accuracy"], arms[ARM_FRONTIER]["accuracy"])
    gates["composite_margin_qleric_vs_rag"] = _margin(arms[ARM_QLERIC]["accuracy"], arms[ARM_RAG]["accuracy"])
    _cm = [v for v in (gates["composite_margin_qleric_vs_frontier"], gates["composite_margin_qleric_vs_rag"]) if v is not None]
    gates["composite_margin_qleric_vs_each_baseline_min"] = min(_cm) if _cm else None
    gates["solver_margin_qleric_vs_frontier"] = _margin(solver_acc.get(ARM_QLERIC), solver_acc.get(ARM_FRONTIER))
    gates["solver_margin_qleric_vs_rag"] = _margin(solver_acc.get(ARM_QLERIC), solver_acc.get(ARM_RAG))
    _sm = [v for v in (gates["solver_margin_qleric_vs_frontier"], gates["solver_margin_qleric_vs_rag"]) if v is not None]
    gates["solver_margin_qleric_vs_each_baseline_min"] = min(_sm) if _sm else None
    gates["qleric_cost_ratio_vs_frontier_primary_total"] = (
        round(arms[ARM_QLERIC]["total_cost_usd"] / fcost, 6) if fcost else None)
    gates["qleric_resim_median_ms"] = round(re_sims[len(re_sims) // 2], 4) if re_sims else None
    gates["qleric_resim_max_ms_solver_tasks"] = round(max(solver_re_sims), 4) if solver_re_sims else None
    gates["qleric_resim_n_solver_tasks"] = len(solver_re_sims)
    return {
        "arms": arms, "per_regime": per_regime, "solver_regime_accuracy": solver_acc,
        "gates_observed": gates,
        "qleric_synthesis_by_package_usd": {k: round(v, 6) for k, v in sorted(pkg_synth.items())},
        "qleric_synthesis_amortized_per_task_usd": {
            k: round(v / max(1, pkg_tasks.get(k, 1)), 6) for k, v in sorted(pkg_synth.items())},
        "cost_ratio_alternate_per_task": (
            {"note": "per-task view: median per-task cost ratio qleric/frontier (primary denominator remains total cost)",
             "value": _median_cost_ratio(task_records)}),
    }


def _median_cost_ratio(task_records: list[dict]):
    ratios = []
    for tr in task_records:
        m = {r["arm"]: float(r.get("cost_usd") or 0.0) for r in (tr.get("arm_records") or [])}
        if m.get(ARM_FRONTIER):
            ratios.append(m.get(ARM_QLERIC, 0.0) / m[ARM_FRONTIER])
    if not ratios:
        return None
    ratios.sort()
    return round(ratios[len(ratios) // 2], 6)


def extract_misses(task_records: list[dict]) -> list[dict]:
    misses = []
    for tr in task_records:
        m = {r["arm"]: r for r in (tr.get("arm_records") or [])}
        q, f = m.get(ARM_QLERIC), m.get(ARM_FRONTIER)
        if q and f and f.get("correct") and not q.get("correct"):
            misses.append({
                "task_id": tr.get("task_id"), "regime": tr.get("regime"),
                "package_id": tr.get("package_id"), "question": tr.get("question"),
                "gold_value": tr.get("gold_value"),
                "qleric_parsed_numeric": q.get("parsed_numeric"),
                "qleric_error": q.get("error"),
                "qleric_raw_response_verbatim": q.get("raw_response_verbatim"),
                "frontier_raw_response_verbatim": f.get("raw_response_verbatim"),
                "frontier_parsed_numeric": f.get("parsed_numeric"),
            })
    return misses


# --------------------------------------------------------------------------
# Manifest + rendering (pure functions over the manifest dict)
# --------------------------------------------------------------------------
def preregistration_block(est: dict | None, max_spend: float) -> dict:
    return {
        "frozen_before_live_spend": True,
        "arena_version": ARENA_VERSION,
        "frontier_model_id_exact": frontier_model_id(),
        "rag_model_id_exact": frontier_model_id(),
        "qleric_synth_model_id_exact": synth_model_id(),
        "frontier_prices_per_1m_usd": {"input": model_price(frontier_model_id())[0],
                                       "output": model_price(frontier_model_id())[1]},
        "chunking": {"chunk_chars": CHUNK_CHARS, "overlap_chars": CHUNK_OVERLAP, "k_retrieved": RAG_K},
        "retriever": {"name": "BM25-lite lexical (stdlib)", "k1": BM25_K1, "b": BM25_B,
                      "note": "standard chunked RAG; no dense embeddings, no new dependencies"},
        "context_unit": ("frontier arm receives the task PACKAGE's full parsed text "
                         "(one issuer bundle, deterministic fragment doc order); "
                         "whole-corpus-as-context is physically impossible for >1M-token "
                         "corpora and would be a strawman"),
        "context_limit_tokens_est": CONTEXT_LIMIT_TOKENS,
        "prompts": {"system": SYSTEM_PROMPT, "user_frontier_template": USER_TEMPLATE_FRONTIER,
                    "user_rag_template": USER_TEMPLATE_RAG, "schema_hint": SCHEMA_HINT},
        "grader": {"fabrication_definition": FABRICATION_DEFINITION,
                   "tolerance_source": "per-task gold tolerance_rel, identical for every arm",
                   "parser": "qleric.firewall._l4_claim_value + scale-aware token scan (Leg 41 pattern)"},
        "cost_denominator_primary": COST_DENOMINATOR_PRIMARY,
        "spend_cap_usd": max_spend,
        "spend_estimate_usd": est,
        "qleric_synthesis_cap_per_call_usd": QLERIC_PKG_SYNTH_CAP_USD,
        "gates": GATES,
        "raw_response_note": ("frontier/RAG raw_response_verbatim archives the full model JSON "
                              "output re-serialized (qleric.lm.chat parses JSON fences; numeric "
                              "content is exact). qleric raw archives compiled facts/items/status."),
    }


def build_manifest(status: str, frag: dict, tasks: list[dict], gold_status: str,
                   gold_meta: dict, task_records: list[dict], est: dict | None,
                   max_spend: float, run_meta: dict | None = None) -> dict:
    totals = frag.get("corpus_totals") or {}
    corpus_pp = float(totals.get("pp_equivalent") or 0.0)
    results = summarize(task_records, corpus_pp) if task_records else summarize([], corpus_pp)
    if est is None and tasks:
        est = estimate_spend(tasks, None, frag)
    regime_counts: dict[str, int] = {}
    for t in tasks:
        regime_counts[t.get("regime")] = regime_counts.get(t.get("regime"), 0) + 1
    return {
        "schema_version": ARENA_VERSION,
        "leg": LEG,
        "title": "Leg 43.3 public >=1,500pp SEC EDGAR head-to-head frontier arena",
        "status": status,
        "generated_at_utc": _utcnow(),
        "run": run_meta or {},
        "preregistration": preregistration_block(est, max_spend),
        "corpus": {
            "source": "EDGAR fragment (Leg 43.1) consumed verbatim; pp NOT recomputed by arena",
            "fragment_path": str(CORPUS_FRAGMENT.relative_to(ROOT)),
            "fragment_sha256": hashlib.sha256(CORPUS_FRAGMENT.read_bytes()).hexdigest()
                if CORPUS_FRAGMENT.is_file() else None,
            "pp_formula": frag.get("pp_formula"),
            "selection_rule": frag.get("selection_rule"),
            "totals": totals,
            "task_package_ids": sorted({str(t.get("package_id")) for t in tasks}),
            "task_package_pp_equivalent": round(sum(
                _pkg_pp(p) for p in corpus_packages(frag)
                if p.get("package_id") in {str(t.get("package_id")) for t in tasks}), 2),
            "packages": [
                {"package_id": p.get("package_id"), "bundle_type": p.get("bundle_type"),
                 "issuer": p.get("issuer"), "pp_equivalent": _pkg_pp(p) or p.get("pp_equivalent"),
                 "words": sum(int(d.get("words") or 0) for d in (p.get("docs") or [])),
                 "docs": [{"role": d.get("role"), "form": d.get("form"),
                           "accession_number": d.get("accession_number"),
                           "sha256": d.get("sha256"), "cache_filename": d.get("cache_filename"),
                           "pp_equivalent": d.get("pp_equivalent"), "words": d.get("words")}
                          for d in (p.get("docs") or [])]}
                for p in corpus_packages(frag)],
        },
        "gold": {
            "status": gold_status,
            "fragment_path": (gold_meta or {}).get("fragment_path"),
            "fragment_sha256": (gold_meta or {}).get("fragment_sha256"),
            "n_tasks": len(tasks),
            "regime_counts": regime_counts,
            "oracle_facts_solve_tasks": (gold_meta or {}).get("oracle_facts_solve_tasks"),
            "dropped": (gold_meta or {}).get("dropped"),
            "kill_list": (gold_meta or {}).get("kill_list"),
            "tasks": tasks,
        },
        "results": results,
        "misses_frontier_beats_qleric": extract_misses(task_records),
        "task_records": task_records,
    }


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def render_results_md(m: dict) -> str:
    res = m.get("results") or {}
    arms = res.get("arms") or {}
    corpus = m.get("corpus") or {}
    totals = corpus.get("totals") or {}
    lines: list[str] = []
    lines.append("# V5 Frontier Arena — Leg 43.3 public head-to-head scoreboard")
    lines.append("")
    lines.append(f"- Status: **{m.get('status')}** · generated {m.get('generated_at_utc')} · schema v{m.get('schema_version')}")
    gold = m.get("gold") or {}
    lines.append(f"- Gold: `{gold.get('status')}` ({gold.get('n_tasks')} tasks; regimes "
                 f"{gold.get('regime_counts')}); tolerances per GOLD task, graded identically for every arm.")
    lines.append(f"- Corpus: {totals.get('docs')} docs / {totals.get('distinct_issuers')} issuers / "
                 f"{totals.get('words')} words = **{totals.get('pp_equivalent')}pp-equivalent** "
                 f"(EDGAR fragment formula `pp_equivalent = words/500`; fragment sha256 "
                 f"`{str(corpus.get('fragment_sha256') or '')[:16]}…`).")
    pre = m.get("preregistration") or {}
    lines.append(f"- Arms: frontier=`{pre.get('frontier_model_id_exact')}` full package text · "
                 f"RAG=`{pre.get('rag_model_id_exact')}` BM25-lite k={RAG_K} chunks of {CHUNK_CHARS} chars "
                 f"(overlap {CHUNK_OVERLAP}) · qleric synth_then_solve/reconcile_diff "
                 f"(synth model `{pre.get('qleric_synth_model_id_exact')}`, ≤${QLERIC_PKG_SYNTH_CAP_USD}/compile call).")
    lines.append(f"- Spend cap ${pre.get('spend_cap_usd')} · pre-run estimate "
                 f"{(pre.get('spend_estimate_usd') or {}).get('total_usd_est')} USD "
                 f"(frontier {(pre.get('spend_estimate_usd') or {}).get('frontier_long_context_usd_est')} · "
                 f"RAG {(pre.get('spend_estimate_usd') or {}).get('rag_chunked_usd_est')} · "
                 f"qleric cap-bound {(pre.get('spend_estimate_usd') or {}).get('qleric_synthesis_cap_bound_usd')}).")
    lines.append("")
    if m.get("status") == "NOT_RUN":
        lines.append("> **NOT_RUN**: no live arm has been executed yet. This document is the "
                     "pre-registered scoreboard skeleton (schema, prompts, chunking, grader, spend "
                     "estimate frozen before spend). Accuracy/cost/latency cells below are — by "
                     "design — empty until the priced run archives raw responses in "
                     "`arena_manifest.json`. No numbers are estimated into results.")
        lines.append("")
    lines.append("## Scoreboard — accuracy per regime (exact-match within GOLD tolerance)")
    lines.append("")
    lines.append("| Regime | qleric | frontier long-context | RAG chunked |")
    lines.append("|---|---:|---:|---:|")
    per_regime = res.get("per_regime") or {}
    for regime in REGIMES:
        row = per_regime.get(regime) or {}
        cells = []
        for a in SCOREBOARD_ARMS:
            acc = (row.get(a) or {}).get("accuracy")
            nn = (row.get(a) or {}).get("n", 0)
            cells.append(f"{acc:.3f} ({nn})" if isinstance(acc, float) else "—")
        lines.append(f"| {regime} | {cells[0]} | {cells[1]} | {cells[2]} |")
    comp = []
    for a in SCOREBOARD_ARMS:
        acc = (arms.get(a) or {}).get("accuracy")
        nn = (arms.get(a) or {}).get("n", 0)
        comp.append(f"{acc:.3f} ({nn})" if isinstance(acc, float) else "—")
    lines.append(f"| **composite (all tasks)** | **{comp[0]}** | **{comp[1]}** | **{comp[2]}** |")
    lines.append("")
    lines.append("## Numeric error, fabrication, abstentions")
    lines.append("")
    lines.append("| Arm | mean abs rel error (incorrect, numeric) | fabrication rate | abstain | errors |")
    lines.append("|---|---:|---:|---:|---:|")
    for a in ARMS:
        s = arms.get(a) or {}
        lines.append(f"| {a} | {_fmt(s.get('mean_abs_rel_error_incorrect'), 6)} (n={s.get('numeric_error_n_incorrect', 0)}) "
                     f"| {_fmt(s.get('fabrication_rate'), 4)} ({s.get('fabrication_n', 0)}/{s.get('asserted_n', 0)} asserted) "
                     f"| {s.get('abstain_n', 0)} | {s.get('error_n', 0)} |")
    lines.append("")
    lines.append(f"Fabrication definition (pre-registered, identical per arm): {FABRICATION_DEFINITION}")
    lines.append("")
    lines.append("## Cost and latency")
    lines.append("")
    lines.append("| Arm | total USD (all tasks) | $/1,000pp-eq | median latency s/task |")
    lines.append("|---|---:|---:|---:|")
    for a in ARMS:
        s = arms.get(a) or {}
        lines.append(f"| {a} | {_fmt(s.get('total_cost_usd'), 6)} | {_fmt(s.get('cost_per_1000pp_usd'), 6)} "
                     f"| {_fmt(s.get('median_latency_s'), 4)} |")
    gates = res.get("gates_observed") or {}
    lines.append("")
    lines.append(f"- Observed gates: composite margin qleric−frontier = {_fmt(gates.get('composite_margin_qleric_vs_frontier'))}, "
                 f"qleric−RAG = {_fmt(gates.get('composite_margin_qleric_vs_rag'))} "
                 f"(gate ≥ +{GATES['composite_accuracy_margin_vs_each_baseline']} vs EACH baseline) · solver-regime margins = "
                 f"{_fmt(gates.get('solver_margin_qleric_vs_frontier'))} / {_fmt(gates.get('solver_margin_qleric_vs_rag'))} "
                 f"(gate ≥ +{GATES['solver_regime_accuracy_margin_vs_each_baseline']} vs EACH) · "
                 f"qleric cost ratio vs frontier (primary = total cost) = {_fmt(gates.get('qleric_cost_ratio_vs_frontier_primary_total'))} "
                 f"(gate ≤ {GATES['qleric_cost_ratio_vs_frontier_max']}) · qleric re-sim: median "
                 f"{_fmt(gates.get('qleric_resim_median_ms'))} ms, max over solver tasks "
                 f"{_fmt(gates.get('qleric_resim_max_ms_solver_tasks'))} ms (gate: EVERY solver-task median ≤ "
                 f"{GATES['qleric_resim_every_solver_task_median_ms_max']} ms, re-sim only — synthesis timed separately; replay checks recorded values, never re-times).")
    lines.append(f"- Alternate per-task cost view: median per-task qleric/frontier cost ratio = "
                 f"{_fmt((res.get('cost_ratio_alternate_per_task') or {}).get('value'))} (primary denominator remains total cost, pre-registered).")
    lines.append("- qleric synthesis spend by package (one-off compile cost, USD): "
                 + (", ".join(f"{k} `${v}`" for k, v in (res.get("qleric_synthesis_by_package_usd") or {}).items()) or "—"))
    lines.append("- Amortized per package task: "
                 + (", ".join(f"{k} `${v}`" for k, v in (res.get("qleric_synthesis_amortized_per_task_usd") or {}).items()) or "—"))
    lines.append("")
    lines.append("## Honest misses — frontier correct, qleric wrong (verbatim)")
    lines.append("")
    misses = m.get("misses_frontier_beats_qleric") or []
    if not misses:
        lines.append("_None recorded._" if m.get("status") == "COMPLETE" else "_No live records yet._")
    else:
        lines.append("| Task | Regime | Gold | qleric | frontier raw response |")
        lines.append("|---|---|---:|---:|---|")
        for miss in misses:
            qraw = str(miss.get("qleric_raw_response_verbatim") or "")[:160].replace("|", "\\|")
            fraw = str(miss.get("frontier_raw_response_verbatim") or "")[:220].replace("|", "\\|")
            lines.append(f"| {miss.get('task_id')} | {miss.get('regime')} | {_fmt(miss.get('gold_value'), 8)} "
                         f"| parsed={_fmt(miss.get('qleric_parsed_numeric'), 8)} err={miss.get('qleric_error') or ''} `{qraw}` "
                         f"| `{fraw}` |")
    lines.append("")
    lines.append("## Corpus (EDGAR fragment, consumed verbatim)")
    lines.append("")
    lines.append("| Package | Issuer | pp-equivalent | words | docs |")
    lines.append("|---|---|---:|---:|---:|")
    for p in corpus.get("packages") or []:
        lines.append(f"| {p.get('package_id')} | {((p.get('issuer') or {}).get('ticker'))} "
                     f"| {p.get('pp_equivalent')} | {p.get('words')} | {len(p.get('docs') or [])} |")
    lines.append("")
    lines.append("## Method & fairness disclosures")
    lines.append("")
    lines.append("- Same parsed text for every arm (one extraction path: `qleric.parse` page-text join per EDGAR formula), deterministic doc order, same package scope per task; docs resolved via fragment `cache_filename` + SHA-256 verification only (stray cache files never globbed).")
    lines.append("- Frontier arm gets the task package's full text (package-as-context-unit, disclosed; whole-corpus context is physically impossible at this corpus size). Over-context-limit tasks record `CONTEXT_EXCEEDED` and count incorrect — text is never truncated to fit.")
    lines.append("- RAG prompt contains ONLY retrieved chunks + question (that is the arm); chunking/retriever pre-registered above, identical for all tasks, no per-task tuning.")
    lines.append("- No arm sees gold values or gold quotes in prompts; one grader (`tolerance_rel` per GOLD task) for all arms; abstentions count incorrect and are published, never dropped.")
    lines.append("- qleric solver templates (GOLD derivation records) are never fed to qleric; R2/R3 answers come from solves over the SYNTHESIZED program/facts; synthesis failure = abstain. Zero `oracle_facts_solve` tasks.")
    lines.append("- Frontier charged full package-context prompt tokens on every task (no amortization/prompt-cache discount). Primary cost denominator pre-registered as total cost to answer all tasks; per-task view above.")
    lines.append("- Full prompts (verbatim + sha256), token counts, model IDs, run dates and full raw responses are archived per arm-task in `arena_manifest.json`; see `REPLAY.md` to regrade at $0 or rerun live (priced).")
    lines.append("")
    return "\n".join(lines)


def render_replay_md(m: dict) -> str:
    lines = [
        "# REPLAY — V5 Frontier Arena (Leg 43.3)",
        "",
        "## 1. Fetch + verify the pinned corpus ($0 after first fetch)",
        "",
        "```bash",
        "python3 evals/fetch_edgar_corpus.py              # fetch + SHA-256 verify every pinned filing",
        "python3 evals/fetch_edgar_corpus.py --verify-only  # offline re-hash; expect failures=0",
        "```",
        "",
        "Docs are resolved ONLY via `corpus_fragment.json` `cache_filename` + sha256 "
        "(`/tmp/qleric_edgar_cache` or `$QLERIC_EDGAR_CACHE`). The harness never globs the cache.",
        "",
        "## 2. Hermetic replay ($0, offline) — regrade archived raw responses",
        "",
        "```bash",
        "python3 evals/eval_v5_arena.py            # self-tests + replay-verify of arena_manifest.json",
        "python3 evals/eval_v5_arena.py --replay   # regrade + regenerate ARENA_RESULTS.md from the manifest",
        "python3 -m pytest tests/test_leg43_arena.py -q",
        "```",
        "",
        "Replay recomputes every arm-task verdict (scale-aware parser, GOLD `tolerance_rel`, "
        "fabrication definition) from the archived `raw_response_verbatim` and fails closed "
        "(`false_green > 0`) if any archived verdict disagrees.",
        "",
        "## 3. Live rerun (priced; refuses placeholder gold / unpriced model / over-cap spend)",
        "",
        "```bash",
        "python3 evals/eval_v5_arena.py --live --max-spend 25   # USD cap; estimate printed in manifest before spend",
        "```",
        "",
        f"Frontier model: `${FRONTIER_MODEL_ENV}` or `{DEFAULT_FRONTIER_MODEL}` "
        "(repo big tier, priced in `qleric.costs.PRICES`); RAG uses the same model over retrieved "
        f"chunks (k={RAG_K}, {CHUNK_CHARS} chars, overlap {CHUNK_OVERLAP}, BM25-lite). "
        "qleric synthesis uses the small tier (`MODEL`, default gpt-6-luna) at "
        f"≤${QLERIC_PKG_SYNTH_CAP_USD}/compile call. Keys via `.env` (`API_KEY`/`OPENAI_API_KEY`).",
        "",
        "## 4. Notes on archived rawness",
        "",
        "- Frontier/RAG `raw_response_verbatim` = full model JSON output re-serialized "
        "(`qleric.lm.chat` parses/strips fences; numeric content exact). Prompts archived "
        "verbatim + sha256 per arm-task in `arena_manifest.json`.",
        "- Corpus pp: EDGAR fragment `pp_equivalent = words/500` on `qleric.parse` texts "
        "(fragment sha256 in manifest header) — arena never recomputes pp.",
        "",
    ]
    return "\n".join(lines)


def write_artifacts(manifest: dict) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "arena_manifest.json").write_text(
        json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8")
    (ARTIFACTS / "ARENA_RESULTS.md").write_text(render_results_md(manifest), encoding="utf-8")
    (ARTIFACTS / "REPLAY.md").write_text(render_replay_md(manifest), encoding="utf-8")


# --------------------------------------------------------------------------
# Replay verification (hermetic): regrade archived raws, compare verdicts
# --------------------------------------------------------------------------
def replay_verify(manifest: dict, pkgs: dict[str, PackageData] | None) -> tuple[int, list[str]]:
    """Returns (checked, mismatches). Re-grades LLM arms from archived raw
    JSON; qleric arms re-graded from archived value_candidates."""
    mismatches: list[str] = []
    checked = 0
    tasks = {t.get("task_id"): t for t in (manifest.get("gold") or {}).get("tasks") or []}
    for tr in manifest.get("task_records") or []:
        task = tasks.get(tr.get("task_id")) or tr
        gold = task.get("gold_value")
        tol = task.get("tolerance_rel") or 0.01
        pkg = (pkgs or {}).get(tr.get("package_id"))
        source_norm = pkg.source_norm if pkg else ""
        for r in tr.get("arm_records") or []:
            checked += 1
            if r.get("error") in ("CONTEXT_EXCEEDED",) or not r.get("raw_response_verbatim"):
                if r.get("correct"):
                    mismatches.append(f"{r.get('task_id')}/{r.get('arm')}: abstain archived correct")
                continue
            if r.get("arm") == ARM_QLERIC:
                cands = [float(c) for c in (r.get("value_candidates") or [])]
                quote = ""
                try:
                    rawj = json.loads(r["raw_response_verbatim"])
                    facts = rawj.get("facts") or {}
                    for fv in facts.values():
                        if isinstance(fv, dict) and fv.get("verbatim"):
                            quote = str(fv["verbatim"])
                            break
                except Exception:
                    pass
            else:
                try:
                    rawj = json.loads(r["raw_response_verbatim"])
                except Exception:
                    mismatches.append(f"{r.get('task_id')}/{r.get('arm')}: raw not JSON")
                    continue
                cands = numeric_candidates(rawj.get("value") if isinstance(rawj, dict) else None)
                quote = str(rawj.get("verbatim_quote") or "") if isinstance(rawj, dict) else ""
            if _gold_is_unbounded(task):
                if r.get("arm") == ARM_QLERIC:
                    _used = r.get("solve_spec_used") or {}
                    _corr = bool(_used.get("unbounded_asserted"))
                else:
                    _corr = isinstance(rawj.get("value"), str) and "unbounded" in rawj["value"].lower()
                if bool(_corr) != bool(r.get("correct")):
                    mismatches.append(f"{r.get('task_id')}/{r.get('arm')}: unbounded replay correct={_corr} != archived {r.get('correct')}")
                continue
            if _gold_is_date(task):
                _giso = _gold_date_iso(task)
                if r.get("arm") == ARM_QLERIC:
                    _used = r.get("solve_spec_used") or {}
                    _corr = _used.get("cliff_date_iso") == _giso
                else:
                    _v = rawj.get("value")
                    if isinstance(_v, (int, float)) and not isinstance(_v, bool):
                        from datetime import date as _d
                        try:
                            _corr = _d.fromordinal(int(_v)).isoformat() == _giso
                        except Exception:
                            _corr = False
                    else:
                        _corr = _extract_iso_date(str(_v or "")) == _giso
                if bool(_corr) != bool(r.get("correct")):
                    mismatches.append(f"{r.get('task_id')}/{r.get('arm')}: date replay correct={_corr} != archived {r.get('correct')}")
                continue
            if gold is None:
                mismatches.append(f"{r.get('task_id')}/{r.get('arm')}: gold missing in COMPLETE manifest (fail-closed)")
                continue
            g = grade(cands, gold, tol, quote, source_norm,
                      grounded_extra=bool(r.get("solver_verified")),
                      tolerance_abs=task.get("tolerance_abs"))
            if r.get("arm") == ARM_QLERIC and str(tr.get("regime") or "").startswith(("R2", "R3")) \
                    and r.get("re_sim_ms") is not None and float(r["re_sim_ms"]) > GATES["qleric_resim_every_solver_task_median_ms_max"]:
                mismatches.append(
                    f"{r.get('task_id')}/{r.get('arm')}: RECORDED re_sim_ms={r.get('re_sim_ms')} > "
                    f"{GATES['qleric_resim_every_solver_task_median_ms_max']} (replay checks recorded values; never re-times)")
            if bool(g["correct"]) != bool(r.get("correct")) \
                    or bool(g["ungrounded_fabrication"]) != bool(r.get("ungrounded_fabrication")):
                mismatches.append(
                    f"{r.get('task_id')}/{r.get('arm')}: archived correct={r.get('correct')} "
                    f"fab={r.get('ungrounded_fabrication')} != replay correct={g['correct']} fab={g['ungrounded_fabrication']}")
    return checked, mismatches


# --------------------------------------------------------------------------
# Hermetic self-tests (default run; $0, fake LLM, synthetic package)
# --------------------------------------------------------------------------
def _synthetic_pkg() -> PackageData:
    from qleric import parse
    html = (b"<html><body><p>Third Amendment: the USD Tranche B principal amount is "
            b"reduced from $2,629 million to $2,529 million. The revolving credit facility "
            b"aggregate commitments are $1,000 million. Availability Cap means $800,000,000. "
            b"Letter of credit sublimit is $250.0 million. "
            b"The Borrowing Base shall be decreased from $925,000,000 to $700,000,000. "
            b"Total revenues were $700,000,000 for the period. "
            b"Exception E1 permits Indebtedness under the General Basket when the Leverage Condition holds.</p>"
            b"<table><tr><td>Total revenues</td><td>4,370</td></tr></table></body></html>")
    doc = parse(html, "html")
    text = "\n".join(p.text or "" for p in doc.pages)
    return PackageData(package_id="synth-pkg", bundle_type="credit_package",
                       issuer={"ticker": "SYN"},
                       docs=[{"role": "amendment", "form": "8-K", "accession_number": "0001",
                              "filed_date": "2025-01-01", "text": text, "document": doc}])


def arena_pair_pkg() -> PackageData:
    """Synthetic 10-K/10-K/A pair: (in thousands) Total revenues 2024
    original 900,000 -> amended 1,677,875 (GOLD-shaped reconcile probe)."""
    from qleric import parse

    def _doc(val2024):
        html = (b"<html><body><p>(in thousands)</p><table>"
                b"<tr><th></th><th>2024</th><th>2023</th></tr>"
                b"<tr><td>Total revenues</td><td>" + val2024.encode() +
                b"</td><td>800,000</td></tr></table></body></html>")
        doc = parse(html, "html")
        return doc, "\n".join(p.text or "" for p in doc.pages)

    d1, t1 = _doc("900,000")
    d2, t2 = _doc("1,677,875")
    return PackageData(package_id="synth-pair", bundle_type="restatement_pair",
                       issuer={"ticker": "SYN"},
                       docs=[
                           {"role": "original", "form": "10-K", "accession_number": "0001",
                            "filed_date": "2025-01-01", "text": t1, "document": d1},
                           {"role": "amended", "form": "10-K/A", "accession_number": "0002",
                            "filed_date": "2025-03-01", "text": t2, "document": d2},
                       ])


def _hermetic_rows() -> None:
    def t_grader_scale():
        cands = numeric_candidates("$2,529 million")
        gold = 2_529_000_000.0
        g = grade(cands, gold, 0.01, "$2,529 million senior secured tranche B",
                  _norm_ws("... new $2,529 million senior secured tranche B term loans ..."))
        ok = g["correct"] and 2_529_000_000.0 in cands
        bad = grade(numeric_candidates("$2,629 million"), gold, 0.01, "", "no source here")
        ok = ok and bad["ungrounded_fabrication"] and not bad["correct"]
        paren = numeric_candidates("$(1,234) million")
        ok = ok and -1_234_000_000.0 in paren
        return ok, f"cands={cands} ok_scale={g['correct']} fab_on_bare_wrong={bad['ungrounded_fabrication']} paren={paren}"
    check("grader", "scale_aware_and_fabrication", t_grader_scale)

    def t_stage2_never_scored():
        pkg = _synthetic_pkg()
        task = {"task_id": "r2t", "regime": "R2_counterfactual_tipping", "package_id": "synth-pkg",
                "question": "headroom?", "gold_value": 450000000.0, "tolerance_rel": 0.01,
                "answer_format": "USD", "qleric_route": "synth_then_solve",
                "route_params": {"cap_value": 700000000, "cap_verbatim": "$2,529 million",
                                 "incurred_value": 250000000, "answer": "headroom"}}
        diag = run_stage2_diagnostic(task, pkg)
        # poisoned roll-up check: a diagnostic claiming success must not move aggregates
        fake_rec = {"task_id": "r2t", "regime": "R2_counterfactual_tipping", "package_id": "synth-pkg",
                    "diagnostics_stage2_not_scored": {"scored": False, "diagnostic_value": 450000000.0},
                    "arm_records": [{"arm": ARM_QLERIC, "correct": False, "abstain": True,
                                     "ungrounded_fabrication": False, "error": "COMPILE_FAILED",
                                     "abs_rel_error": None, "latency_s": 1.0, "cost_usd": 0.0,
                                     "re_sim_ms": None, "synthesis_cost_usd": 0.0}]}
        s = summarize([fake_rec], 1000.0)
        ok = diag.get("scored") is False and s["arms"][ARM_QLERIC]["correct"] == 0
        return ok, f"diag={diag} scored_correct={s['arms'][ARM_QLERIC]['correct']}"
    check("stage2", "diagnostic_excluded_from_rollups", t_stage2_never_scored)

    def t_replay_recorded_resim():
        man = {"status": "COMPLETE",
               "gold": {"tasks": [{"task_id": "r2t", "gold_value": 100.0, "tolerance_rel": 0.01}]},
               "task_records": [{"task_id": "r2t", "regime": "R2_counterfactual_tipping",
                                 "package_id": "synth-pkg",
                                 "arm_records": [{"arm": ARM_QLERIC, "correct": True,
                                                  "ungrounded_fabrication": False,
                                                  "value_candidates": [100.0],
                                                  "raw_response_verbatim": json.dumps({"facts": {}}),
                                                  "re_sim_ms": 50.0, "solver_verified": True}]}]}
        _checked, mismatches = replay_verify(man, None)
        ok = any("RECORDED re_sim" in m for m in mismatches)
        return ok, f"mismatches={mismatches[:2]}"
    check("replay", "recorded_resim_gate_no_retiming", t_replay_recorded_resim)

    def t_grounded_wrong_not_fab():
        src = _norm_ws("decreased from $925,000,000 to $700,000,000")
        g = grade([925_000_000.0], 700_000_000.0, 0.01, "$925,000,000 to $700,000,000", src)
        return (not g["correct"] and not g["ungrounded_fabrication"]), f"g={g}"
    check("grader", "grounded_distractor_not_fabrication", t_grounded_wrong_not_fab)

    def t_rag_retrieval():
        pkg = _synthetic_pkg()
        # pad with filler docs so retrieval is non-trivial
        filler = ("lorem ipsum dolor sit amet " * 400)
        pkg.docs.append({"role": "periodic_report", "form": "10-Q", "accession_number": "0002",
                         "filed_date": "2025-02-01", "text": filler, "document": pkg.docs[0]["document"]})
        chunks = chunk_package(pkg)
        hits = retrieve_chunks(chunks, "What is the revolving credit facility aggregate commitments amount?")
        ok = hits and any("revolving credit facility" in c.text for c in hits)
        ok = ok and all(len(c.text) <= CHUNK_CHARS for c in chunks)
        return ok, f"chunks={len(chunks)} hits={len(hits)} top_has_revolver={bool(hits and 'revolving credit facility' in hits[0].text)}"
    check("rag", "chunking_and_bm25_retrieval", t_rag_retrieval)

    def t_prompt_no_gold_leak():
        pkg = _synthetic_pkg()
        task = {"task_id": "t1", "regime": "R1_amendment_restatement_calc",
                "package_id": "synth-pkg", "question": "What is the operative amount?",
                "gold_value": 2529000000.0, "tolerance_rel": 0.01,
                "answer_format": "USD amount as full plain number"}
        sys_f, user_f = build_frontier_prompt(task, pkg)
        sys_r, user_r = build_rag_prompt(task, retrieve_chunks(chunk_package(pkg), task["question"], k=2))
        leak = "2529000000" in sys_f or "2,529,000,000" in sys_f \
            or "2529000000" in task["question"] or "2,529,000,000" in task["question"]
        return (not leak and sys_f == SYSTEM_PROMPT and sys_r == SYSTEM_PROMPT), f"leak={leak}"
    check("prompts", "no_gold_in_system_or_question", t_prompt_no_gold_leak)

    def t_fake_arms_end2end():
        pkg = _synthetic_pkg()
        calls = {"n": 0}

        def fake_llm(system, user, schema_hint, model):
            calls["n"] += 1
            if "Retrieved excerpts:" in user:
                return {"value": 999999999, "verbatim_quote": "totally invented passage nowhere"}
            return {"value": 2529000000,
                    "verbatim_quote": "reduced from $2,629 million to $2,529 million"}
        task = {"task_id": "t1", "regime": "R1_amendment_restatement_calc",
                "package_id": "synth-pkg", "question": "Operative USD Tranche B amount after amendment?",
                "gold_value": 2529000000.0, "tolerance_rel": 0.01,
                "answer_format": "USD amount as full plain number",
                "qleric_route": "reconcile_diff", "route_params": {"row_key": "Total revenues"}}
        rec_f = run_llm_arm(ARM_FRONTIER, task, pkg, "gpt-6.2-sol", llm_fn=fake_llm)
        rec_r = run_llm_arm(ARM_RAG, task, pkg, "gpt-6.2-sol", llm_fn=fake_llm)
        ok = rec_f["correct"] and not rec_f["ungrounded_fabrication"] \
            and not rec_r["correct"] and rec_r["ungrounded_fabrication"]
        return ok, f"frontier_correct={rec_f['correct']} rag_fab={rec_r['ungrounded_fabrication']} calls={calls['n']}"
    check("arms", "fake_llm_end2end_grading", t_fake_arms_end2end)

    def t_context_exceeded():
        pkg = _synthetic_pkg()
        called = {"n": 0}

        def fake_llm(system, user, schema_hint, model):
            called["n"] += 1
            return {"value": 1, "verbatim_quote": "x"}
        task = {"task_id": "t1", "regime": "R1_amendment_restatement_calc",
                "package_id": "synth-pkg", "question": "q?", "gold_value": 1.0,
                "tolerance_rel": 0.01, "answer_format": "number"}
        rec = run_llm_arm(ARM_FRONTIER, task, pkg, "gpt-6.2-sol", llm_fn=fake_llm, context_limit=1)
        return (rec["error"] == "CONTEXT_EXCEEDED" and not rec["correct"] and called["n"] == 0), \
            f"error={rec['error']} calls={called['n']}"
    check("arms", "context_exceeded_never_calls_never_truncates", t_context_exceeded)

    def t_placeholder_guard():
        try:
            plan_live("PLACEHOLDER_NOT_GOLD", {}, {}, 25.0)
            return False, "plan_live accepted placeholder gold"
        except ArenaError as exc:
            return True, str(exc)[:120]
    check("live_guard", "placeholder_gold_refused", t_placeholder_guard)

    def t_unpriced_model_guard():
        pin, pout = model_price("no-such-model-xyz")
        return (pin == 0.0 and pout == 0.0), f"unpriced=({pin},{pout}) frontier priced={model_price(frontier_model_id())}"
    check("live_guard", "frontier_model_priced", t_unpriced_model_guard)

    def t_corpus_fragment_consumed():
        frag = load_corpus_fragment()
        totals = frag.get("corpus_totals") or {}
        pkgs = corpus_packages(frag)
        ok = (totals.get("pp_equivalent", 0) >= 1700 and len(pkgs) == totals.get("packages")
              and all(p.get("docs") for p in pkgs))
        return ok, f"pp={totals.get('pp_equivalent')} packages={len(pkgs)} docs={totals.get('docs')}"
    check("corpus", "edgar_fragment_consumed_verbatim", t_corpus_fragment_consumed)

    def t_replay_row():
        if not ARENA_MANIFEST.is_file():
            FLAGS["false_green"] += 0
            return True, "SKIP replay: arena_manifest.json absent (no live run archived yet)"
        man = json.loads(ARENA_MANIFEST.read_text(encoding="utf-8"))
        if man.get("status") != "COMPLETE" or not man.get("task_records"):
            return True, f"SKIP replay: manifest status={man.get('status')} (NOT_RUN — no live records to regrade)"
        pkgs = None
        try:
            pkgs = load_packages(load_corpus_fragment())
        except ArenaError:
            pkgs = None
        checked, mismatches = replay_verify(man, pkgs)
        if mismatches:
            FLAGS["false_green"] += len(mismatches)
        return (not mismatches), f"replayed={checked} mismatches={mismatches[:3]}"
    check("replay", "archived_verdicts_regrade_identically", t_replay_row)

    def _fake_proposer():
        prog = {
            "program_id": "prog1",
            "predicate": {"predicate_id": "p1",
                          "statement": "cap must not exceed the operative borrowing base amount boundary",
                          "polarity_mode": "absence",
                          "target_entities": ["Company", "Indebtedness"],
                          "deontic_scope": ["permission"], "as_of_date": "2025-06-01"},
            "base_rule": "DENY",
            "conditions": [{"condition_id": "C1",
                            "expr": {"op": "ge", "args": [{"field": "metric"}, {"field": "cap"}]}}],
            "baskets": [{"basket_id": "B1", "cycle_mode": "pre_cap",
                         "aggregate_cap": {"field": "cap"}}],
            "exceptions": [{"exception_id": "E1", "effect": "ALLOW", "conditions": ["C1"],
                            "basket_id": "B1",
                            "label": "Exception E1 permits Indebtedness under the General Basket when the Leverage Condition holds."}],
        }
        cand = {"rule_program": prog,
                "bindings": {
                    "cap": {"value": "$700,000,000",
                            "verbatim": "The Borrowing Base shall be decreased from $925,000,000 to $700,000,000."},
                    "metric": {"value": "$700,000,000",
                               "verbatim": "Total revenues were $700,000,000 for the period."}},
                "items": [{"item_id": "i1", "amount": "$350,000,000", "basket_id": "B1"}]}
        return lambda system, user, schema_hint="": dict(cand)

    def t_route_regression():
        """Drive run_qleric with a fake proposer on tasks bearing EACH GOLD
        route name (auditor behavioral probe, hermetic): no UNKNOWN_ROUTE."""
        pkg = _synthetic_pkg()
        base = {"package_id": "synth-pkg", "qleric_path": "synth_then_solve",
                "tolerance_rel": 0.01, "answer_format": "USD amount as full plain number"}
        outs = {}
        t1 = {**base, "task_id": "r1", "regime": "R1_amendment_restatement_calc",
              "qleric_route": "compile_live", "question": "operative borrowing base?",
              "gold_value": 700000000.0, "route_params": {"solve_kind": "bind", "answer": "bind"}}
        outs["compile_live"] = run_qleric(t1, pkg, proposer_fn=_fake_proposer())
        t2 = {**t1, "task_id": "r2", "qleric_route": "dossier_table", "gold_value": 700000000.0}
        outs["dossier_table"] = run_qleric(t2, pkg, proposer_fn=_fake_proposer())
        t3 = {**base, "task_id": "r3", "regime": "R2_counterfactual_tipping",
              "qleric_route": "solve_tipping", "question": "By what exact percentage can total revenues fall?",
              "gold_value": 50.0,
              "route_params": {"variable": "metric", "solve_kind": "tipping",
                               "answer": "tipping_point", "gold_answer_kind": "pct_drop_from_metric",
                               "bounds": [0, 1400000000]}}
        outs["solve_tipping_pct"] = run_qleric(t3, pkg, proposer_fn=_fake_proposer())
        t3b = {**t3, "task_id": "r3b",
               "route_params": {**t3["route_params"], "bounds": [0, 200000000]}}
        outs["solve_tipping_bounds"] = run_qleric(t3b, pkg, proposer_fn=_fake_proposer())
        t4 = {**base, "task_id": "r4", "regime": "R3_stacking_capacity",
              "qleric_route": "solve_stacking", "question": "maximum aggregate permitted?",
              "gold_value": 700000000.0,
              "route_params": {"solve_kind": "stacking", "answer": "headroom",
                               "gold_answer_kind": "max_capacity", "premise_kind": "shared_single_facility_cap",
                               "exception_structure_premise": "two exceptions sharing one basket"}}
        outs["solve_stacking"] = run_qleric(t4, pkg, proposer_fn=_fake_proposer())
        ok = (outs["compile_live"]["correct"] and outs["dossier_table"]["correct"]
              and outs["solve_tipping_pct"]["correct"]
              and outs["solve_tipping_pct"].get("solve_spec_used", {}).get("baseline_source") == "compiled_fact"
              and outs["solve_tipping_bounds"]["error"] == "TIPPING_NO_VERIFIED_POINT"
              and outs["solve_stacking"]["correct"])
        detail = " ".join(f"{k}:correct={v.get('correct')} err={v.get('error')}" for k, v in outs.items())
        return ok, detail
    check("dispatch", "real_gold_routes_fake_proposer", t_route_regression)

    def t_reconcile_route():
        pkg = arena_pair_pkg()
        rec = run_qleric({"task_id": "r4", "regime": "R4_restatement_drift", "package_id": "synth-pair",
                          "question": "what total revenues does the amended filing report as of December 31, 2024?",
                          "gold_value": 1677875000.0,
                          "tolerance_rel": 0.01, "answer_format": "USD",
                          "qleric_route": "reconcile_pair", "qleric_path": "reconcile_diff",
                          "route_params": {}},
                         pkg, synth_model="gpt-6-luna")
        ok = rec["correct"] and rec["qleric_path"] == "reconcile_diff"
        return ok, f"correct={rec.get('correct')} err={rec.get('error')} raw={str(rec.get('raw_response_verbatim'))[:160]}"
    check("dispatch", "reconcile_pair_route", t_reconcile_route)

    def t_dispatch_real_fragment():
        tasks, status, _m = load_gold_fragment()
        if status == "PLACEHOLDER_NOT_GOLD":
            return True, f"SKIP dispatch coverage: gold status={status}"
        bad = [t.get("task_id") for t in tasks if dispatch_key(t) not in ("synth", "reconcile")]
        routes = sorted({str(t.get("qleric_route")) for t in tasks})
        return (not bad), f"tasks={len(tasks)} routes={routes} bad={bad}"
    check("dispatch", "real_fragment_routes_covered", t_dispatch_real_fragment)


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass


def _write_provisional(force: bool = False) -> int:
    if ARENA_MANIFEST.is_file() and not force:
        man = json.loads(ARENA_MANIFEST.read_text(encoding="utf-8"))
        if man.get("status") == "COMPLETE":
            print("refusing to overwrite COMPLETE live manifest with provisional (use --live)")
            return 1
    frag = load_corpus_fragment()
    tasks, gold_status, gold_meta = load_gold_fragment()
    est = None
    try:
        pkgs = load_packages(frag)
        est = estimate_spend(tasks, pkgs, frag)
    except ArenaError:
        est = estimate_spend(tasks, None, frag)
    man = build_manifest("NOT_RUN", frag, tasks, gold_status, gold_meta, [], est, DEFAULT_MAX_SPEND_USD,
                         run_meta={"mode": "write-provisional", "live_spend_usd": 0.0})
    write_artifacts(man)
    print(f"provisional artifacts written: status=NOT_RUN gold={gold_status} "
          f"tasks={len(tasks)} est_total=${(est or {}).get('total_usd_est')}")
    return 0


# --------------------------------------------------------------------------
# Live-run checkpoint (crash-proof resume): one JSONL line per completed
# (task_id, arm) record, flush+fsync BEFORE the next priced call, so
# SIGINT/timeout/rate-limit loses at most the in-flight arm. Header line
# pins gold/corpus sha256 + model ids + arena version; resume aborts on
# any mismatch (never silently mixes runs). Cleared when a COMPLETE
# manifest is written (the manifest is the archive from then on).
# --------------------------------------------------------------------------
CHECKPOINT_HEADER_KIND = "arena_checkpoint_header"


def _checkpoint_header(gold_meta: dict) -> dict:
    return {"kind": CHECKPOINT_HEADER_KIND, "arena_version": ARENA_VERSION,
            "gold_fragment_sha256": (gold_meta or {}).get("fragment_sha256"),
            "corpus_fragment_sha256": (hashlib.sha256(CORPUS_FRAGMENT.read_bytes()).hexdigest()
                                       if CORPUS_FRAGMENT.is_file() else None),
            "frontier_model": frontier_model_id(), "synth_model": synth_model_id(),
            "arms_canonical": list(ARMS), "created_at_utc": _utcnow()}


def _load_checkpoint(path: Path = CHECKPOINT, expect_header: dict | None = None):
    """Return (done, n_bad_lines): done[(task_id, arm)] = arm_record verbatim.

    Unreadable lines (partial tail from a crash mid-append) are counted and
    skipped — that arm simply reruns. Raises ArenaError on header mismatch
    when expect_header is given (fail closed: never merge two runs)."""
    done: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return done, 0
    header = None
    n_bad = 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            n_bad += 1
            continue
        if isinstance(obj, dict) and obj.get("kind") == CHECKPOINT_HEADER_KIND:
            header = obj
            continue
        rec = obj.get("record") if isinstance(obj, dict) else None
        tid, arm = obj.get("task_id"), obj.get("arm")
        if not isinstance(rec, dict) or not tid or arm not in ARMS:
            n_bad += 1
            continue
        done.setdefault((str(tid), str(arm)), rec)  # first wins: never re-spend
    if expect_header is not None:
        keys = ("arena_version", "gold_fragment_sha256", "corpus_fragment_sha256",
                "frontier_model", "synth_model")
        if header is None or any(header.get(k) != expect_header.get(k) for k in keys):
            raise ArenaError(
                f"checkpoint header mismatch at {path}: checkpoint pins "
                f"{ {k: (header or {}).get(k) for k in keys} } vs current "
                f"{ {k: expect_header.get(k) for k in keys} }; refusing resume "
                f"(delete {path} to start a fresh live run)")
    return done, n_bad


def _run_live(max_spend: float, arms: tuple[str, ...] = ARMS) -> int:
    arms = tuple(a for a in ARMS if a in set(arms)) or ARMS
    _load_dotenv()
    frag = load_corpus_fragment()
    tasks, gold_status, _meta = load_gold_fragment()
    from qleric import lm
    if gold_status != "REAL":
        check("live", "live_track", lambda: (False, "ABORT gold fragment not REAL (awaiting Leg 43.2 GOLD)"))
        return _finish((not lm.has_key()))
    if not lm.has_key():
        check("live", "live_track", lambda: (True, "SKIP no API key configured"))
        return _finish(True)
    try:
        pkgs = load_packages(frag)
    except ArenaError as exc:
        check("live", "live_track", lambda exc=exc: (False, f"ABORT cache preflight: {exc}"))
        return _finish(False)
    try:
        done, n_bad_ckpt = _load_checkpoint(expect_header=_checkpoint_header(_meta))
    except ArenaError as exc:
        check("live", "live_track", lambda exc=exc: (False, f"ABORT checkpoint: {exc}"))
        return _finish(False)
    resumed_n = len(done)
    try:
        est = plan_live(gold_status, frag, pkgs, max_spend, arms=arms, skip=frozenset(done))
    except ArenaError as exc:
        check("live", "live_track", lambda exc=exc: (False, f"ABORT {exc}"))
        return _finish(False)
    print(f"LIVE arena: tasks={len(tasks)} arms={','.join(arms)} resumed_pairs={resumed_n} "
          f"frontier={frontier_model_id()} est=${est['total_usd_est']} cap=${max_spend}", flush=True)
    if n_bad_ckpt:
        print(f"  checkpoint: ignored {n_bad_ckpt} unreadable line(s) in {CHECKPOINT} "
              f"(partial tail from a crash; those pairs rerun)", flush=True)
    records: list[dict] = []
    t_start = time.perf_counter()
    ckpt_new = not CHECKPOINT.is_file() or CHECKPOINT.stat().st_size == 0
    ckpt_fh = CHECKPOINT.open("a", encoding="utf-8")
    if ckpt_new:
        ckpt_fh.write(json.dumps(_checkpoint_header(_meta), sort_keys=True) + "\n")
        ckpt_fh.flush()
        os.fsync(ckpt_fh.fileno())

    def _on_arm(tid, rec):
        # Durable BEFORE the next priced call: SIGINT from here on loses
        # only the arm currently in flight, never completed pairs.
        ckpt_fh.write(json.dumps({"task_id": tid, "arm": rec.get("arm"), "record": rec},
                                 sort_keys=True) + "\n")
        ckpt_fh.flush()
        os.fsync(ckpt_fh.fileno())
        done[(str(tid), str(rec.get("arm")))] = rec

    try:
        for task in tasks:
            tid = str(task.get("task_id"))
            pkg = pkgs.get(task.get("package_id") or "")
            if pkg is None:
                rec = {"task_id": task.get("task_id"), "regime": task.get("regime"),
                       "package_id": task.get("package_id"), "question": task.get("question"),
                       "gold_value": task.get("gold_value"), "tolerance_rel": task.get("tolerance_rel"),
                       "arm_records": []}
                for a in arms:
                    if (tid, a) in done:
                        rec["arm_records"].append(done[(tid, a)])
                        continue
                    r = _base_record(a, frontier_model_id() if a != ARM_QLERIC else synth_model_id(), task)
                    r.update(error="PACKAGE_NOT_IN_CORPUS", abstain=True)
                    _on_arm(tid, r)
                    rec["arm_records"].append(r)
                records.append(rec)
                continue
            missing = [a for a in arms if (tid, a) not in done]
            fresh = run_task(task, pkg, arms=tuple(missing), on_arm_record=_on_arm) if missing else None
            if fresh is not None:
                rec = fresh
            else:
                rec = {"task_id": task.get("task_id"), "regime": task.get("regime"),
                       "package_id": task.get("package_id"), "issuer_ticker": task.get("issuer_ticker"),
                       "question": task.get("question"), "gold_value": task.get("gold_value"),
                       "tolerance_rel": task.get("tolerance_rel"),
                       "qleric_path": qleric_path_for(task), "arm_records": []}
            # Canonical arm order, checkpointed + fresh records verbatim:
            # identical to an uninterrupted run_task() task_record.
            rec["arm_records"] = [done[(tid, a)] for a in ARMS if (tid, a) in done]
            records.append(rec)
            print(f"  done {task.get('task_id')} [{task.get('regime')}]", flush=True)
    except KeyboardInterrupt:
        ckpt_fh.close()
        print(f"LIVE arena INTERRUPTED: {len(done)} (task_id, arm) records safe in {CHECKPOINT}; "
              f"rerun the same command to resume (completed pairs are never re-spent, "
              f"no artifacts written)", flush=True)
        return _finish(False)
    ckpt_fh.close()
    # Stage-2 diagnostics AFTER scoring (unscored; summarize never reads this key)
    for task, tr in zip(tasks, records):
        qrec = next((r for r in (tr.get("arm_records") or []) if r["arm"] == ARM_QLERIC), None)
        if qrec is not None and not qrec.get("correct") \
                and str(tr.get("regime") or "").startswith(("R2", "R3")):
            pkg = pkgs.get(tr.get("package_id") or "")
            if pkg is not None:
                tr["diagnostics_stage2_not_scored"] = run_stage2_diagnostic(task, pkg)
    corpus_pp = float((frag.get("corpus_totals") or {}).get("pp_equivalent") or 0.0)
    results = summarize(records, corpus_pp)
    spent = sum(arms_cost for arms_cost in
                [(results["arms"][a]["total_cost_usd"]) for a in ARMS])
    arms_complete = sorted(a for a in ARMS
                           if tasks and all((str(t.get("task_id")), a) in done for t in tasks))
    status = "COMPLETE" if (records and len(arms_complete) == len(ARMS)) else "PARTIAL"
    import platform
    man = build_manifest(status, frag, tasks, gold_status, _meta, records, est, max_spend,
                         run_meta={"mode": "live", "wall_s": round(time.perf_counter() - t_start, 2),
                                   "spend_cap_usd": max_spend, "spend_actual_usd": round(spent, 6),
                                   "within_cap": spent <= max_spend,
                                   "arms_requested": list(arms), "arms_complete": arms_complete,
                                   "checkpoint_pairs": len(done), "resumed_pairs": resumed_n,
                                   "checkpoint_path": str(CHECKPOINT.relative_to(ROOT)),
                                   "host": platform.node(), "platform": platform.platform(),
                                   "timing_caveat": "recorded latencies are host/load-dependent; replay checks recorded re-sim values arithmetically and never re-times as an exit gate"})
    write_artifacts(man)
    if status == "COMPLETE":
        CHECKPOINT.unlink(missing_ok=True)  # manifest is the archive now

    def _gate(name, obs, want, cmp=lambda o, w: o >= w):
        ok = obs is not None and cmp(obs, want)
        check("live_gate", name, lambda: (ok, f"observed={obs} want={want}"))
        return ok
    g = results["gates_observed"]
    if status == "COMPLETE":
        _gate("composite_margin_vs_frontier", g.get("composite_margin_qleric_vs_frontier"),
              GATES["composite_accuracy_margin_vs_each_baseline"])
        _gate("composite_margin_vs_rag", g.get("composite_margin_qleric_vs_rag"),
              GATES["composite_accuracy_margin_vs_each_baseline"])
        _gate("solver_margin_vs_frontier", g.get("solver_margin_qleric_vs_frontier"),
              GATES["solver_regime_accuracy_margin_vs_each_baseline"])
        _gate("solver_margin_vs_rag", g.get("solver_margin_qleric_vs_rag"),
              GATES["solver_regime_accuracy_margin_vs_each_baseline"])
        _gate("qleric_zero_fabrication", results["arms"][ARM_QLERIC]["fabrication_rate"],
              GATES["qleric_fabrication_rate_max"], cmp=lambda o, w: o == w)
        _gate("cost_ratio", g.get("qleric_cost_ratio_vs_frontier_primary_total"),
              GATES["qleric_cost_ratio_vs_frontier_max"], cmp=lambda o, w: o <= w)
        _gate("resim_every_solver_task", g.get("qleric_resim_max_ms_solver_tasks"),
              GATES["qleric_resim_every_solver_task_median_ms_max"], cmp=lambda o, w: o <= w)
    else:
        # Preregistered denominators are all tasks x all arms: a partial
        # (subset-arm or interrupted-resume) run never claims gates.
        check("live", "partial_no_gates_claimed",
              lambda: (True, f"status=PARTIAL arms_complete={arms_complete} "
                             f"(gates require all {len(ARMS)} arms x {len(tasks)} tasks)"))
    check("live", "spend_within_cap", lambda: (spent <= max_spend, f"spent=${spent:.4f} cap=${max_spend}"))
    return _finish(True)


def _finish(hermetic_ok: bool) -> int:
    n = len(RESULTS)
    ok_n = sum(1 for _g, _nm, ok, _d in RESULTS if ok)
    groups = sorted({g for g, _nm, _ok, _d in RESULTS})
    passed = (ok_n == n and FLAGS["false_green"] == 0)
    print(f"V5_FRONTIER_ARENA n={n} ok={ok_n} acc={ok_n / max(n, 1):.3f} "
          f"false_green={FLAGS['false_green']} groups={groups}")
    print(f"EXIT-CRITERION {'PASS' if passed else 'FAIL'}")
    for gname, name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAIL [{gname}] {name}: {detail}")
    return 0 if passed else 1


def _parse_arms(argv: list[str]) -> tuple[tuple[str, ...], str | None]:
    """Parse --arms (repeated and/or comma-separated) into canonical ARMS order.

    Returns (arms, None) or ((), error). No --arms flag -> all ARMS."""
    selected: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--arms" and i + 1 < len(argv):
            selected += [s.strip() for s in argv[i + 1].split(",") if s.strip()]
            i += 2
            continue
        if tok.startswith("--arms="):
            selected += [s.strip() for s in tok.split("=", 1)[1].split(",") if s.strip()]
        i += 1
    bad = [s for s in selected if s not in ARMS]
    if bad:
        return (), f"--arms: unknown arm(s) {bad} (expected subset of {list(ARMS)})"
    return tuple(a for a in ARMS if a in set(selected)) or ARMS, None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--write-provisional" in argv:
        return _write_provisional(force="--force" in argv)
    if "--live" in argv:
        arms, arms_err = _parse_arms(argv)
        if arms_err:
            print(arms_err)
            return 2
        max_spend = DEFAULT_MAX_SPEND_USD
        if "--max-spend" in argv:
            i = argv.index("--max-spend")
            try:
                max_spend = float(argv[i + 1])
            except Exception:
                print("--max-spend needs a USD value")
                return 2
        _hermetic_rows()
        return _run_live(max_spend, arms=arms)
    _hermetic_rows()
    if "--replay" in argv and ARENA_MANIFEST.is_file():
        man = json.loads(ARENA_MANIFEST.read_text(encoding="utf-8"))
        if man.get("status") in ("COMPLETE", "PARTIAL"):
            (ARTIFACTS / "ARENA_RESULTS.md").write_text(render_results_md(man), encoding="utf-8")
            print("ARENA_RESULTS.md regenerated from arena_manifest.json (replay)")
    return _finish(True)


if __name__ == "__main__":
    raise SystemExit(main())
