"""Cost ledger: every LLM call recorded. Keyless runs cost exactly $0.

Usage stats live on the result meta (tokens in/out when the provider reports
them, else chars/4 estimate). Aggregate with evals/eval.py --cost or read
COSTS.jsonl appended per query when QLERIC_COST_LOG=1.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
import time
from typing import Iterator

LEDGER: list[dict] = []
_LOCK = threading.Lock()


class CostTracker:
    """Thread-safe per-query cost accumulator isolated across worker pools."""

    def __init__(self, parent: CostTracker | None = None) -> None:
        self._lock = threading.Lock()
        self._parent = parent
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cached_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.cost_usd: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int, cost_usd: float,
            cached_tokens: int = 0, reasoning_tokens: int = 0) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(prompt_tokens)
            self.completion_tokens += int(completion_tokens)
            self.cached_tokens += int(cached_tokens or 0)
            self.reasoning_tokens += int(reasoning_tokens or 0)
            self.cost_usd += float(cost_usd)
        if self._parent is not None:
            self._parent.add(prompt_tokens, completion_tokens, cost_usd,
                             cached_tokens=cached_tokens, reasoning_tokens=reasoning_tokens)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cost_usd": round(self.cost_usd, 6),
            }


_ACTIVE_TRACKER: ContextVar[CostTracker | None] = ContextVar("_ACTIVE_TRACKER", default=None)


@contextmanager
def track_costs() -> Iterator[CostTracker]:
    """Scope cost accumulation to one query and its descendant threads."""
    parent = _ACTIVE_TRACKER.get()
    tracker = CostTracker(parent=parent)
    tok = _ACTIVE_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKER.reset(tok)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def record(model: str, prompt_chars: int, completion_chars: int,
           prompt_tokens: int = 0, completion_tokens: int = 0,
           cost_usd: float = 0.0, cached_tokens: int = 0,
           reasoning_tokens: int = 0) -> dict:
    pt = prompt_tokens or estimate_tokens("x" * prompt_chars)
    ct = completion_tokens or estimate_tokens("x" * completion_chars)
    # reasoning_tokens is a subset of completion_tokens where the provider
    # reports it (OpenAI completion_tokens_details); clamp for safety.
    rt = min(max(int(reasoning_tokens or 0), 0), ct)
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": int(cached_tokens or 0),
        "reasoning_tokens": rt,
        "completion_chars": int(completion_chars or 0),
        "cost_usd": cost_usd,
    }
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.add(pt, ct, cost_usd, cached_tokens=entry["cached_tokens"],
                    reasoning_tokens=rt)
    with _LOCK:
        LEDGER.append(entry)
        del LEDGER[:-10000]  # bound in-process growth on long-lived servers
        if os.getenv("QLERIC_COST_LOG") == "1":
            with open("COSTS.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
    return entry


def total() -> dict:
    with _LOCK:
        snap = list(LEDGER)
    return {
        "calls": len(snap),
        "prompt_tokens": sum(e["prompt_tokens"] for e in snap),
        "completion_tokens": sum(e["completion_tokens"] for e in snap),
        "cached_tokens": sum(int(e.get("cached_tokens") or 0) for e in snap),
        "reasoning_tokens": sum(int(e.get("reasoning_tokens") or 0) for e in snap),
        "completion_chars": sum(int(e.get("completion_chars") or 0) for e in snap),
        "cost_usd": round(sum(e["cost_usd"] for e in snap), 6),
    }


def entries_since(calls: int) -> list[dict]:
    """Ledger entries appended after the first ``calls`` entries (best-effort
    under the 10k-entry prune: a pruned prefix makes the slice short)."""
    with _LOCK:
        snap = list(LEDGER)
    start = max(0, int(calls or 0))
    return snap[start:] if len(snap) >= start else []


# Starting estimates, NOT provider quotes: update from invoices as providers change.
# Unknown models intentionally cost $0 (unpriced, never guessed).
# Rates are (input, output, cached_input) per 1M tokens. Cached input uses the
# conservative end of providers' automatic-cache discounts (50% of input for
# OpenAI-style prefix caching; Anthropic cache reads bill at 0.1x input):
# never understates spend while a model's real cached rate is unconfirmed.
PRICES = {
    "gpt-6-luna": (0.10, 0.50, 0.05),
    "gpt-6.2-sol": (2.00, 10.00, 1.00),
    "gpt-6.2-astra": (8.00, 40.00, 4.00),
    "gpt-6-sol": (2.00, 10.00, 1.00),
    "gpt-6-astra": (10.00, 50.00, 5.00),
    "gpt-4o": (2.50, 10.00, 1.25),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
}


def price(model: str, prompt_tokens: int, completion_tokens: int,
          cached_tokens: int = 0) -> float:
    """USD for a call. cached_tokens (a subset of prompt_tokens) bills at the
    model's cached-input rate instead of the fresh-input rate; clamped to
    [0, prompt_tokens] so over-reported cache hits never bill negative."""
    cached = min(max(cached_tokens or 0, 0), max(prompt_tokens or 0, 0))
    for prefix, rates in PRICES.items():
        if model.startswith(prefix):
            pin, pout = rates[0], rates[1]
            pcached = rates[2] if len(rates) > 2 else pin * 0.5
            return ((prompt_tokens - cached) / 1e6 * pin
                    + cached / 1e6 * pcached
                    + completion_tokens / 1e6 * pout)
    return 0.0
