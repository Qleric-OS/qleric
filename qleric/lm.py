"""LLM adapter: one chat() interface over any OpenAI-compatible endpoint. BYOK.

No vendor SDK. Plain HTTPS + JSON covers Anthropic, OpenAI, Gemini, Ollama,
or anything speaking /v1/chat/completions. Single pass; verification is local.

Env: MODEL, BASE_URL, API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY).
Model families handled: claude-* (Anthropic messages API), gpt-*/o* (OpenAI),
anything else via BASE_URL (Gemini/Ollama/OpenAI-compatible).
"""
from __future__ import annotations

import base64
import json
import os
import random
import time
from typing import Sequence
import urllib.error
import urllib.request



class LMError(RuntimeError):
    pass

# Small (default) and big (escalation) tiers. gpt-6.2-sol supersedes 6.1
# at the same price ("near-Astra performance", Oct 2026).
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_BIG_MODEL = "gpt-6.2-sol"


def has_key() -> bool:
    """An LLM key is available: the ladder can engage without spending surprises."""
    import os as _os
    return bool(_os.getenv("API_KEY", "") or _os.getenv("OPENAI_API_KEY", "")
                or _os.getenv("ANTHROPIC_API_KEY", ""))

# Legacy reasoning models needing a special payload (no response_format,
# no system role). GPT-6 family takes the standard path.
_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def is_reasoning_model(model: str) -> bool:
    return model.lower().startswith(_REASONING_PREFIXES)


def _config(model: str | None = None) -> tuple[str, str, str]:
    """Resolve (base_url, api_key, model). Anthropic needs its own base URL + headers."""
    model = model or os.getenv("MODEL", DEFAULT_MODEL)
    base_url = os.getenv("BASE_URL", "").rstrip("/")
    api_key = (os.getenv("API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
               or os.getenv("ANTHROPIC_API_KEY", ""))
    if not base_url:
        base_url = ("https://api.anthropic.com/v1" if model.startswith("claude")
                    else "https://api.openai.com/v1")
    return base_url, api_key, model


def _system_with_schema(system: str, schema_hint: str) -> str:
    """Static prefix first: system + schema instruction, byte-identical across
    shards and repair rounds. The schema must live here, not at the end of the
    (per-call) user turn: alone, the shared system prompt sits below OpenAI's
    1,024-token automatic prefix-caching floor, so no call could ever hit the
    cache; with the ~154-token hint included the prefix clears it."""
    return f"{system}\n\nRespond with JSON matching this shape:\n{schema_hint}"


def _anthropic_payload(model: str, system: str, user: str, schema_hint: str,
                       history: Sequence[dict] | None = None) -> dict:
    msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in (history or ())]
    msgs.append({"role": "user", "content": user})
    return {
        "model": model,
        "max_tokens": 4096,
        "system": _system_with_schema(system, schema_hint),
        "messages": msgs,
    }


def _openai_payload(model: str, system: str, user: str, schema_hint: str,
                    max_completion: int | None = None,
                    history: Sequence[dict] | None = None) -> dict:
    augmented_system = _system_with_schema(system, schema_hint)
    hist_msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in (history or ())]
    if is_reasoning_model(model):
        # o-series: user role only, no response_format, completion tokens.
        if hist_msgs:
            msgs = [{"role": "user", "content": f"{augmented_system}\n\n{hist_msgs[0]['content']}"}]
            msgs.extend(hist_msgs[1:])
            msgs.append({"role": "user", "content": user})
        else:
            msgs = [{"role": "user", "content": f"{augmented_system}\n\n{user}"}]
        return {"model": model,
                "reasoning_effort": "low",
                "max_completion_tokens": 4096,
                "messages": msgs}
    # gpt-6-luna 400s `temperature` (probed) but honors `reasoning_effort`
    # (reasoning_tokens 19->0); the chat fallback strips effort for
    # endpoints that reject it.
    payload = {
        "model": model,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": augmented_system},
            *hist_msgs,
            {"role": "user", "content": user},
        ],
    }
    if max_completion is not None:
        payload["max_completion_tokens"] = max_completion
    return payload


def _strip_fences(text: str) -> str:
    """Models often wrap JSON in ```json fences despite instructions. Unwrap."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rsplit("```", 1):
            t = t.rsplit("```", 1)[0]
    return t.strip()


# Bounded transient retry (v1.0 closing): 1 initial attempt + 3 backoff retries.
# Sleeps are the bounded resource; the stripped-payload fallback still gets one shot.
_MAX_RETRIES = 3
_RETRY_DELAYS = (0.5, 1.5, 3.5)
_RETRY_JITTER = 0.2
_MAX_RETRY_AFTER_S = 10.0
_TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})


def _is_transient(err: BaseException) -> bool:
    """Retryable iff transient HTTP status or socket/read timeout (fail-fast otherwise)."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code in _TRANSIENT_CODES
    if isinstance(err, TimeoutError):  # socket.timeout aliases TimeoutError since 3.3
        return True
    return isinstance(err, urllib.error.URLError) and isinstance(err.reason, TimeoutError)


def _retry_after_s(err: BaseException) -> float:
    """Honored Retry-After seconds, clamped to [0, _MAX_RETRY_AFTER_S]."""
    headers = getattr(err, "headers", getattr(err, "hdrs", None))
    if headers is None:
        return 0.0
    try:
        return min(max(float(headers.get("Retry-After", "")), 0.0), _MAX_RETRY_AFTER_S)
    except (TypeError, ValueError):
        return 0.0


def _send_json_chat(
    variants: list[dict],
    base_url: str,
    api_key: str,
    resolved: str,
    prompt_chars: int,
    timeout: int,
) -> dict:
    is_anthropic = "anthropic.com" in base_url
    url = base_url + ("/messages" if is_anthropic else "/chat/completions")
    headers = {"Content-Type": "application/json"}
    if is_anthropic:
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = f"Bearer {api_key}"

    body, err = None, None
    backoff = 0  # transient retries consumed; shared across payload variants
    for attempt in variants:
        req = urllib.request.Request(
            url, data=json.dumps(attempt).encode(), headers=headers, method="POST"
        )
        while body is None:
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read()
            except Exception as e:
                err = e
                if backoff >= _MAX_RETRIES or not _is_transient(e):
                    break
                delay = _RETRY_DELAYS[backoff] * random.uniform(1.0 - _RETRY_JITTER, 1.0 + _RETRY_JITTER)
                backoff += 1
                time.sleep(max(delay, _retry_after_s(e)))
            else:
                try:
                    body = json.loads(raw.decode())
                except Exception as e:
                    raise LMError(f"LLM request failed: invalid JSON response: {e}") from e
        if body is not None:
            break
    if body is None:
        raise LMError(f"LLM request failed: {err}")
    usage = body.get("usage", {}) if isinstance(body, dict) else {}
    pt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    ct = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    _det = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = _det.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
    _cdet = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    if not isinstance(_cdet, dict):
        _cdet = {}
    reasoning = (_cdet.get("reasoning_tokens") or _cdet.get("thinking_tokens")
                 or usage.get("reasoning_tokens") or 0)
    try:
        text = (body["content"][0]["text"] if is_anthropic
                else body["choices"][0]["message"]["content"])
        out = json.loads(_strip_fences(text))
    except Exception as e:
        raise LMError(f"Could not parse LLM JSON: {e}")
    try:
        from . import costs as _costs
        reported_pt = pt
        pt = pt or _costs.estimate_tokens("x" * prompt_chars)
        ct = ct or _costs.estimate_tokens(text)
        cached_tokens = int(cached or 0)
        # Anthropic input_tokens excludes cache reads; OpenAI prompt_tokens
        # includes cached_tokens as a subset. Bill cached tokens at the
        # cached rate on the provider-reported total either way.
        bill_pt = reported_pt + cached_tokens if (is_anthropic and reported_pt) else pt
        _costs.record(resolved, prompt_chars, len(text), pt, ct,
                      _costs.price(resolved, bill_pt, ct, cached_tokens=cached_tokens),
                      cached_tokens=cached_tokens,
                      reasoning_tokens=int(reasoning or 0))
    except Exception:
        pass
    return out


def chat(system: str, user: str, schema_hint: str = '{"fields": {}}',
         model: str | None = None, timeout: int = 120,
         max_completion: int | None = None,
         history: Sequence[dict] | None = None) -> dict:
    """Call the configured model, return parsed JSON. Raises LMError on failure.

    Transient 429/5xx + socket/read timeouts retry 3x with backoff; client/auth
    and JSON errors fail fast. Failed attempts never touch costs.LEDGER.
    Optional ``history`` appends prior ``{"role", "content"}`` turns between
    the static system prefix and the current ``user`` message so multi-turn
    repairs keep the Round-1 dossier byte-identical for automatic prefix caching.
    """
    base_url, api_key, resolved = _config(model)
    if not api_key:
        raise LMError("No API key: set API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY).")
    is_anthropic = "anthropic.com" in base_url
    payload = (_anthropic_payload(resolved, system, user, schema_hint, history=history)
               if is_anthropic
               else _openai_payload(resolved, system, user, schema_hint, max_completion, history=history))
    hist_chars = sum(len(str(m.get("content") or "")) for m in (history or ()))
    prompt_chars = len(system) + hist_chars + len(user) + len(schema_hint)
    variants = [payload]
    if "reasoning_effort" in payload:
        variants.append({k: v for k, v in payload.items() if k != "reasoning_effort"})
    return _send_json_chat(variants, base_url, api_key, resolved, prompt_chars, timeout)


def chat_vision(
    system: str,
    user: str,
    images_png: Sequence[bytes],
    schema_hint: str = '{"fields": {}}',
    *,
    model: str | None = None,
    timeout: int = 120,
    max_completion: int | None = None,
    detail: str = "low",
) -> dict:
    """Call configured multimodal VLM on tight PNG crops, returning parsed JSON and recording cost."""
    base_url, api_key, resolved = _config(model)
    if not api_key:
        raise LMError("No API key: set API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY).")
    if not images_png:
        raise ValueError("chat_vision requires at least one PNG crop")

    augmented_system = _system_with_schema(system, schema_hint)
    prompt_text = user
    is_anthropic = "anthropic.com" in base_url
    if is_anthropic:
        blocks: list[dict] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(img).decode("ascii"),
                },
            }
            for img in images_png
        ]
        blocks.append({"type": "text", "text": prompt_text})
        payload: dict = {
            "model": resolved,
            "max_tokens": max_completion or 2048,
            "system": augmented_system,
            "messages": [{"role": "user", "content": blocks}],
        }
        variants = [payload]
    else:
        oai_blocks: list[dict] = [{"type": "text", "text": prompt_text}]
        for img in images_png:
            b64 = base64.b64encode(img).decode("ascii")
            oai_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": detail},
            })
        if is_reasoning_model(resolved):
            payload = {
                "model": resolved,
                "reasoning_effort": "low",
                "max_completion_tokens": max_completion or 2048,
                "messages": [{"role": "user", "content": [{"type": "text", "text": augmented_system}, *oai_blocks]}],
            }
            variants = [payload]
        else:
            payload = {
                "model": resolved,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": augmented_system},
                    {"role": "user", "content": oai_blocks},
                ],
            }
            if max_completion is not None:
                payload["max_completion_tokens"] = max_completion
            variants = [payload, {k: v for k, v in payload.items() if k != "reasoning_effort"}]

    prompt_chars = len(augmented_system) + len(prompt_text) + 128 * len(images_png)
    return _send_json_chat(variants, base_url, api_key, resolved, prompt_chars, timeout)
