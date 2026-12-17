"""Hermetic unit tests for v1.0 closing §13.1: bounded retry/backoff in qleric/lm.py.

No network, no sleeps, no spend: urlopen + sleep are mocked throughout.
"""
from __future__ import annotations

import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from qleric import costs
from qleric.lm import LMError, chat


def _ok_envelope(payload_text: str = '{"ok": true}') -> bytes:
    return json.dumps({
        "choices": [{"message": {"content": payload_text}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }).encode()


class _Resp:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    hdrs = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError("http://test/v1/chat/completions", code, "boom", hdrs, None)


class TestLMRetryBackoff(unittest.TestCase):
    def setUp(self):
        self._saved_env = {k: os.environ.get(k) for k in ("API_KEY", "MODEL", "BASE_URL")}
        os.environ["API_KEY"] = "test-key"
        os.environ["MODEL"] = "gpt-6-luna"
        os.environ.pop("BASE_URL", None)
        self._ledger_len = len(costs.LEDGER)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        del costs.LEDGER[self._ledger_len:]

    def _assert_band(self, slept: float, base: float):
        self.assertGreaterEqual(slept, base * 0.8 - 1e-9)
        self.assertLessEqual(slept, base * 1.2 + 1e-9)

    def test_transient_503_500_then_success_records_once(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(503)
            if calls["n"] == 2:
                raise _http_error(500)
            return _Resp(_ok_envelope())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                patch("qleric.lm.time.sleep") as sleep:
            out = chat("sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls["n"], 3)
        self.assertEqual(sleep.call_count, 2)
        for i, base in enumerate((0.5, 1.5)):
            self._assert_band(sleep.call_args_list[i].args[0], base)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 1)

    def test_retry_after_honored_and_clamped(self):
        for retry_after, expect in (("8", 8.0), ("30", 10.0), ("soon", None)):
            with self.subTest(retry_after=retry_after):
                seq = [_http_error(429, retry_after), _Resp(_ok_envelope())]
                with patch("urllib.request.urlopen", side_effect=seq), \
                        patch("qleric.lm.time.sleep") as sleep:
                    out = chat("sys", "user")
                self.assertEqual(out, {"ok": True})
                self.assertEqual(sleep.call_count, 1)
                slept = sleep.call_args_list[0].args[0]
                if expect is None:  # unparseable Retry-After -> backoff band applies
                    self._assert_band(slept, 0.5)
                else:
                    self.assertAlmostEqual(slept, expect)

    def test_fail_fast_client_errors_never_sleep(self):
        for code in (400, 401, 403, 404):
            with self.subTest(code=code):
                calls = {"n": 0}

                def fake_urlopen(req, timeout=None, _code=code):
                    calls["n"] += 1
                    raise _http_error(_code)

                with patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                        patch("qleric.lm.time.sleep") as sleep:
                    with self.assertRaises(LMError):
                        chat("sys", "user")
                # reasoning payload + stripped fallback, zero backoff sleeps
                self.assertEqual(calls["n"], 2)
                self.assertEqual(sleep.call_count, 0)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 0)

    def test_fail_fast_invalid_json_envelope(self):
        with patch("urllib.request.urlopen", return_value=_Resp(b"<html>not json</html>")) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            with self.assertRaises(LMError):
                chat("sys", "user")
        self.assertEqual(uo.call_count, 1)
        self.assertEqual(sleep.call_count, 0)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 0)

    def test_fail_fast_invalid_model_json(self):
        with patch("urllib.request.urlopen", return_value=_Resp(_ok_envelope("nope {"))) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            with self.assertRaises(LMError):
                chat("sys", "user")
        self.assertEqual(uo.call_count, 1)
        self.assertEqual(sleep.call_count, 0)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 0)

    def test_persistent_503_bounded_attempts_no_record(self):
        with patch("urllib.request.urlopen", side_effect=_http_error(503)) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            with self.assertRaises(LMError):
                chat("sys", "user")
        # 4 attempts on payload 1 + 1 fallback shot, exactly 3 shared-budget sleeps
        self.assertEqual(uo.call_count, 5)
        self.assertEqual(sleep.call_count, 3)
        for i, base in enumerate((0.5, 1.5, 3.5)):
            self._assert_band(sleep.call_args_list[i].args[0], base)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 0)

    def test_stripped_fallback_succeeds_after_transient_storm(self):
        def fake_urlopen(req, timeout=None):
            if b"reasoning_effort" in req.data:
                raise _http_error(500)
            return _Resp(_ok_envelope())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            out = chat("sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(uo.call_count, 5)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 1)

    def test_socket_timeout_retried_then_success(self):
        seq = [TimeoutError("timed out"), _Resp(_ok_envelope())]
        with patch("urllib.request.urlopen", side_effect=seq) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            out = chat("sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(uo.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        self._assert_band(sleep.call_args_list[0].args[0], 0.5)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 1)

    def test_wrapped_timeout_in_urlerror_retried(self):
        seq = [urllib.error.URLError(TimeoutError("read timed out")), _Resp(_ok_envelope())]
        with patch("urllib.request.urlopen", side_effect=seq) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            out = chat("sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(uo.call_count, 2)
        self.assertEqual(sleep.call_count, 1)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 1)

    def test_non_timeout_urlerror_fail_fast(self):
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.URLError(ConnectionRefusedError("refused"))) as uo, \
                patch("qleric.lm.time.sleep") as sleep:
            with self.assertRaises(LMError):
                chat("sys", "user")
        self.assertEqual(uo.call_count, 2)  # payload fallback only, no backoff
        self.assertEqual(sleep.call_count, 0)
        self.assertEqual(len(costs.LEDGER) - self._ledger_len, 0)

    def test_usage_cached_and_reasoning_recorded(self):
        body = json.dumps({
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40,
                      "prompt_tokens_details": {"cached_tokens": 80},
                      "completion_tokens_details": {"reasoning_tokens": 25}},
        }).encode()
        rt0 = costs.total()["reasoning_tokens"]
        with patch("urllib.request.urlopen", return_value=_Resp(body)), \
                patch("qleric.lm.time.sleep"):
            with costs.track_costs() as tracker:
                chat("sys", "user")
        entry = costs.LEDGER[-1]
        self.assertEqual(entry["cached_tokens"], 80)
        self.assertEqual(entry["reasoning_tokens"], 25)
        self.assertEqual(entry["completion_chars"], len('{"ok": true}'))
        snap = tracker.snapshot()
        self.assertEqual(snap["cached_tokens"], 80)
        self.assertEqual(snap["reasoning_tokens"], 25)
        tot = costs.total()
        self.assertEqual(tot["reasoning_tokens"] - rt0, 25)
        self.assertEqual(costs.entries_since(self._ledger_len)[-1]["reasoning_tokens"], 25)

    def test_usage_reasoning_clamped_and_absent_defaults_zero(self):
        body = json.dumps({
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7,
                      "completion_tokens_details": {"reasoning_tokens": 999}},
        }).encode()
        with patch("urllib.request.urlopen", return_value=_Resp(body)):
            chat("sys", "user")
        self.assertEqual(costs.LEDGER[-1]["reasoning_tokens"], 7)
        self.assertEqual(costs.LEDGER[-1]["cached_tokens"], 0)

    def test_multiturn_history_preserves_prefix_and_system_schema(self):
        captured: list[dict] = []

        def _fake_urlopen(req, timeout=120):
            captured.append(json.loads(req.data.decode()))
            return _Resp(_ok_envelope())

        hist = [
            {"role": "user", "content": "DOSSIER: Section 6.01 Indebtedness $100M"},
            {"role": "assistant", "content": '{"rule_program":{}}'},
        ]
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            chat("SYS_PREFIX", "Fix diagnostic X", schema_hint='{"rule_program":{}}', history=hist)
        self.assertEqual(len(captured), 1)
        msgs = captured[0]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertIn("SYS_PREFIX", msgs[0]["content"])
        self.assertIn('{"rule_program":{}}', msgs[0]["content"])
        self.assertEqual(msgs[1]["content"], hist[0]["content"])
        self.assertEqual(msgs[2]["content"], hist[1]["content"])
        self.assertEqual(msgs[3]["content"], "Fix diagnostic X")


if __name__ == "__main__":
    unittest.main()
