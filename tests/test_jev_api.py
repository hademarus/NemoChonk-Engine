"""Unit tests for TypeSafe `/v1/systemone`, OpenDecisions `/v1/decisions`, and OpenAI `logprobs`."""

from __future__ import annotations

import io
import json
import math
import os
import socket
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

try:
    import PIL  # noqa: F401
except ImportError:
    import types

    _pil = types.ModuleType("PIL")
    _pil.UnidentifiedImageError = type("UnidentifiedImageError", (Exception,), {})
    _pil.Image = types.SimpleNamespace(Image=object)
    sys.modules["PIL"] = _pil

from http_server import make_handler  # noqa: E402
from jev_api import choice_confidence, score_expected_and_confidence  # noqa: E402


class FakeTokenizer:
    """Deterministic lightweight tokenizer covering Tekken specials, A..Z, space+A..Z, and words."""

    def __init__(self) -> None:
        self.bos_id = 1
        self.eos_id = 2
        self.num_special = 100
        self._specials = {
            "<s>": 1,
            "</s>": 2,
            "[INST]": 3,
            "[/INST]": 4,
            "[THINK]": 10,
            "[/THINK]": 11,
            "[TOOL_CALLS]": 12,
            "[ARGS]": 13,
            "[CALL_ID]": 14,
            "[SYSTEM_PROMPT]": 15,
            "[/SYSTEM_PROMPT]": 16,
        }
        self._str_to_id: dict[str, int] = dict(self._specials)
        self._id_to_str: dict[int, str] = {v: k for k, v in self._specials.items()}
        next_id = 200
        # Bare A..Z
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self._str_to_id[ch] = next_id
            self._id_to_str[next_id] = ch
            next_id += 1
        # Space-prefixed " A".." Z"
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            key = f" {ch}"
            self._str_to_id[key] = next_id
            self._id_to_str[next_id] = key
            next_id += 1
        # Sample content tokens
        for word in ("Hello", " world", "!", "yes", "no", "thought"):
            self._str_to_id[word] = next_id
            self._id_to_str[next_id] = word
            next_id += 1
        self._next_id = next_id

    def special_id(self, token_str: str) -> int:
        return self._specials[token_str]

    def empty_thinking_block(self) -> list[int]:
        return [self._specials["[THINK]"], self._specials["[/THINK]"]]

    def forced_tool(self, choice, tools):
        return None

    def encode_text(self, text: str) -> list[int]:
        if text in self._str_to_id:
            return [self._str_to_id[text]]
        # Multi-char fallback: encode each character deterministically
        ids: list[int] = []
        for ch in text:
            if ch not in self._str_to_id:
                self._str_to_id[ch] = self._next_id
                self._id_to_str[self._next_id] = ch
                self._next_id += 1
            ids.append(self._str_to_id[ch])
        return ids

    def encode_prompt_with_specials(self, text: str, *, add_bos_if_missing: bool = True) -> list[int]:
        ids = self.encode_text(text)
        if add_bos_if_missing and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        return ids

    def encode_chat(
        self,
        messages: list[dict],
        reasoning_effort: str = "high",
        tools=None,
        continue_final: bool = False,
    ) -> tuple[list[int], list]:
        ids = [self.bos_id]
        imgs: list[tuple[int, int, bytes]] = []
        for m in messages:
            content = m.get("content")
            if m.get("role") == "system":
                ids.append(self._specials["[SYSTEM_PROMPT]"])
                ids.extend(self.encode_text(str(content or "")))
                ids.append(self._specials["[/SYSTEM_PROMPT]"])
            else:
                ids.append(self._specials["[INST]"])
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "text":
                            ids.extend(self.encode_text(str(part.get("text") or "")))
                        elif part.get("type") == "image_url":
                            ids.append(10)  # [IMG] placeholder token
                            imgs.append((28, 28, b"\x00" * (3 * 28 * 28 * 4)))
                else:
                    ids.extend(self.encode_text(str(content or "")))
                ids.append(self._specials["[/INST]"])
        return ids, imgs

    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special and tid < self.num_special:
                continue
            parts.append(self._id_to_str.get(tid, f"<{tid}>"))
        return "".join(parts)

    def split_reply(self, ids: list[int]):
        t_open = self._specials["[THINK]"]
        t_close = self._specials["[/THINK]"]
        if ids and ids[0] == t_open and t_close in ids:
            idx = ids.index(t_close)
            return self.decode_ids(ids[1:idx]), self.decode_ids(ids[idx + 1 :], skip_special=True), []
        return None, self.decode_ids(ids, skip_special=True), []


class FakeEngine:
    def __init__(self, diag_responder=None, gen_tokens: list[int] | None = None, cv_names: list[str] | None = None):
        self.diag_responder = diag_responder
        self.gen_tokens = gen_tokens or []
        self.cv_names = cv_names or ["ablit"]
        self.rpc_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def health(self) -> dict:
        return {"status": "ok", "max_seq_len": 32768, "max_slots": 4}

    def rpc(self, payload: dict, timeout: float = 600.0) -> dict:
        self.rpc_calls.append(payload)
        op = payload.get("op")
        if op == "cv_list":
            return {
                "default_control_vector": None,
                "control_vectors": [{"name": n} for n in self.cv_names],
            }
        if op == "diag_logprobs":
            if self.diag_responder is not None:
                return self.diag_responder(payload)
            return {"num_tokens": 1, "mean_nll": 0.1, "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": [], "top_k_logprobs": []}]}
        return {"error": f"unknown op {op}"}

    def stream_tokens(self, payload: dict, keepalive_s: float = 0.0):
        self.stream_calls.append(payload)
        for tok in self.gen_tokens:
            yield {"token": tok}
        yield {
            "done": True,
            "prompt_tokens": len(payload["prompt_ids"]),
            "cached_tokens": 0,
            "generated_tokens": len(self.gen_tokens),
        }


def _http_post_raw(
    engine: FakeEngine,
    tok: FakeTokenizer,
    path: str,
    data: bytes,
    content_type: str = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    hdr_lines = [
        f"POST {path} HTTP/1.1",
        "Host: localhost",
        "Connection: close",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(data)}",
    ]
    for k, v in (extra_headers or {}).items():
        hdr_lines.append(f"{k}: {v}")
    req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8")
    reply = io.BytesIO()
    c_sock, s_sock = socket.socketpair()
    sock = Mock(wraps=s_sock)
    sock.setsockopt = Mock()
    sock.makefile.return_value = io.BytesIO(req + data)
    sock.sendall.side_effect = reply.write
    handler = make_handler(engine, tok, "NemoChonk-Nano")
    env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "1048576"}
    try:
        with patch.dict(os.environ, env), patch.object(handler, "log_message"):
            handler(sock, ("127.0.0.1", 1), None)
    finally:
        c_sock.close()
        s_sock.close()
    sock.makefile.return_value = io.BytesIO(reply.getvalue())
    with HTTPResponse(sock) as resp:
        resp.begin()
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post(engine: FakeEngine, tok: FakeTokenizer, path: str, body: dict) -> tuple[int, dict]:
    return _http_post_raw(engine, tok, path, json.dumps(body).encode("utf-8"))


def _build_multipart(boundary: str, parts: list[tuple[str, str | None, bytes]]) -> bytes:
    chunks: list[bytes] = []
    for name, ct, payload in parts:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n'.encode("utf-8"))
        if ct:
            chunks.append(f"Content-Type: {ct}\r\n".encode("utf-8"))
        chunks.append(b"\r\n")
        chunks.append(payload)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)


class MathHelperTest(unittest.TestCase):
    def test_choice_confidence_exact_typesafe_formula(self):
        self.assertAlmostEqual(choice_confidence([0.92, 0.07, 0.01]), 0.88, places=6)
        self.assertAlmostEqual(choice_confidence([1 / 3, 1 / 3, 1 / 3]), 0.0, places=6)
        self.assertAlmostEqual(choice_confidence([1.0, 0.0, 0.0]), 1.0, places=6)
        self.assertAlmostEqual(choice_confidence([0.5, 0.5]), 0.0, places=6)

    def test_score_expected_and_confidence(self):
        exp, conf = score_expected_and_confidence([0.0, 0.0, 0.01, 0.99])
        self.assertAlmostEqual(exp, 2.99, places=6)
        self.assertGreater(conf, 0.98)
        # Opposite endpoints 50/50 -> minimum ordinal confidence 0.0
        exp_bi, conf_bi = score_expected_and_confidence([0.5, 0.0, 0.0, 0.5])
        self.assertAlmostEqual(exp_bi, 1.5, places=6)
        self.assertAlmostEqual(conf_bi, 0.0, places=6)
        # Adjacent 50/50 split -> strictly higher confidence than opposite endpoints
        _, conf_adj = score_expected_and_confidence([0.0, 0.5, 0.5, 0.0])
        self.assertGreater(conf_adj, 0.6)


class SystemOneApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = FakeTokenizer()

    def test_noul_choice_score_full_response_and_calibration(self):
        # Assign exact logprobs to letters A, B, C, D and their space variants
        letter_lps = {
            self.tok.encode_text("A")[0]: math.log(0.85),
            self.tok.encode_text(" A")[0]: math.log(0.05),  # total A = 0.90
            self.tok.encode_text("B")[0]: math.log(0.07),
            self.tok.encode_text(" B")[0]: math.log(0.01),  # total B = 0.08
            self.tok.encode_text("C")[0]: math.log(0.015),
            self.tok.encode_text(" C")[0]: math.log(0.005),  # total C = 0.02
            self.tok.encode_text("D")[0]: math.log(0.001),
            self.tok.encode_text(" D")[0]: math.log(0.0005),
        }

        def responder(payload: dict) -> dict:
            tids = payload["target_token_ids"][0]
            return {
                "num_tokens": 1,
                "mean_nll": 0.1,
                "positions": [
                    {
                        "token_id": -1,
                        "token_logprob": 0.0,
                        "top_k_ids": tids,
                        "top_k_logprobs": [letter_lps.get(tid, -20.0) for tid in tids],
                    }
                ],
            }

        eng = FakeEngine(diag_responder=responder)
        status, data = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "model": "NemoChonk-Nano@ablit",
                "state": {"ticket": "I was charged twice. Refund please!"},
                "calibrate": False,
                "rotations": 1,
                "questions": {
                    "billing": {
                        "type": "noul",
                        "instructions": "Is this ticket about billing?",
                    },
                    "dept": {
                        "type": "choice",
                        "instructions": "Which team should handle this?",
                        "criteria": {"payments": None, "infra": "Servers", "support": "General"},
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this ticket?",
                        "criteria": ["Low", "Medium", "High", "Critical"],
                    },
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["model"], "NemoChonk-Nano@ablit")
        self.assertEqual(data["usage"]["output_tokens"], 0)
        self.assertGreater(data["usage"]["input_tokens"], 0)

        # Noul: no confidence field, probability ~ 0.90 / (0.90 + 0.08)
        noul = data["answers"]["billing"]
        self.assertEqual(noul["type"], "noul")
        self.assertNotIn("confidence", noul)
        self.assertAlmostEqual(noul["noul"], 0.90 / 0.98, places=4)

        # Choice: payments wins with 0.90
        ch = data["answers"]["dept"]
        self.assertEqual(ch["type"], "choice")
        self.assertEqual(ch["choice"], "payments")
        self.assertAlmostEqual(ch["probabilities"]["payments"], 0.90, places=4)
        self.assertAlmostEqual(ch["confidence"], choice_confidence([0.90, 0.08, 0.02]), places=4)

        # Score: includes legend, probabilities, expected score, confidence
        sc = data["answers"]["urgency"]
        self.assertEqual(sc["type"], "score")
        self.assertEqual(sc["legend"], {"0": "Low", "1": "Medium", "2": "High", "3": "Critical"})
        self.assertLess(sc["score"], 0.2)
        self.assertGreater(sc["confidence"], 0.85)

        # Verify control_vector="ablit" forwarded to every diag_logprobs call
        diag_calls = [c for c in eng.rpc_calls if c.get("op") == "diag_logprobs"]
        self.assertEqual(len(diag_calls), 3)
        self.assertTrue(all(c["control_vector"] == "ablit" for c in diag_calls))

        # Now verify calibrate=True (T > 1) softens probabilities toward uniform
        status_cal, data_cal = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "model": "NemoChonk-Nano",
                "state": "test",
                "calibrate": True,
                "rotations": 1,
                "questions": {
                    "billing": {"type": "noul", "instructions": "Billing?"},
                },
            },
        )
        self.assertEqual(status_cal, 200)
        self.assertLess(data_cal["answers"]["billing"]["noul"], noul["noul"])
        self.assertGreater(data_cal["answers"]["billing"]["noul"], 0.5)

    def test_choice_rotation_debiasing_and_early_stop(self):
        # Pass 1 gives small margin (< 2.5 nats) -> triggers pass 2 rotation and averages
        call_idx = {"n": 0}
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]

        def responder_ambig(payload: dict) -> dict:
            call_idx["n"] += 1
            tids = payload["target_token_ids"][0]
            # Always favor letter A slightly (pure position bias: 0.6 vs 0.4)!
            # With 2 rotations ([opt1, opt2] then [opt2, opt1]), averaged probs become exact 0.5 / 0.5!
            lps = {tid_a: math.log(0.6), tid_b: math.log(0.4)}
            return {
                "num_tokens": 1,
                "mean_nll": 0.5,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [lps.get(t, -20.0) for t in tids]}],
            }

        eng = FakeEngine(diag_responder=responder_ambig)
        status, data = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "state": "ambiguous",
                "calibrate": False,
                "rotations": 2,
                "questions": {
                    "pick": {"type": "choice", "instructions": "Pick", "criteria": {"x": None, "y": None}},
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(call_idx["n"], 2)
        self.assertAlmostEqual(data["answers"]["pick"]["probabilities"]["x"], 0.5, places=4)
        self.assertAlmostEqual(data["answers"]["pick"]["probabilities"]["y"], 0.5, places=4)

        # High-margin pass 1 (>= 2.5 nats) -> early stops at 1 pass
        call_idx["n"] = 0

        def responder_confident(payload: dict) -> dict:
            call_idx["n"] += 1
            tids = payload["target_token_ids"][0]
            lps = {tid_a: math.log(0.99), tid_b: math.log(0.01)}
            return {
                "num_tokens": 1,
                "mean_nll": 0.01,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [lps.get(t, -20.0) for t in tids]}],
            }

        eng2 = FakeEngine(diag_responder=responder_confident)
        status2, _ = _http_post(
            eng2,
            self.tok,
            "/v1/systemone",
            {
                "state": "clear",
                "calibrate": False,
                "rotations": 2,
                "questions": {
                    "pick": {"type": "choice", "instructions": "Pick", "criteria": {"x": None, "y": None}},
                },
            },
        )
        self.assertEqual(status2, 200)
        self.assertEqual(call_idx["n"], 1)

    def test_large_choice_tournament_over_26_options(self):
        tid_a = self.tok.encode_text("A")[0]

        def responder(payload: dict) -> dict:
            tids = payload["target_token_ids"][0]
            return {
                "num_tokens": 1,
                "mean_nll": 0.1,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [-0.1 if t == tid_a else -4.0 for t in tids]}],
            }

        eng = FakeEngine(diag_responder=responder)
        criteria = {f"cat_{i}": f"Category {i}" for i in range(35)}
        status, data = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "state": "sample",
                "calibrate": False,
                "questions": {"big": {"type": "choice", "instructions": "Pick category", "criteria": criteria}},
            },
        )
        self.assertEqual(status, 200)
        ans = data["answers"]["big"]
        self.assertEqual(len(ans["probabilities"]), 35)
        self.assertAlmostEqual(sum(ans["probabilities"].values()), 1.0, places=3)

    def test_validation_errors(self):
        eng = FakeEngine()
        st, err = _http_post(eng, self.tok, "/v1/systemone", {"questions": {"a": {"type": "noul", "instructions": "x"}}})
        self.assertEqual(st, 400)
        self.assertIn("state", err["error"]["message"])

        st, err = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {"state": "x", "questions": {"b": {"type": "box", "instructions": "Find box"}}},
        )
        self.assertEqual(st, 400)
        self.assertEqual(err["error"]["code"], "unsupported_question_type")

        st, err = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "state": "x",
                "assets": {"a": {"type": "audio", "url": "https://example.com/a.mp3"}},
                "questions": {"a": {"type": "noul", "instructions": "Is it loud?"}},
            },
        )
        self.assertEqual(st, 400)
        self.assertEqual(err["error"]["code"], "unsupported_asset_type")

    def test_multipart_image_assets_and_strict_validation(self):
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]
        seen_images: list[list] = []

        def responder(payload: dict) -> dict:
            seen_images.append(list(payload.get("images") or []))
            tids = payload["target_token_ids"][0]
            lps = {tid_a: math.log(0.92), tid_b: math.log(0.08)}
            return {
                "num_tokens": 1,
                "mean_nll": 0.08,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [lps.get(t, -20.0) for t in tids]}],
            }

        eng = FakeEngine(diag_responder=responder)
        req_obj = {
            "model": "NemoChonk-Nano",
            "state": {"door": "a3f1c2e8-door"},
            "assets": {"a3f1c2e8-door": {"type": "image", "part": "door-photo"}},
            "calibrate": False,
            "questions": {
                "person_present": {"type": "noul", "instructions": "Is there a person in door?"},
            },
        }
        boundary = "----TestBoundary123"
        mp_body = _build_multipart(
            boundary,
            [
                ("request", "application/json", json.dumps(req_obj).encode("utf-8")),
                ("door-photo", "image/jpeg", b"\xff\xd8\xff\xe0FAKEJPEG"),
            ],
        )
        st, data = _http_post_raw(
            eng,
            self.tok,
            "/v1/systemone",
            mp_body,
            content_type=f"multipart/form-data; boundary={boundary}",
            extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
        )
        self.assertEqual(st, 200)
        self.assertAlmostEqual(data["answers"]["person_present"]["noul"], 0.92, places=4)
        self.assertEqual(len(seen_images), 1)
        self.assertEqual(len(seen_images[0]), 1)
        self.assertEqual(seen_images[0][0]["height"], 28)

        # Orphaned file part must fail closed with 400
        mp_orphan = _build_multipart(
            boundary,
            [
                ("request", "application/json", json.dumps(req_obj).encode("utf-8")),
                ("door-photo", "image/jpeg", b"\xff\xd8\xff\xe0FAKEJPEG"),
                ("extra-part", "image/png", b"\x89PNG"),
            ],
        )
        st_orph, err_orph = _http_post_raw(
            eng, self.tok, "/v1/systemone", mp_orphan, content_type=f"multipart/form-data; boundary={boundary}"
        )
        self.assertEqual(st_orph, 400)
        self.assertIn("Unreferenced", err_orph["error"]["message"])

        # Box question must STILL fail closed even with a valid image asset
        req_box = dict(req_obj, questions={"loc": {"type": "box", "instructions": "Locate person"}})
        mp_box = _build_multipart(
            boundary,
            [
                ("request", "application/json", json.dumps(req_box).encode("utf-8")),
                ("door-photo", "image/jpeg", b"\xff\xd8\xff\xe0FAKEJPEG"),
            ],
        )
        st_box, err_box = _http_post_raw(
            eng, self.tok, "/v1/systemone", mp_box, content_type=f"multipart/form-data; boundary={boundary}"
        )
        self.assertEqual(st_box, 400)
        self.assertEqual(err_box["error"]["code"], "unsupported_question_type")

    def test_json_inline_image_assets(self):
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]
        seen_images: list[list] = []

        def responder(payload: dict) -> dict:
            seen_images.append(list(payload.get("images") or []))
            tids = payload["target_token_ids"][0]
            lps = {tid_a: math.log(0.85), tid_b: math.log(0.15)}
            return {
                "num_tokens": 1,
                "mean_nll": 0.15,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [lps.get(t, -20.0) for t in tids]}],
            }

        eng = FakeEngine(diag_responder=responder)
        st, data = _http_post(
            eng,
            self.tok,
            "/v1/systemone",
            {
                "state": "Inspect the attached photo",
                "assets": {"photo": {"type": "image", "data": "iVBORw0KGgo=", "media_type": "image/png"}},
                "calibrate": False,
                "questions": {"red": {"type": "noul", "instructions": "Is the photo mostly red?"}},
            },
        )
        self.assertEqual(st, 200)
        self.assertAlmostEqual(data["answers"]["red"]["noul"], 0.85, places=4)
        self.assertEqual(len(seen_images[0]), 1)


class DecisionsApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = FakeTokenizer()

    def test_decisions_list_format(self):
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]

        def responder(payload: dict) -> dict:
            tids = payload["target_token_ids"][0]
            lps = {tid_a: math.log(0.2), tid_b: math.log(0.8)}
            return {
                "num_tokens": 1,
                "mean_nll": 0.2,
                "positions": [{"token_id": -1, "token_logprob": 0.0, "top_k_ids": tids, "top_k_logprobs": [lps.get(t, -20.0) for t in tids]}],
            }

        eng = FakeEngine(diag_responder=responder)
        st, data = _http_post(
            eng,
            self.tok,
            "/v1/decisions",
            {
                "context": "Customer asks for a refund.",
                "calibrate": False,
                "rotations": 1,
                "questions": [
                    {"id": "is_spam", "type": "boolean", "question": "Is this spam?"},
                    {"id": "route", "type": "choice", "question": "Route?", "options": ["sales", "billing"]},
                    {"id": "sev", "type": "score", "question": "Severity?", "options": ["low", "high"]},
                ],
            },
        )
        self.assertEqual(st, 200)
        self.assertFalse(data["decisions"]["is_spam"]["answer"])
        self.assertAlmostEqual(data["decisions"]["is_spam"]["noul"], 0.2, places=4)
        self.assertEqual(data["decisions"]["route"]["answer"], "billing")
        self.assertEqual(data["decisions"]["sev"]["answer"], 1)
        self.assertAlmostEqual(data["decisions"]["sev"]["expected"], 0.8, places=4)


class OpenAILogprobsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = FakeTokenizer()

    def test_chat_fast_single_token_logprobs(self):
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]
        tid_c = self.tok.encode_text("C")[0]

        def responder(payload: dict) -> dict:
            return {
                "num_tokens": 1,
                "mean_nll": 0.1,
                "positions": [
                    {
                        "token_id": -1,
                        "token_logprob": 0.0,
                        "top_k_ids": [tid_a, tid_b, tid_c],
                        "top_k_logprobs": [-0.05, -3.2, -5.1],
                    }
                ],
            }

        eng = FakeEngine(diag_responder=responder)
        st, data = _http_post(
            eng,
            self.tok,
            "/v1/chat/completions",
            {
                "model": "NemoChonk-Nano",
                "messages": [{"role": "user", "content": "Pick A, B, or C"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "enable_thinking": False,
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
        self.assertEqual(st, 200)
        # Fast path used diag_logprobs directly without streaming decode!
        self.assertEqual(len(eng.stream_calls), 0)
        ch = data["choices"][0]
        self.assertEqual(ch["message"]["content"], "A")
        lp = ch["logprobs"]["content"]
        self.assertEqual(len(lp), 1)
        self.assertEqual(lp[0]["token"], "A")
        self.assertEqual(lp[0]["bytes"], [65])
        self.assertAlmostEqual(lp[0]["logprob"], -0.05, places=5)
        self.assertEqual(len(lp[0]["top_logprobs"]), 2)
        self.assertEqual(lp[0]["top_logprobs"][1]["token"], "B")

    def test_chat_multi_token_logprobs_skips_think_prefix(self):
        t_open = self.tok.special_id("[THINK]")
        t_close = self.tok.special_id("[/THINK]")
        t_th = self.tok.encode_text("thought")[0]
        t_hi = self.tok.encode_text("Hello")[0]
        t_bang = self.tok.encode_text("!")[0]
        gen = [t_open, t_th, t_close, t_hi, t_bang, self.tok.eos_id]

        def responder(payload: dict) -> dict:
            scored = payload["scored_token_ids"]
            return {
                "num_tokens": len(scored),
                "mean_nll": 0.2,
                "positions": [
                    {
                        "token_id": tid,
                        "token_logprob": -0.15,
                        "top_k_ids": [tid, t_hi],
                        "top_k_logprobs": [-0.15, -2.5],
                    }
                    for tid in scored
                ],
            }

        eng = FakeEngine(diag_responder=responder, gen_tokens=gen)
        st, data = _http_post(
            eng,
            self.tok,
            "/v1/chat/completions",
            {
                "model": "NemoChonk-Nano",
                "messages": [{"role": "user", "content": "Say hi"}],
                "max_tokens": 10,
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
        self.assertEqual(st, 200)
        ch = data["choices"][0]
        self.assertEqual(ch["message"]["reasoning"], "thought")
        self.assertEqual(ch["message"]["content"], "Hello!")
        lp = ch["logprobs"]["content"]
        self.assertEqual([e["token"] for e in lp], ["Hello", "!"])

    def test_chat_logprobs_validation(self):
        eng = FakeEngine()
        st, _ = _http_post(
            eng,
            self.tok,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5},
        )
        self.assertEqual(st, 400)
        st, _ = _http_post(
            eng,
            self.tok,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 25},
        )
        self.assertEqual(st, 400)
        st, _ = _http_post(
            eng,
            self.tok,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "stream": True},
        )
        self.assertEqual(st, 400)

    def test_legacy_completions_logprobs_fast_and_multi(self):
        tid_a = self.tok.encode_text("A")[0]
        tid_b = self.tok.encode_text("B")[0]

        def responder(payload: dict) -> dict:
            scored = payload["scored_token_ids"]
            return {
                "num_tokens": len(scored),
                "mean_nll": 0.1,
                "positions": [
                    {
                        "token_id": tid,
                        "token_logprob": -0.02,
                        "top_k_ids": [tid_a, tid_b],
                        "top_k_logprobs": [-0.02, -4.0],
                    }
                    for tid in scored
                ],
            }

        eng = FakeEngine(diag_responder=responder, gen_tokens=[tid_a, tid_b])
        st, data = _http_post(
            eng,
            self.tok,
            "/v1/completions",
            {"prompt": "Answer:", "max_tokens": 1, "temperature": 0.0, "logprobs": 2},
        )
        self.assertEqual(st, 200)
        self.assertEqual(len(eng.stream_calls), 0)
        lp = data["choices"][0]["logprobs"]
        self.assertEqual(lp["tokens"], ["A"])
        self.assertEqual(lp["text_offset"], [0])
        self.assertIn("B", lp["top_logprobs"][0])

        st2, data2 = _http_post(
            eng,
            self.tok,
            "/v1/completions",
            {"prompt": "Answer:", "max_tokens": 2, "temperature": 0.5, "logprobs": 2},
        )
        self.assertEqual(st2, 200)
        lp2 = data2["choices"][0]["logprobs"]
        self.assertEqual(lp2["tokens"], ["A", "B"])
        self.assertEqual(lp2["text_offset"], [0, 1])


if __name__ == "__main__":
    unittest.main()
