#!/usr/bin/env python3
"""TypeSafe System-One (`/v1/systemone`), OpenDecisions (`/v1/decisions`), and OpenAI `logprobs` helpers.

Implements training-free, single-forward-pass calibrated probabilistic decision readout
over `nemochonk_engine`'s `diag_logprobs` IPC op (zero text generation, zero extra GPU
memory, full Tier-1 `control_vector` / `model@alias` compatibility).

Endpoints served via `server/http_server.py`:
  - `POST /v1/systemone`  — TypeSafe Jev API (`noul`, `choice`, `score`)
  - `POST /v1/decisions`  — OpenDecisions-compatible batch decision API
  - Standard OpenAI `logprobs` / `top_logprobs` on `/v1/chat/completions` & `/v1/completions`
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import uuid
from typing import Any

SEMIF_LETTER_SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
SEMIF_NUMBER_SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its numeric option index, with no explanation or reasoning."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10
MAX_OPENAI_TOP_LOGPROBS = 20

# Fitted Tier-1 calibration temperatures for NemoChonk-Nano-95B-A7B-Preview
# (OpenDecisions n=300, 2 rotations; overridable via env or per-request `temperatures`).
DEFAULT_CALIBRATION_TEMPS: dict[str, float] = {
    "choice": 2.1909,
    "noul": 1.9309,
    "score": 1.5953,
}


class JevValidationError(ValueError):
    """Client-side schema or parameter validation error (maps to HTTP 400)."""

    def __init__(self, message: str, *, param: str | None = None, code: str = "invalid_value") -> None:
        super().__init__(message)
        self.param = param
        self.code = code


def _logsumexp(vals: list[float]) -> float:
    if not vals:
        return -100.0
    peak = max(vals)
    if not math.isfinite(peak):
        return -100.0
    return peak + math.log(sum(math.exp(v - peak) for v in vals))


def _softmax_with_temp(logprobs: list[float], temperature: float = 1.0) -> list[float]:
    if not logprobs:
        return []
    t = max(float(temperature), 1e-6)
    scaled = [lp / t for lp in logprobs]
    lse = _logsumexp(scaled)
    probs = [math.exp(s - lse) for s in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(logprobs)] * len(logprobs)
    return [p / total for p in probs]


def choice_confidence(probs: list[float]) -> float:
    """TypeSafe Choice confidence: normalized peak above uniform `(p_max - 1/n) / (1 - 1/n)`."""
    n = len(probs)
    if n <= 1:
        return 1.0
    p_max = max(probs)
    uniform = 1.0 / float(n)
    conf = (p_max - uniform) / (1.0 - uniform)
    return max(0.0, min(1.0, conf))


def score_expected_and_confidence(probs: list[float]) -> tuple[float, float]:
    """Expected ordinal score `sum(i * p_i)` and distance-aware confidence in `[0, 1]`.

    Uses normalized mean absolute deviation from the expected score:
      `confidence = 1 - E[|X - E[X]|] / ((n - 1) / 2)`
    which equals 1.0 for a point mass on any level, 0.0 for a 50/50 split on opposite
    endpoints `0` and `n - 1`, and rewards probability concentrated on adjacent levels.
    """
    n = len(probs)
    if n <= 1:
        return 0.0, 1.0
    expected = sum(float(i) * p for i, p in enumerate(probs))
    max_mad = float(n - 1) / 2.0
    mad = sum(p * abs(float(i) - expected) for i, p in enumerate(probs))
    conf = 1.0 - (mad / max_mad) if max_mad > 0.0 else 1.0
    return expected, max(0.0, min(1.0, conf))


def default_temperatures() -> dict[str, float]:
    """Return effective default Tier-1 calibration temperatures (env-overridable)."""
    out = dict(DEFAULT_CALIBRATION_TEMPS)
    for qtype, env_key in (
        ("choice", "NC_JEV_TEMP_CHOICE"),
        ("noul", "NC_JEV_TEMP_NOUL"),
        ("score", "NC_JEV_TEMP_SCORE"),
    ):
        raw = os.environ.get(env_key)
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0.0:
                    out[qtype] = val
            except ValueError:
                pass
    return out


def default_rotations() -> int:
    raw = os.environ.get("NC_JEV_DEFAULT_ROTATIONS", "2")
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


class OptionTokenCache:
    """Caches single-token label IDs (bare + distinct space-prefixed BPE variants)."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._letter_variants: dict[str, list[int]] | None = None
        self._number_variants: dict[int, dict[str, list[int]] | None] = {}

    def letter_variants(self) -> dict[str, list[int]]:
        if self._letter_variants is not None:
            return self._letter_variants
        bare: dict[str, int] = {}
        for ch in LETTERS:
            ids = self._tokenizer.encode_text(ch)
            if len(ids) != 1:
                raise RuntimeError(f"Tokenizer did not encode uppercase letter {ch!r} as a single token")
            bare[ch] = int(ids[0])
        variants: dict[str, list[int]] = {ch: [tid] for ch, tid in bare.items()}
        space_cands: dict[str, int] = {}
        for ch in LETTERS:
            sids = self._tokenizer.encode_text(f" {ch}")
            if len(sids) == 1:
                space_cands[ch] = int(sids[0])
        if len(space_cands) == len(LETTERS):
            bare_set = set(bare.values())
            counts: dict[int, int] = {}
            for stid in space_cands.values():
                counts[stid] = counts.get(stid, 0) + 1
            for ch, stid in space_cands.items():
                if stid >= 0 and counts[stid] == 1 and stid not in bare_set:
                    variants[ch].append(stid)
        self._letter_variants = variants
        return variants

    def number_variants(self, count: int) -> dict[str, list[int]] | None:
        """Return `{str(i): [tid, ...]}` iff every `0..count-1` encodes to a unique single token."""
        if count in self._number_variants:
            return self._number_variants[count]
        bare: dict[str, int] = {}
        seen: set[int] = set()
        for i in range(count):
            key = str(i)
            ids = self._tokenizer.encode_text(key)
            if len(ids) != 1 or int(ids[0]) in seen:
                self._number_variants[count] = None
                return None
            tid = int(ids[0])
            bare[key] = tid
            seen.add(tid)
        variants: dict[str, list[int]] = {k: [tid] for k, tid in bare.items()}
        space_cands: dict[str, int] = {}
        for i in range(count):
            key = str(i)
            sids = self._tokenizer.encode_text(f" {key}")
            if len(sids) == 1:
                space_cands[key] = int(sids[0])
        if len(space_cands) == count:
            counts: dict[int, int] = {}
            for stid in space_cands.values():
                counts[stid] = counts.get(stid, 0) + 1
            for key, stid in space_cands.items():
                if stid >= 0 and counts[stid] == 1 and stid not in seen:
                    variants[key].append(stid)
        self._number_variants[count] = variants
        return variants


def _empty_thinking_suffix(tokenizer: Any) -> list[int]:
    """Return `[THINK, /THINK]` token IDs so the model emits the answer token immediately."""
    try:
        return list(tokenizer.empty_thinking_block())
    except Exception:
        try:
            t_open = int(tokenizer.special_id("[THINK]"))
            t_close = int(tokenizer.special_id("[/THINK]"))
            if t_open >= 0 and t_close >= 0 and t_open != t_close:
                return [t_open, t_close]
        except Exception:
            pass
    return []


def _normalize_image_assets(
    raw_assets: Any,
    multipart_files: dict[str, tuple[str | None, bytes]] | None = None,
) -> dict[str, str]:
    """Validate and resolve TypeSafe `assets` into `{ref: image_url_or_data_uri}`.

    Supports:
      - Multipart file parts: `{"type": "image", "part": "<part_name>"}`
      - JSON inline base64:   `{"type": "image", "data": "<b64>", "media_type": "image/jpeg"}`
                              (or `"base64"` / data URI in `"data"` or `"url"`)
      - JSON remote URL:      `{"type": "image", "url": "https://..."}`
    """
    files = multipart_files or {}
    if raw_assets is None:
        if files:
            orphan = ", ".join(sorted(files))
            raise JevValidationError(
                f"Multipart file part(s) not referenced by any asset: {orphan}.",
                param="assets",
            )
        return {}
    if not isinstance(raw_assets, dict):
        raise JevValidationError(
            "'assets' must be an object mapping reference strings to asset definitions.",
            param="assets",
        )

    resolved: dict[str, str] = {}
    used_parts: set[str] = set()
    for ref, adef in raw_assets.items():
        ref_key = str(ref)
        if not ref_key:
            raise JevValidationError("Asset reference key must be non-empty.", param="assets")
        if not isinstance(adef, dict):
            raise JevValidationError(
                f"Asset '{ref_key}' must be an object.",
                param=f"assets.{ref_key}",
            )
        atype = str(adef.get("type") or "").strip().lower()
        if atype != "image":
            raise JevValidationError(
                f"Unsupported asset type {adef.get('type')!r} for '{ref_key}': only 'image' is supported.",
                param=f"assets.{ref_key}.type",
                code="unsupported_asset_type",
            )

        part_name = adef.get("part")
        url_val = adef.get("url")
        data_val = adef.get("data") if "data" in adef else adef.get("base64")

        if part_name is not None:
            if not isinstance(part_name, str) or not part_name.strip():
                raise JevValidationError(
                    f"Asset '{ref_key}' 'part' must be a non-empty string.",
                    param=f"assets.{ref_key}.part",
                )
            if part_name not in files:
                raise JevValidationError(
                    f"Asset '{ref_key}' references missing multipart file part '{part_name}'.",
                    param=f"assets.{ref_key}.part",
                )
            if part_name in used_parts:
                raise JevValidationError(
                    f"Multipart file part '{part_name}' is referenced by multiple assets.",
                    param=f"assets.{ref_key}.part",
                )
            used_parts.add(part_name)
            part_ct, part_bytes = files[part_name]
            if not part_bytes:
                raise JevValidationError(
                    f"Multipart file part '{part_name}' is empty.",
                    param=f"assets.{ref_key}.part",
                )
            mime = (part_ct or "application/octet-stream").split(";", 1)[0].strip().lower()
            allowed_mimes = ("image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif", "application/octet-stream", "")
            if mime not in allowed_mimes:
                raise JevValidationError(
                    f"Unsupported image content-type {mime!r} for part '{part_name}'.",
                    param=f"assets.{ref_key}.part",
                )
            b64 = base64.b64encode(part_bytes).decode("ascii")
            resolved[ref_key] = f"data:{mime or 'image/png'};base64,{b64}"
        elif isinstance(url_val, str) and url_val.strip():
            resolved[ref_key] = url_val.strip()
        elif isinstance(data_val, str) and data_val.strip():
            raw_s = data_val.strip()
            if raw_s.startswith("data:"):
                resolved[ref_key] = raw_s
            else:
                mime = str(adef.get("media_type") or adef.get("mime_type") or "image/png").strip()
                resolved[ref_key] = f"data:{mime};base64,{raw_s}"
        else:
            raise JevValidationError(
                f"Image asset '{ref_key}' requires 'part' (multipart), 'data' (base64), or 'url'.",
                param=f"assets.{ref_key}",
            )

    unused = sorted(set(files.keys()) - used_parts)
    if unused:
        raise JevValidationError(
            f"Unreferenced multipart file part(s): {', '.join(unused)}.",
            param="assets",
        )
    return resolved


def _build_user_content_with_assets(
    payload_text: str,
    asset_urls: dict[str, str] | None,
) -> Any:
    """Split `payload_text` into multimodal text + `image_url` chunks when `asset_urls` is non-empty."""
    if not asset_urls:
        return payload_text
    keys_sorted = sorted(asset_urls.keys(), key=len, reverse=True)
    pat = re.compile("(" + "|".join(re.escape(k) for k in keys_sorted) + ")")
    parts = pat.split(payload_text)
    chunks: list[dict[str, Any]] = []
    inserted: set[str] = set()
    for part in parts:
        if not part:
            continue
        if part in asset_urls:
            chunks.append({"type": "text", "text": part})
            if part not in inserted:
                inserted.add(part)
                chunks.append({"type": "image_url", "image_url": {"url": asset_urls[part]}})
        else:
            chunks.append({"type": "text", "text": part})

    # Attach any declared image asset whose ref string was not literally present in state/criterion
    unmatched = [k for k in asset_urls if k not in inserted]
    if unmatched:
        prefix_chunks: list[dict[str, Any]] = []
        for k in unmatched:
            prefix_chunks.append({"type": "text", "text": f"[Image asset: {k}]\n"})
            prefix_chunks.append({"type": "image_url", "image_url": {"url": asset_urls[k]}})
        chunks = prefix_chunks + chunks
    return chunks


def _encode_semif_prompt(
    tokenizer: Any,
    state: Any,
    instructions: str,
    options: list[tuple[str, str]],
    *,
    numeric_labels: bool = False,
    asset_urls: dict[str, str] | None = None,
) -> tuple[list[int], list[tuple[int, int, bytes]]]:
    """Encode a single-pass SemIf decision prompt with empty thinking block and optional image assets."""
    if numeric_labels:
        sys_prompt = SEMIF_NUMBER_SYSTEM
        opt_rows = [
            {"index": str(i), "description": desc}
            for i, (_, desc) in enumerate(options)
        ]
    else:
        sys_prompt = SEMIF_LETTER_SYSTEM
        opt_rows = [
            {"letter": LETTERS[i], "description": desc}
            for i, (_, desc) in enumerate(options)
        ]
    payload = {
        "evidence": state,
        "criterion": instructions,
        "options": opt_rows,
    }
    payload_text = json.dumps(payload, ensure_ascii=False)
    user_content = _build_user_content_with_assets(payload_text, asset_urls)
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]
    prompt_ids, images = tokenizer.encode_chat(msgs, reasoning_effort="low")
    suffix = _empty_thinking_suffix(tokenizer)
    return list(prompt_ids) + suffix, list(images)


def _publish_ipc_images(
    images: list[tuple[int, int, bytes]],
    shm_ring: Any = None,
) -> tuple[list[dict[str, Any]], list[str], list[int], list[int]]:
    """Publish preprocessed FP32 CHW images to SHM ring or `/dev/shm` files for IPC."""
    if not images:
        return [], [], [], []
    if shm_ring is not None:
        shm_pub = shm_ring.publish_images(images)
        if shm_pub is not None:
            descs, slots, gens = shm_pub
            return descs, [], slots, gens
    tmp_paths: list[str] = []
    descs = []
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    for idx, (h, w, raw_f32) in enumerate(images):
        fpath = os.path.join(shm_dir, f"nc_diag_img_{uuid.uuid4().hex}_{idx}.f32")
        with open(fpath, "wb") as f:
            f.write(raw_f32)
        tmp_paths.append(fpath)
        descs.append({"height": h, "width": w, "path": fpath})
    return descs, tmp_paths, [], []


def _cleanup_ipc_images(
    tmp_paths: list[str],
    shm_ring: Any,
    shm_slots: list[int],
    shm_gens: list[int],
) -> None:
    if shm_slots and shm_ring is not None:
        shm_ring.abort(shm_slots, shm_gens)
    for p in tmp_paths:
        try:
            os.unlink(p)
        except OSError:
            pass


def _aggregate_variant_logprobs(
    top_k_ids: list[int],
    top_k_logprobs: list[float],
    option_variant_ids: list[list[int]],
) -> tuple[list[float], float]:
    lp_map = dict(zip(top_k_ids, top_k_logprobs))
    fallback = (min(top_k_logprobs) - 5.0) if top_k_logprobs else -30.0
    opt_lps: list[float] = []
    matched_mass = 0.0
    for var_ids in option_variant_ids:
        present = [lp_map[tid] for tid in var_ids if tid in lp_map]
        if not present:
            opt_lps.append(fallback)
        else:
            opt_lps.append(_logsumexp(present))
            matched_mass += sum(math.exp(lp) for lp in present)
    return opt_lps, min(1.0, max(0.0, matched_mass))


def _query_option_logprobs(
    client: Any,
    prompt_ids: list[int],
    option_variant_ids: list[list[int]],
    cv_spec: str,
    max_seq_len: int | None = None,
    *,
    images: list[tuple[int, int, bytes]] | None = None,
    shm_ring: Any = None,
) -> tuple[list[float], float]:
    """Run one single-pass `diag_logprobs` IPC call for the given option token variants."""
    if not prompt_ids:
        raise JevValidationError("Empty tokenized prompt", param="state")
    if max_seq_len is not None and len(prompt_ids) >= max_seq_len:
        raise JevValidationError(
            f"Prompt length ({len(prompt_ids)} tokens) exceeds context window ({max_seq_len}).",
            param="state",
            code="context_length_exceeded",
        )
    flat_targets: list[int] = []
    seen: set[int] = set()
    for row in option_variant_ids:
        for tid in row:
            if tid not in seen:
                seen.add(tid)
                flat_targets.append(tid)

    pos = len(prompt_ids) - 1
    img_descs, tmp_paths, shm_slots, shm_gens = _publish_ipc_images(images or [], shm_ring=shm_ring)
    try:
        rpc_req: dict[str, Any] = {
            "op": "diag_logprobs",
            "full_ids": prompt_ids,
            "prompt_len": len(prompt_ids),
            "scored_positions": [pos],
            "scored_token_ids": [-1],
            "top_k": max(len(flat_targets), 1),
            "target_token_ids": [flat_targets],
            "gate_pos": pos,
            "steer_from_pos": pos,
            "control_vector": cv_spec,
        }
        if img_descs:
            rpc_req["images"] = img_descs
        res = client.rpc(rpc_req, timeout=600.0)
    finally:
        _cleanup_ipc_images(tmp_paths, shm_ring, shm_slots, shm_gens)
    if res.get("error"):
        raise RuntimeError(str(res["error"]))
    positions = res.get("positions") or []
    if not positions:
        raise RuntimeError("Engine returned no logprob positions")
    p0 = positions[0]
    top_ids = [int(x) for x in (p0.get("top_k_ids") or [])]
    top_lps = [float(x) for x in (p0.get("top_k_logprobs") or [])]
    return _aggregate_variant_logprobs(top_ids, top_lps, option_variant_ids)


def _score_options_single_pass(
    client: Any,
    tokenizer: Any,
    token_cache: OptionTokenCache,
    state: Any,
    instructions: str,
    options: list[tuple[str, str]],
    *,
    temperature: float,
    cv_spec: str,
    max_seq_len: int | None,
    asset_urls: dict[str, str] | None = None,
    shm_ring: Any = None,
) -> tuple[list[float], list[float], int]:
    """Score `options` in one pass; returns `(probs, raw_opt_logprobs, input_tokens)`."""
    n = len(options)
    if n == 1:
        return [1.0], [0.0], 0
    if n <= len(LETTERS):
        lvars = token_cache.letter_variants()
        opt_var_ids = [lvars[LETTERS[i]] for i in range(n)]
        prompt_ids, images = _encode_semif_prompt(
            tokenizer, state, instructions, options, numeric_labels=False, asset_urls=asset_urls
        )
        opt_lps, _ = _query_option_logprobs(
            client, prompt_ids, opt_var_ids, cv_spec, max_seq_len, images=images, shm_ring=shm_ring
        )
        return _softmax_with_temp(opt_lps, temperature), opt_lps, len(prompt_ids)

    nvars = token_cache.number_variants(n)
    if nvars is not None:
        opt_var_ids = [nvars[str(i)] for i in range(n)]
        prompt_ids, images = _encode_semif_prompt(
            tokenizer, state, instructions, options, numeric_labels=True, asset_urls=asset_urls
        )
        opt_lps, _ = _query_option_logprobs(
            client, prompt_ids, opt_var_ids, cv_spec, max_seq_len, images=images, shm_ring=shm_ring
        )
        return _softmax_with_temp(opt_lps, temperature), opt_lps, len(prompt_ids)

    # Fallback for >26 options when numeric indices are multi-token: 2-stage A..Z tournament.
    chunk_size = 25
    chunks = [options[i : i + chunk_size] for i in range(0, n, chunk_size)]
    total_in_toks = 0
    per_chunk_probs: list[list[float]] = []
    shortlist_indices: list[int] = []
    per_chunk_keep = max(1, min(chunk_size, 26 // max(1, len(chunks))))
    offset = 0
    for chunk in chunks:
        c_probs, _, c_toks = _score_options_single_pass(
            client,
            tokenizer,
            token_cache,
            state,
            instructions,
            chunk,
            temperature=temperature,
            cv_spec=cv_spec,
            max_seq_len=max_seq_len,
            asset_urls=asset_urls,
            shm_ring=shm_ring,
        )
        total_in_toks += c_toks
        per_chunk_probs.append(c_probs)
        ranked = sorted(range(len(chunk)), key=lambda idx: c_probs[idx], reverse=True)
        for idx in ranked[:per_chunk_keep]:
            shortlist_indices.append(offset + idx)
        offset += len(chunk)

    shortlist_indices = shortlist_indices[: len(LETTERS)]
    shortlist_opts = [options[i] for i in shortlist_indices]
    final_probs, final_lps, f_toks = _score_options_single_pass(
        client,
        tokenizer,
        token_cache,
        state,
        instructions,
        shortlist_opts,
        temperature=temperature,
        cv_spec=cv_spec,
        max_seq_len=max_seq_len,
        asset_urls=asset_urls,
        shm_ring=shm_ring,
    )
    total_in_toks += f_toks

    full_probs = [0.0] * n
    full_lps = [-30.0] * n
    for local_i, global_i in enumerate(shortlist_indices):
        full_probs[global_i] = final_probs[local_i]
        full_lps[global_i] = final_lps[local_i]
    s = sum(full_probs)
    if s > 0.0:
        full_probs = [p / s for p in full_probs]
    return full_probs, full_lps, total_in_toks


def _parse_systemone_question(qid: str, qdef: Any) -> dict[str, Any]:
    """Validate and normalize one question definition from `/v1/systemone`."""
    if not isinstance(qdef, dict):
        raise JevValidationError(f"Question '{qid}' must be an object.", param=f"questions.{qid}")
    qtype = str(qdef.get("type") or "").strip().lower()
    if qtype not in ("noul", "choice", "score"):
        raise JevValidationError(
            f"Unsupported question type {qdef.get('type')!r} for '{qid}': "
            "supported types are 'noul', 'choice', and 'score'.",
            param=f"questions.{qid}.type",
            code="unsupported_question_type",
        )
    instructions = qdef.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise JevValidationError(
            f"Question '{qid}' requires non-empty string 'instructions'.",
            param=f"questions.{qid}.instructions",
        )
    instructions = instructions.strip()
    criteria = qdef.get("criteria")

    if qtype == "noul":
        if criteria is None:
            t_desc = "The proposition is true (yes)."
            f_desc = "The proposition is false (no)."
        elif isinstance(criteria, dict):
            t_raw = criteria.get("true")
            f_raw = criteria.get("false")
            t_desc = str(t_raw).strip() if t_raw not in (None, "") else "The proposition is true (yes)."
            f_desc = str(f_raw).strip() if f_raw not in (None, "") else "The proposition is false (no)."
        else:
            raise JevValidationError(
                f"Noul question '{qid}' 'criteria' must be an object with optional 'true'/'false' keys or omitted.",
                param=f"questions.{qid}.criteria",
            )
        return {
            "type": "noul",
            "instructions": instructions,
            "options": [("true", f"true: {t_desc}"), ("false", f"false: {f_desc}")],
        }

    if qtype == "choice":
        opts: list[tuple[str, str]] = []
        if isinstance(criteria, dict):
            for k, v in criteria.items():
                key = str(k)
                if not key:
                    raise JevValidationError(
                        f"Choice question '{qid}' has an empty option key.",
                        param=f"questions.{qid}.criteria",
                    )
                if v is None or str(v).strip() == "" or str(v).strip() == key:
                    opts.append((key, key))
                else:
                    opts.append((key, f"{key}: {str(v).strip()}"))
        elif isinstance(criteria, list) and all(isinstance(x, str) and x.strip() for x in criteria):
            seen_k: set[str] = set()
            for x in criteria:
                key = x.strip()
                if key not in seen_k:
                    seen_k.add(key)
                    opts.append((key, key))
        else:
            raise JevValidationError(
                f"Choice question '{qid}' requires 'criteria' as an object mapping option keys to descriptions.",
                param=f"questions.{qid}.criteria",
            )
        if not 1 <= len(opts) <= MAX_CHOICE_OPTIONS:
            raise JevValidationError(
                f"Choice question '{qid}' must define between 1 and {MAX_CHOICE_OPTIONS} options (got {len(opts)}).",
                param=f"questions.{qid}.criteria",
            )
        return {
            "type": "choice",
            "instructions": instructions,
            "options": opts,
        }

    # qtype == "score"
    legend: dict[str, str] = {}
    score_opts: list[tuple[str, str]] = []
    if isinstance(criteria, list):
        if not 2 <= len(criteria) <= MAX_SCORE_LEVELS:
            raise JevValidationError(
                f"Score question '{qid}' 'criteria' must contain between 2 and {MAX_SCORE_LEVELS} levels "
                f"(got {len(criteria)}).",
                param=f"questions.{qid}.criteria",
            )
        for idx, desc in enumerate(criteria):
            if not isinstance(desc, str) or not desc.strip():
                raise JevValidationError(
                    f"Score question '{qid}' level {idx} must be a non-empty string.",
                    param=f"questions.{qid}.criteria",
                )
            d_str = desc.strip()
            legend[str(idx)] = d_str
            score_opts.append((str(idx), f"{idx}: {d_str}"))
    elif isinstance(criteria, dict):
        if not 2 <= len(criteria) <= MAX_SCORE_LEVELS:
            raise JevValidationError(
                f"Score question '{qid}' 'criteria' must contain between 2 and {MAX_SCORE_LEVELS} levels.",
                param=f"questions.{qid}.criteria",
            )
        for idx, (_, desc) in enumerate(criteria.items()):
            d_str = str(desc).strip() if desc is not None else str(idx)
            legend[str(idx)] = d_str
            score_opts.append((str(idx), f"{idx}: {d_str}"))
    else:
        raise JevValidationError(
            f"Score question '{qid}' requires 'criteria' as an ordered list of 2..{MAX_SCORE_LEVELS} level descriptions.",
            param=f"questions.{qid}.criteria",
        )
    return {
        "type": "score",
        "instructions": instructions,
        "options": score_opts,
        "legend": legend,
    }


def _resolve_request_temps(body: dict[str, Any]) -> dict[str, float]:
    calibrate = body.get("calibrate", True)
    if not isinstance(calibrate, bool):
        raise JevValidationError("'calibrate' must be a boolean.", param="calibrate")
    temps = default_temperatures() if calibrate else {"choice": 1.0, "noul": 1.0, "score": 1.0}
    raw_temps = body.get("temperatures")
    if raw_temps is not None:
        if not isinstance(raw_temps, dict):
            raise JevValidationError("'temperatures' must be an object mapping type -> positive number.", param="temperatures")
        for k, v in raw_temps.items():
            if k not in ("choice", "noul", "score"):
                raise JevValidationError(f"Unknown temperature type {k!r}.", param="temperatures")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
                raise JevValidationError(f"Temperature for {k!r} must be a positive number.", param="temperatures")
            temps[k] = float(v)
    return temps


def _resolve_rotations(body: dict[str, Any]) -> int:
    raw = body.get("rotations")
    if raw is None:
        return default_rotations()
    if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 8:
        raise JevValidationError("'rotations' must be an integer between 1 and 8.", param="rotations")
    return raw


def _evaluate_normalized_question(
    client: Any,
    tokenizer: Any,
    token_cache: OptionTokenCache,
    state: Any,
    qnorm: dict[str, Any],
    *,
    temperature: float,
    rotations: int,
    cv_spec: str,
    max_seq_len: int | None,
    early_stop_margin: float = 2.5,
    asset_urls: dict[str, str] | None = None,
    shm_ring: Any = None,
) -> tuple[dict[str, Any], int]:
    """Evaluate one normalized question, returning `(answer_obj, input_tokens)`."""
    qtype = qnorm["type"]
    instructions = qnorm["instructions"]
    options: list[tuple[str, str]] = qnorm["options"]
    n = len(options)

    if qtype == "choice" and n > 1 and n <= len(LETTERS) and rotations > 1:
        k_rots = min(rotations, n)
        # Spread cyclic shifts across the option ring
        step = max(1, n // k_rots)
        shifts = [(r * step) % n for r in range(k_rots)]
        accum: dict[str, float] = {oid: 0.0 for oid, _ in options}
        total_in_toks = 0
        used_rots = 0
        for r_idx, shift in enumerate(shifts):
            rot_opts = options[shift:] + options[:shift]
            probs_r, raw_lps_r, in_toks_r = _score_options_single_pass(
                client,
                tokenizer,
                token_cache,
                state,
                instructions,
                rot_opts,
                temperature=temperature,
                cv_spec=cv_spec,
                max_seq_len=max_seq_len,
                asset_urls=asset_urls,
                shm_ring=shm_ring,
            )
            total_in_toks += in_toks_r
            used_rots += 1
            for (oid, _), p in zip(rot_opts, probs_r):
                accum[oid] += p
            if r_idx == 0 and len(raw_lps_r) >= 2:
                sorted_lps = sorted(raw_lps_r, reverse=True)
                if sorted_lps[0] - sorted_lps[1] >= early_stop_margin:
                    break
        probs = [accum[oid] / float(used_rots) for oid, _ in options]
        ps = sum(probs)
        if ps > 0.0:
            probs = [p / ps for p in probs]
    else:
        probs, _, total_in_toks = _score_options_single_pass(
            client,
            tokenizer,
            token_cache,
            state,
            instructions,
            options,
            temperature=temperature,
            cv_spec=cv_spec,
            max_seq_len=max_seq_len,
            asset_urls=asset_urls,
            shm_ring=shm_ring,
        )

    if qtype == "noul":
        p_true = max(0.0, min(1.0, float(probs[0])))
        return {"type": "noul", "noul": round(p_true, 6)}, total_in_toks

    if qtype == "choice":
        prob_map = {oid: round(float(p), 6) for (oid, _), p in zip(options, probs)}
        best_idx = max(range(n), key=lambda i: probs[i])
        return {
            "type": "choice",
            "choice": options[best_idx][0],
            "confidence": round(choice_confidence(probs), 6),
            "probabilities": prob_map,
        }, total_in_toks

    # qtype == "score"
    expected, conf = score_expected_and_confidence(probs)
    prob_map = {str(i): round(float(p), 6) for i, p in enumerate(probs)}
    return {
        "type": "score",
        "score": round(expected, 6),
        "confidence": round(conf, 6),
        "legend": dict(qnorm["legend"]),
        "probabilities": prob_map,
    }, total_in_toks


def handle_systemone(
    body: dict[str, Any],
    *,
    client: Any,
    tokenizer: Any,
    token_cache: OptionTokenCache,
    model_name: str,
    cv_spec: str,
    multipart_files: dict[str, tuple[str | None, bytes]] | None = None,
    shm_ring: Any = None,
) -> dict[str, Any]:
    """Execute a TypeSafe `POST /v1/systemone` request (text, JSON, or image assets)."""
    if "state" not in body or body["state"] is None:
        raise JevValidationError("'state' is required and must not be null.", param="state")
    asset_urls = _normalize_image_assets(body.get("assets"), multipart_files=multipart_files)
    raw_questions = body.get("questions")
    if not isinstance(raw_questions, dict) or not raw_questions:
        raise JevValidationError("'questions' must be a non-empty object mapping question IDs to definitions.", param="questions")

    temps = _resolve_request_temps(body)
    rotations = _resolve_rotations(body)
    normalized = {str(qid): _parse_systemone_question(str(qid), qdef) for qid, qdef in raw_questions.items()}

    max_seq_len: int | None = None
    try:
        max_seq_len = int(client.health().get("max_seq_len", 0)) or None
    except Exception:
        pass

    answers: dict[str, dict[str, Any]] = {}
    total_input_tokens = 0
    for qid, qnorm in normalized.items():
        ans, in_toks = _evaluate_normalized_question(
            client,
            tokenizer,
            token_cache,
            body["state"],
            qnorm,
            temperature=temps[qnorm["type"]],
            rotations=rotations,
            cv_spec=cv_spec,
            max_seq_len=max_seq_len,
            asset_urls=asset_urls,
            shm_ring=shm_ring,
        )
        answers[qid] = ans
        total_input_tokens += in_toks

    resp_model = str(body.get("model") or model_name)
    return {
        "model": resp_model,
        "answers": answers,
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": 0,
        },
    }


def _normalize_decisions_questions(raw_questions: Any) -> dict[str, dict[str, Any]]:
    """Accept either a list of OpenDecisions question dicts or a `/v1/systemone` dict."""
    if isinstance(raw_questions, dict) and raw_questions:
        out: dict[str, dict[str, Any]] = {}
        for qid, qdef in raw_questions.items():
            if not isinstance(qdef, dict):
                raise JevValidationError(f"Question '{qid}' must be an object.", param="questions")
            remapped = _remap_decision_qdef(str(qid), qdef)
            out[str(qid)] = _parse_systemone_question(str(qid), remapped)
        return out
    if isinstance(raw_questions, list) and raw_questions:
        out = {}
        for idx, qdef in enumerate(raw_questions):
            if not isinstance(qdef, dict):
                raise JevValidationError(f"Question at index {idx} must be an object.", param="questions")
            qid = str(qdef.get("id") or f"q{idx}")
            remapped = _remap_decision_qdef(qid, qdef)
            out[qid] = _parse_systemone_question(qid, remapped)
        return out
    raise JevValidationError("'questions' must be a non-empty list or object.", param="questions")


def _remap_decision_qdef(qid: str, qdef: dict[str, Any]) -> dict[str, Any]:
    raw_type = str(qdef.get("type") or "").strip().lower()
    if raw_type in ("boolean", "yes_no", "binary", "predicate"):
        raw_type = "noul"
    elif raw_type == "" and "options" in qdef:
        raw_type = "score" if qdef.get("ordered") else "choice"
    elif raw_type == "choice" and qdef.get("ordered") is True:
        raw_type = "score"

    instructions = qdef.get("instructions") or qdef.get("question") or qdef.get("prompt")
    criteria = qdef.get("criteria") if "criteria" in qdef else qdef.get("options")
    return {
        "type": raw_type,
        "instructions": instructions,
        "criteria": criteria,
    }


def handle_decisions(
    body: dict[str, Any],
    *,
    client: Any,
    tokenizer: Any,
    token_cache: OptionTokenCache,
    model_name: str,
    cv_spec: str,
    multipart_files: dict[str, tuple[str | None, bytes]] | None = None,
    shm_ring: Any = None,
) -> dict[str, Any]:
    """Execute an OpenDecisions-compatible `POST /v1/decisions` request."""
    state = body["context"] if "context" in body and body["context"] is not None else body.get("state")
    if state is None:
        raise JevValidationError("'context' (or 'state') is required.", param="context")

    asset_urls = _normalize_image_assets(body.get("assets"), multipart_files=multipart_files)
    normalized = _normalize_decisions_questions(body.get("questions"))
    temps = _resolve_request_temps(body)
    rotations = _resolve_rotations(body)

    max_seq_len: int | None = None
    try:
        max_seq_len = int(client.health().get("max_seq_len", 0)) or None
    except Exception:
        pass

    decisions: dict[str, dict[str, Any]] = {}
    total_input_tokens = 0
    for qid, qnorm in normalized.items():
        ans, in_toks = _evaluate_normalized_question(
            client,
            tokenizer,
            token_cache,
            state,
            qnorm,
            temperature=temps[qnorm["type"]],
            rotations=rotations,
            cv_spec=cv_spec,
            max_seq_len=max_seq_len,
            asset_urls=asset_urls,
            shm_ring=shm_ring,
        )
        total_input_tokens += in_toks
        if ans["type"] == "noul":
            p_true = float(ans["noul"])
            decisions[qid] = {
                "type": "noul",
                "answer": p_true >= 0.5,
                "noul": p_true,
                "confidence": round(abs(2.0 * p_true - 1.0), 6),
                "probabilities": {"true": p_true, "false": round(1.0 - p_true, 6)},
            }
        elif ans["type"] == "choice":
            decisions[qid] = {
                "type": "choice",
                "answer": ans["choice"],
                "confidence": ans["confidence"],
                "probabilities": ans["probabilities"],
            }
        else:
            probs_map = ans["probabilities"]
            best_lvl = max(probs_map, key=lambda k: probs_map[k])
            decisions[qid] = {
                "type": "score",
                "answer": int(best_lvl),
                "expected": ans["score"],
                "score": ans["score"],
                "confidence": ans["confidence"],
                "legend": ans["legend"],
                "probabilities": probs_map,
            }

    resp_model = str(body.get("model") or model_name)
    return {
        "model": resp_model,
        "decisions": decisions,
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": 0,
        },
    }


# ---------------------------------------------------------------------------
# Standard OpenAI `logprobs` / `top_logprobs` helpers
# ---------------------------------------------------------------------------


def parse_chat_logprobs_params(body: dict[str, Any]) -> tuple[bool, int, tuple[str, str] | None]:
    """Validate OpenAI chat `logprobs` & `top_logprobs` fields.

    Returns `(want_logprobs, top_k, error_tuple_or_None)`.
    """
    raw_lp = body.get("logprobs")
    raw_top = body.get("top_logprobs")
    if raw_lp is not None and not isinstance(raw_lp, bool):
        return False, 0, ("logprobs", "Expected a boolean for 'logprobs'.")
    want_lp = bool(raw_lp) if raw_lp is not None else False
    if raw_top is not None:
        if isinstance(raw_top, bool) or not isinstance(raw_top, int) or not 0 <= raw_top <= MAX_OPENAI_TOP_LOGPROBS:
            return False, 0, (
                "top_logprobs",
                f"Expected an integer between 0 and {MAX_OPENAI_TOP_LOGPROBS} for 'top_logprobs'.",
            )
        if not want_lp:
            return False, 0, ("top_logprobs", "'top_logprobs' requires 'logprobs' to be true.")
        return True, raw_top, None
    return want_lp, 0, None


def parse_completion_logprobs_param(body: dict[str, Any]) -> tuple[int | None, tuple[str, str] | None]:
    """Validate OpenAI legacy `/v1/completions` `logprobs` field (null or int 0..20)."""
    raw = body.get("logprobs")
    if raw is None or raw is False:
        return None, None
    if raw is True:
        return 1, None
    if not isinstance(raw, int) or not 0 <= raw <= MAX_OPENAI_TOP_LOGPROBS:
        return None, (
            "logprobs",
            f"Expected null or an integer between 0 and {MAX_OPENAI_TOP_LOGPROBS} for 'logprobs'.",
        )
    return raw, None


def _decode_single_token(tokenizer: Any, token_id: int) -> tuple[str, list[int]]:
    text = tokenizer.decode_ids([int(token_id)], skip_special=False)
    return text, list(text.encode("utf-8"))


def _build_chat_token_logprob(
    tokenizer: Any,
    token_id: int,
    token_lp: float,
    top_k_ids: list[int],
    top_k_lps: list[float],
    top_k: int,
) -> dict[str, Any]:
    tok_str, tok_bytes = _decode_single_token(tokenizer, token_id)
    top_list: list[dict[str, Any]] = []
    for tid, lp in list(zip(top_k_ids, top_k_lps))[: max(0, top_k)]:
        t_s, t_b = _decode_single_token(tokenizer, int(tid))
        top_list.append({"token": t_s, "logprob": float(lp), "bytes": t_b})
    return {
        "token": tok_str,
        "logprob": float(token_lp),
        "bytes": tok_bytes,
        "top_logprobs": top_list,
    }


def fast_single_token_logprobs(
    client: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    top_k: int,
    cv_spec: str,
    img_descs: list[dict[str, Any]] | None = None,
) -> tuple[int, float, list[int], list[float]]:
    """Single-pass greedy next-token readout via `diag_logprobs` (no decode loop)."""
    pos = len(prompt_ids) - 1
    k_req = max(1, int(top_k))
    rpc_req: dict[str, Any] = {
        "op": "diag_logprobs",
        "full_ids": prompt_ids,
        "prompt_len": len(prompt_ids),
        "scored_positions": [pos],
        "scored_token_ids": [-1],
        "top_k": k_req,
        "target_token_ids": [],
        "gate_pos": pos,
        "steer_from_pos": pos,
        "control_vector": cv_spec,
    }
    if img_descs:
        rpc_req["images"] = img_descs
    res = client.rpc(rpc_req, timeout=600.0)
    if res.get("error"):
        raise RuntimeError(str(res["error"]))
    positions = res.get("positions") or []
    if not positions:
        raise RuntimeError("Engine returned no logprob positions")
    p0 = positions[0]
    top_ids = [int(x) for x in (p0.get("top_k_ids") or [])]
    top_lps = [float(x) for x in (p0.get("top_k_logprobs") or [])]
    if not top_ids:
        raise RuntimeError("Engine returned empty top_k_ids")
    return top_ids[0], top_lps[0], top_ids, top_lps


def build_chat_logprobs_for_tokens(
    client: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    gen_ids: list[int],
    *,
    top_k: int,
    cv_spec: str,
    skip_leading_think: bool = True,
    img_descs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score generated token IDs via one `diag_logprobs` pass into OpenAI `choices[0].logprobs`."""
    if not gen_ids:
        return {"content": []}

    # Exclude tokens inside `[THINK]...[/THINK]` so `logprobs.content` aligns with `message.content`.
    start_idx = 0
    if skip_leading_think:
        try:
            think_open = int(tokenizer.special_id("[THINK]"))
            think_close = int(tokenizer.special_id("[/THINK]"))
            if gen_ids[0] == think_open and think_close in gen_ids:
                start_idx = gen_ids.index(think_close) + 1
        except Exception:
            pass

    content_indices = [i for i in range(start_idx, len(gen_ids)) if gen_ids[i] != tokenizer.eos_id]
    if not content_indices:
        return {"content": []}

    p_len = len(prompt_ids)
    full_ids = list(prompt_ids) + list(gen_ids)
    scored_positions = [p_len - 1 + i for i in content_indices]
    scored_token_ids = [int(gen_ids[i]) for i in content_indices]

    rpc_req: dict[str, Any] = {
        "op": "diag_logprobs",
        "full_ids": full_ids,
        "prompt_len": p_len,
        "scored_positions": scored_positions,
        "scored_token_ids": scored_token_ids,
        "top_k": max(1, int(top_k)),
        "target_token_ids": [],
        "gate_pos": p_len - 1,
        "steer_from_pos": p_len - 1,
        "control_vector": cv_spec,
    }
    if img_descs:
        rpc_req["images"] = img_descs
    res = client.rpc(rpc_req, timeout=600.0)
    if res.get("error"):
        raise RuntimeError(str(res["error"]))
    positions = res.get("positions") or []
    content_entries: list[dict[str, Any]] = []
    for pos_obj, tid in zip(positions, scored_token_ids):
        top_ids = [int(x) for x in (pos_obj.get("top_k_ids") or [])]
        top_lps = [float(x) for x in (pos_obj.get("top_k_logprobs") or [])]
        tok_lp = float(pos_obj.get("token_logprob", 0.0))
        content_entries.append(_build_chat_token_logprob(tokenizer, tid, tok_lp, top_ids, top_lps, top_k))
    return {"content": content_entries}


def build_completion_logprobs_for_tokens(
    client: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    gen_ids: list[int],
    *,
    top_k: int,
    cv_spec: str,
) -> dict[str, Any]:
    """Score generated token IDs into OpenAI legacy `/v1/completions` `choices[0].logprobs`."""
    if not gen_ids:
        return {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}

    p_len = len(prompt_ids)
    full_ids = list(prompt_ids) + list(gen_ids)
    scored_positions = [p_len - 1 + i for i in range(len(gen_ids))]
    scored_token_ids = [int(t) for t in gen_ids]

    res = client.rpc(
        {
            "op": "diag_logprobs",
            "full_ids": full_ids,
            "prompt_len": p_len,
            "scored_positions": scored_positions,
            "scored_token_ids": scored_token_ids,
            "top_k": max(1, int(top_k)),
            "target_token_ids": [],
            "gate_pos": p_len - 1,
            "steer_from_pos": p_len - 1,
            "control_vector": cv_spec,
        },
        timeout=600.0,
    )
    if res.get("error"):
        raise RuntimeError(str(res["error"]))
    positions = res.get("positions") or []

    tokens_out: list[str] = []
    token_lps_out: list[float] = []
    top_lps_out: list[dict[str, float]] = []
    offsets_out: list[int] = []
    offset = 0
    for pos_obj, tid in zip(positions, scored_token_ids):
        tok_str, _ = _decode_single_token(tokenizer, tid)
        tokens_out.append(tok_str)
        token_lps_out.append(float(pos_obj.get("token_logprob", 0.0)))
        offsets_out.append(offset)
        offset += len(tok_str)
        top_ids = [int(x) for x in (pos_obj.get("top_k_ids") or [])]
        top_lps = [float(x) for x in (pos_obj.get("top_k_logprobs") or [])]
        top_map: dict[str, float] = {}
        for ktid, klp in list(zip(top_ids, top_lps))[: max(0, top_k)]:
            ks, _ = _decode_single_token(tokenizer, int(ktid))
            if ks not in top_map:
                top_map[ks] = float(klp)
        top_lps_out.append(top_map)
    return {
        "tokens": tokens_out,
        "token_logprobs": token_lps_out,
        "top_logprobs": top_lps_out,
        "text_offset": offsets_out,
    }
