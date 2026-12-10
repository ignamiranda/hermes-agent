"""Token and character budgeting for a message and a turn, plus the replay keys the wire still
carries and the request text a fallback summary restates."""

from __future__ import annotations

import importlib
import json
import re
from typing import Any

from agent.compression_marker import (
    elide,
)
from agent.model_metadata import (
    estimate_tokens_rough,
)
from agent.redact import redact_derived_text
from agent.replayed_reasoning import (
    codex_reasoning_replay_tokens,
    strip_opaque_replay_items,
)
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _content_text_for_contains,
)


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


def _redact_compaction_text(text: Any) -> str:
    """Redact text that crosses a compaction summary boundary (strict mode).
    ``force=True`` overrides ``security.redact_secrets: false``; URL credentials are redacted too, since
    summaries persist and re-enter every later prompt."""
    return redact_derived_text(text)


def _dedupe_append(items: list[str], value: str, *, limit: int) -> None:
    value = value.strip()
    if value and value not in items and len(items) < limit:
        items.append(value)


def _tc_get(obj: Any, key: str, default: Any = "") -> Any:
    """Field of a dict- or object-shaped tool call (or its ``function`` sub-object)."""
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _extract_tool_call_name_and_args(tool_call: Any) -> tuple[str, str]:
    """Return a best-effort ``(name, arguments)`` pair for dict/object tool calls."""
    fn = _tc_get(tool_call, "function") or {}
    return str(_tc_get(fn, "name") or "unknown"), str(_tc_get(fn, "arguments") or "")


def _tool_calls_by_id(messages: list[dict[str, Any]]) -> dict[str, tuple]:
    """Map ``tool_call_id -> (tool_name, raw_arguments)`` over every assistant tool call."""
    out: dict[str, tuple] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = _tc_get(tc, "function", {})
            out[_tc_get(tc, "id") or ""] = (_tc_get(fn, "name", "unknown"), _tc_get(fn, "arguments"))
    return out


def _collect_path_mentions(text: str, relevant_files: list[str], *, limit: int = 12) -> None:
    for match in _cc()._PATH_MENTION_RE.findall(text):
        _dedupe_append(relevant_files, match.rstrip(".,:;"), limit=limit)


def _collect_paths_from_jsonish(obj: Any, relevant_files: list[str]) -> None:
    """Harvest path-like values (known keys + inline mentions) from parsed tool arguments."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in {"path", "workdir", "file_path", "output_path"} and isinstance(val, str):
                _dedupe_append(relevant_files, val, limit=12)
            _collect_paths_from_jsonish(val, relevant_files)
    elif isinstance(obj, list):
        for val in obj:
            _collect_paths_from_jsonish(val, relevant_files)
    elif isinstance(obj, str):
        _collect_path_mentions(obj, relevant_files)


def _compact_fallback_turn(value: Any) -> str:
    """One-line, redacted, length-capped rendering of a turn's content for the static fallback."""
    text = _redact_compaction_text(_content_text_for_contains(value))
    text = re.sub(r"\bgh[pousr]_[A-Za-z0-9_]{8,}\b", "[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = elide(text, _cc()._FALLBACK_TURN_MAX_CHARS)
    return re.sub(r"\bgh[pousr]_[A-Za-z0-9_.-]+", "[REDACTED]", text)


def _bullets(items: list[str], limit: int = 8) -> str:
    """Markdown bullets of the first ``limit`` distinct non-blank items, or ``None.``."""
    unique = [item for item in dict.fromkeys(item.strip() for item in items) if item][:limit]
    return "\n".join(f"- {item}" for item in unique) if unique else "None."


def _content_length_for_budget(raw_content: Any) -> int:
    """Effective char-length of message content for budgeting: text by length plus the learned
    per-image price (``agent.image_token_cost``, same figure the trigger estimator uses) per image."""
    if isinstance(raw_content, str):
        return len(raw_content)
    if not isinstance(raw_content, list):
        return len(str(raw_content or ""))
    from agent.image_token_cost import current_image_token_cost

    image_chars = current_image_token_cost() * _cc()._CHARS_PER_TOKEN
    # Any text-bearing part counts its text; image_url payload size is irrelevant.
    return sum(
        (image_chars if _cc()._is_image_part(p) else len(p.get("text", "") or "")) if isinstance(p, dict) else len(str(p))
        for p in raw_content
    )


def _serialized_length_for_budget(value: Any) -> int:
    """Return a stable char-length for non-content replay/metadata fields."""
    if isinstance(value, str) or value is None:
        return len(value or "")
    try:
        return len(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return len(str(value))


# Replay/metadata fields invisible to content/tool_calls accounting but shipped
# on the wire. ``reasoning_details`` is handled by _reasoning_details_text_chars.
_REPLAY_BUDGET_KEYS = "reasoning", "reasoning_content", "codex_reasoning_items", "codex_message_items"


# Keys replayed on EVERY retained assistant turn: Codex items ride every request and message items are needed
# for prefix-cache continuity. Generic thinking keys ship for the newest turn only elsewhere (Anthropic strips
# older, Bedrock never replays, strict chat-completions reject or pad the field); charging them everywhere overcut.
_ALWAYS_REPLAYED_BUDGET_KEYS = "codex_reasoning_items", "codex_message_items"


_NEWEST_TURN_ONLY_BUDGET_KEYS = "reasoning", "reasoning_content"


# Sidecars whose shadowed compaction checkpoints are dropped from stale turns.
_STALE_REPLAY_PRUNE_KEYS = "codex_reasoning_items",


def _reasoning_details_text_chars(value: Any) -> int:
    """Thinking-text chars inside a ``reasoning_details`` envelope (never the signed/base64 envelope blobs)."""
    if isinstance(value, str):
        return len(value)
    parts = [value] if isinstance(value, dict) else value if isinstance(value, list) else []
    return sum(
        len(part) if isinstance(part, str)
        else sum(len(t) for t in (part.get(k) for k in ("thinking", "text", "summary")) if isinstance(t, str))
        if isinstance(part, dict) else 0
        for part in parts
    )


def _estimate_msg_budget_tokens(msg: dict, charge_stale_thinking: bool = True) -> int:
    """Token estimate for one message in the tail-protection budget walks.
    Counts content, the full ``tool_call`` envelope (arguments-only undercounted parallel-call turns by 2-15x),
    and always-replayed provider fields. Always-replayed fields are charged because the preflight estimator sees
    the full shape; a mismatched size class protects blob-heavy rows as "small" and compaction re-fires.
    ``charge_stale_thinking=False`` skips newest-turn-only thinking keys. Accounting only; never mutates."""
    # Charge the wire substitute, not both it and the clean display content.
    sidecar = msg.get("api_content")
    content = sidecar if isinstance(sidecar, str) and sidecar and msg.get("role") in ("user", "assistant") else msg.get("content") or ""
    text_tokens = estimate_tokens_rough(content) if isinstance(content, str) else _content_length_for_budget(content) // _cc()._CHARS_PER_TOKEN
    tokens = text_tokens + 10  # +10 for role/key overhead
    tokens += sum(estimate_tokens_rough(str(tc)) for tc in msg.get("tool_calls") or [] if isinstance(tc, dict))
    for key in _ALWAYS_REPLAYED_BUDGET_KEYS:  # ciphertext priced by provider count, never bytes (#125920)
        tokens += _serialized_length_for_budget(strip_opaque_replay_items(msg.get(key))) // _cc()._CHARS_PER_TOKEN
    tokens += codex_reasoning_replay_tokens(msg)
    if not charge_stale_thinking:
        return tokens
    # Wire ships at most ONE generic thinking key (reasoning_content wins);
    # charging both double-counts on echo-back providers.
    _rc = msg.get("reasoning_content")
    _skip_reasoning_dup = isinstance(_rc, str) and bool(_rc.strip())
    for key in _NEWEST_TURN_ONLY_BUDGET_KEYS:
        if key == "reasoning" and _skip_reasoning_dup:
            continue
        tokens += _serialized_length_for_budget(msg.get(key)) // _cc()._CHARS_PER_TOKEN
    # Charge only thinking TEXT, never the signed/base64 envelope; skip when the
    # same text already rides in reasoning/reasoning_content.
    # When the same thinking text already rides in ``reasoning``/``reasoning_content`` (measured
    # byte-identical on Anthropic-wire sessions), skip it here entirely so the prose is not charged twice on
    # top of the envelope exclusion. See #73298.
    if not (msg.get("reasoning") or msg.get("reasoning_content")):
        tokens += _reasoning_details_text_chars(msg.get("reasoning_details")) // _cc()._CHARS_PER_TOKEN
    return tokens


def _last_index_with_role(messages: list[dict[str, Any]], role: str) -> int:
    """Index of the newest dict message with ``role``, or -1."""
    return max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == role), default=-1)


def _last_assistant_index(messages: list[dict[str, Any]]) -> int:
    """Newest assistant message index, or -1 (the one turn whose thinking may replay; see ``_NEWEST_TURN_ONLY_BUDGET_KEYS``)."""
    return _last_index_with_role(messages, "assistant")


def _pending_tool_round(messages: list[dict[str, Any]]) -> range:
    """Indices of the tool results the transcript ends with — a round the model has not answered yet; empty when
    the round already has an assistant answer.

    The model answers a tool result by emitting the NEXT assistant message, so rows that landed after the round
    without being one do not settle it: a /steer (delivered after the newest tool result, and two can land in one
    iteration), a background-process notice delivered as a user row, a prompt queued behind the turn. Those rows
    are walked over, and the round is reported pending while no assistant row follows it (#137105)."""
    end = len(messages)
    # Walk back over the rows appended after the round that are not the model's answer to it.
    while end and messages[end - 1].get("role") not in ("assistant", "tool"):
        end -= 1
    start = end
    while start > 0 and messages[start - 1].get("role") == "tool":
        start -= 1
    return range(start, end)


# Gateway reply pointer prepended to a user turn (gateway/run_inbound.py
# ``_prepend_inbound_reply_context``), optionally behind the Discord triggering note.
# Non-greedy: a quote that itself contains the closing delimiter is only partly
# stripped, which over-counts the request and keeps the conservative anchor.
_GATEWAY_REPLY_POINTER_RE = re.compile(
    r'\A(?:\[Triggering message id: [^\n]*\]\n\n)?'
    r'\[Replying to(?: your previous message| an earlier scheduled cron delivery \([^)\n]*\))?: ".*?"\]\n\n',
    re.DOTALL,
)


def _restated_request_text(content: Any) -> str:
    """A user turn's text, stripped, after the last in-flight replay header if present.

    A request restated by an earlier compaction carries the replay header (and possibly the
    old summary) before it; the text after the last header is the request itself, so a task
    that survives several cycles never stacks headers or drags an old summary along.
    """
    text = _content_text_for_contains(content).strip()
    if _INFLIGHT_TASK_REPLAY_HEADER in text:
        text = text.rsplit(_INFLIGHT_TASK_REPLAY_HEADER, 1)[1].strip()
    return text


def _request_text_as_typed(content: Any) -> str:
    """The request a user turn carries, byte for byte: what follows the last in-flight replay frame and the
    newline that ends it. A re-statement repeats it verbatim, so the one transcript row showing it (#131104)
    keeps the user's indentation and trailing text."""
    text = _content_text_for_contains(content)
    if _INFLIGHT_TASK_REPLAY_HEADER in text:
        text = text.rsplit(_INFLIGHT_TASK_REPLAY_HEADER, 1)[1].removeprefix("\n")
    return text


def _authored_request_text(content: Any) -> str:
    """Text the user wrote in a turn, without the gateway's reply-to pointer.

    The pointer quotes another message verbatim; it disambiguates which message is being
    answered but is not part of the request, so it must not count toward request size.
    """
    return _GATEWAY_REPLY_POINTER_RE.sub("", _restated_request_text(content), count=1).strip()


def _is_text_only_content(content: Any) -> bool:
    """Whether the active request can be restated without losing a content part."""
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, str)
        or (
            isinstance(part, dict)
            and part.get("type") in {"text", "input_text"}
            and isinstance(part.get("text"), str)
        )
        for part in content
    )


def _append_text_to_content(content: Any, text: str, *, prepend: bool = False) -> Any:
    """Append or prepend plain text to message content (string or multimodal list)."""
    if content is None:
        return text
    if isinstance(content, list):
        text_block = {"type": "text", "text": text}
        return [text_block, *content] if prepend else [*content, text_block]
    rendered = content if isinstance(content, str) else str(content)
    return text + rendered if prepend else rendered + text
