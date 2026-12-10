"""Reading and classifying summary content: prefixes, provenance, blank/actionable user turns and
the historical-task snapshot."""

from __future__ import annotations

import importlib
import re
from typing import Any, Optional

from agent.compression_marker import (
    elide,
)
from agent.context_compressor.mixin_surface import CompressorSurface
from session_rules import turns as _turns
from session_rules.turns import (
    _BACKGROUND_PROCESS_NOTIFICATION_PREFIX,
    _HANDOFF_MARKER_PREFIX,
    _HISTORICAL_SUMMARY_PREFIXES,
    _HISTORICAL_TASK_SECTION_RE,
    _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    _content_text_for_contains,
)
from tools.results import strip_archive_list
from tools.todo_tool import TODO_INJECTION_HEADER


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionContentMixin(CompressorSurface):
    @staticmethod
    def _strip_summary_prefix(summary: str) -> str:
        """Return the summary body without the current, legacy, or any historical prefix."""
        text = (summary or "").strip()
        # Drop merged prior-tail content up to the delimiter so it never leaks into the next prompt.
        if _MERGED_SUMMARY_DELIMITER in text:
            text = text.split(_MERGED_SUMMARY_DELIMITER, 1)[1].strip()
        # Exact prefixes first; the bare marker last catches an adopted paraphrased echo (#132934).
        for prefix in (_cc().SUMMARY_PREFIX, _cc().LEGACY_SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES, _HANDOFF_MARKER_PREFIX):
            if text.startswith(prefix):
                text = text[len(prefix):].lstrip()
                break
        # Strip the end marker (re-appended on insertion); forced merged summaries may keep
        # live tail content after it, so truncate at the marker wherever it sits.
        marker_idx = text.find(_SUMMARY_END_MARKER)
        if marker_idx >= 0:
            text = text[:marker_idx].rstrip()
        return text

    @classmethod
    def _with_summary_prefix(cls, summary: str) -> str:
        """Normalize summary text to the current compaction handoff format."""
        text = cls._strip_summary_prefix(summary)
        return f"{_cc().SUMMARY_PREFIX}\n{text}" if text else _cc().SUMMARY_PREFIX

    @staticmethod
    def _starts_with_summary_prefix(text: str, paraphrased: bool = False) -> bool:
        """Return True if *text* begins with any known handoff prefix (or, when *paraphrased*, a paraphrased handoff head)."""
        return _turns._starts_with_summary_prefix(text, paraphrased)

    @classmethod
    def classify_summary_content(cls, content: Any, paraphrased: bool = False) -> Optional[str]:
        """Classify how *content* relates to a compaction summary.
        Returns ``"standalone"`` (whole message is a handoff), ``"merged"`` (preserved content +
        delimiter + summary body), or None. *paraphrased* enables the marker+vocabulary fallback;
        pass it only for rows known to be model output (a user may paste the marker)."""
        return _turns.classify_summary_content(content, paraphrased)

    @classmethod
    def _is_context_summary_content(cls, content: Any, paraphrased: bool = False) -> bool:
        return _turns._is_context_summary_content(content, paraphrased)

    @staticmethod
    def _has_compressed_summary_metadata(message: Any) -> bool:
        """Return True if *message* carries the in-process compressed-summary flag."""
        return _turns._has_compressed_summary_metadata(message)

    @classmethod
    def _transcript_has_real_user_turn(cls, messages: list[dict[str, Any]]) -> bool:
        """Return whether *messages* contain a user-authored (not synthetic summary) turn."""
        return any(
            isinstance(m, dict) and m.get("role") == "user" and not cls._is_synthetic_compression_user_turn(m)
            for m in messages
        )

    @classmethod
    def _is_synthetic_compression_user_turn(cls, message: Any) -> bool:
        """Recognize internal user-role rows by content marker (SessionDB drops metadata)."""
        if not isinstance(message, dict) or message.get("role") != "user":
            return False
        if cls._is_context_summary_message(message):
            return True
        text = _content_text_for_contains(message.get("content")).strip()
        # Recovery nudges are scaffolding, not human turns; lazy import avoids an import cycle.
        from agent.conversation_loop import (
            _CODEX_ACK_CONTINUATION_NUDGE,
            _CODEX_INCOMPLETE_NUDGE,
            _DEGENERATE_FINAL_NUDGE,
            _DROPPED_TOOLCALL_NUDGE_CONTENT,
            _EMPTY_TOOL_RESPONSE_NUDGE,
            _LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
            _LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX,
            _LENGTH_CONTINUATION_NETWORK_STUB,
            _LENGTH_CONTINUATION_OUTPUT_LIMIT,
        )
        return text in {
            _cc().COMPRESSION_CONTINUATION_USER_CONTENT, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
            _cc().MAX_ITERATIONS_SUMMARY_REQUEST, _CODEX_INCOMPLETE_NUDGE, _CODEX_ACK_CONTINUATION_NUDGE,
            _DEGENERATE_FINAL_NUDGE, _DROPPED_TOOLCALL_NUDGE_CONTENT, _EMPTY_TOOL_RESPONSE_NUDGE,
            _LENGTH_CONTINUATION_NETWORK_STUB, _LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
            _LENGTH_CONTINUATION_OUTPUT_LIMIT,
        } or text.startswith((
            _BACKGROUND_PROCESS_NOTIFICATION_PREFIX, TODO_INJECTION_HEADER + "\n", _LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX,
        ))

    @staticmethod
    def _validate_summary_user_provenance(summary: str, has_user_turn: bool) -> None:
        """Reject user attribution when the source transcript has no user."""
        if has_user_turn:
            return
        match = _HISTORICAL_TASK_SECTION_RE.search(summary)
        task_snapshot = match.group(0).split("\n", 1)[-1].strip() if match else ""
        # The "User asked:" scan can false-positive on quoted tool output; acceptable, since
        # the RuntimeError only costs one retry on the existing fallback path.
        if task_snapshot != _cc()._NO_USER_TASK_SENTINEL or re.search(r"\bUser\s+asked\s*:", summary, re.IGNORECASE):
            raise RuntimeError(
                "Context compression summary invented user attribution for a session with no user-authored turns",
            )

    @classmethod
    def _is_context_summary_message(cls, message: Any) -> bool:
        """Return True for summary handoff messages by metadata or content."""
        return _turns._is_context_summary_message(message)

    @classmethod
    def _is_blank_user_turn(cls, message: Any) -> bool:
        """Return whether *message* is an empty, non-summary user-role echo."""
        return _turns._is_blank_user_turn(message)

    @classmethod
    def _is_actionable_user_turn(cls, message: Any) -> bool:
        """Return whether *message* contains user input worth anchoring."""
        return _turns._is_actionable_user_turn(message)

    @classmethod
    def _blank_echo_indices_after(cls, messages: list[dict[str, Any]], user_idx: int) -> set[int]:
        """Return contiguous blank echoes after a user event; removable only if an assistant follows."""
        if user_idx < 0:
            return set()
        idx = user_idx + 1
        while idx < len(messages) and cls._is_blank_user_turn(messages[idx]):
            idx += 1
        if idx == user_idx + 1 or idx >= len(messages) or messages[idx].get("role") != "assistant":
            return set()
        return set(range(user_idx + 1, idx))

    @classmethod
    def _derive_auto_focus_topic(cls, messages: list[dict[str, Any]]) -> Optional[str]:
        """Infer a compact focus hint from the most recent real user turns."""
        candidates: list[str] = []
        for msg in reversed(messages):
            # display_kind notices are operational traffic, not user intent.
            if msg.get("role") != "user" or cls._is_synthetic_compression_user_turn(msg) or msg.get("display_kind"):
                continue
            text = _cc()._redact_compaction_text(_cc()._typed_user_text(_content_text_for_contains(msg.get("content"))).strip())
            if not text:
                continue
            text = " ".join(text.split())
            if len(text) > _cc()._AUTO_FOCUS_TURN_MAX_CHARS:
                text = text[: _cc()._AUTO_FOCUS_TURN_MAX_CHARS - 1].rstrip() + "…"
            candidates.append(text)
            if len(candidates) >= _cc()._AUTO_FOCUS_MAX_TURNS:
                break
        if not candidates:
            return None
        candidates.reverse()
        focus = "Recent user focus:\n" + "\n".join(f"- {item}" for item in candidates)
        if len(focus) > _cc()._AUTO_FOCUS_MAX_CHARS:
            focus = focus[: _cc()._AUTO_FOCUS_MAX_CHARS - 1].rstrip() + "…"
        return focus

    @classmethod
    def _latest_user_task_snapshot(cls, messages: list[dict[str, Any]]) -> Optional[str]:
        """Return a deterministic task-snapshot line from the newest real user turn.
        The summarizer must not invent the active-task anchor from a prompt example or a stale prior
        summary; this grounds it in the exact compacted turns."""
        # Reuse the runtime's real-user predicate so scaffolding rows can never anchor.
        from agent.conversation_compression import _is_real_user_message
        for msg in reversed(messages):
            if msg.get("role") != "user" or not _is_real_user_message(msg):
                continue
            text = _cc()._redact_compaction_text(_cc()._typed_user_text(_content_text_for_contains(msg.get("content"))).strip())
            if not text:
                continue
            if len(text) > _cc()._ACTIVE_TASK_MAX_CHARS:
                # Past the cap, drop a gateway reply quote first so elision cannot keep the quote
                # and cut the request.
                text = _cc()._redact_compaction_text(_cc()._authored_request_text(msg.get("content"))) or text
            text = re.sub(r"\s+", " ", text)
            # Elide AFTER repr: repr would escape the marker's "Hermes's" and hide a copy from the
            # guard. Authored text within the cap stays whole; a longer request split out of an
            # oversized turn is restated verbatim by _reappend_inflight_user_task, not by this snapshot.
            text = repr(text) if len(text) <= _cc()._ACTIVE_TASK_MAX_CHARS else elide(repr(text), _cc()._ACTIVE_TASK_MAX_CHARS)
            return (
                f"User asked (deterministic, from compacted turns): {text}\n"
                "Historical only; newer protected-tail messages after this summary win."
            )
        return None

    @classmethod
    def _ground_historical_task_snapshot(cls, summary: str, messages: list[dict[str, Any]]) -> str:
        """Force the task snapshot section to match a real user turn when possible."""
        snapshot = cls._latest_user_task_snapshot(messages)
        if not snapshot:
            return summary

        body = cls._strip_summary_prefix(summary)
        # Keep the trailing blank line: re.sub eats it, and a glued "## " heading breaks
        # this regex on the next compaction (deleting every following section).
        replacement = f"{_cc().HISTORICAL_TASK_HEADING}\n{snapshot}\n\n"
        if _HISTORICAL_TASK_SECTION_RE.search(body):
            # Replace the first task section and drop every later one: a summarizer that emits both the
            # canonical heading and the legacy alias would otherwise leave a second, undisclaimed task section.
            seen = False

            def _collapse(_m: re.Match) -> str:
                nonlocal seen
                if seen:
                    return ""
                seen = True
                return replacement

            return _HISTORICAL_TASK_SECTION_RE.sub(_collapse, body).strip()
        return f"{replacement}{body}".strip()

    @classmethod
    def _find_context_summaries(cls, messages: list[dict[str, Any]], start: int, end: int) -> list[tuple[int, str]]:
        """Find handoff summaries inside a compression window."""
        n = len(messages)
        # Clamp: callers may pass end = len(messages)+1.
        # Defensive: clamp bounds so a caller passing an out-of-range end (e.g. tail-cut returning
        # len(messages)+1 when head_end >= n) cannot trigger IndexError. (#75588)
        start = max(0, min(start, n))
        end = max(start, min(end, n))
        return [  # an earlier archive list is not summary text: it must not seed the next summarizer
            (idx, strip_archive_list(cls._strip_summary_prefix(_content_text_for_contains(messages[idx].get("content")))))
            for idx in range(start, end) if cls._is_context_summary_message(messages[idx])
        ]

    @classmethod
    def _find_latest_context_summary(
        cls, messages: list[dict[str, Any]], start: int, end: int,
    ) -> tuple[Optional[int], str]:
        """Find the newest handoff summary inside a compression window."""
        summaries = cls._find_context_summaries(messages, start, end)
        return summaries[-1] if summaries else (None, "")

    @classmethod
    def _strip_context_summary_handoff_message(cls, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Drop stale handoff data while preserving merged prior-tail content.
        Returns a copy for non-handoff rows, the unwrapped prior-tail content for merged handoffs
        (delimiter form, or legacy end-marker form), and ``None`` for standalone ones."""
        return _turns._strip_context_summary_handoff_message(message)
