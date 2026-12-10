"""The compress run itself: head/tail assembly, summary placement, finalization and the
``compress`` entry point."""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent.context_compressor.mixin_surface import CompressorSurface
from agent.context_compressor_tail import (
    with_skill_safety_rule,
)
from agent.context_compressor_window import summary_view
from agent.message_metadata import data_use_requirement, stamp_data_use
from agent.model_metadata import (
    estimate_messages_tokens_rough,
)
from session_rules.turns import (
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    _content_text_for_contains,
    carry_summary_into_replay_sidecars,
)

if TYPE_CHECKING:
    from agent.context_compressor.transcript import _HandoffScan

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionOrchestrateMixin(CompressorSurface):
    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        """True if a non-empty middle region exists (lets the gateway ``/compress`` guard skip the LLM call)."""
        compress_start = self._align_boundary_forward(messages, self._protect_head_size(messages))
        compress_end = self._find_tail_cut_by_tokens(messages, compress_start)
        return compress_start < compress_end

    def _scan_window_handoffs(
        self, messages: list[dict[str, Any]], compress_start: int, compress_end: int,
        turns_to_summarize: list[dict[str, Any]],
    ) -> _HandoffScan:
        """Rehydrate ``_previous_summary`` / user-turn provenance from in-transcript handoffs.
        Handoff rows are removed from the summarizer window (merged handoffs unwrap to their prior-tail
        content) and ``tail_start`` advances past a handoff beyond the window. The pre-scan state is
        captured so an aborted attempt can roll the mutation back (#57835)."""
        scan = _cc()._HandoffScan(
            turns_to_summarize=turns_to_summarize, summary_indices=set(), tail_start=compress_end,
            # Snapshot so an aborted attempt can roll back the self-heal mutation (#57835).
            previous_summary_before=self._previous_summary,
            has_user_turn_before=getattr(self, "_summary_has_user_turn", None),
        )
        # Always scan the full transcript for handoffs: a narrow scan could hide a same-session
        # handoff and wrongly trigger the cross-session discard (#57835, #83248).
        summary_search_start = 1 if messages and messages[0].get("role") == "system" else 0
        summary_hits = self._find_context_summaries(messages, summary_search_start, len(messages))
        real_user_present = self._transcript_has_real_user_turn(messages)
        if not summary_hits:
            # No handoff anywhere but _previous_summary is set: it came from another session —
            # discard. Never decide this from a compress_end-bounded miss (#83248).
            if self._previous_summary:
                self._previous_summary = None
            self._summary_has_user_turn = real_user_present
            return scan

        summary_idx, summary_body = summary_hits[-1]
        if not self._previous_summary:
            self._previous_summary = "\n\n".join(body for _, body in summary_hits if body) or self._previous_summary
        # Zero-user provenance (#64650) rides on the newest handoff hit.
        provenance = messages[summary_idx].get(_cc().COMPRESSED_SUMMARY_HAS_USER_TURN_KEY)
        if real_user_present:
            self._summary_has_user_turn = True
        elif isinstance(provenance, bool):
            self._summary_has_user_turn = provenance
        elif self._summary_has_user_turn is None:
            # Legacy handoffs lack provenance: assume a user turn unless the exact no-user sentinel is present.
            self._summary_has_user_turn = not (summary_body and _cc()._NO_USER_TASK_SENTINEL in summary_body)
        scan.summary_indices = {idx for idx, _ in summary_hits}

        # Summary rows are excluded from summarizer input, but a merged handoff carries genuine
        # prior-tail user content — unwrap it into the window (#47274); standalone ones drop (None).
        # The newest hit (summary_idx) may itself be a merged handoff — recover its prior tail too.
        def _window_row(idx: int, msg: dict[str, Any]):
            if idx not in scan.summary_indices:
                return msg
            return self._strip_context_summary_handoff_message(_cc()._fresh_compaction_message_copy(msg))

        window = [_window_row(idx, msg) for idx, msg in enumerate(messages[compress_start:summary_idx], start=compress_start)]
        window.append(_window_row(summary_idx, messages[summary_idx]))
        scan.turns_to_summarize = [row for row in window if row is not None] + messages[summary_idx + 1:compress_end]
        if summary_idx >= compress_end:
            scan.tail_start = summary_idx + 1
        return scan

    def _begin_compress_attempt(self, current_tokens: Optional[int], force: bool) -> dict[str, Any]:
        """Reset per-call result state (callers read it after compress()) and open telemetry."""
        self._last_summary_dropped_count = 0
        self._last_summary_fallback_used = False
        self._last_feasibility_skip = False
        self._last_summary_error = None
        self._last_aux_model_failure_error = None
        self._last_aux_model_failure_model = None
        self._last_compress_aborted = False
        self._last_compress_refused_would_grow = False
        self._last_summary_overload_degraded = False
        self._last_compression_made_progress = False
        # Do NOT reset the *_failure flags: the cooldown early-return doesn't re-assert them, so a
        # reset would fall through to the destructive static fallback (#29559). Success clears them.
        telemetry = self._begin_compression_telemetry(current_tokens=current_tokens)
        telemetry["chunk_count"] = 0
        # Manual /compress bypasses the failure cooldown and the structural no-op backoff (#93022).
        if force:
            self._clear_compression_failure_cooldown()
            self._structural_no_op_backoff_until = 0.0
        return telemetry

    def _structural_no_op_result(self, telemetry: dict[str, Any], failure_class: str, reason: str,
                                 n_messages: int = 0) -> None:
        """Nothing eligible to compress: transient backoff (#93022), never an ineffectiveness strike."""
        telemetry["failure_class"] = failure_class
        self._last_compression_savings_pct = 0.0
        self._record_structural_no_op(reason, n_messages)

    def lift_structural_backoff_if_grown(self, n_messages: int) -> None:
        """A structural no-op said "nothing eligible among N messages"; more messages is new evidence."""
        if self._structural_no_op_backoff_until and n_messages > getattr(self, "_structural_no_op_len", 0):
            self._structural_no_op_backoff_until = 0.0

    def _drop_blank_echoes(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove blank platform echoes trailing the latest actionable user turn."""
        blank = self._blank_echo_indices_after(messages, self._find_last_user_message_idx(messages, 0))
        return [m for idx, m in enumerate(messages) if idx not in blank] if blank else messages

    def _log_compression_start(
        self, display_tokens: int, compress_start: int, compress_end: int, n_turns: int, tail_msgs: int,
    ) -> None:
        logger.info(
            "Context compression triggered (%d tokens >= %d threshold)", display_tokens, self.threshold_tokens,
        )
        logger.info(
            "Model context limit: %d tokens (%.0f%% = %d)",
            self.context_length, self.threshold_percent * 100, self.threshold_tokens,
        )
        logger.info(
            "Summarizing turns %d-%d (%d turns), protecting %d head + %d tail messages",
            compress_start + 1, compress_end, n_turns, compress_start, tail_msgs,
        )

    def _abort_on_summary_failure(
        self, telemetry: dict[str, Any], n_skipped: int, previous_summary_before_scan: Optional[str],
    ) -> bool:
        """Abort (messages unchanged) on a terminal failure or when configured to; True when aborted.
        Access/quota, network, truncated and empty-content failures ALWAYS abort (#29559); an overload
        aborts only until the sustained-overload escalation (#123167); otherwise
        ``abort_on_summary_failure`` decides between abort and the static fallback."""
        terminal_failure = next(
            ((failure_class, message) for flag, failure_class, message in _cc()._TERMINAL_SUMMARY_FAILURES if getattr(self, flag)),
            None,
        )
        if terminal_failure is None and not self.abort_on_summary_failure:
            return False
        self._last_summary_dropped_count = 0  # nothing actually dropped
        self._last_summary_fallback_used = False
        self._last_compress_aborted = True
        failure_class, message = terminal_failure or (
            "summary_generation_aborted",
            "Summary generation failed — aborting compression (compression.abort_on_summary_failure=true). "
            "%d message(s) preserved unchanged. Conversation is frozen until the next /compress or /new.",
        )
        telemetry["failure_class"] = failure_class
        # Roll back the self-heal rehydration so the aborted attempt is a true no-op (#57835). Only the
        # attempt still owning summary work may roll back: a detached stale attempt (reachable here via
        # the deterministic summary pin) must not revert the fallback's _previous_summary.
        from agent.conversation_compression import _caller_attempt_is_current

        if _caller_attempt_is_current(self):
            self._previous_summary = previous_summary_before_scan
        if not self.quiet_mode:
            logger.warning(message, n_skipped)
        return True

    _COMPRESSION_NOTE = "[Note: Some earlier conversation turns have been compacted into a handoff summary to preserve context space. The current session state may still reflect earlier work, so build on that summary and state rather than re-doing work. Your persistent memory (MEMORY.md, USER.md) remains fully authoritative regardless of compaction.]"

    def _assemble_head(self, messages: list[dict[str, Any]], compress_start: int) -> list[dict[str, Any]]:
        """Protected head with the compaction note on the system prompt and stale handoffs stripped."""
        compressed = []
        for i in range(compress_start):
            # Head handoff already lives in _previous_summary: strip it (standalone dropped, merged
            # keeps prior-tail text). Merged rows hold real user text — never blanket-skip.
            msg = _cc()._fresh_compaction_message_copy(messages[i])
            if i == 0 and msg.get("role") == "system":
                existing = msg.get("content")
                if self._COMPRESSION_NOTE not in _content_text_for_contains(existing):
                    sep = "\n\n" if isinstance(existing, str) and existing else ""
                    msg["content"] = _cc()._append_text_to_content(existing, sep + self._COMPRESSION_NOTE)
            stripped = self._strip_context_summary_handoff_message(msg)
            if stripped is not None:
                compressed.append(stripped)
        return compressed

    def _fallback_summary_for_window(
        self, telemetry: dict[str, Any], turns_to_summarize: list[dict[str, Any]],
        n_dropped: int, feasibility_skip: bool,
    ) -> str:
        """Deterministic fallback so the model gets recoverable continuity anchors."""
        if not self.quiet_mode and feasibility_skip:
            logger.info("Pre-LLM summary skip — inserting deterministic fallback context summary")
        elif not self.quiet_mode:
            logger.warning("Summary generation failed — inserting deterministic fallback context summary")
        self._last_summary_dropped_count = n_dropped
        self._last_summary_fallback_used = True
        telemetry["fallback_used"] = True
        # Feasibility skip is deliberate, not aux-model breakage — keep the telemetry class distinct.
        # An escalated overload outranks the aux->main retry's earlier aux_model_fallback label.
        telemetry["failure_class"] = "summary_overload_degraded" if self._last_summary_overload_degraded else (
            telemetry.get("failure_class") or ("feasibility_skip" if feasibility_skip else "summary_generation_failed")
        )
        summary = self._build_static_fallback_summary(
            turns_to_summarize,
            # A stale error from an earlier failure must not be embedded in a feasibility-skip fallback.
            reason=None if feasibility_skip else self._last_summary_error,
        )
        # The fallback row replaces the older handoff in the transcript, and the next compaction drops
        # handoff rows from its window as "already folded into _previous_summary". Publish it like a
        # real summary so its anchors reach the next summarizer instead of the stale in-memory one.
        self._previous_summary = self._strip_summary_prefix(summary)
        return summary

    def _assemble_tail(
        self, messages: list[dict[str, Any]], compress_end: int, tail_start: int, summary_indices: set,
    ) -> list[dict[str, Any]]:
        """Protected tail with already-folded handoff rows dropped and merged handoffs unwrapped."""
        tail_messages: list[dict[str, Any]] = []
        # Start at tail_start, not compress_end: the rehydration scan may have advanced it (#57835).
        for i in range(max(compress_end, tail_start), len(messages)):
            if i in summary_indices and i >= tail_start:
                continue  # already folded into _previous_summary; don't re-emit
            stripped = self._strip_context_summary_handoff_message(_cc()._fresh_compaction_message_copy(messages[i]))
            if stripped is not None:
                tail_messages.append(stripped)
        return tail_messages

    @staticmethod
    def _summary_placement(
        compressed: list[dict[str, Any]], tail_messages: list[dict[str, Any]], compress_start: int,
    ) -> tuple[str, bool, bool, Optional[int]]:
        """Pick the summary row's role so template-visible alternation holds.
        Returns ``(summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx)``. Roles
        read the assembled (post-strip) head/tail and are TEMPLATE-VISIBLE: Mistral-strict templates
        skip tool rows for alternation, so alternate against what the template counts."""
        last_head_role: Optional[str] = "user"
        if compressed:
            # None = all-exempt head: the summary opens the visible sequence and must be "user".
            last_head_role = _cc()._last_template_visible_role(compressed)
        first_tail_visible_idx, first_tail_role = next(
            ((idx, role) for idx, role in enumerate(map(_cc()._template_visible_role, tail_messages)) if role is not None),
            (None, None),
        )
        # System-only head: the summary is the first visible message and Anthropic requires role=user
        # (#52160). Zero-user-turn guard (#58753): if no user row with non-empty TEXT survives, the
        # summary must be role="user" or OpenAI-compatible backends reject. Image-only rows don't count.
        force_user_leading = compress_start == 0 or last_head_role == "system" or not any(
            m.get("role") == "user" and bool(_content_text_for_contains(m.get("content")).strip())
            for m in (*compressed, *tail_messages)
        )
        # Alternate against head first, then tail; None (all-exempt head) means "user".
        summary_role = "user" if last_head_role in {None, "assistant", "tool"} or force_user_leading else "assistant"
        merge_into_tail = False
        # Flip on a tail collision only if that doesn't collide with the head. All-exempt head pins "user";
        # flipping would open the visible sequence with "assistant". Neither alternates: merge into the first tail row.
        if first_tail_role is not None and summary_role == first_tail_role:
            flipped = "assistant" if summary_role == "user" else "user"
            if flipped != last_head_role and last_head_role is not None and not force_user_leading:
                summary_role = flipped
            else:
                merge_into_tail = bool(tail_messages)
        return summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx

    def _merge_summary_into_tail_row(
        self, msg: dict[str, Any], summary: str, summary_role: str, force_user_leading: bool,
    ) -> None:
        """Fold the summary into a carried tail row (in place) when no standalone role alternates."""
        old_content = msg.get("content", "")
        if force_user_leading and summary_role == "user":
            # Anthropic/Bedrock: summary must lead the first visible message; the real request
            # follows the end marker.
            prefix, suffix = summary + "\n\n" + _SUMMARY_END_MARKER + "\n\n", ""
            msg["content"] = _cc()._append_text_to_content(old_content, prefix, prepend=True)
        else:
            # Old tail content is kept as delimited reference BEFORE the summary; the end marker goes last.
            prefix = _MERGED_PRIOR_CONTEXT_HEADER + "\n"
            suffix = "\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n" + summary + "\n\n" + _SUMMARY_END_MARKER
            msg["content"] = _cc()._append_text_to_content(
                _cc()._append_text_to_content(old_content, suffix, prepend=False), prefix, prepend=True,
            )
        # Frontends use this to detect a summary-prefixed message.
        msg[_cc().COMPRESSED_SUMMARY_METADATA_KEY], msg[_cc().COMPRESSED_SUMMARY_HAS_USER_TURN_KEY] = True, bool(self._summary_has_user_turn)
        # The converters replay native sidecars instead of content: carry the added text into them.
        carry_summary_into_replay_sidecars(msg, prefix=prefix, suffix=suffix)

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: Optional[int] = None, focus_topic: Optional[str] = None,
        force: bool = False, memory_context: str = "", bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        """Summarize the middle turns: prune tool-result bodies (tool-call args untouched), protect head and a
        token-budget tail from the pruned copy, summarize, then clean orphaned tool pairs. ``force`` clears the failure cooldown and bypasses
        the feasibility skip; ``bypass_cooldown`` runs the summary LLM without clearing the cooldown.

        Args: focus_topic: Optional focus string for guided compression. When provided, the summariser will
        prioritise preserving information related to this topic and be more aggressive about compressing
        everything else. Inspired by Claude Code's ``/compact``. force: If True, clear any active
        summary-failure cooldown before running so a manual ``/compress`` can retry immediately after an
        auto-compression abort, and bypass the pre-LLM feasibility skip so an explicit user request always
        exercises the full summary path. Auto-compress callers pass False. memory_context: Optional
        provider-supplied context to preserve in the summary prompt. Whitespace-only values are ignored.
        bypass_cooldown: If True, run the summary LLM even while the summary-failure cooldown is armed,
        WITHOUT clearing it (#100661). Set by provider-proven overflow recovery, which is already bounded by
        the caller's attempt budget.
        """
        # A detached stale attempt must not even reset per-call state the fallback owns. Staleness that
        # arises mid-compress is caught by the write-point gates below; this covers stale-at-entry.
        from agent.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        telemetry = self._begin_compress_attempt(current_tokens, force)
        telemetry["has_focus_topic"] = bool(focus_topic)
        n_messages = len(messages)
        # Only need head + 3 tail messages minimum (token budget decides the real tail size)
        _min_for_compress = self._protect_head_size(messages) + 3 + 1
        if n_messages <= _min_for_compress:
            self._structural_no_op_result(
                telemetry, "insufficient_messages", f"only {n_messages} messages (need > {_min_for_compress})",
                n_messages,
            )
            return messages
        display_tokens = current_tokens if current_tokens else self.last_prompt_tokens or estimate_messages_tokens_rough(messages)
        spare_pending_images = bool(self._spared_pending_tool_round(messages))
        # Unpruned copy for no-op/abort returns (history stays lossless) and finalize; head/tail are
        # assembled and measured from the pruned copy (#61932).
        canonical_messages = self._drop_blank_echoes(messages)
        # Phases 1-2: prune (cheap, no LLM call), drop blank echoes, determine boundaries on the pruned
        # copy so a pressure-demoted tail can compress (#61932)
        messages, pruned_count, compress_start, compress_end = self._plan_compaction_window(messages)
        if pruned_count and not self.quiet_mode:
            logger.info("Pre-compression: pruned %d old tool result(s)", pruned_count)
        n_messages = len(messages)
        if compress_start >= compress_end:
            self._record_compression_regions(
                head_messages=messages[:compress_start], middle_messages=[], tail_messages=messages[compress_end:],
            )
            self._structural_no_op_result(
                telemetry, "no_compressible_window",
                f"compress_start ({compress_start}) >= compress_end ({compress_end}) - transcript fits within tail budget",
                n_messages,
            )
            return canonical_messages
        prepared = self._take_prepared_summary(
            messages, compress_start, fresh=bool(force or focus_topic or bypass_cooldown),
            provider_context=bool(memory_context.strip()),
        )
        compress_end = prepared.compress_end if prepared is not None else compress_end
        # Summarize first, archive after: the summarizer reads the ORIGINAL rows; _commit_window writes later.
        plan, messages = messages, summary_view(messages, canonical_messages, compress_start, compress_end)
        turns_to_summarize = messages[compress_start:compress_end]
        scan = self._scan_window_handoffs(messages, compress_start, compress_end, turns_to_summarize)
        turns_to_summarize = scan.turns_to_summarize
        self._record_compression_regions(
            head_messages=messages[:compress_start], middle_messages=turns_to_summarize, tail_messages=messages[compress_end:],
        )
        telemetry["chunk_count"] = 1 if turns_to_summarize else 0
        if not turns_to_summarize:
            # Window is only handoff rows (#59496): skip the aux call; _previous_summary is KEPT —
            # it came from this transcript.
            self._structural_no_op_result(
                telemetry, "empty_post_handoff_window",
                f"window {compress_start}-{compress_end} holds only already-summarized handoffs",
                n_messages,
            )
            return canonical_messages
        if not self.quiet_mode:
            self._log_compression_start(
                display_tokens, compress_start, compress_end, len(turns_to_summarize), n_messages - scan.tail_start,
            )

        # Phase 3: Generate structured summary (or skip the LLM when the middle is too small to matter)
        # Choke point for staleness that arose during phases 1-2: everything below writes shared state
        # (feasibility counters, fallback diagnostics, finalize's cursor/rearm resets), and the inner
        # _summarize_window/_generate_summary gates cover staleness arising during the LLM call itself.
        from agent.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        feasibility_skip = not (force or prepared) and (
            self._fallback_streak_skip(telemetry)
            or self._feasibility_skip(telemetry, turns_to_summarize, compress_start, compress_end)
        )
        summary = None  # pre-LLM summary skip (feasibility or benched model): no LLM call; Phase 4 inserts the deterministic fallback
        if prepared:
            # The pass ran this window through _generate_summary; adopt its result as an inline call would.
            summary = self._adopt_prepared_summary(prepared)
        elif not feasibility_skip:
            summary = self._summarize_window(
                messages, turns_to_summarize, scan, focus_topic, memory_context, bypass_cooldown,
            )
            if not summary and self._abort_on_summary_failure(
                telemetry, compress_end - compress_start, scan.previous_summary_before,
            ):
                return canonical_messages
        if not summary:
            summary = self._fallback_summary_for_window(
                telemetry, turns_to_summarize, compress_end - compress_start, feasibility_skip,
            )
        # Phase 4: the summary exists, so archive what the compaction drops or shortens, then assemble.
        messages, pruned_count = self._commit_window(canonical_messages, plan, pruned_count, compress_start, compress_end)
        compressed = self._assemble_with_archive_list(messages, compress_start, compress_end, scan, summary)
        return self._finalize_compressed(compressed, canonical_messages, n_messages, spare_pending_images, pruned_count)

    def _assemble_compressed(
        self, messages: list[dict[str, Any]], compress_start: int, compress_end: int, scan: _HandoffScan, summary: str,
    ) -> list[dict[str, Any]]:
        """Head + summary + tail from the pruned copy: its tool-result demotions are what let an oversized
        head/tail compress at all (#61932); tool-call arguments are never rewritten by pruning."""
        compressed = self._assemble_head(messages, compress_start)
        tail_messages = self._assemble_tail(messages, compress_end, scan.tail_start, scan.summary_indices)
        summary, compressed, tail_messages = with_skill_safety_rule(summary, compressed, tail_messages)
        summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx = (
            self._summary_placement(compressed, tail_messages, compress_start)
        )
        summarized = messages[compress_start:compress_end]  # their data_use carries onto the summary that replaces them
        if not merge_into_tail:
            # End marker stops weak models treating the quoted summary as fresh input (#11475) or regurgitating it (#33256).
            compressed.append({
                "role": summary_role, "content": summary + "\n\n" + _SUMMARY_END_MARKER,
                _cc().COMPRESSED_SUMMARY_METADATA_KEY: True,
                _cc().COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: bool(self._summary_has_user_turn),
            })
            stamp_data_use(compressed[-1], sorted(data_use_requirement(summarized)))
        # Default carrier is tail[0]: an exempt row absorbs the summary invisibly; the forced repair path needs a non-empty role=user row.
        merge_target_idx = first_tail_visible_idx if force_user_leading and first_tail_visible_idx is not None else 0
        for tail_idx, msg in enumerate(tail_messages):
            # Tag carried-forward tail rows so archive_and_compact treats their originals as superseded duplicates (#86366).
            if isinstance(msg, dict):
                msg[_cc()._COMPACTION_TAIL_MARKER] = True
            if merge_into_tail and tail_idx == merge_target_idx:
                self._merge_summary_into_tail_row(msg, summary, summary_role, force_user_leading)
                stamp_data_use(msg, sorted(data_use_requirement([msg, *summarized])))
            compressed.append(msg)
        return compressed
