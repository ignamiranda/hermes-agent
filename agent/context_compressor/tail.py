"""Tail assembly: tool-pair sanitizing, the boundary aligners, the token-budget cut and the
handoff scan that decide which turns stay verbatim."""

from __future__ import annotations

import importlib
import logging
from typing import Any, Optional

from agent.context_compressor.mixin_surface import CompressorSurface
from session_rules import turns as _turns
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _SUMMARY_END_MARKER,
    _content_text_for_contains,
    carry_summary_into_replay_sidecars,
    drop_stale_api_content,
)

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionTailMixin(CompressorSurface):
    @staticmethod
    def _get_tool_call_id(tc) -> str:
        """Canonical call ID for logging only; matching must use _tool_call_id_variants."""
        return (_cc()._tc_get(tc, "call_id") or _cc()._tc_get(tc, "id") or "").strip()

    @staticmethod
    def _tool_call_id_variants(tc) -> set:
        """Return every id variant a result might reference *tc* by (forwards to session_rules.turns).

        Thin forwarder — the policy owner is ``session_rules.turns.tool_call_id_variants``, which
        also expands ``response_item_id`` and composite ``call|item`` bridge spellings (#63000), so the
        compressor's pairing tolerance matches the pre-call sanitizer's exactly and the two can never drift.
        """
        from session_rules.turns import tool_call_id_variants
        return set(tool_call_id_variants(tc))

    def _sanitize_tool_pairs(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove orphaned tool results and strip orphaned tool_calls after compression.
        Stubs would be dropped by repair_message_sequence when call_id != id."""
        from agent.agent_runtime_helpers import _classify_tool_call_orphans
        _, result_call_ids, orphaned_result_msgs, missing_tool_calls = _classify_tool_call_orphans(messages)
        orphaned_results = {id(m) for m in orphaned_result_msgs}
        if orphaned_results:
            messages = [m for m in messages if id(m) not in orphaned_results]
            if not self.quiet_mode:
                logger.info("Compression sanitizer: removed %d orphaned tool result(s)", len(orphaned_results))
        # Strip orphaned tool_calls (not stub them: stubs get dropped by repair_message_sequence
        # when call_id != id). A call survives if ANY id variant still has a result.
        if not missing_tool_calls:
            return messages
        # In-flight protection: compression can fire before the executor appends the result, so the last non-tool
        # assistant's calls are presumed pending and kept verbatim (skip trailing tool results first: a multi-call
        # batch between appends is still in flight). Unanswered survivors are stubbed pre-API by sanitize_api_messages.
        idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") != "tool"), -1)
        trailing_inflight = messages[idx] if idx >= 0 and messages[idx].get("role") == "assistant" else None
        stripped_count = 0
        for msg in messages:
            tcs = msg.get("tool_calls")
            if msg.get("role") != "assistant" or msg is trailing_inflight or not tcs:
                continue
            kept = [tc for tc in tcs if self._tool_call_id_variants(tc) & result_call_ids]
            if len(kept) == len(tcs):
                continue
            stripped_count += len(tcs) - len(kept)
            if kept:
                msg["tool_calls"] = kept
            else:
                msg.pop("tool_calls", None)
                # Keep visible content so the API does not reject an empty turn.
                content = msg.get("content")
                if not content or (isinstance(content, str) and not content.strip()):
                    msg["content"] = "(tool call removed)"
        if stripped_count and not self.quiet_mode:
            logger.info("Compression sanitizer: stripped %d orphaned tool_call(s) from assistant messages", stripped_count)
        return messages

    def _align_boundary_forward(self, messages: list[dict[str, Any]], idx: int) -> int:
        """Push a compress-start boundary forward past any orphan tool results."""
        while idx < len(messages) and messages[idx].get("role") == "tool":
            idx += 1
        return idx

    def _align_boundary_backward(self, messages: list[dict[str, Any]], idx: int) -> int:
        """Pull a compress-end boundary back so a tool group is not split (orphaned tail results would be dropped)."""
        if idx <= 0 or idx >= len(messages):
            return idx
        check = next((i for i in range(idx - 1, -1, -1) if messages[i].get("role") != "tool"), -1)
        # Landed on the parent assistant: move before it so the group is summarised together.
        if check >= 0 and messages[check].get("role") == "assistant" and messages[check].get("tool_calls"):
            return check
        return idx

    @classmethod
    def _is_real_user_turn(cls, message: dict[str, Any]) -> bool:
        """Actionable user turn that is not synthetic scaffolding — the row test both index scans share.

        Weaker than ``agent.conversation_compression._is_real_user_message``, which also rejects
        metadata-flagged scaffolding this pair cannot see; use that one when the question is
        "is this a genuine inbound user message".
        """
        return _turns._is_real_user_turn(message)

    @classmethod
    def _real_user_indices_desc(cls, messages: list[dict[str, Any]], head_end: int) -> list[int]:
        """Newest-first indices of actionable, non-synthetic user turns at or after *head_end* (no handoffs/blank echoes)."""
        return [
            i for i in range(len(messages) - 1, head_end - 1, -1)
            if cls._is_real_user_turn(messages[i])
        ]

    def _find_last_user_message_idx(self, messages: list[dict[str, Any]], head_end: int) -> int:
        """Return the latest actionable user turn at or after *head_end*, or -1."""
        # Early-exit generator: callers want the newest hit only, and collecting every index
        # (``_real_user_indices_desc``) costs a full backward scan per call.
        return next(
            (i for i in range(len(messages) - 1, head_end - 1, -1) if self._is_real_user_turn(messages[i])),
            -1,
        )

    def _find_last_assistant_message_idx(self, messages: list[dict[str, Any]], head_end: int) -> int:
        """Last text-bearing non-summary assistant reply at/after *head_end* (else last non-summary assistant), or -1."""
        last_any = -1
        for i in range(len(messages) - 1, head_end - 1, -1):
            msg = messages[i]
            if msg.get("role") != "assistant" or self._is_context_summary_message(msg):
                continue
            if last_any < 0:
                last_any = i
            content = msg.get("content")
            # Multimodal content: any non-empty text block counts.
            if (isinstance(content, str) and content.strip()) or (isinstance(content, list) and any(
                isinstance(p, dict) and isinstance(t := (p.get("text") or p.get("content")), str) and t.strip()
                for p in content
            )):
                return i
        return last_any

    def _ensure_last_assistant_message_in_tail(
        self, messages: list[dict[str, Any]], cut_idx: int, head_end: int,
    ) -> int:
        """Keep the most recent assistant reply in the protected tail, re-aligned back so a tool group is not split."""
        last_asst_idx = self._find_last_assistant_message_idx(messages, head_end)
        if last_asst_idx < 0 or last_asst_idx >= cut_idx:
            return cut_idx
        new_cut = self._align_boundary_backward(messages, last_asst_idx)
        if not self.quiet_mode:
            logger.debug(
                "Anchoring tail cut to last assistant message at index %d (was %d, aligned to %d) to keep "
                "the previously-visible reply out of the compaction summary (#29824)",
                last_asst_idx, cut_idx, new_cut,
            )
        return max(new_cut, head_end + 1)

    def _ensure_last_user_message_in_tail(self, messages: list[dict[str, Any]], cut_idx: int, head_end: int) -> int:
        """Guarantee the most recent user message is in the protected tail.
        Tool-group alignment can pull the cut past the last user message; once summarized, the prefix
        tells the model to answer only messages AFTER the summary, so the active ask silently vanishes.
        If the head_end clamp would strand the user without its reply, the cut is pushed forward past
        the whole turn-pair instead so it is summarised as completed."""
        last_user_idx = self._find_last_user_message_idx(messages, head_end)
        if last_user_idx < 0 or last_user_idx >= cut_idx:
            return cut_idx
        # A user message is already a clean boundary; _align_boundary_backward would
        # needlessly pull the cut into the preceding tool group.
        if not self.quiet_mode:
            logger.debug(
                "Anchoring tail cut to last user message at index %d (was %d) to prevent active-task loss after compression",
                last_user_idx, cut_idx,
            )
        adjusted = max(last_user_idx, head_end + 1)
        if adjusted > last_user_idx:
            # Clamp would strand the user without its reply: push forward past the whole pair.
            pair_end = self._find_turn_pair_end(messages, last_user_idx)
            if not self.quiet_mode:
                logger.debug(
                    "Causal Coupling: cut would split turn-pair at user %d; pushing cut forward to "
                    "pair_end %d so the completed pair is summarised together (#22523)", last_user_idx, pair_end,
                )
            return max(pair_end, head_end + 1)
        return adjusted

    @classmethod
    def _has_merged_inflight_replay(cls, message: Any) -> bool:
        """Recognize the active request on a handoff, including after DB reload (content-only)."""
        return _turns.carrier_restates_inflight_request(message)

    @classmethod
    def _find_inflight_user_task(
        cls, messages: list[dict[str, Any]]
    ) -> Optional[dict[str, Any]]:
        """Return the user turn that is still awaiting completion, or ``None``.

        Scans the WHOLE transcript, not just the compressible region: a cron
        run's only user turn is the job prompt sitting in the protected head
        (``protect_first_n`` keeps system + first user), which is exactly the
        turn ``_find_last_user_message_idx`` cannot see (#100818).

        A turn is in-flight when the transcript does not already end with a
        completed assistant reply — i.e. a text-bearing assistant message with
        no pending ``tool_calls``.  A trailing ``tool`` result or an assistant
        message that still has ``tool_calls`` outstanding means the run was
        interrupted mid-task and the instruction is still owed an answer.

        Handoff carriers and synthetic scaffolding rows are excluded via the
        same filter pair as ``_find_last_user_message_idx``, so an idle session
        whose only user-role row is an inherited summary yields ``None`` and is
        never re-animated (#80622).
        """
        from agent.conversation_compression import _is_real_user_message

        last_user_idx = -1
        # Find the newest user message that carries at least one image part. We anchor on image-bearing user
        # messages (not all user messages) so a plain text follow-up after a big-image turn still strips the
        # old image — matching the problem kilocode#9434 set out to solve.
        # Newest tool message carrying an image. Tool-result images (``vision_analyze``,
        # screenshot-returning tools) accumulate on their own timeline and the user anchor never protects
        # the stale ones: a session whose only image-bearing user message is the FIRST one leaves ``anchor
        # <= 0`` and strips nothing at all, so twenty tool results keep multi-MB of base64 in every request
        # body until the provider answers 413 -- and the 413 handler's recovery compaction lands right back
        # here and frees nothing, which is the wedge in #89938. Keep the newest tool image, since that is
        # the one the model is reasoning about, and drop every older one wherever it sits.
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            # _is_real_user_message also rejects metadata-flagged scaffolding
            # (_todo_snapshot_synthetic, recovery nudges, ...) that
            # _is_actionable_user_turn cannot see.
            if cls._is_actionable_user_turn(msg) and _is_real_user_message(msg):
                last_user_idx = i
                break
            if cls._has_merged_inflight_replay(msg):
                # A previous cycle merged the live request onto this summary
                # carrier; it is the only copy left, so it is still the task.
                last_user_idx = i
                break
        if last_user_idx < 0:
            return None

        for msg in reversed(messages[last_user_idx + 1:]):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                # Trailing tool result (or anything else): still mid-task.
                break
            if msg.get("tool_calls"):
                break
            if _content_text_for_contains(msg.get("content")).strip():
                # Final answer already delivered — replaying the ask would
                # hand the model finished work as a fresh instruction.
                return None
            # Empty assistant row (a bare reasoning/stub turn): keep looking.
        return messages[last_user_idx]

    def _reappend_inflight_user_task(
        self,
        compressed: list[dict[str, Any]],
        inflight: Optional[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Restate an unfinished user task after the compaction handoff.

        ``SUMMARY_PREFIX`` instructs the model to act only on a user message
        that appears AFTER the summary, and to do nothing when none does.  When
        the single in-flight instruction lived in the protected head, the
        assembled transcript orders it before the handoff and the run ends in a
        ``[SILENT]`` no-op that the scheduler records as success (#100818).

        Re-append a copy of that turn after the surviving tail so the prefix's
        "latest user message" pointer resolves to it again.  If the transcript
        already ends on a template-visible user row, appending a second one
        would break user/assistant alternation, so the restatement is merged
        onto the handoff carrier instead — after ``_SUMMARY_END_MARKER``, which
        is the boundary the prefix's rule is written against.
        """
        if inflight is None or not compressed:
            return compressed

        carrier_idx = -1
        for idx in range(len(compressed) - 1, -1, -1):
            if self._is_context_summary_message(compressed[idx]):
                carrier_idx = idx
                break
        if carrier_idx < 0:
            # No handoff was emitted — nothing reordered the instruction.
            return compressed

        for msg in compressed[carrier_idx + 1:]:
            if self._is_real_user_turn(msg):
                # A real request already follows the summary.
                return compressed

        carrier = compressed[carrier_idx]
        carrier_text = _content_text_for_contains(carrier.get("content"))
        if _SUMMARY_END_MARKER not in carrier_text:
            return compressed
        if carrier_text.split(_SUMMARY_END_MARKER, 1)[1].strip():
            # The _force_user_leading layout keeps the live request on the
            # carrier itself, after the marker. Already actionable.
            return compressed

        # Keep any reply pointer: the restated task still needs its disambiguation.
        if not _cc()._restated_request_text(inflight.get("content")):
            return compressed
        task_text = _cc()._request_text_as_typed(inflight.get("content"))

        if not self.quiet_mode:
            logger.info(
                "Re-appending the in-flight user task after the compaction "
                "handoff so it stays actionable (#100818)"
            )

        last_visible_role = _cc()._last_template_visible_role(compressed)
        from agent.message_metadata import (
            MESSAGE_UID,
            mark_inflight_restatement,
            typed_ask_fields,
        )
        from session_rules.turns import message_uid_or_none, record_absorbed_message
        if self._has_merged_inflight_replay(inflight):
            # Never copy a summary carrier (its metadata marks it synthetic): a plain user row, keeping only the ask stamp.
            replay = {"role": "user", "content": task_text, "display_metadata": typed_ask_fields(inflight)}
        else:
            replay = _cc()._fresh_compaction_message_copy(inflight)
        replay.pop(_cc()._COMPACTION_TAIL_MARKER, None)
        # A restated row is NEW at the compaction boundary: never persist the
        # in-flight turn's original timestamp, or timestamp-ordered views show
        # the question after its own answer (#121064). Dropping it lets the
        # store stamp compaction time (its monotonic now_ts orders it last).
        replay.pop("timestamp", None)
        if isinstance(replay.get("content"), str):
            # Plain text: rebuild from the header-stripped task text so a
            # task surviving several compactions never stacks headers.
            replay["content"] = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + task_text
        else:
            # Multimodal parts: keep them, prepend the header text part.
            replay["content"] = _cc()._append_text_to_content(
                replay.get("content"),
                _INFLIGHT_TASK_REPLAY_HEADER + "\n",
                prepend=True,
            )
        drop_stale_api_content(replay)

        # The replay is a replacement for the in-flight row, not an additional
        # occurrence of it. When the original survived in the protected head,
        # retaining it gives the durable transcript two active rows with the
        # same message_uid and renders the request twice after reload.
        mark_inflight_restatement(replay)  # only the standalone row: the merged layout is already a summary

        if replay_uid := message_uid_or_none(replay):
            before = len(compressed)
            kept = list(compressed)
            compressed[:] = [
                msg
                for msg in compressed
                if not (
                    msg is not carrier
                    and msg.get("role") == "user"
                    and msg.get(MESSAGE_UID) == replay_uid
                )
            ]
            # When the removed row opened the window, the head's tool flow
            # (assistant tool_calls) would now lead; native Gemini rejects a
            # leading model functionCall turn. Open the window on the carrier.
            first = next(i for i, msg in enumerate(compressed) if msg.get("role") != "system")
            if len(compressed) != before and compressed[first].get("role") != "user":
                if _cc()._template_visible_role(carrier) is None:
                    # Carrier merged into a tail assistant(tool_calls) row: moving it would split it from its
                    # tool results. Keep the head row and append no replay: the tool results after the
                    # summary keep the turn in flight, and one row holds the uid (#131104).
                    compressed[:] = kept
                    return compressed
                compressed.insert(first, compressed.pop(compressed.index(carrier)))
            # The summary role was picked against a head that ended on the row
            # just removed: an assistant carrier would now open the visible
            # sequence (or follow an assistant). Use the _force_user_leading
            # layout instead — carrier role=user, request after its end marker.
            if len(compressed) != before and _cc()._template_visible_role(carrier) == "assistant" and (
                _cc()._last_template_visible_role(compressed[: compressed.index(carrier)]) != "user"
            ):
                carrier["role"] = "user"
                last_visible_role = _cc()._last_template_visible_role(compressed)

        if last_visible_role == "user":
            # Alternation is judged on template-visible rows only (tool_calls /
            # tool rows are exempt), so a user-pinned summary followed by a
            # tool tail still "ends on user": a standalone user row would break
            # the Mistral-style pre-flight check (#58753). Merge onto the
            # carrier instead — its own metadata marks it synthetic, and the
            # header after its end marker lets _has_merged_inflight_replay
            # (used by _ensure_compressed_has_user_turn) see intent as present
            # instead of inserting a second copy of the same request.
            restated = "\n\n" + _INFLIGHT_TASK_REPLAY_HEADER + "\n" + task_text
            carrier["content"] = _cc()._append_text_to_content(carrier.get("content"), restated)
            carry_summary_into_replay_sidecars(carrier, suffix=restated)
            # The carrier absorbed a durable user turn: record its uid (merge witness).
            record_absorbed_message(carrier, inflight)
            return compressed

        compressed.append(replay)
        return compressed
