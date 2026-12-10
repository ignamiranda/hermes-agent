"""The automatic-compression gate: whether a compaction may run, the tail budget walk and the
proactive prune pass over the protected tail."""

from __future__ import annotations

import hashlib
import importlib
import logging
import time
from typing import Any, Callable, Optional

from agent.context_compressor.mixin_surface import CompressorSurface
from agent.context_compressor.prune_text import _PRUNE_MIN_CHARS

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionGateMixin(CompressorSurface):
    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        """Return ``(should_compress, reason)``.
        ``reason`` is None unless compression is needed but blocked: ``"cooldown:<seconds>"`` or
        ``"ineffective"``. Callers should surface a warning when it is non-None."""
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        if tokens < self.threshold_tokens:
            return False, None
        if self._automatic_compression_blocked():
            return False, self._compression_block_reason() or "blocked"
        return True, None

    def _compression_block_reason(self, *, ignore_cooldown: bool = False) -> str | None:
        """Block reason: ``"cooldown:<s>"``, ``"structural_backoff:<s>"``, ``"ineffective"``, or None (a cooldown the
        gate's ``ignore_cooldown`` bypassed is never the reason)."""
        cooldown_until = 0.0 if ignore_cooldown else self._summary_failure_cooldown_until
        for label, until in (("cooldown", cooldown_until), ("structural_backoff", self._structural_no_op_backoff_until)):
            remaining = until - time.monotonic()
            if remaining > 0:
                return f"{label}:{remaining:.0f}"
        return "ineffective" if self._tripped() else None

    def _tripped(self) -> bool:
        """Only provider-confirmed ineffective compactions trip the breaker.

        A static fallback still reclaims the window, so blocking on it lets the prompt run into the
        provider's hard limit. The fallback streak instead benches the failing summary model
        (``_fallback_streak_skip``), which is what stops a paid fallback loop (#63008).
        """
        return self._ineffective_compression_count >= 2

    def _automatic_compression_blocked(self, *, ignore_cooldown: bool = False) -> bool:
        """Whether auto-compaction is in cooldown or tripped; ``ignore_cooldown`` skips only the summary-failure cooldown."""
        if not self._automatic_compression_blocked_locally(ignore_cooldown=ignore_cooldown):
            return False
        # Blocked locally: durable rows may have been cleared by another agent, so refresh before honouring.
        self._refresh_durable_guards()
        return self._automatic_compression_blocked_locally(ignore_cooldown=ignore_cooldown)

    def _automatic_compression_blocked_locally(self, *, ignore_cooldown: bool = False) -> bool:
        """Evaluate the automatic-compaction gate on in-memory state only."""
        # Summary-LLM cooldown: without this every turn re-fires and re-inserts the fallback marker (#11529).
        # Manual /compress passes force=True, which clears the cooldown first. Structural no-op backoff is
        # transient (in-memory, no strikes); auto-compaction resumes when it lapses.
        for until, skip, what in (
            (self._summary_failure_cooldown_until, ignore_cooldown, "summary LLM in cooldown"),
            (self._structural_no_op_backoff_until, False, "structural no-op backoff"),
        ):
            remaining = until - time.monotonic()
            if remaining > 0 and not skip:
                if not self.quiet_mode:
                    logger.debug("Compression deferred — %s for %.0fs more", what, remaining)
                return True
        # Anti-thrash back-off must not be permanent: after _ANTI_THRASH_RECOVERY_SECONDS blocked, allow ONE
        # probe by dropping the ineffective count to 1 strike (persisted). Deadline is armed lazily and persisted on the row.
        if self._tripped():
            # Wall clock: the deadline is persisted so a rebuilt compressor resumes the SAME window.
            # Wall clock, not monotonic: the deadline is persisted on the session row (#100185) so a fresh
            # compressor bound to the same session — the gateway rebuilds the AIAgent on every cache
            # eviction — resumes the SAME window instead of restarting it. Without that, a blocked messaging
            # session never earned its probe and stayed blocked forever.
            _now = time.time()
            if self._anti_thrash_recovery_deadline <= 0.0 or (
                # Clock jumped backwards: never wait longer than one window from now.
                self._anti_thrash_recovery_deadline - _now > self._ANTI_THRASH_RECOVERY_SECONDS
            ):
                self._set_anti_thrash_recovery_deadline(_now + self._ANTI_THRASH_RECOVERY_SECONDS)
            elif _now >= self._anti_thrash_recovery_deadline:
                self._set_anti_thrash_recovery_deadline(0.0)
                # Anti-thrashing: back off if recent compressions were ineffective. The back-off must not be
                # permanent (#14694): the tripped state was judged against the transcript as it existed THEN
                # (e.g. a middle region too small to matter), but the conversation keeps growing and can
                # accumulate plenty of compressible material later. Without a recovery path the session
                # never auto-compacts again and rides into the provider's hard context limit. Recovery is a
                # probation probe: after _ANTI_THRASH_RECOVERY_SECONDS of continuous block, allow ONE
                # attempt by dropping the ineffective counter to 1 strike (persisted, so sibling agents on
                # the same session row unblock too). If the probe is ineffective again the very next verdict
                # re-trips the guard, so the worst case in the truly-incompressible state is one compaction
                # attempt per recovery window — bounded, not thrash. The clock is armed lazily on the first
                # BLOCKED evaluation and persisted on the session row (#100185): a fresh process/compressor
                # that loads a durable tripped counter (#69872) with no stored deadline starts a full window
                # blocked, preserving the restart-must-not-disarm contract (#54923) — but one that loads an
                # already-armed deadline resumes that window instead of restarting it.
                if self._ineffective_compression_count >= 2:
                    self._record_ineffective_compression_verdict(1)
                if not self.quiet_mode:
                    logger.info(
                        "Anti-thrashing recovery: %.0fs elapsed since the guard tripped — allowing one "
                        "compaction probe (ineffective=%d fallback=%d).",
                        self._ANTI_THRASH_RECOVERY_SECONDS,
                        self._ineffective_compression_count,
                        self._fallback_compression_streak,
                    )
                return False
            if not self.quiet_mode:
                logger.warning(
                    "Compression skipped — repeated compaction attempts did not restore healthy context. "
                    "ineffective=%d fallback=%d. Auto-compaction will retry once in %.0fs. Consider /new "
                    "to start fresh, or /compress <topic> for focused compression.",
                    self._ineffective_compression_count,
                    self._fallback_compression_streak,
                    max(0.0, self._anti_thrash_recovery_deadline - _now),
                )
            return True
        # Guard not tripped: disarm any pending clock so a later trip starts a full window.
        self._set_anti_thrash_recovery_deadline(0.0)
        return False

    def _walk_tail_budget(
        self, messages: list[dict[str, Any]], head_end: int, ceiling: int, min_tail: int, *, cut_at_break: bool,
        price: Optional[Callable[[int], int]] = None,
    ) -> tuple[int, int]:
        """Accumulate message tokens newest-first until ``ceiling`` (once ``min_tail`` rows are kept).
        Returns ``(cut_idx, accumulated)``; ``cut_idx`` is the first protected index. On the budget
        break the cut stays at the last accepted row, or moves onto the breaking row when
        ``cut_at_break``. Only the newest assistant turn's thinking is charged (#73624) unless the route
        echoes stale thinking every turn — must agree with the preflight estimate (#84371); ``price`` overrides it."""
        n, price = len(messages), price or self._tail_row_pricer(messages)
        accumulated = 0
        cut = n  # start from beyond the end
        for i in range(n - 1, head_end - 1, -1):
            msg_tokens = price(i)
            if accumulated + msg_tokens > ceiling and (n - i) >= min_tail:
                return (i if cut_at_break else cut), accumulated
            accumulated += msg_tokens
            cut = i
        return cut, accumulated

    def _tail_row_pricer(self, messages: list[dict[str, Any]]) -> Callable[[int], int]:
        """Per-row tail price ``index -> tokens``: the walk's accounting, shared by every gate that sizes a tail region."""
        newest_asst_idx = _cc()._last_assistant_index(messages)
        charge_all_thinking = self._stale_thinking_on_wire()
        native_budget = self._native_anthropic_budget()
        if native_budget:
            costs = native_budget(messages)
            return lambda i: costs[i]
        return lambda i: _cc()._estimate_msg_budget_tokens(messages[i], charge_all_thinking or i == newest_asst_idx)

    def _prune_boundary(
        self, result: list[dict[str, Any]], protect_tail_count: int, protect_tail_tokens: int | None,
    ) -> int:
        """First index of the protected tail; token budget (when given) beats the count floor."""
        if protect_tail_tokens is None or protect_tail_tokens <= 0:
            return len(result) - protect_tail_count
        # Token-budget walk; cap the message-count floor like tail-cut so a bulky recent run stays prunable.
        min_protect = min(protect_tail_count, len(result), _cc()._MAX_TAIL_MESSAGE_FLOOR)
        boundary, _ = self._walk_tail_budget(result, 0, protect_tail_tokens, min_protect, cut_at_break=True)
        # Apply the floor in count-space: `max` in index-space would invert (smaller index = MORE protected).
        return min(boundary, len(result) - min_protect)

    @staticmethod
    def _dedupe_tool_results(result: list[dict[str, Any]]) -> int:
        """Pass 1: keep the newest copy of identical tool results, back-reference older ones."""
        pruned = 0
        content_hashes: set = set()
        for i in range(len(result) - 1, -1, -1):
            msg = result[i]
            content = msg.get("content") or ""
            # Non-string/multimodal-envelope shapes can't be hashed by text.
            if msg.get("role") != "tool" or not isinstance(content, str) or len(content) < _cc()._PRUNE_MIN_CHARS:
                continue
            h = hashlib.md5(content.encode("utf-8", errors="replace"), usedforsecurity=False).hexdigest()[:12]
            if h in content_hashes:
                result[i] = {**msg, "content": "[Duplicate tool output — same content as a more recent call]"}
                pruned += 1
            content_hashes.add(h)
        return pruned

    @staticmethod
    def _demote_tool_result_at(
        result: list[dict[str, Any]], idx: int, call_id_to_tool: dict[str, tuple[str, str]],
        min_prune_chars: int, protected_skills: Optional[set[str]] = None,
    ) -> bool:
        """Replace the tool result at ``idx`` with a 1-line summary; True if modified.
        ``protected_skills`` (lower-cased) spares matching skill_view bodies; None (pressure pass) overrides the guard."""
        msg = result[idx]
        if msg.get("role") != "tool":
            return False
        content = msg.get("content", "")
        if isinstance(content, list) or (isinstance(content, dict) and content.get("_multimodal")):
            # Shared strip policy with pass 3.5 (also drops the stale api_content sidecar).
            new_msg = _cc()._strip_images_from_tool_msg(msg)
            if new_msg is not None:
                result[idx] = new_msg
            return new_msg is not None
        if not _cc()._is_demotable_text(content, min_prune_chars):
            return False
        tool_name, tool_args = call_id_to_tool.get(msg.get("tool_call_id", ""), ("unknown", ""))
        if _cc()._is_protected_skill_row(tool_name, tool_args, protected_skills):
            return False
        result[idx] = {**msg, "content": _cc()._summarize_tool_result(tool_name, tool_args, content)}
        return True

    def _tail_soft_ceiling(self, token_budget: int) -> int:
        """Optional tail rows may overrun the budget by 1.5x so whole rows are kept, but never past
        ``TAIL_MAX_CONTEXT_FRACTION`` of the window — on a small window the overrun alone was a third
        of the request. Required anchors and atomic tool groups may still exceed it."""
        ceiling = int(token_budget * 1.5)
        ctx = getattr(self, "context_length", 0) or 0
        if ctx > 0:
            ceiling = min(ceiling, int(ctx * _cc().TAIL_MAX_CONTEXT_FRACTION))
        return max(ceiling, token_budget)

    def _prune_old_tool_results(
        self, messages: list[dict[str, Any]], protect_tail_count: int,
        protect_tail_tokens: int | None = None, min_prune_chars: int = _PRUNE_MIN_CHARS,
    ) -> tuple[list[dict[str, Any]], int]:
        """Project old tool-result bodies to bounded summaries without rewriting tool-call arguments.
        Returns ``(messages, count)``; token budget (when given) takes priority over the
        message-count floor."""
        if not messages:
            return messages, 0
        result = [m.copy() for m in messages]
        call_id_to_tool = _cc()._tool_calls_by_id(result)
        prune_boundary = self._prune_boundary(result, protect_tail_count, protect_tail_tokens)
        # The pending tool round is output the model asked for and has not read yet: a stub makes it re-run the
        # call (side effects included) or answer blind. Passes 2-4 spare it, call args included, unless it alone
        # exceeds the tail's hard share of the input budget the threshold is computed from (the output reservation
        # is not room the round can keep) — the #61932 single-200KB-read case, which must still give way.
        spared = self._spared_pending_tool_round(result)
        prune_boundary = min(prune_boundary, spared.start) if spared else prune_boundary
        pruned = self._dedupe_tool_results(result)
        # Just-loaded / tail-referenced skills keep full skill_view bodies through the ordinary passes.
        # Without this, a skill loaded moments before a compaction can be demoted to metadata while the
        # model still believes its instructions are in context. See #32106.
        protected_skills = _cc()._collect_protected_skill_names(result, prune_boundary)
        # Pass 2: summarize old tool results. Tool-call arguments are canonical execution
        # records and are never rewritten; summary input is bounded separately by
        # _render_tool_call_for_summary(). An unread round too big to spare can straddle the boundary: its
        # rows before it keep the same head/tail excerpt the pressure pass gives the rest (#137105).
        unread = _cc()._pending_tool_round(result)
        pruned += sum(
            (self._demote_unread_at if i in unread else self._demote_tool_result_at)(
                result, i, call_id_to_tool, min_prune_chars, protected_skills)
            for i in range(max(0, prune_boundary))
        )
        # Pass 3: retire image payloads inside the protected tail; re-sent embeds otherwise make
        # compression look ineffective and trip anti-thrash. Newest frames stay live.
        # Newest frames stay live for follow-up QA; unread spared results stay live too. See #92699.
        pruned += _cc()._retire_stale_tool_result_images(result, spared=spared)
        if protect_tail_tokens is not None and protect_tail_tokens > 0 and result:
            pruned += self._pressure_demote_tail(
                result, prune_boundary, protect_tail_tokens, call_id_to_tool, min_prune_chars, spared,
            )
        return result, pruned

    def _reset_proactive_prune_rearm(self) -> None:
        """Fully rearm the proactive prune and let a future lockout warn again.

        Every path that zeroes the rearm mark (compaction, session
        reset/end/rebind, model recalibration) is a reclamation or a fresh
        start, so the over-threshold no-op dedup key must not survive it —
        otherwise an identical lockout after a full compaction (rearm back
        at 0) would be silent (#101889).
        """
        self._proactive_prune_rearm_tokens = self._proactive_prune_cold_credit = 0
        self._last_reclaim_block_warn = None

    def _billed_basis_over_threshold(self, current_tokens: int | None) -> bool:
        """Whether a provider-billed reading says the session is over threshold.

        ``current_tokens`` is the provider's ``prompt_tokens`` (or the
        overhead-aware fallback estimate): it counts the system prompt and tool
        schemas, which the message-only estimate behind
        ``_proactive_prune_rearm_tokens`` does not. Used to stop schema
        overhead from parking the prune rearm gate above a real request that is
        already over ``threshold_tokens`` (#101889).
        """
        return (
            current_tokens is not None
            and self.threshold_tokens > 0
            and current_tokens >= self.threshold_tokens
        )

    def _warn_reclamation_no_op(
        self,
        reason: str,
        current_tokens: int | None,
        before: int | None = None,
    ) -> None:
        """Warn when an over-threshold session's reclamation path no-ops.

        A session sitting above ``threshold_tokens`` with every reclamation
        path declining is the failure mode from #101889: context keeps growing
        until the provider's hard limit rejects the request, with nothing in
        the log to explain it. Silent below the threshold (a declined prune
        there is ordinary hysteresis, not a lockout). Deduped on
        ``reason`` + the rearm snapshot so a busy tool loop logs once per
        distinct state, not once per iteration; the key is cleared whenever
        the session drops back under threshold or any reclamation resets the
        rearm mark (prune commit, compaction, session reset/rebind, model
        recalibration) so a later lockout warns again.
        """
        # The explicit None check is redundant with the predicate; it narrows
        # ``current_tokens`` for the type checker on the format below.
        if current_tokens is None or not self._billed_basis_over_threshold(
            current_tokens
        ):
            self._last_reclaim_block_warn = None
            return
        key = (reason, int(self._proactive_prune_rearm_tokens))
        if self._last_reclaim_block_warn == key:
            return
        self._last_reclaim_block_warn = key
        logger.warning(
            "Context is over the compression threshold (~%s of %s tokens) but "
            "reclamation did not run: %s (message-token estimate %s, prune "
            "rearm mark %s). The session may keep growing until the provider "
            "rejects the request — /compact to compress history now.",
            f"{int(current_tokens):,}",
            f"{int(self.threshold_tokens):,}",
            reason,
            "n/a" if before is None else f"{int(before):,}",
            f"{int(self._proactive_prune_rearm_tokens):,}",
        )
