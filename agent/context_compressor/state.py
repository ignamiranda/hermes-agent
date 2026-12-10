"""Per-session durable state: the counters, streaks and cooldowns a compressor persists across
turns and reads back through ``DurableStateMixin``."""

from __future__ import annotations

import contextlib
import importlib
import logging
import time
from typing import Any, Optional

from agent.context_compressor.mixin_surface import CompressorSurface

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionStateMixin(CompressorSurface):
    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Clear all per-session compaction state at a real session boundary.
        Session end (CLI exit, gateway expiry, id rotation) — NOT /new or /reset. Every per-session
        flag/counter can contaminate the next live session (suppressed compression, stale cooldowns,
        misleading warnings), so the whole surface is reset here.

        Session end (CLI exit, gateway expiry, session-id rotation) goes through this method rather than
        ``on_session_reset()`` (/new, /reset). The original fix (#38788) only cleared ``_previous_summary``,
        but the same cross-session contamination risk applies to every per-session variable that
        ``on_session_reset()`` clears: stale ``_ineffective_compression_count`` can suppress compression in
        a subsequent live session; ``_summary_failure_cooldown_until`` can block summary generation;
        ``_last_compress_aborted`` can make callers think compression is still aborted;
        ``_last_aux_model_failure_*`` can surface stale error warnings; ``_last_summary_dropped_count`` /
        ``_last_summary_fallback_used`` can produce misleading user warnings.
        """
        self._reset_session_compaction_state()

    def _reset_real_usage_pairing(self) -> None:
        """Forget the real-usage state read by real_usage_pending()."""
        self.last_real_prompt_tokens = self.last_compression_rough_tokens = 0
        self.awaiting_real_usage_after_compression = self._provider_omits_usage = False

    def _reset_session_compaction_state(self) -> None:
        """Shared per-session reset for /new, /reset and session end."""
        if self.prepared_compaction is not None:
            self.prepared_compaction.discard("session boundary")
        # A handoff may carry role="user" only for alternation, so role alone can't prove a human turn existed.
        self._previous_summary = self._summary_has_user_turn = self._last_summary_error = None
        self._last_aux_model_failure_error = self._last_aux_model_failure_model = None
        # The model the aux lane actually resolved for the most recent summary call (an ``auto`` route
        # may differ from ``summary_model``/``model``). Recorded so a failed auto-resolved model is
        # named in the user-visible warning and falls back to the main model (#116472).
        self._last_aux_resolved_model = None
        self._consecutive_timeout_failures = self._consecutive_truncation_failures = 0
        # Sustained-overload escalation bookkeeping (#123167): per-session, reset by success.
        self._consecutive_overload_aborts = 0
        self._last_summary_overload_degraded = False
        # Turns unrecoverably dropped by a static fallback, so callers can warn.
        self._last_summary_dropped_count = 0
        self._last_summary_fallback_used = self._last_feasibility_skip = False
        self._last_compression_savings_pct = 100.0
        self._ineffective_compression_count = 0
        # Wall-clock probe deadline; 0.0 = unarmed (durable copy re-read via _load_anti_thrash_recovery_deadline).
        self._anti_thrash_recovery_deadline = self._structural_no_op_backoff_until = 0.0
        self._structural_no_op_len = 0
        # Observability only; never feeds the strike latch or the fallback streak.
        self._prellm_skip_count = 0
        # Only a healthy completed summary resets this; ordinary fitting responses do not.
        self._fallback_compression_streak = 0
        # Wall-clock time of the next summary-model probe while the fallback streak benches it; 0.0 = unarmed.
        self._fallback_probe_at = 0.0
        # Armed at a completed boundary; consumed by the next real prompt count in update_from_response().
        self._verify_compaction_cleared_threshold = False
        # Lets the boundary wrapper tell a completed rewrite from a no-op without inferring from length.
        self._last_compression_made_progress = False
        # Transient summary errors must not block a fresh session.
        self._summary_failure_cooldown_until = 0.0
        # True while the local cooldown failed to persist: an empty durable row then means unknown, not cleared.
        self._cooldown_persist_failed = False
        # Callers read this to know compression was attempted but aborted (freeze until manual /compress).
        self._last_compress_aborted = self._last_compress_refused_would_grow = False
        self._context_probed = self._context_probe_persistable = False
        self._reset_real_usage_pairing()
        self._last_compression_telemetry = self._active_compression_telemetry = None
        self._compression_telemetry_seed = None
        self._reset_proactive_prune_rearm()

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None:
        """Bind the current session row so durable cooldowns can round-trip. ``persistence`` is the storage
        interface handle beside ``session_db``; binding the same store again without one keeps its handle."""
        if self.prepared_compaction is not None and (session_id or "") != self._session_id:
            self.prepared_compaction.discard("session rebind")
        if persistence is None and session_db is not None and session_db is getattr(self, "_session_db", None):
            persistence = getattr(self, "_persistence", None)
        self._session_db, self._persistence = session_db, persistence
        self._session_id = session_id or ""
        self._summary_failure_cooldown_until = 0.0
        self._cooldown_persist_failed = False
        self._last_summary_error = None
        self._consecutive_timeout_failures = self._consecutive_truncation_failures = self._fallback_compression_streak = 0
        self._consecutive_overload_aborts = 0
        self._ineffective_compression_count = self._prellm_skip_count = 0
        self._anti_thrash_recovery_deadline = self._structural_no_op_backoff_until = self._fallback_probe_at = 0.0
        self._reset_proactive_prune_rearm()
        self.get_active_compression_failure_cooldown()
        self._load_fallback_compression_streak()
        self._load_ineffective_compression_count()
        self._load_anti_thrash_recovery_deadline()
        self._load_fallback_probe_at()
        self._load_consecutive_overload_aborts()
        self._load_proactive_prune_rearm_tokens()

    def on_session_start(self, session_id: str, **kwargs) -> None:
        """Bind session-scoped compression state for a new or resumed session."""
        super().on_session_start(session_id, **kwargs)
        boundary_reason = kwargs.get("boundary_reason")
        old_session_id = kwargs.get("old_session_id")
        if "session_db" in kwargs:
            session_db, persistence = kwargs["session_db"], kwargs.get("persistence")
        else:
            session_db, persistence = getattr(self, "_session_db", None), getattr(self, "_persistence", None)
        previous_fallback_streak = self._fallback_compression_streak
        previous_ineffective_count = self._ineffective_compression_count
        previous_overload_aborts = self._consecutive_overload_aborts
        previous_probe_at = self._fallback_probe_at
        if boundary_reason == "compression" and old_session_id:
            # Parent row carries the streak/strike state across the rotation.
            def _parent(method: str, label: str, current: int) -> int:
                found, value = self._durable_read(method, label, int, 0, session_db=session_db, session_id=old_session_id,
                                                  persistence=persistence)
                return value if found and value is not None else current

            previous_fallback_streak = _parent(
                "get_compression_fallback_streak", "compression parent fallback streak", previous_fallback_streak,
            )
            previous_ineffective_count = _parent(
                "get_compression_ineffective_count", "compression parent ineffective count", previous_ineffective_count,
            )
            previous_overload_aborts = _parent(
                "get_compression_overload_streak", "compression parent overload streak", previous_overload_aborts,
            )
        self.bind_session_state(session_db, session_id, persistence=persistence)
        if boundary_reason == "compression":
            # Rotation creates a fresh child row first; carry the streak until boundary bookkeeping persists it.
            self._fallback_compression_streak = previous_fallback_streak
            # The bench probe deadline lives in the model-config blob, which the child row lacks.
            self._set_fallback_probe_at(previous_probe_at)
            # No later bookkeeping writes the strike counter, so persist it onto the child row now (#54923).
            if self._ineffective_compression_count != previous_ineffective_count:
                self._ineffective_compression_count = previous_ineffective_count
                self._persist_ineffective_compression_count()
            # Same for the sustained-overload budget: nothing else writes the child row at the boundary.
            if self._consecutive_overload_aborts != previous_overload_aborts:
                self._consecutive_overload_aborts = previous_overload_aborts
                self._persist_consecutive_overload_aborts()

    def _load_proactive_prune_rearm_tokens(self) -> None:
        """Restore the cache-boundary runway and the cold-prune credit for a resumed durable session."""
        for key in (_cc().PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY, _cc().PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY):  # attr == key
            self._load_durable(key, "get_session_model_config_value", "proactive prune runway", int, 0, key, 0)

    def _clear_durable_proactive_prune_rearm(self) -> None:
        """Best-effort removal of the persisted prune-runway keys; transcript untouched."""
        self._durable_write("patch_session_model_config", "proactive prune runway clear", dict(_cc().PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR))

    def _persist_fallback_compression_streak(self) -> None:
        self._durable_write("set_compression_fallback_streak", "compression fallback streak", self._fallback_compression_streak)

    def _load_consecutive_overload_aborts(self) -> None:
        """Restore the sustained-overload budget so a fresh compressor bound to a resumed session
        inherits it (#123167 review P1; same contract as the fallback streak, #100185)."""
        self._load_durable("_consecutive_overload_aborts", "get_compression_overload_streak", "compression overload streak", int, 0)

    def _persist_consecutive_overload_aborts(self) -> None:
        self._durable_write("set_compression_overload_streak", "compression overload streak", self._consecutive_overload_aborts)

    def _clear_terminal_summary_failures(self) -> None:
        """Clear every terminal summary-failure flag."""
        for flag, _class, _msg in _cc()._TERMINAL_SUMMARY_FAILURES:
            setattr(self, flag, False)

    def _reset_consecutive_overload_aborts(self) -> None:
        """Zero the sustained-overload budget and ALWAYS write the row: the in-memory count is not
        authoritative when two agents share a session, so skipping the write would let another
        agent's streak survive a success or runtime switch."""
        self._consecutive_overload_aborts = 0
        self._persist_consecutive_overload_aborts()

    def _increment_consecutive_overload_aborts(self) -> None:
        """Count one overload abort. The bound row is bumped atomically and is authoritative, so two
        agents on one session cannot lose a strike; memory-only when unbound or the row is missing."""
        found, streak = self._durable_read(
            "increment_compression_overload_streak", "compression overload streak increment", int, 0,
        )
        self._consecutive_overload_aborts = streak if found and streak else self._consecutive_overload_aborts + 1

    def _load_ineffective_compression_count(self) -> None:
        """Load the durable anti-thrash strike count so a restart never disarms a guard."""
        self._load_durable("_ineffective_compression_count", "get_compression_ineffective_count", "compression ineffective count", int, 0)

    def _persist_ineffective_compression_count(self) -> None:
        self._durable_write("set_compression_ineffective_count", "compression ineffective count", self._ineffective_compression_count)

    def _load_anti_thrash_recovery_deadline(self) -> None:
        """Restore the durable recovery deadline (wall-clock epoch); missing storage leaves it disarmed.

        See #100185.
        """
        self._load_durable("_anti_thrash_recovery_deadline", "get_compression_recovery_deadline", "compression recovery deadline", float, 0.0)

    def _set_anti_thrash_recovery_deadline(self, deadline: float) -> None:
        """Set the recovery deadline, persisting on change only (0 = disarmed)."""
        if deadline == self._anti_thrash_recovery_deadline:
            return
        self._anti_thrash_recovery_deadline = deadline
        self._durable_write("set_compression_recovery_deadline", "compression recovery deadline", deadline)

    def _record_ineffective_compression_verdict(self, count: int) -> None:
        """Set the anti-thrash strike counter; persists only on change."""
        if count == self._ineffective_compression_count:
            return
        self._ineffective_compression_count = count
        self._persist_ineffective_compression_count()

    def _record_structural_no_op(self, reason: str, n_messages: int = 0) -> None:
        """Defer retries after a structural no-op WITHOUT striking the anti-thrash breaker.
        Nothing eligible existed, so nothing was "ineffective"; striking would permanently disarm
        auto-compaction on short sessions. The backoff still stops per-turn re-scans. It is a
        verdict about THIS transcript shape: a serving process that keeps the compressor across
        turns (the gateway daemon) lifts it as soon as the transcript has grown (``compress``)."""
        self._structural_no_op_backoff_until = time.monotonic() + self._STRUCTURAL_NO_OP_BACKOFF_SECONDS
        self._structural_no_op_len = int(n_messages or 0)
        if not self.quiet_mode:
            logger.warning(
                "Compression skipped (%s): retrying in %.0fs (structural no-op backoff)", reason,
                self._STRUCTURAL_NO_OP_BACKOFF_SECONDS,
            )

    def record_rejected_compaction(self) -> None:
        """One ineffective strike for a pre-commit rejection; no real-usage arming or streak change (nothing committed)."""
        self._record_ineffective_compression_verdict(self._ineffective_compression_count + 1)
        if not self.quiet_mode:
            logger.warning(
                "Compaction rejected before commit (would grow the transcript); ineffective_compression_count=%d",
                self._ineffective_compression_count,
            )

    def record_completed_compaction(self, *, used_fallback: bool = False, feasibility_skip: bool = False) -> None:
        """Record one completed boundary; ``feasibility_skip`` is streak-neutral but still arms the real-usage verdict."""
        # A completed boundary proves compressibility: lift any structural no-op backoff.
        self._structural_no_op_backoff_until = 0.0
        self._verify_compaction_cleared_threshold = True
        if feasibility_skip:
            # A deliberate pre-LLM summary skip (#60451, benched model) is not a summary-quality verdict: it must
            # neither extend a fallback streak (the streak decides whether the summary model is called)
            # nor reset one (a skip proves nothing about the summary model's health).
            if not self.quiet_mode:
                logger.info(
                    "Compaction completed via pre-LLM summary skip; fallback_compression_streak unchanged (%d)",
                    self._fallback_compression_streak,
                )
            return
        if used_fallback:
            self._fallback_compression_streak += 1
            if not self.quiet_mode:
                logger.warning(
                    "Compaction completed with a deterministic fallback summary. fallback_compression_streak=%d",
                    self._fallback_compression_streak,
                )
        elif self._fallback_compression_streak:
            self._fallback_compression_streak = 0
        self._persist_fallback_compression_streak()
        # Any completed boundary (incl. the degraded fallback) settles the overload budget (#123167).
        self._reset_consecutive_overload_aborts()

    def _record_compression_failure_cooldown(self, cooldown_seconds: float, error: Optional[str]) -> None:
        # Never shorten a longer live deadline; record the latest error text only.
        self._summary_failure_cooldown_until = max(self._summary_failure_cooldown_until, time.monotonic() + float(cooldown_seconds))
        # A later stall or timeout records the latest error text but keeps the later of the two clocks. See
        # #96775.
        self._last_summary_error = error
        cooldown_until = time.time() + max(0.0, self._summary_failure_cooldown_until - time.monotonic())
        if not getattr(self, "_session_db", None) or not getattr(self, "_session_id", ""):
            return
        # A store without the recorder or a failed write both leave the durable row unauthoritative.
        self._cooldown_persist_failed = not self._durable_write(
            "record_compression_failure_cooldown", "compression failure cooldown", cooldown_until, error,
        )

    def record_timeout_failure(self, error: str, failure_kind: str = "timeout") -> None:
        """Consecutive timeout/stall via the ladder; error persisted as ``backoff:<kind>:strategy=<tail_mode>`` for restarts."""
        stamped = f"backoff:{failure_kind or 'timeout'}:strategy={getattr(self, 'tail_mode', None) or 'unknown'}: {error}"
        seconds = float(_cc()._next_timeout_cooldown(self))
        # The first rung (60s) is shorter than the default idle stall window (120s): the next oversized turn
        # re-entered the same silent route ~1 min after burning the full window (#112420). A stall cooldown
        # can never be shorter than the window that just failed to show progress.
        with contextlib.suppress(Exception):
            from agent.conversation_compression import (
                resolve_context_compression_timeouts,
            )
            idle, _ceiling = resolve_context_compression_timeouts()
            seconds = max(seconds, float(idle))
        self._record_compression_failure_cooldown(seconds, stamped)

    def _clear_compression_failure_cooldown(self) -> None:
        # Fence check BEFORE cooldown-clear: a late cancelled worker must not undo the host's timeout cooldown.
        # Class-qualified helper calls: tests bind this single method onto a bare stub.
        if _cc().ContextCompressor._compression_cancelled(self):
            logger.info("Skipping compression cooldown clear: host already cancelled this compression attempt")
            return
        self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
        self._consecutive_timeout_failures = self._consecutive_truncation_failures = 0
        self._cooldown_persist_failed = False
        _cc().ContextCompressor._durable_write(self, "clear_compression_failure_cooldown", "compression failure cooldown clear")

    def _derive_trigger(self, model: str, context_length: int, provider: str) -> tuple[float, float, int]:
        """``(base_percent, effective_percent, threshold_tokens)`` for a model/window, from the raw config
        value so a switch away from an overridden model falls back correctly. Pure: the one place the
        trigger math lives, shared by ``update_model`` and the switch guard's preview so the number the
        guard quotes is the number the compressor installs (#83450). Excludes the auxiliary-summariser
        ceiling, which the feasibility probe re-derives per runtime."""
        base_percent = _cc().resolve_model_threshold(model, self.model_thresholds, self._config_threshold_percent, provider)
        effective_percent = self._effective_threshold_percent(context_length, base_percent)
        threshold = self._compute_threshold_tokens(context_length, effective_percent, self.max_tokens)
        cap = self._effective_threshold_cap(context_length)
        if cap is not None:
            threshold = min(threshold, cap)
        return base_percent, effective_percent, threshold

    def _effective_threshold_cap(self, context_length: int) -> int | None:
        """The configured ``threshold_tokens`` cap clamped to the window; None when no cap is configured."""
        cap = self.threshold_tokens_cap
        return min(cap, context_length) if cap is not None and cap > 0 else None
