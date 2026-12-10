"""The ``ContextCompressor`` core: construction, session lifecycle, public entry points and the
method groups it composes from the ``*Mixin`` modules beside it."""

from __future__ import annotations

import importlib
import json
import logging
import re
import sqlite3
import time
from typing import Any, Optional

from agent.context_compressor.content import CompressionContentMixin
from agent.context_compressor.gate import CompressionGateMixin
from agent.context_compressor.inflight import CompressionInflightMixin
from agent.context_compressor.model import CompressionModelMixin
from agent.context_compressor.orchestrate import CompressionOrchestrateMixin
from agent.context_compressor.state import CompressionStateMixin
from agent.context_compressor.summarize import CompressionSummaryMixin
from agent.context_compressor.summarize_prompt import CompressionSummaryPromptMixin
from agent.context_compressor.tail import CompressionTailMixin
from agent.context_compressor_durable import DurableStateMixin
from agent.context_compressor_prellm import PreLlmSkipMixin
from agent.context_compressor_prune import ProactivePruneMixin
from agent.context_compressor_sampling import SummaryInputSamplingMixin
from agent.context_compressor_summary import SummaryDispatchMixin
from agent.context_compressor_tail import (
    lean_tail_budget,
)
from agent.context_compressor_telemetry import CompressionTelemetryMixin
from agent.context_compressor_window import CompactionWindowMixin
from agent.context_default_record import last_defaulted_context_length
from agent.context_engine import ContextEngine
from agent.error_classifier import classify_api_error
from agent.micro_compaction import MicroCompactionMixin
from agent.model_metadata import (
    estimate_messages_tokens_rough,
)
from persistence.core.errors import PersistenceError

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class ContextCompressor(
    SummaryDispatchMixin, SummaryInputSamplingMixin, PreLlmSkipMixin, CompressionTelemetryMixin,
    MicroCompactionMixin, ProactivePruneMixin, CompactionWindowMixin, DurableStateMixin,
    CompressionStateMixin, CompressionModelMixin, CompressionGateMixin, CompressionSummaryMixin,
    CompressionSummaryPromptMixin, CompressionContentMixin, CompressionTailMixin,
    CompressionInflightMixin, CompressionOrchestrateMixin, ContextEngine,
):
    """Default context engine: prune tool results, protect head/tail, summarize the middle with an
    LLM, and iteratively update the previous summary on later compactions."""

    @property
    def name(self) -> str:
        return "compressor"

    def on_session_reset(self) -> None:
        """Reset all per-session state for /new or /reset (also resets micro-compaction)."""
        super().on_session_reset()
        self._reset_session_compaction_state()
        self._reset_micro_compact_cursor_state()
        self._micro_compact_passes = self._micro_compact_tokens_saved_total = self._micro_compact_turns_since_pass = 0

    def _reset_micro_compact_cursor_state(self) -> None:
        """Forget the rolling micro summary and its cursor/failure bookkeeping."""
        self._micro_compact_cursor = 0
        self._micro_compact_rolling_summary = ""
        self._micro_compact_consecutive_failures = 0
        self._micro_compact_last_failure_cursor = -1

    def _emit_init_summary_once(self) -> None:
        """Emit the init log line once, on first context-length resolution (keeps __init__ non-blocking)."""
        if not getattr(self, "_log_init_summary", False):
            return
        self._log_init_summary = False
        logger.info(
            "Context compressor initialized: model=%s context_length=%d threshold=%d (%.0f%%) "
            "target_ratio=%.0f%% tail_budget=%d provider=%s base_url=%s",
            self.model, self._resolved_context_length, self.threshold_tokens,
            self.threshold_percent * 100, self.summary_target_ratio * 100,
            self.tail_token_budget,
            self.provider or "none", self.base_url or "none",
        )

    def _resolve_context_length(self) -> int:
        """Resolve and cache the model's context length on first access."""
        if self._resolved_context_length is None:
            self._resolved_context_length = _cc().get_model_context_length(
                self.model, base_url=self.base_url, api_key=self.api_key, config_context_length=self._config_context_length,
                provider=self.provider, custom_providers=self.custom_providers)
            self._context_default = (self.model, self.base_url, last_defaulted_context_length())  # agent.context_pin label
            # Raise-only small-context floor; must run after context_length resolves and before threshold_tokens derives.
            self.threshold_percent = self._effective_threshold_percent(self._resolved_context_length, self._base_threshold_percent)
            self._emit_init_summary_once()
        return self._resolved_context_length

    @property
    def context_length(self) -> int:
        return self._resolve_context_length()

    @context_length.setter
    def context_length(self, value: int) -> None:
        # Re-assigning the SAME window must not wipe runtime corrections to derived budgets.
        if value == getattr(self, "_resolved_context_length", None):
            return
        self._resolved_context_length = value
        # Re-apply the raise-only floor so percent and tokens derive from the same window.
        _base = getattr(self, "_base_threshold_percent", None)
        if _base is not None:
            self.threshold_percent = self._effective_threshold_percent(value, _base)
        self._threshold_tokens = self._tail_token_budget = self._max_summary_tokens = None
        self._emit_init_summary_once()

    @property
    def threshold_tokens(self) -> int:
        if self._threshold_tokens is None:
            # Resolve the window first: it may floor threshold_percent as a side effect.
            _ctx = self.context_length
            self._threshold_tokens = self._compute_threshold_tokens(_ctx, self.threshold_percent, self.max_tokens)
            self._apply_threshold_tokens_cap()
        return self._threshold_tokens

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        self._threshold_tokens = value

    @property
    def tail_token_budget(self) -> int:
        if self._tail_token_budget is None:
            if getattr(self, "tail_mode", "lean") == "lean":
                # Lean mode: tail is a small clamped recency window; the summary carries continuity.
                budget = lean_tail_budget(self.context_length, self.threshold_tokens)
            else:
                budget = int(self.threshold_tokens * self.summary_target_ratio)
            if self.context_length > 0:
                budget = min(budget, int(self.context_length * _cc().TAIL_MAX_CONTEXT_FRACTION))
            self._tail_token_budget = max(1, budget)
        return self._tail_token_budget

    @tail_token_budget.setter
    def tail_token_budget(self, value: int) -> None:
        self._tail_token_budget = value

    @property
    def max_summary_tokens(self) -> int:
        if self._max_summary_tokens is None:
            self._max_summary_tokens = min(int(self.context_length * 0.05), _cc()._SUMMARY_TOKENS_CEILING)
        return self._max_summary_tokens

    @max_summary_tokens.setter
    def max_summary_tokens(self, value: int) -> None:
        self._max_summary_tokens = value

    def get_active_compression_failure_cooldown(self, *, refresh: bool = False) -> Optional[dict[str, Any]]:
        """Return the live compression-failure cooldown for the bound session."""
        if refresh:
            # Rollback must distinguish an authoritative empty row from a failed read; the return value can't.
            self._last_cooldown_refresh_was_authoritative = None
        now_mono = time.monotonic()
        local_state = None
        local_remaining = self._summary_failure_cooldown_until - now_mono
        if local_remaining > 0:
            local_state = {
                "cooldown_until": time.time() + local_remaining, "remaining_seconds": local_remaining,
                "error": self._last_summary_error,
            }
            if not refresh:
                return local_state
        session_db = getattr(self, "_session_db", None)
        store = self._store_interface()
        getter = getattr(session_db, "get_compression_failure_cooldown", None) if session_db and store is None else None
        if not getattr(self, "_session_id", "") or (getter is None and store is None):
            return local_state
        try:
            if store is not None:
                now = time.time()
                cooldown = store.messages.read_compression_cooldown(self._session_id, now)
                state = None if cooldown is None else {
                    "cooldown_until": cooldown.until, "remaining_seconds": cooldown.until - now, "error": cooldown.error}
            else:
                state = getter(self._session_id) if callable(getter) else None
        except Exception as exc:
            if refresh:
                self._last_cooldown_refresh_was_authoritative = False
            if isinstance(exc, (sqlite3.Error, PersistenceError)):
                logger.debug("compression failure cooldown lookup failed: %s", exc)
            return local_state
        if refresh:
            self._last_cooldown_refresh_was_authoritative = True
        remaining_seconds = float(state.get("remaining_seconds") or 0.0) if state else 0.0
        if state is None or remaining_seconds <= 0:
            # Local cooldown never reached the DB, so an empty row is not evidence it was cleared; keep local.
            if refresh and local_state is not None and self._cooldown_persist_failed:
                return local_state
            if refresh:
                self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
            return None
        # Hygiene-only cooldowns share the column but are not a 429/aux fault; the in-agent compressor may run.
        # A hygiene write may have overwritten an aux-model row; drop the in-memory cooldown too.
        # Hygiene watchdog timeouts and turn-hold deferrals persist the same column so the pre-agent pass
        # can skip (#74136), but they are not evidence of a 429/aux-model fault. The in-conversation
        # compressor has its own budget and must still be allowed to run (#86972).
        if _cc()._is_hygiene_preagent_only_cooldown(state.get("error")):
            self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
            return None
        self._summary_failure_cooldown_until = now_mono + remaining_seconds
        self._last_summary_error = state.get("error")
        self._cooldown_persist_failed = False
        return {
            "cooldown_until": float(state.get("cooldown_until") or 0.0), "remaining_seconds": remaining_seconds,
            "error": self._last_summary_error,
        }

    def _compression_cancelled(self) -> bool:
        """Read the host-owned cooperative cancellation signal, if installed."""
        # #76354 review F4: fence check BEFORE cooldown-clear. A late worker whose host already timed out
        # (and recorded a timeout cooldown) must not undo that cooldown when its summary eventually
        # succeeds. The hook is installed by compress_context for the duration of the fenced call; when it
        # reports cancellation, keep the host's cooldown.
        cancelled_check = getattr(self, "_compression_cancelled_check", None)
        if not callable(cancelled_check):
            return False
        try:
            return bool(cancelled_check())
        except Exception:
            logger.debug("compression cancellation check failed", exc_info=True)
            return False

    def __init__(
        self, model: str, threshold_percent: float = 0.50, protect_first_n: int = 3, protect_last_n: int = 20,
        summary_target_ratio: float = 0.20, quiet_mode: bool = False, summary_model_override: str | None = None,
        base_url: str = "", api_key: str = "", config_context_length: int | None = None, provider: str = "",
        api_mode: str = "", abort_on_summary_failure: bool = False, max_tokens: int | None = None,
        model_thresholds: dict[str, float] | None = None, threshold_tokens_cap: Any = None,
        proactive_prune_tokens: int = 0, proactive_prune_min_result_chars: int = 8000,
        proactive_prune_min_reclaim_tokens: int = 4096, min_tail_user_messages: int = 1, tail_mode: str = "lean",
        custom_providers: list | None = None,
    ):
        self.model, self.base_url, self.api_key, self.provider, self.api_mode = model, base_url, api_key, provider, api_mode
        # "lean" = small clamped tail + verbatim-user summary section; "legacy" = 0.20*window tail.
        self.tail_mode = tail_mode if tail_mode in ("legacy", "lean") else "lean"
        # Per-model context_length overrides live in custom_providers; without them deferred
        # resolution falls back to the hardcoded family catalog (#83324).
        self.custom_providers = custom_providers or None
        # Per-model overrides (longest substring match wins); floor applied on top.
        self.model_thresholds = model_thresholds or {}
        # Raw config value, before override/floor; fallback when switching to a model with no override.
        self._config_threshold_percent = threshold_percent
        self._base_threshold_percent = _cc().resolve_model_threshold(model, self.model_thresholds, threshold_percent, provider)
        self.threshold_percent = self._base_threshold_percent
        # Effective trigger = min(ratio threshold, cap); re-applied in update_model().
        self.threshold_tokens_cap = self._coerce_threshold_tokens_cap(threshold_tokens_cap)
        # Aux summariser window installed by the feasibility probe; None until it runs.
        self._aux_context_ceiling: int | None = None
        self.protect_first_n, self.protect_last_n = protect_first_n, protect_last_n
        # Proactive prune runs independently of the full-compression trigger. 0 = disabled.
        self.proactive_prune_tokens = int(proactive_prune_tokens or 0)
        # Floor at 200 chars: below that a summary can exceed what it replaces and pass 2 re-summarizes
        # its own output every turn. Configured 0 keeps the 8000 default via `or`.
        self.proactive_prune_min_result_chars = max(_cc()._PRUNE_MIN_CHARS, int(proactive_prune_min_result_chars or 8000))
        # Every commit breaks the prompt-cache prefix; require a meaningful reclaim batch so fires are episodic.
        self.proactive_prune_min_reclaim_tokens = max(0, int(proactive_prune_min_reclaim_tokens or 0))
        # Rearm after a committed prune only once the prompt regrows; cold prunes credit the next warm gate.
        self._proactive_prune_rearm_tokens = self._proactive_prune_cold_credit = 0
        # Dedup key for the over-threshold "reclamation no-oped" warning
        # (#101889) so a tool loop riding above the threshold warns once per
        # distinct reason + rearm snapshot instead of every iteration.
        self._last_reclaim_block_warn: tuple[str, int] | None = None
        self.min_tail_user_messages = min_tail_user_messages
        self.summary_target_ratio = max(0.10, min(summary_target_ratio, 0.80))
        self.quiet_mode = quiet_mode
        # Usable input = context_length - max_tokens; only a positive int counts as a reservation.
        self.max_tokens = self._coerce_max_tokens(max_tokens)
        # True: summary failure aborts (messages unchanged); False: insert deterministic handoff and drop middle.
        # Output-token reservation: the provider carves max_tokens out of the context window, so the usable
        # input budget is context_length - max_tokens. None = provider default => assume no reservation.
        # (#43547) Coerce defensively: only a positive int is a real reservation; any other value (None,
        # non-numeric, <=0) means "no reservation" so the threshold arithmetic never sees a non-int (e.g. a
        # test MagicMock).
        self.abort_on_summary_failure = abort_on_summary_failure

        # Micro-compaction is OFF by default: each pass breaks the prompt-cache prefix every turn.
        self._micro_compact_enabled = False
        self._reset_micro_compact_cursor_state()
        self._micro_compact_defrag_threshold_tokens = 2000
        # Set when _defrag_rolling_summary pops _DB_PERSISTED_MARKER in place; finalize_turn resets the flush cursor.
        # Set by _defrag_rolling_summary when it pops _DB_PERSISTED_MARKER from a live dict in place;
        # consumed by finalize_turn to invalidate the agent's bounded flush-scan cursor (sibling of the
        # #75170 site).
        self._flush_scan_cursor_invalidated: bool = False
        self._micro_compact_passes = self._micro_compact_tokens_saved_total = self._micro_compact_turns_since_pass = 0
        # Cadence dial: how often the cache-breaking pass is paid. 1 = every turn.
        self._micro_compact_every_n_turns: int = 1
        # Deferred: get_model_context_length() may issue a sync HTTP probe that must not block construction.
        # Floor and cap are applied on first resolution (see _resolve_context_length / threshold_tokens).
        # The small-context threshold floor and the absolute threshold cap both need the resolved window, so
        # they are applied on first resolution (see _resolve_context_length / the threshold_tokens property)
        # instead of here. update_model() re-derives the floor for a new window from
        # _config_threshold_percent (the raw config value snapshotted above), so switching small -> large
        # correctly drops back to the configured value. See #32221.
        self._config_context_length = config_context_length
        self._configured_threshold_percent = self.threshold_percent
        self._resolved_context_length: int | None = None
        self._threshold_tokens = self._tail_token_budget = self._max_summary_tokens = None
        self.compression_count = 0
        # The init log reports resolved budgets; emit it on first resolution to keep construction non-blocking.
        # The "initialized" log reports resolved token budgets, which would force the deferred
        # get_model_context_length() probe to run inside __init__ and re-introduce the exact synchronous
        # blocking this change removes (#32221). Emit it on first context-length resolution instead so
        # construction stays non-blocking on every path (not just quiet).
        self._log_init_summary = not quiet_mode
        self._context_probed = False  # True after a step-down from context error
        self.last_prompt_tokens = self.last_completion_tokens = 0
        self._reset_real_usage_pairing()
        self.summary_model = summary_model_override or ""
        self._session_db: Any = None
        self._persistence: Any = None
        self._session_id: str = ""
        # Per-session state (also reset by /new, /reset and session end).
        self._reset_session_compaction_state()
        # Terminal summary failures (access/quota, network, empty content, finish_reason=length): compress()
        # must ABORT and preserve the session regardless of abort_on_summary_failure (see _TERMINAL_SUMMARY_FAILURES).
        self._clear_terminal_summary_failures()

    def update_from_response(self, usage: dict[str, Any]):
        """Update tracked token usage from API response."""
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_completion_tokens = usage.get("completion_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", self.last_prompt_tokens + self.last_completion_tokens)
        self._apply_real_prompt_verdict()
        # Consume the flag once real usage arrives even without prompt_tokens, so it can't stay armed.
        self._verify_compaction_cleared_threshold = self.awaiting_real_usage_after_compression = False

    def _apply_real_prompt_verdict(self) -> None:
        """Pair the real prompt count with its rough estimate and judge the armed compaction verdict."""
        if self.last_prompt_tokens > 0:
            self.last_real_prompt_tokens = self.last_prompt_tokens
            self._provider_omits_usage = False
            if self.last_prompt_tokens < self.threshold_tokens:
                # Any real reading below the trigger proves the prompt fits: clear the latch. The fallback streak survives.
                self._record_ineffective_compression_verdict(0)
            # Anti-thrash verdict lives HERE: effectiveness is "prompt under threshold" per the provider's real count,
            # not "messages shrank"; should_compress() runs twice per turn with mixed measures and would reset it.
            # Anti-thrashing verdict, judged HERE because this is the only place that sees the provider's
            # real prompt count for the just-compacted conversation. Effectiveness is "did the prompt get
            # under the threshold?", not "did the message list shrink?": compaction can only shrink
            # messages, while the system prompt and tool schemas are an incompressible floor (with 50+
            # tools, 20-30K tokens — see #14695). When that floor alone meets the threshold, every pass
            # shrinks messages by a healthy margin yet leaves the prompt over the line, so the next turn
            # compacts again, forever. It must NOT live in should_compress(): that runs twice per turn with
            # two different measures (a rough preflight estimate and the real post-response count, #36718),
            # and the rough one can dip below the threshold and reset the strike every turn, re-opening the
            # loop. Keying on real usage compares like with like and fires exactly once per compaction.
            if self._verify_compaction_cleared_threshold:
                if self.last_prompt_tokens >= self.threshold_tokens:
                    self._record_ineffective_compression_verdict(self._ineffective_compression_count + 1)
                    if not self.quiet_mode:
                        logger.warning(
                            "Compaction did not clear the threshold: %d real tokens still >= %d. The "
                            "incompressible prompt (system prompt + tool schemas) may already exceed it, "
                            "in which case shrinking messages cannot help. ineffective_compression_count=%d",
                            self.last_prompt_tokens, self.threshold_tokens,
                            self._ineffective_compression_count,
                        )
                else:
                    self._record_ineffective_compression_verdict(0)

    def maybe_seed_preflight_display_tokens(self, preflight_tokens: int) -> None:
        """Display-only seed of ``last_prompt_tokens`` from the 0 state; the -1 sentinel and real readings are preserved."""
        if self.last_prompt_tokens == 0 and preflight_tokens > 0:
            self.last_prompt_tokens = preflight_tokens

    def snapshot_preflight_display_tokens(self) -> int:
        """Capture the display token count before a speculative preflight seed."""
        return self.last_prompt_tokens

    def rollback_interrupted_preflight_display_tokens(self, snapshot: int) -> None:
        """Restore a speculative display seed without touching compaction state."""
        if self.awaiting_real_usage_after_compression and self.last_prompt_tokens == -1:
            return
        self.last_prompt_tokens = snapshot

    def note_usage_less_response(self) -> None:
        """A completed response carried no usage: until a real reading arrives, this provider cannot
        adjudicate context pressure, so rough estimates decide instead of waiting forever (#2153)."""
        self._provider_omits_usage = True

    def note_native_compaction_checkpoint(self) -> None:
        """Wait for real usage before trusting a newly checkpointed request.

        Native Responses compaction replaces durable history with an opaque
        encrypted checkpoint. Its serialized size is unrelated to the token
        count billed by the provider, so the first rough estimate after capture
        can jump by more than the whole context window. Reuse the one-response
        compaction latch and discard any stale local-compression baseline; the
        next provider response then pairs its real usage with the rough estimate
        for the checkpointed request.
        """
        self.awaiting_real_usage_after_compression = True
        self.last_compression_rough_tokens = 0

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        """True when a whole-context ROUGH estimate over threshold must wait ONE request for the
        provider's real usage. Callers skip this for usage-anchored figures (real prompt count +
        delta of what was appended since), which never defer. A rough figure defers right after a
        local or native compaction (the last real reading is stale — the latch) and on any
        transcript the anchor does not cover (first request, rewind/edit-resend, reloaded history):
        the next response re-anchors it. It never defers once the provider has proven it omits
        usage, or the estimate would be the only signal and compression could never fire (#2153);
        the overflow handler compacts reactively in every case."""
        if rough_tokens < self.threshold_tokens:
            return False
        if self.awaiting_real_usage_after_compression:
            return True
        # Estimate magnitude is not evidence of overflow, even past the full window.
        # Let the provider adjudicate; its overflow error still triggers reactive recovery.
        if self.last_real_prompt_tokens >= self.threshold_tokens:
            return False
        return not self._provider_omits_usage

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        """True when compression should run now (anti-thrash included; see :meth:`should_compress_info` for the reason)."""
        return self.should_compress_info(prompt_tokens)[0]

    def _refresh_durable_guards(self) -> None:
        """Re-read durable cooldown + breaker state; called only when a gate is about to block."""
        for label, refresh in (
            ("cooldown", lambda: self.get_active_compression_failure_cooldown(refresh=True)),
            ("ineffective-count", self._load_ineffective_compression_count),
        ):
            try:
                refresh()
            except Exception as exc:
                logger.debug("compression %s refresh failed: %s", label, exc)

    def _fallback_anchors(self, turns_to_summarize: list[dict[str, Any]]) -> dict[str, list[str]]:
        """Locally extractable anchors: user asks, actions, files, blockers, last dropped turns."""
        user_asks: list[str] = []
        assistant_actions: list[str] = []
        tool_actions: list[str] = []
        relevant_files: list[str] = []
        blockers: list[str] = []
        last_dropped_turns: list[str] = []
        call_id_to_tool: dict[str, tuple[str, str]] = {}
        for msg in turns_to_summarize:
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                name, raw_args = _cc()._extract_tool_call_name_and_args(tc)
                args = _cc()._redact_compaction_text(raw_args)
                call_id = str(_cc()._tc_get(tc, "id") or "")
                if call_id:
                    call_id_to_tool[call_id] = (name, args)
                if args:
                    try:
                        parsed = json.loads(args)
                    except Exception:
                        parsed = args
                    _cc()._collect_paths_from_jsonish(parsed, relevant_files)
        for msg in turns_to_summarize:
            role = msg.get("role", "unknown")
            content = msg.get("content")
            text = _cc()._compact_fallback_turn(_cc()._typed_user_text(content) if role == "user" and isinstance(content, str) else content)
            _cc()._collect_path_mentions(text, relevant_files)
            synthetic_user = role == "user" and self._is_synthetic_compression_user_turn(msg)
            tool_names = [_cc()._extract_tool_call_name_and_args(tc)[0] for tc in (msg.get("tool_calls") or [])] if role == "assistant" else []
            turn_text = text
            if tool_names:
                prefix = "tool calls: " + ", ".join(tool_names[:6])
                turn_text = f"{prefix}; {turn_text}" if turn_text else prefix
            turn_label = "INTERNAL CONTEXT" if synthetic_user else str(role).upper()
            if turn_text.strip():
                last_dropped_turns.append(f"{turn_label}: {turn_text.strip()}")
                del last_dropped_turns[:-8]
            if len(text) > 600:
                text = text[:420].rstrip() + " ... " + text[-160:].lstrip()
            if role == "user" and text and not synthetic_user:
                user_asks.append(text)
            elif role == "assistant":
                if tool_names:
                    assistant_actions.append("Called tool(s): " + ", ".join(tool_names[:6]))
                elif text:
                    assistant_actions.append(text)
            elif role == "tool":
                tool_name, tool_args = call_id_to_tool.get(str(msg.get("tool_call_id") or ""), ("unknown", ""))
                tool_actions.append(_cc()._summarize_tool_result(tool_name, tool_args, text or ""))
                if re.search(r"\b(error|failed|exception|traceback|timeout|timed out|fatal)\b", text, re.IGNORECASE):
                    blockers.append(text[:500])
        return {
            "user_asks": user_asks,
            "completed": [f"{idx}. {item}" for idx, item in enumerate((assistant_actions + tool_actions)[:12], start=1)],
            "relevant_files": relevant_files,
            "blockers": blockers,
            "last_dropped_turns": last_dropped_turns,
        }

    def _on_summary_failure(
        self, e: Exception, turns_to_summarize: list[dict[str, Any]], focus_topic: Optional[str], memory_context: str,
    ) -> Optional[str]:
        """Classify a summary-call failure; retry once on the main model (returning its result) or arm a cooldown (None)."""
        # A detached stale attempt must not arm a failure cooldown or stamp error state the fallback
        # attempt owns; unwind as a cancellation so none of the shared-state writes below can land.
        from agent.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        # Only a genuine no-provider RuntimeError gets the long cooldown; empty/invalid-response
        # RuntimeErrors are transient and must get the main-model retry below first.
        # ``call_llm`` raises ``RuntimeError`` for two very different cases: 1. 2. An empty/invalid response
        # from a configured provider (``_validate_llm_response`` empty-``choices``/``None``, or our
        # empty-``content`` guard above) — a transient/proxy fault that should fall back to the main model
        # first, exactly like the transport errors handled below. Only (1) belongs in the long no-provider
        # cooldown; (2) and every other exception flow into the generic fallback logic so they get a
        # main-model retry before any cooldown. (#11978, #11914)
        if isinstance(e, RuntimeError) and "no llm provider configured" in str(e).lower():
            self._record_compression_failure_cooldown(_cc()._SUMMARY_FAILURE_COOLDOWN_SECONDS, "no auxiliary LLM provider configured")
            self._last_summary_error = "no auxiliary LLM provider configured"
            logger.warning(
                "Context compression: no provider available for summary. Middle turns will be dropped without "
                "summary for %d seconds.",
                _cc()._SUMMARY_FAILURE_COOLDOWN_SECONDS,
            )
            return None
        verdict = classify_api_error(e)
        kind = _cc()._classify_summary_failure(e, verdict)
        access_error = _cc()._is_summary_access_or_quota_error(e, verdict)
        # Auth/permission/quota failures are not retryable: flag so compress() preserves the
        # session. A distinct summary_model still gets the one-shot main-model fallback.
        if access_error:
            self._last_summary_auth_failure = True  # name kept for callers; covers the access/quota class
            self._clear_fallback_latch_after_access_error()  # #138469
        if kind.json_decode and not kind.model_not_found and not kind.timeout:
            logger.error(
                "Context compression failed: auxiliary LLM returned a non-JSON response. provider=%s "
                "summary_model=%s main_model=%s base_url=%s err=%s",
                self.provider or "auto", self.summary_model or "(main)", self.model, self.base_url or "default", e,
            )
        # A distinct summary model gets ONE main-model retry: a specific reason for known transient classes,
        # else a best-effort "failed" retry — losing N turns is worse than one extra summary attempt.
        # ``provider: auto`` resolves a model per call WITHOUT setting ``summary_model``; use the model the
        # aux lane actually resolved so an auto route that keeps returning empty content (a proxy channel
        # answering 200 with no body) is abandoned for the main model instead of retried forever (#116472).
        _route_model = str(
            self.summary_model or getattr(self, "_last_aux_resolved_model", "") or ""
        ).strip()
        if _route_model and _route_model != self.model and not getattr(self, "_summary_model_fallen_back", False):
            self._fallback_to_main_for_compression(e, kind.fallback_reason(), failed_model=_route_model)
            # Retry immediately on the main model.
            return self._generate_summary(turns_to_summarize, focus_topic=focus_topic, memory_context=memory_context)

        # Transient errors: short cooldown for JSON-decode/streaming-closed/empty-content. Timeouts escalate
        # 60s→300s→900s (structural repeat offenders) and take precedence over the short rung; truncation
        # escalates on its own counter (see _TIMEOUT_COOLDOWN_LADDER).
        if kind.timeout:
            _transient_cooldown = _cc()._next_timeout_cooldown(self)
        elif kind.truncated:
            _transient_cooldown = _cc()._next_timeout_cooldown(self, "_consecutive_truncation_failures")
        else:
            _transient_cooldown = 30 if (kind.json_decode or kind.streaming_closed or kind.empty_content) else 60
        err_text = _cc()._short_error_text(e)
        self._record_compression_failure_cooldown(_transient_cooldown, err_text)
        self._last_summary_error = err_text
        # Terminal network/empty-content failure after any fallback: flag so compress() ABORTS
        # and preserves the session; independent of abort_on_summary_failure.
        if kind.streaming_closed:
            # A terminal connection/network failure or empty-content response from a degraded provider (we
            # reach this branch only after any main-model fallback has already been tried or is
            # unavailable). Flag it so compress() ABORTS and preserves the session unchanged instead of
            # destroying the middle window for a placeholder marker — retrying once the provider recovers is
            # strictly better than dropping context (#29559, #25585, #94448).
            self._last_summary_network_failure = True
        elif kind.truncated:
            self._last_summary_truncated_failure = True
        elif kind.empty_content:
            self._last_summary_empty_content_failure = True
        elif kind.overloaded and not access_error:
            # A 403/402 that also says "overloaded" is an auth/quota abort (#29559), not an
            # overload strike: counting it would let the next real 503 skip its grace (#115906).
            self._increment_consecutive_overload_aborts()
            # Sustained overload stops being terminal after N strikes (#123167; see the constant).
            self._last_summary_overload_failure = (
                self._consecutive_overload_aborts < _cc()._CONSECUTIVE_OVERLOAD_ABORT_ESCALATION
            )
            self._last_summary_overload_degraded = not self._last_summary_overload_failure
            if self._last_summary_overload_degraded:
                # The latest failure class decides: a stale network/empty/truncated/auth flag from
                # an earlier failure (only a success clears those) must not keep aborting forever.
                self._clear_terminal_summary_failures()
        logger.warning(
            "Failed to generate context summary: %s. Further summary attempts paused for %d seconds.", e,
            _transient_cooldown,
        )
        return None

    def _finalize_compressed(
        self, compressed: list[dict[str, Any]], messages: list[dict[str, Any]], n_messages: int,
        spare_pending_images: bool, pruned_count: int = 0,
    ) -> list[dict[str, Any]]:
        """Post-assembly cleanup: orphan pairs, media, savings, markers, replay prune, mem trim."""
        # Single-prompt cron shape: the only live instruction sits in the protected head, BEFORE the
        # handoff, and SUMMARY_PREFIX reads that as "nothing to do" — restate it past the boundary
        # (#100818). Sanitize FIRST: the trailing-in-flight exemption (#79278) walks back from the list
        # end, and a replay user row there would strip a genuinely pending assistant(tool_calls).
        compressed = self._sanitize_tool_pairs(compressed)
        spared = _cc()._pending_tool_round(compressed) if spare_pending_images else range(0)
        compressed = self._reappend_inflight_user_task(compressed, self._find_inflight_user_task(messages))
        self.compression_count += 1
        # Replace historical image payloads with placeholders; multi-MB base64 blobs otherwise
        # exceed body limits.
        # Replace image parts in all compressed messages before the newest image-bearing user turn with a
        # short text placeholder. Without this, tail messages keep their original multi-MB base-64 image
        # payloads forever, which can push every subsequent API request past the provider's body-size limit
        # and wedge the session. Port of Kilo-Org/kilocode#9434.
        compressed = _cc()._strip_historical_media(compressed, spared=spared)

        # Like-for-like savings: current_tokens includes system prompt/tool schemas, new_estimate is
        # messages-only; comparing them fakes ~96% savings and kills the anti-thrashing guard.
        # Message-only savings are diagnostic; the verdict belongs to the next provider prompt count.
        pre_estimate = estimate_messages_tokens_rough(messages)
        saved_estimate = pre_estimate - estimate_messages_tokens_rough(compressed)
        savings_pct = (saved_estimate / pre_estimate * 100) if pre_estimate > 0 else 0
        self._last_compression_savings_pct = savings_pct
        if not self.quiet_mode:
            logger.info("Compressed: %d -> %d messages (~%d tokens saved, %.0f%%)", n_messages, len(compressed), saved_estimate, savings_pct)
            logger.info("Compression #%d complete", self.compression_count)

        # Invariant (#57491): no compacted message leaves compress() with a persistence marker.
        _cc()._strip_persistence_markers(compressed)
        _pruned_replay = _cc()._prune_stale_reasoning_replay(compressed)
        if _pruned_replay and not self.quiet_mode:
            logger.info("Pruned stale replay items from %d assistant message(s) during compaction", _pruned_replay)
        self._record_compression_effect(n_messages, compressed, pre_estimate, pruned_count, _pruned_replay)
        self._last_compression_made_progress = True

        # Compaction frees the biggest allocation: hand pages back to the OS (glibc/config-gated,
        # rate-limited, #70782). debug, not warning: compression must never fail because of a trim.
        try:
            # A successful compaction just freed the largest allocation a long session ever drops (the
            # compressed-away message dicts), which makes this the natural point to hand allocator pages
            # back to the OS. #76905's trim lifecycle covers the gateway/TUI housekeeping loops but not the
            # CLI compression path, so RSS keeps the pre-compaction high-water mark until exit. (#70782)
            from hermes_cli.mem_trim import trim_memory
            trim_memory(reason="post-compression", collect=False)  # a full GC freezes every thread (#146375)
        except Exception as exc:
            logger.debug("post-compression memory trim failed: %s: %s", type(exc).__name__, exc)

        # Batch marker holds MORE history than the rolling summary: reset micro state so it can't
        # supersede/defrag content it lacks; the next micro pass rehydrates from the batch marker.
        self._reset_micro_compact_cursor_state()
        self._reset_proactive_prune_rearm()
        return compressed
