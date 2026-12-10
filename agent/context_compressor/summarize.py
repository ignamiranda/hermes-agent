"""Producing the summary: budget, serialization of the records, the fallback summary and the
auxiliary LLM call with its retries."""

from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Optional

from agent.auxiliary_client import (
    AuxiliaryExplicitCancellation,
    aux_interrupt_protection,
    extract_content_or_reasoning,
)
from agent.compression_marker import (
    elide,
    elide_middle,
)
from agent.context_compressor.constants import _SUMMARY_INPUT_MAX_CHARS
from agent.context_compressor.mixin_surface import CompressorSurface
from agent.context_compressor_tail import (
    demote_stale_tail_tools,
)
from agent.context_compressor_typed_input import (
    TYPED_TURNS_POINTER,
    typed_summary_messages,
)
from agent.conversation_compression_scaffolding import is_user_role_scaffolding
from agent.message_metadata import data_use_requirement
from agent.model_metadata import (
    estimate_messages_tokens_rough,
)
from agent.redact import redact_sensitive_text

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionSummaryMixin(CompressorSurface):
    def _compute_summary_budget(self, turns_to_summarize: list[dict[str, Any]]) -> int:
        """Scale the summary token budget with content size and context window."""
        content_tokens = estimate_messages_tokens_rough(turns_to_summarize)
        budget = int(content_tokens * _cc()._SUMMARY_RATIO)
        return max(_cc()._MIN_SUMMARY_TOKENS, min(budget, self.max_summary_tokens))

    # Summarizer-input limits: the budget is the summary model's window, not the main model's.
    _CONTENT_MAX = 6000       # total chars per message body

    _CONTENT_HEAD = 4000      # chars kept from the start

    _CONTENT_TAIL = 1500      # chars kept from the end

    _TOOL_ARGS_MAX = 1500     # tool call argument chars

    _TOOL_ARGS_HEAD = 1200    # kept from the start of tool args

    # Aggregate cap applied after per-message limits; class alias so subclasses/tests can override.
    _SUMMARY_INPUT_MAX_CHARS = _SUMMARY_INPUT_MAX_CHARS

    def _render_tool_args_for_summary(self, arguments: str) -> str:
        """Redacted, capped tool-call arguments for the summarizer."""
        # Redact the FULL args before cutting: delimited secrets (PEM BEGIN…END) only match whole, so a
        # pre-redaction cut would leave a key body straddling the cut unredacted in the persisted summary.
        args = _cc()._redact_compaction_text(arguments or "")
        return args[:self._TOOL_ARGS_HEAD] + "..." if len(args) > self._TOOL_ARGS_MAX else args

    def _render_tool_call_for_summary(self, tc: Any) -> str:
        """``  name(args)`` line for the summarizer; object-shaped calls render as ``name(...)``."""
        if not isinstance(tc, dict):
            fn = getattr(tc, "function", None)
            return f"  {getattr(fn, 'name', '?') if fn else '?'}(...)"
        fn = tc.get("function", {})
        return f"  {fn.get('name', '?')}({self._render_tool_args_for_summary(fn.get('arguments', ''))})"

    def _serialize_records_for_summary(self, turns: list[dict[str, Any]]) -> list[str]:
        """Serialize turns into a list of labeled, redacted records for the summarizer."""
        # Lazy import: agent_runtime_helpers pulls heavy transitive imports.
        from agent.agent_runtime_helpers import strip_think_blocks
        parts = []
        for msg in turns:
            role = msg.get("role", "unknown")
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(_cc()._summary_part_text(part) for part in content if isinstance(part, (dict, str)))
            content = _cc()._redact_compaction_text(content or "")
            content = _cc()._MEDIA_DIRECTIVE_RE.sub("[media attachment]", content)
            # Strip inline <think>-style blocks: scratch work wastes summarizer context and risks being kept as fact.
            if role == "assistant" and content:
                content = strip_think_blocks(None, content)
            if len(content) > self._CONTENT_MAX:
                content = elide_middle(content, self._CONTENT_HEAD, self._CONTENT_TAIL)
            if role == "tool":
                parts.append(f"[TOOL RESULT {msg.get('tool_call_id', '')}]: {content}")
                continue
            if role == "assistant" and msg.get("tool_calls", []):
                content += "\n[Tool calls:\n" + "\n".join(map(self._render_tool_call_for_summary, msg["tool_calls"])) + "\n]"
            parts.append(f"[{role.upper()}]: {content}")
        return parts

    def _serialize_for_summary(self, turns: list[dict[str, Any]]) -> str:
        """Serialize turns into labeled, redacted text for the summarizer."""
        return "\n\n".join(self._serialize_records_for_summary(turns))

    def _build_static_fallback_summary(
        self, turns_to_summarize: list[dict[str, Any]], reason: str | None = None,
    ) -> str:
        """Deterministic handoff when the LLM summarizer is unavailable: locally extractable anchors (user asks,
        actions, files, errors) in the normal summary structure so downstream prompts recover gracefully."""
        anchors = self._fallback_anchors(turns_to_summarize)
        user_asks = anchors["user_asks"]
        completed = anchors["completed"]
        active_task = f"User asked: {user_asks[-1]!r}" if user_asks else _cc()._NO_USER_TASK_SENTINEL
        previous_summary_note = ""
        if self._previous_summary:
            previous_summary = redact_sensitive_text(self._previous_summary.strip())
            previous_summary = elide(previous_summary, _cc()._FALLBACK_PREVIOUS_SUMMARY_MAX_CHARS)
            previous_summary_note = (
                "\n\n## Previous Summary Snapshot\n"
                f"{previous_summary}\n\n"
                "The previous compaction summary above remains background "
                "continuity context because the latest LLM summary update failed."
            )

        reason_text = f" Summary failure reason: {reason}." if reason else ""
        body = f"""{_cc().HISTORICAL_TASK_HEADING}
{active_task}

## Goal
Recovered from a deterministic fallback because the LLM context summarizer was unavailable. Continue from the protected recent messages after this summary and use current file/system state for exact details.{previous_summary_note}

## Constraints & Preferences
- This fallback was generated locally without an LLM summary call.
- Secrets and credentials were redacted before preservation.
- The summary may be incomplete; prefer verifying current files, git state, processes, and test results instead of assuming omitted details.

## Completed Actions
{chr(10).join(completed) if completed else "None recoverable from compacted turns."}

## Active State
Unknown from deterministic fallback. Inspect current repository/session state if needed.

## Blocked
{_cc()._bullets(anchors["blockers"], limit=5)}

## Key Decisions
None recoverable from deterministic fallback.

## Resolved Questions
None recoverable from deterministic fallback.

## Relevant Files
{_cc()._bullets(anchors["relevant_files"], limit=12)}

## Last Dropped Turns
{_cc()._bullets(anchors["last_dropped_turns"], limit=8)}

## Critical Context
Summary generation was unavailable, so this is a best-effort deterministic fallback for {len(turns_to_summarize)} compacted message(s).{reason_text}"""
        # Per-turn truncation cuts [SKILL_PRUNED] markers; re-derive from raw turns and re-inject.
        # Ghost-skill defense (#32106): the fallback's per-turn truncation (``_FALLBACK_TURN_MAX_CHARS``)
        # routinely cuts [SKILL_PRUNED: ...] markers out of the compacted turns. Re-derive the ghosted
        # skills from the raw turn contents and re-inject deterministically, exactly like the LLM-summary
        # path.
        _pruned_names = _cc()._collect_ghosted_skill_names(turns_to_summarize)
        del _pruned_names[_cc()._MAX_PRUNED_SKILL_MARKERS:]
        summary = self._with_summary_prefix(_cc()._redact_compaction_text(body.strip()))
        summary = elide(summary, _cc()._FALLBACK_SUMMARY_MAX_CHARS)
        # Re-inject AFTER the size cap: markers live at the end, where truncation cuts.
        summary = _cc()._reinject_pruned_skill_markers(summary, _pruned_names)
        return self._augment_summary_lean(summary, turns_to_summarize)

    def _demote_stale_tail_tools(self, messages: list[dict[str, Any]], tail_start: int) -> list[dict[str, Any]]:
        """Lean mode: demote stale tail tool results to recovery stubs (``demote_stale_tail_tools``)."""
        result, demoted = demote_stale_tail_tools(messages, tail_start, getattr(self, "_session_id", "") or "")
        if demoted and not self.quiet_mode:
            logger.info("Lean tail: demoted %d stale tool result(s)", demoted)
        return result

    def _augment_summary_lean(self, summary: str, turns_to_summarize: list[dict[str, Any]]) -> str:
        """Append deterministic lean-mode sections to a summary; no-op in legacy mode."""
        if getattr(self, "tail_mode", "lean") != "lean":
            return summary
        for heading, build in (
            (_cc()._LEAN_ANCHOR_HEADING, lambda: _cc()._redact_compaction_text(_cc()._build_anchor_index(turns_to_summarize))),
            (_cc()._LEAN_USER_MESSAGES_HEADING, lambda: _cc()._redact_compaction_text(_cc()._build_verbatim_user_section(turns_to_summarize))),
            (_cc()._LEAN_RECOVERY_HEADING, lambda: _cc()._build_recovery_footer(getattr(self, "_session_id", "") or "", len(turns_to_summarize))),
        ):
            if heading not in summary:
                summary += build()
        return summary

    def _record_summary_input_coverage(self, coverage: dict[str, int]) -> None:
        """Expose lean sampling coverage without including transcript content in telemetry."""
        telemetry = getattr(self, "_active_compression_telemetry", None)
        if not isinstance(telemetry, dict):
            return
        telemetry.update({
            "summary_input_chars": coverage["input_chars"],
            "summary_input_sampled_chars": coverage["sampled_chars"],
            "summary_input_omitted_chars": coverage["omitted_chars"],
            "summary_input_record_count": coverage["record_count"],
            "summary_input_sampled_record_count": coverage["sampled_record_count"],
            "summary_input_elided_record_count": coverage["elided_record_count"],
        })

    def _fallback_to_main_for_compression(
        self, e: Exception, reason: str, failed_model: Optional[str] = None
    ) -> None:
        """Fall back from a separate ``summary_model`` to the main model: record the aux failure, clear model + cooldown.

        ``failed_model`` names the model that actually failed — an ``auto`` route resolves one per call
        without setting ``summary_model``, so without it the user warning would have no model to name
        (#116472)."""
        failed = str(
            failed_model or self.summary_model or getattr(self, "_last_aux_resolved_model", "") or ""
        ).strip()
        self._summary_model_fallen_back = True
        logger.warning(
            "Summary model '%s' %s (%s). Falling back to main model '%s' for compression.",
            failed or "(auto)", reason, e, self.model,
        )
        self._last_aux_model_failure_error = _cc()._short_error_text(e)
        self._last_aux_model_failure_model = failed or None
        telemetry = getattr(self, "_active_compression_telemetry", None)
        if isinstance(telemetry, dict):
            telemetry["fallback_used"] = True
            telemetry["failure_class"] = telemetry.get("failure_class") or "aux_model_fallback"
        self.summary_model = ""  # empty = use main model
        self._clear_compression_failure_cooldown()  # no cooldown — retry immediately

    def _call_summary_llm(self, messages: list[dict[str, str]], prompt_started_at: float, data_use: frozenset[str] = frozenset()) -> str:
        """Issue the single aux summary call; return validated content text.
        ``messages`` is the ``[system, user]`` pair from ``_build_summary_prompt``.
        Raises RuntimeError for empty content or a length-truncated (PARTIAL) summary so the failure
        routes through main-model fallback + cooldown instead of wiping the compacted turns."""
        # call_llm writes the route it actually selected; never pre-resolve a second, stale pair.
        _aux_route: dict[str, str] = {}
        call_kwargs: dict[str, Any] = {
            "task": "compression",
            "main_runtime": {
                "model": self.model, "provider": self.provider, "base_url": self.base_url, "api_key": self.api_key,
                "api_mode": self.api_mode,
            },
            "messages": list(messages), "route_info": _aux_route, "data_use": data_use,
            # NO max_tokens: a forwarded hard cap truncates summaries (thinking models burn it). Timeout: call_llm config.
        }
        # Pinned route (stall fallback) replaces task routing so the retry leaves the stalled backend.
        self._apply_summary_route(call_kwargs, _cc()._pinned_summary_call_kwargs())
        # Compression is atomic: protect the in-flight summary call from a mid-turn gateway interrupt.
        # Without this, an incoming user message aborts the summary and compression falls back to a degraded
        # static marker, losing the real handoff (#23975). Re-entrant: a main-model retry (_generate_summary
        # recursion) re-enters harmlessly.
        _aux_call_start = time.monotonic()
        _latency_info: dict[str, int] = {"prompt_build_ms": max(0, int((_aux_call_start - prompt_started_at) * 1000))}
        call_kwargs["latency_info"] = _latency_info
        # Per-attempt observable (#114594): with this line a stalled attempt is distinguishable from a slow
        # one — silence before it is prompt build, silence after it is the summary provider.
        logger.info(
            "Compression summary call dispatched: model=%s prompt_chars=%s prompt_build_ms=%s",
            self.summary_model or self.model, f"{sum(len(m.get('content') or '') for m in messages):,}",
            _latency_info["prompt_build_ms"],
        )
        try:
            with aux_interrupt_protection():
                response = _cc().call_llm(**call_kwargs)
        finally:
            route_known = bool(_aux_route.get("provider") and _aux_route.get("model"))
            _aux_model = _aux_route.get("model") or self.summary_model or self.model or ""
            # Remember the resolved model for the failure path: an ``auto`` route picks one per call
            # without setting ``summary_model``, so only this names it in the user warning (#116472).
            self._last_aux_resolved_model = _aux_model or None
            self._record_aux_compression_call(
                prompt_messages=call_kwargs["messages"],
                # max_tokens is intentionally absent; .get() keeps the telemetry hook from breaking the call.
                max_tokens=call_kwargs.get("max_tokens"),
                duration_ms=int((time.monotonic() - _aux_call_start) * 1000),
                aux_provider=_aux_route.get("provider") or self.provider or "",
                aux_model=_aux_model,
                effective_aux_context=self.context_length if route_known and _aux_model == self.model else None,
                phase_timings=_latency_info,
            )
        if self._compression_cancelled():
            raise AuxiliaryExplicitCancellation()
        self._note_aux_route_fallback(_aux_route)
        # Reasoning-field fallback (DeepSeek/Qwen/Kimi put the summary in reasoning_content); capped.
        content = extract_content_or_reasoning(response, max_reasoning_chars=8000)
        where = f"(provider={self.provider or 'auto'} model={self.summary_model or self.model})"
        # Some OpenAI-compatible proxies (e.g. cmkey.cn, one-api channels) return a well-formed HTTP 200
        # with an empty or whitespace-only ``content`` instead of an error or empty ``choices``. That
        # payload passes ``_validate_llm_response`` (a ``message`` exists), so it reaches here and would
        # otherwise be stored as a prefix-only summary with no body — silently wiping the compacted turns
        # and making the model forget the in-progress task (#11978, #11914). Treat empty content as a
        # failure so it routes through the same main-model fallback + cooldown machinery as a transport
        # error, rather than replacing real context with an empty summary.
        if not content.strip():
            raise RuntimeError(f"Context compression LLM returned empty content {where}")
        if _cc()._is_refusal_response(response, content):
            # Treat a refusal as unusable content. This deliberately reuses the
            # established fallback/cooldown/abort path for an empty body, so it
            # can never be committed as `_previous_summary`.
            raise RuntimeError(f"Context compression LLM returned refusal content {where}")
        # A finish_reason of "length" means the summarizer hit its output token cap mid-generation: the text
        # present is PARTIAL. Persisting a partial summary as the compaction checkpoint silently truncates
        # the conversation's memory — the cut-off text replaces the real middle turns AND is fed back into
        # every subsequent iterative update prompt, compounding the loss across compactions. Treat it as a
        # failure so it routes through the same main-model fallback + abort machinery as other degraded
        # responses instead of becoming a checkpoint. (Ported from earendil-works/pi#7048.)
        # A length stop means the merged rolling summary is partial — persisting it would silently drop the
        # tail of the merge and feed the cut-off text into every later micro-compact pass. Leave the
        # exchange unabsorbed instead; a later pass retries it. (Same class as _generate_summary's guard;
        # pi#7048.)
        if _cc()._response_finish_reason(response) == "length":
            raise RuntimeError(
                f"Context compression summary was truncated ({_cc()._TRUNCATED_SUMMARY_MARKER}): generation hit the output "
                f"token cap and the summary is incomplete {where}"
            )
        return content

    def _generate_summary(
        self, turns_to_summarize: list[dict[str, Any]], focus_topic: Optional[str] = None,
        memory_context: str = "", bypass_cooldown: bool = False,
    ) -> Optional[str]:
        """Structured summary of the turns (iterative update when a previous summary exists); None if all attempts fail."""
        prompt_started_at = time.monotonic()
        if self._compression_cancelled():
            raise AuxiliaryExplicitCancellation()
        # bypass_cooldown: provider-proven overflow gets ONE real attempt while armed.
        if prompt_started_at < self._summary_failure_cooldown_until and not bypass_cooldown:
            logger.debug(
                # See #100661.
                "Skipping context summary during cooldown (%.0fs remaining)",
                self._summary_failure_cooldown_until - prompt_started_at,
            )
            return None
        # Strict-redact inputs that bypass _serialize_for_summary (focus string, prior summary).
        if focus_topic:
            focus_topic = _cc()._redact_compaction_text(focus_topic)
        if self._previous_summary:
            self._previous_summary = _cc()._redact_compaction_text(self._previous_summary)
        summary_budget = self._compute_summary_budget(turns_to_summarize)
        # Ghost-skill defense: LLMs paraphrase [SKILL_PRUNED] markers away; collect the names
        # deterministically BEFORE the call (from the turn LIST, not the bounded text), re-inject after.
        _pruned_skill_names = list(dict.fromkeys(
            _cc()._collect_ghosted_skill_names(turns_to_summarize) + _cc()._extract_pruned_skill_names(self._previous_summary or "")
        ))[:_cc()._MAX_PRUNED_SKILL_MARKERS]
        # Lean mode even-samples oversized input (one bounded request, never a second).
        if getattr(self, "tail_mode", "lean") == "lean":
            records = self._serialize_records_for_summary(turns_to_summarize)
            slices: list = []
            content_to_summarize, coverage = self._sample_summary_records(records, slices)
            self._record_summary_input_coverage(coverage)
            # Typed turns (#146750): user, assistant tool_calls and tool output each keep their real role.
            # Typed rows (async-delegation results, notices; not /steer) and flagged nudges are not user input.
            typed_turns = typed_summary_messages(
                turns_to_summarize, records, slices,
                lambda m: self._is_real_user_turn(m) and not is_user_role_scaffolding(m),
                self._render_tool_args_for_summary,
            )
            content_to_summarize = TYPED_TURNS_POINTER
        else:
            typed_turns = []
            content_to_summarize = self._bound_summary_input(self._serialize_for_summary(turns_to_summarize))
        has_user_turn = getattr(self, "_summary_has_user_turn", None)
        if has_user_turn is None:
            has_user_turn = self._transcript_has_real_user_turn(turns_to_summarize)
        messages = self._build_summary_prompt(content_to_summarize, summary_budget, focus_topic, memory_context, has_user_turn)
        messages[1:1] = typed_turns
        messages[-1]["content"] += self._summary_language_anchor(turns_to_summarize) if has_user_turn else ""
        try:
            content = self._call_summary_llm(messages, prompt_started_at, data_use_requirement(turns_to_summarize))
            # Strip <think> blocks: they would be stored, injected, and compounded on every iterative update.
            from agent.agent_runtime_helpers import strip_think_blocks
            content = strip_think_blocks(None, content).strip() or content
            # The summarizer may echo secrets verbatim; redact the output too.
            summary = _cc()._redact_compaction_text(content.strip())
            # Restore any [SKILL_PRUNED] marker the summarizer paraphrased away (#32106).
            summary = _cc()._reinject_pruned_skill_markers(summary, _pruned_skill_names)
            summary = self._ground_historical_task_snapshot(summary, turns_to_summarize)
            summary = self._augment_summary_lean(summary, turns_to_summarize)
            self._validate_summary_user_provenance(summary, has_user_turn)
            # A detached stale attempt must not publish its late summary onto shared compressor state:
            # the fallback already advanced _previous_summary and owns the cooldown/error fields. The
            # candidate itself is discarded downstream by the working-attempt check; bail here so the
            # attribute writes never land. Entry-generation claims (lock sit-outs) do not count; the
            # working marker is the ownership boundary for summary state.
            from agent.conversation_compression import _raise_if_stale_attempt

            _raise_if_stale_attempt(self)
            self._record_summary_success(summary)
            return self._with_summary_prefix(summary)
        except Exception as e:  # health: allow BLE001 -- unchanged summary boundary: every failure goes to _on_summary_failure
            return self._on_summary_failure(e, turns_to_summarize, focus_topic, memory_context)
