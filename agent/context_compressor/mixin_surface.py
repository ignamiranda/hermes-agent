"""What a ``ContextCompressor`` mixin may read from its host.

The compressor's method groups are mixins composed onto ``ContextCompressor`` (``compressor.py``); a
mixin calls methods and reads state another mixin or the core declares. A type checker reads one
module at a time, so each of those names is declared once here and every mixin takes this class as a
base. Declarations only: the owning mixin supplies the signature and the body, the runtime class adds
no attribute, and ``Any`` is deliberate -- the surface says a name exists, not what it takes, so a
mixin cannot be typed against a signature it does not own.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    class CompressorSurface:
        """Declarations of the cross-mixin surface (never instantiated, never a runtime base)."""

        _ANTI_THRASH_RECOVERY_SECONDS: Any
        _STRUCTURAL_NO_OP_BACKOFF_SECONDS: Any
        _adopt_prepared_summary: Any
        _align_boundary_backward: Any
        _align_boundary_forward: Any
        _anti_thrash_recovery_deadline: Any
        _apply_summary_route: Any
        _assemble_with_archive_list: Any
        _begin_compression_telemetry: Any
        _blank_echo_indices_after: Any
        _bound_summary_input: Any
        _build_static_fallback_summary: Any
        _build_summary_prompt: Any
        _clear_compression_failure_cooldown: Any
        _clear_durable_proactive_prune_rearm: Any
        _clear_terminal_summary_failures: Any
        _commit_window: Any
        _compression_cancelled: Any
        _compute_threshold_tokens: Any
        _config_threshold_percent: Any
        _demote_unread_at: Any
        _derive_trigger: Any
        _durable_read: Any
        _durable_write: Any
        _effective_threshold_cap: Any
        _effective_threshold_percent: Any
        _ensure_last_assistant_message_in_tail: Any
        _ensure_last_user_message_in_tail: Any
        _fallback_anchors: Any
        _fallback_compression_streak: Any
        _fallback_streak_skip: Any
        _feasibility_skip: Any
        _finalize_compressed: Any
        _find_context_summaries: Any
        _find_last_user_message_idx: Any
        _find_tail_cut_by_tokens: Any
        _find_turn_pair_end: Any
        _ground_historical_task_snapshot: Any
        _ineffective_compression_count: Any
        _is_actionable_user_turn: Any
        _is_context_summary_message: Any
        _is_real_user_turn: Any
        _load_durable: Any
        _load_fallback_compression_streak: Any
        _load_fallback_probe_at: Any
        _native_anthropic_budget: Any
        _note_aux_route_fallback: Any
        _on_summary_failure: Any
        _persist_fallback_compression_streak: Any
        _plan_compaction_window: Any
        _pressure_demote_tail: Any
        _protect_head_size: Any
        _real_user_indices_desc: Any
        _record_aux_compression_call: Any
        _record_compression_regions: Any
        _record_ineffective_compression_verdict: Any
        _record_structural_no_op: Any
        _record_summary_success: Any
        _refresh_durable_guards: Any
        _reset_consecutive_overload_aborts: Any
        _reset_proactive_prune_rearm: Any
        _reset_real_usage_pairing: Any
        _sample_summary_records: Any
        _set_anti_thrash_recovery_deadline: Any
        _set_fallback_probe_at: Any
        _spared_pending_tool_round: Any
        _stale_thinking_on_wire: Any
        _strip_context_summary_handoff_message: Any
        _strip_summary_prefix: Any
        _structural_no_op_backoff_until: Any
        _summarize_window: Any
        _summary_failure_cooldown_until: Any
        _summary_language_anchor: Any
        _tail_row_pricer: Any
        _tail_soft_ceiling: Any
        _take_prepared_summary: Any
        _transcript_has_real_user_turn: Any
        _validate_summary_user_provenance: Any
        _walk_tail_budget: Any
        _with_summary_prefix: Any
        abort_on_summary_failure: Any
        api_key: Any
        api_mode: Any
        base_url: Any
        context_length: Any
        get_active_compression_failure_cooldown: Any
        last_prompt_tokens: Any
        max_summary_tokens: Any
        max_tokens: Any
        model: Any
        model_thresholds: Any
        on_session_start: Any
        prepared_compaction: Any
        protect_last_n: Any
        provider: Any
        quiet_mode: Any
        tail_token_budget: Any
        threshold_percent: Any
        threshold_tokens: Any
        threshold_tokens_cap: Any

else:
    CompressorSurface = object
