"""Model identity and thresholds: what ``update_model`` recomputes and the caps/threshold percent
the compressor derives from them."""

from __future__ import annotations

import importlib
from typing import Any

from agent.context_compressor.mixin_surface import CompressorSurface
from agent.model_metadata import (
    MINIMUM_CONTEXT_LENGTH,
)


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionModelMixin(CompressorSurface):
    def preview_threshold_tokens(self, model: str, context_length: int, provider: str = "") -> int:
        """The trigger ``update_model`` would install, without mutating state."""
        return self._derive_trigger(model, context_length, provider)[2]

    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: Any = "", provider: str = "",
        api_mode: str = "", max_tokens: int | None = None,
    ) -> None:
        """Update model info after a model switch or fallback activation."""
        runtime_changed = (model, provider, base_url, api_mode) != (self.model, self.provider, self.base_url, self.api_mode)
        self.model, self.base_url, self.api_key, self.provider, self.api_mode = model, base_url, api_key, provider, api_mode
        self.context_length = context_length
        # max_tokens=None means "unspecified": keep the existing output reservation.
        # A switch that genuinely changes the output budget passes the new value explicitly. (#43547)
        if max_tokens is not None:
            self.max_tokens = self._coerce_max_tokens(max_tokens)
        if runtime_changed:
            # The aux ceiling was probed against the previous main runtime (an "auto" aux route follows the
            # main model); the caller re-runs the feasibility probe. A same-runtime recompute (overflow-reported
            # window, grown local window, tier cap) keeps it: the summariser did not change (#114707).
            self._aux_context_ceiling = None
        self._base_threshold_percent, self.threshold_percent, self.threshold_tokens = self._derive_trigger(
            model, context_length, provider)
        self._apply_threshold_tokens_cap()
        # Reset to None so the property recomputes via the mode-aware path (not the legacy formula).
        self._tail_token_budget = None
        _ = self.tail_token_budget  # eager recompute, same timing as before
        self.max_summary_tokens = min(int(context_length * 0.05), _cc()._SUMMARY_TOKENS_CEILING)
        # Old usage cannot price a new model. Clear it without arming the post-compaction
        # latch: the next response supplies usage or enables the usage-less fallback.
        self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = 0
        self._reset_real_usage_pairing()
        # Strikes were judged against the previous threshold; void them durably too.
        self._record_ineffective_compression_verdict(0)
        self._prellm_skip_count = 0
        if runtime_changed:
            self._fallback_compression_streak = 0
            self._persist_fallback_compression_streak()
            # Cooldowns are scoped to the failed model/provider; a switch gets an immediate attempt.
            self._clear_compression_failure_cooldown()
            # The overload budget rode those cooldowns; a new runtime restarts it too.
            self._reset_consecutive_overload_aborts()
        self._verify_compaction_cleared_threshold = self._last_compression_made_progress = False
        # Runway was computed against the previous model's trigger; clear the durable copy too.
        self._reset_proactive_prune_rearm()
        self._clear_durable_proactive_prune_rearm()

    # When the MINIMUM_CONTEXT_LENGTH floor binds on a small window, trigger near the top instead.
    _MIN_CTX_TRIGGER_RATIO = 0.85

    # Anti-thrash recovery: after this long blocked, allow ONE probe (counters drop to 1 strike).
    # Anti-thrash recovery window (#14694): once the ineffective breaker trips, automatic
    # compaction stays blocked for this long, then ONE probe attempt is allowed (the count drops to 1 strike,
    # so another ineffective pass re-trips immediately). Long enough that a genuinely incompressible session
    # isn't compacting in a loop; short enough that a session which has since grown real compressible
    # material recovers well before it rides into the provider's hard context limit.
    _ANTI_THRASH_RECOVERY_SECONDS = 300.0

    # Structural no-op (nothing eligible) is not an ineffective attempt: defer retries instead of striking.
    _STRUCTURAL_NO_OP_BACKOFF_SECONDS = 300.0

    @staticmethod
    def _coerce_max_tokens(value: Any) -> int | None:
        """Normalize max_tokens to a positive int, or None for "no reservation"."""
        try:
            ivalue = int(value) if value is not None else 0
        except (TypeError, ValueError):
            return None
        return ivalue if ivalue > 0 else None

    # Same normalization: a threshold_tokens cap is a positive int, or None for "no cap".
    _coerce_threshold_tokens_cap = _coerce_max_tokens

    def _apply_threshold_tokens_cap(self) -> None:
        """Clamp threshold_tokens to the configured cap (itself clamped to the context length) and to the
        auxiliary summariser's window when the feasibility probe installed one."""
        cap = self._effective_threshold_cap(self.context_length)
        if cap is not None and cap < self.threshold_tokens:
            self.threshold_tokens = cap
        # Durable, so every recomputation honours it rather than a one-time assignment (#114707).
        _aux_ceiling = getattr(self, "_aux_context_ceiling", None)
        if isinstance(_aux_ceiling, int) and 0 < _aux_ceiling < self.threshold_tokens:
            self.threshold_tokens = _aux_ceiling

    @staticmethod
    def _effective_threshold_percent(context_length: int, threshold_percent: float) -> float:
        """Raise-only small-context threshold floor: models under 512K trigger at >= 75%."""
        if context_length and context_length < _cc()._SMALL_CTX_WINDOW_LIMIT:
            return max(threshold_percent, _cc()._SMALL_CTX_THRESHOLD_PERCENT)
        return threshold_percent

    @staticmethod
    def _effective_input_window(context_length: int, max_tokens: int | None) -> int:
        """Usable input budget: the window minus the output reservation, or the whole window when the reservation
        is unset or leaves nothing."""
        effective_window = context_length - (max_tokens or 0)
        return effective_window if effective_window > 0 else context_length

    @staticmethod
    def _compute_threshold_tokens(
        context_length: int, threshold_percent: float, max_tokens: int | None = None,
    ) -> int:
        """Compute the compaction trigger in tokens from the effective input budget.
        Base is ``(context_length - max_tokens) * threshold_percent`` floored at MINIMUM_CONTEXT_LENGTH;
        when the floor binds it is capped at 85% of the budget so small windows can still fire.

        The base value is ``effective_input_budget * threshold_percent``, floored at
        ``MINIMUM_CONTEXT_LENGTH`` so large-context models don't compress prematurely at 50%. BUT that floor
        degenerates at small windows: for a model whose ``context_length`` is at/below the minimum (e.g. a
        64K local model), ``max(0.5*64000, 64000) == 64000`` makes the threshold equal the ENTIRE window —
        auto-compression can never fire because the provider rejects the request before usage reaches 100%
        (#14690).
        The provider reserves ``max_tokens`` of output space out of the same window, so the usable INPUT
        budget is ``context_length - max_tokens``. With a large ``max_tokens`` (e.g. 65536 on a custom
        provider) the input budget is materially smaller than the raw window, and a threshold based on the
        full window lets the session hit a provider 400 before compaction fires (#43547). The percentage and
        the degenerate-window check below both operate on the effective input budget. ``max_tokens=None``
        (provider default) conservatively assumes no reservation (full window).
        """
        effective_window = _cc().ContextCompressor._effective_input_window(context_length, max_tokens)
        pct_value = int(effective_window * threshold_percent)
        floored = max(pct_value, MINIMUM_CONTEXT_LENGTH)
        # The floor must not consume output headroom: cap at 85% when it is the binding term. Near-minimum windows
        # otherwise trigger at ~98%, and providers that silently clip over-window prompts (ollama) never raise the
        # overflow backstop, so the session wedges. An explicit threshold_percent above 85% is user intent; not capped.
        trigger_cap = int(effective_window * _cc().ContextCompressor._MIN_CTX_TRIGGER_RATIO)
        if effective_window > 0 and floored > pct_value and floored > trigger_cap:
            floored = max(pct_value, trigger_cap)
        # A percentage at/above the window is unreachable; trigger at 85% instead.
        if effective_window > 0 and floored >= effective_window:
            return max(1, min(trigger_cap, effective_window - 1))
        return floored
