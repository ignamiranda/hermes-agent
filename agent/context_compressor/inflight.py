"""The in-flight user task: finding the turn the model has not answered yet and re-appending it
after compaction."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from agent.context_compressor.mixin_surface import CompressorSurface
from agent.context_compressor_tail import (
    tail_cut_pricer,
    tail_cut_progress_floor,
)

logger = logging.getLogger("agent.context_compressor")


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


class CompressionInflightMixin(CompressorSurface):
    def _ensure_last_n_user_messages_in_tail(
        self, messages: list[dict[str, Any]], cut_idx: int, head_end: int, n: int,
    ) -> int:
        """Keep the last N actionable user messages in the tail; n <= 1 delegates to the single-message method.

        Only REAL actionable user turns count toward N — the collector uses the same
        ``_is_actionable_user_turn`` / ``_is_synthetic_compression_user_turn`` pair as
        ``_find_last_user_message_idx``, so blank platform echoes, compaction handoffs, continuation
        markers, and todo-snapshot rows never consume a slot (#69291 bug class).
        A user message is already a clean boundary — there is no tool_call/result group that spans across
        it, so ``_align_boundary_backward`` is intentionally NOT called. Calling it can pull the cut past
        the user message into the preceding assistant(tool_calls)→tool group and split it (#22566).
        """
        if n <= 1:
            return self._ensure_last_user_message_in_tail(messages, cut_idx, head_end)

        # A user message is already a clean boundary: deliberately NO _align_boundary_backward
        # here, it would pull the cut into the preceding tool group and split it.
        user_indices = self._real_user_indices_desc(messages, head_end)
        if not user_indices or user_indices[min(n, len(user_indices)) - 1] >= cut_idx:
            return cut_idx
        return max(user_indices[min(n, len(user_indices)) - 1], head_end + 1)

    def _find_turn_pair_end(self, messages: list[dict[str, Any]], user_idx: int) -> int:
        """Index after the turn-pair (user -> assistant -> tools) at *user_idx*; ``user_idx + 1`` when no reply yet."""
        idx = user_idx + 1
        if idx >= len(messages) or messages[idx].get("role") != "assistant":
            return idx  # no assistant reply immediately following
        return self._align_boundary_forward(messages, idx + 1)

    def _stale_thinking_on_wire(self) -> bool:
        """Whether the route replays stale thinking every turn; tail walks and preflight MUST agree or compaction loops."""
        try:
            from agent.message_sanitization import stale_thinking_reaches_wire
            return stale_thinking_reaches_wire(
                *(getattr(self, attr, "") or "" for attr in ("api_mode", "provider", "model", "base_url"))
            )
        except Exception:
            return False

    def _native_anthropic_budget(self):
        """Tail prices on a preserved-thinking native Anthropic route, else None (``context_compressor_tail``)."""
        from agent.context_compressor_tail import native_anthropic_tail_prices
        return native_anthropic_tail_prices(self)

    def _find_tail_cut_by_tokens(
        self, messages: list[dict[str, Any]], head_end: int, token_budget: int | None = None,
        *, allow_split_turn: bool = True,
    ) -> int:
        """Walk backward accumulating tokens until the budget; return the tail start index.
        Optional rows are bounded by a 1.5x soft ceiling. Required last-user/last-assistant (and
        multi-user) anchors and their atomic tool groups may exceed it; tool groups are never split.
        ``allow_split_turn`` is disabled by rolling micro-compaction, which consumes complete
        exchanges only; batch/manual compaction enables it so an oversized active turn can progress."""
        if token_budget is None:
            token_budget = self.tail_token_budget
        n = len(messages)
        # Bounded recent-message floor: protect_last_n is a minimum up to a cap so bulky tool runs
        # aren't all kept.
        available_tail = max(0, n - head_end - 1)
        min_tail_floor = max(3, min(self.protect_last_n, _cc()._MAX_TAIL_MESSAGE_FLOOR))
        # Keep >= 2 non-head messages summarizable so a tiny middle still saves messages.
        compressible_tail_cap = max(3, available_tail - 2)
        min_tail = min(min_tail_floor, compressible_tail_cap, available_tail) if available_tail > 1 else 0
        soft_ceiling = self._tail_soft_ceiling(token_budget)
        # The count floor is opportunistic: oversized optional rows must not ride it past the token
        # ceiling (#108647), so the walk runs floorless whenever the ceiling can hold at least the wire
        # overhead of that many empty rows. Only when it cannot does the continuity floor win — no
        # token-respecting floor exists then. Required user/assistant anchors and atomic tool groups
        # are applied below and may still necessarily exceed the ceiling.
        walk_floor = 0 if soft_ceiling >= min_tail * _cc()._estimate_msg_budget_tokens({}) else min_tail
        price = tail_cut_pricer(self, messages, head_end)
        cut_idx, accumulated = self._walk_tail_budget(messages, head_end, soft_ceiling, walk_floor, cut_at_break=False, price=price)
        # Whole transcript fits soft_ceiling: re-cut with the raw budget so a worthwhile middle exists (else #40803 loop).
        if cut_idx <= head_end and 0 < accumulated <= soft_ceiling:
            cut_idx, _ = self._walk_tail_budget(messages, head_end, token_budget, min_tail, cut_at_break=True, price=price)

        fallback_cut = n - min_tail
        # The newest row never leaves the tail, whatever its role. When it alone exceeds the ceiling the walk accepts
        # nothing, and a cut at ``n`` summarised e.g. the pending tool round the model had not read (the split below
        # then took the whole turn); aligning from ``n - 1`` keeps that row's group whole, as atomic groups may
        # exceed the ceiling.
        cut_idx = min(cut_idx, n - max(walk_floor, 1))
        # Small conversations: force a cut after the head so compression still removes something.
        if cut_idx <= head_end:
            cut_idx = max(fallback_cut, head_end + 1)
        cut_idx = self._align_boundary_backward(messages, cut_idx)
        # Anchors below keep the most recent user turn (active task, #10896) and the latest visible
        # assistant reply (#29824) in the tail; each only walks the cut backward, so chaining them is
        # normally monotonic. One bounded exception: when a single in-progress turn alone exceeds the
        # soft ceiling, anchoring its opening request retains the whole turn and blows the budget by
        # design — then the clean tool-group boundary above wins and that request rides the handoff
        # (#80449). The N-user promise (#70250) is never relaxed.
        last_user_idx = self._find_last_user_message_idx(messages, head_end)
        user_anchored_cut = self._ensure_last_user_message_in_tail(messages, cut_idx, head_end)
        split_oversized_turn = False
        # ``user_anchored_cut < cut_idx`` means the anchor found a real user turn strictly inside the
        # compressible region (see ``_ensure_last_user_message_in_tail``), so ``last_user_idx`` is a
        # valid index into that region from here on.
        if (
            allow_split_turn
            and user_anchored_cut < cut_idx
            # The handoff can restate text, but cannot replace an audio, image,
            # or unknown structured input with its text-only projection.
            and _cc()._is_text_only_content(messages[last_user_idx].get("content"))
            # A single oversized user message is indivisible and must stay verbatim in the tail; this
            # exception is only for aggregate turn growth after a normally sized opening request.
            and _cc()._estimate_msg_budget_tokens(messages[last_user_idx]) <= soft_ceiling
            # The token ceiling is the only size guard: the request is restated verbatim after the
            # handoff, so a character cap only pinned long requests (e.g. /goal prompts) in place.
            # Only split when there is real turn body to summarize: if the oversized weight is the
            # active turn's own newest group, the pre-anchor cut retains it anyway, so taking the
            # active request out of the tail buys no reclaim and loses the #10896 anchor.
            and any(messages[i].get("tool_calls") for i in range(last_user_idx, cut_idx))
            # ...and only when the anchored region really is over the ceiling: a short transcript
            # (whole session under the budget) anchors for free, so the exception must not fire.
            # Measured with the walk's own accounting (#84371), not a second thought-charge rule.
            and self._walk_tail_budget(
                messages, user_anchored_cut, soft_ceiling, 0, cut_at_break=False
            )[0] > user_anchored_cut
        ):
            split_oversized_turn = True
            if not self.quiet_mode:
                logger.debug(
                    "Active turn exceeds protected-tail soft ceiling; keeping tool-group-aligned "
                    "mid-turn cut at index %d instead of anchoring user message %d (#80449)",
                    cut_idx, last_user_idx,
                )
        else:
            cut_idx = user_anchored_cut
        # An older visible assistant reply can precede the active user turn; under the split above,
        # pulling back to it would undo the bounded exception.
        if not split_oversized_turn:
            asst_anchored_cut = self._ensure_last_assistant_message_in_tail(messages, cut_idx, head_end)
            # The assistant anchor needs the same bound the user anchor got in #80449. In a long
            # agentic turn whose assistant rows only carry tool_calls (no text reply yet), the
            # newest text-bearing assistant is the PREVIOUS turn's closer: anchoring to it retains
            # the whole oversized active turn, the middle collapses to nothing, and the session
            # wedges in no_progress (#131412). When the anchored region holds tool-call bodies and is
            # over the soft ceiling, keep the walk's tool-group-aligned cut instead.
            if (
                asst_anchored_cut < cut_idx
                and allow_split_turn
                and any(messages[i].get("tool_calls") for i in range(asst_anchored_cut, cut_idx))
                # Priced like the walk (#84371): stale thinking the wire never carries must not trip it.
                and sum(map(self._tail_row_pricer(messages), range(asst_anchored_cut, cut_idx))) > soft_ceiling
            ):
                if not self.quiet_mode:
                    logger.debug(
                        "Assistant reply anchor would retain an over-ceiling region; keeping "
                        "tool-group-aligned cut at index %d instead of anchoring to %d (#131412)",
                        cut_idx, asst_anchored_cut,
                    )
            else:
                cut_idx = asst_anchored_cut

        # Optional multi-user anchor; n<=1 is gated here (not delegated): re-running the single-user anchor after
        # the assistant anchor could re-trigger its forward turn-pair push. Runs even under the split: the
        # N-user promise (#70250) is a user-facing setting and must outrank the budget, so it pulls the cut
        # back to the Nth user turn — which is why the split only ever relaxes the single-user anchor.
        # getattr: plugin engines and __new__ doubles skip __init__.
        _min_tail_users = getattr(self, "min_tail_user_messages", 1)
        if isinstance(_min_tail_users, int) and not isinstance(_min_tail_users, bool) and _min_tail_users > 1:
            cut_idx = self._ensure_last_n_user_messages_in_tail(messages, cut_idx, head_end, _min_tail_users)

        # Floor guarantees progress (>= 1 non-handoff message claimed); re-align FORWARD only so a raised cut
        # can't split a tool group (backward would give the floor's message back).
        return min(n, self._align_boundary_forward(messages, max(cut_idx, tail_cut_progress_floor(self, messages, head_end, cut_idx))))
