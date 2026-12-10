"""Message copies, checkpoint sidecars, archive watermarks and the salvage path for a transcript
that grew before it could be summarized."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Optional

from agent.context_compressor_tail import (
    elide_keeping_skill_safety_rule,
)
from agent.model_metadata import (
    estimate_messages_tokens_rough,
)
from session_rules.turns import (
    _DB_PERSISTED_MARKER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _SUMMARY_END_MARKER,
    user_originated_turn_view,
)


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


def _fresh_compaction_message_copy(msg: dict[str, Any]) -> dict[str, Any]:
    """Copy a message for compaction assembly without persistence markers (``_strip_persistence_markers`` is authoritative)."""
    fresh = msg.copy()
    fresh.pop(_DB_PERSISTED_MARKER, None)
    return fresh


def _template_visible_role(message: Any) -> Optional[str]:
    """Role as counted by strict chat-template alternation checks.
    Mistral-family templates exempt ``tool`` rows and assistant rows with ``tool_calls`` from
    alternation. Returns ``None`` for messages the check skips."""
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    return None if role == "tool" or (role == "assistant" and message.get("tool_calls")) else role


def _last_template_visible_role(messages: list[dict[str, Any]]) -> Optional[str]:
    """Last role a strict alternation template would count in *messages*.

    ``None`` when every row is template-exempt (tool flow only).
    """
    return next(
        (
            role
            for role in (_template_visible_role(m) for m in reversed(messages))
            if role is not None
        ),
        None,
    )


def _strip_persistence_markers(messages: list[dict[str, Any]]) -> None:
    """Enforce the invariant: no assembled message carries a persistence marker.
    A leaked ``_db_persisted`` makes the child-session rotation flush skip the row, losing it from state.db.
    Per-copy-site strips are positional and re-leak when a copy site is added; this terminal sweep makes the
    guarantee structural. Run once on the fully assembled list; mutates in place (compaction-local copies)."""
    for msg in messages:
        if isinstance(msg, dict):
            msg.pop(_DB_PERSISTED_MARKER, None)


class StaleHeldHistory(RuntimeError):
    """The history a lease-less rewrite holds is no longer the session's live generation.

    Its newest exact row is inactive: another compaction already committed (a ``/compress`` on this or
    another surface, or an earlier prune/micro pass). Published anyway, the stale rewrite would archive the
    winner's rows under the lease-less watermark and clone them back as a "concurrent tail" — two summary
    generations live. Prune and micro-compaction hold no compression lease, so they abort on this instead.
    """


def _archive_watermark_for(session_db: Any, session_id: str, held: list[dict[str, Any]],
                           start_watermark: Optional[int] = None, *, persistence: Any = None) -> Optional[int]:
    """The archive watermark for a commit that rewrites the history this process holds.

    Without one, ``archive_and_compact`` archives every active row, including turns another surface appended
    to the same session since this process loaded it (a Desktop session continued from Telegram) and rows
    that arrived while the commit was being built. Those never reached this process, so they would be marked
    summarized away with no summary holding them: still displayed and searchable, but gone from the model's
    history. Capping at the newest row the process held sends them down the
    concurrent-append path instead (cloned after the new set), the same rule the in-place compaction commit
    applies. *start_watermark* is the store's watermark from before any slow step; it defaults to now.
    A store without the watermark API keeps today's archive-everything commit.

    Raises :class:`StaleHeldHistory` when the newest held exact row is no longer active. The in-place commit
    falls back to the lease watermark there because its lease rules out an overlapping compaction; prune and
    micro-compaction hold no lease, so for them that fallback would publish a stale generation beside the one
    that won. ``persistence`` is the storage interface handle the reads go through when the store has one.
    """
    if persistence is not None:
        if start_watermark is None:
            start_watermark = int(persistence.messages.active_watermark(session_id).last_active or 0)
    else:
        watermark_of = getattr(session_db, "get_active_message_watermark", None)
        if not callable(watermark_of) or not callable(getattr(session_db, "get_message_role", None)):
            return None
        if start_watermark is None:
            start_watermark = watermark_of(session_id)
    from agent.conversation_compression import held_archive_watermark
    return held_archive_watermark(session_db, session_id, start_watermark, held, stale_raises=True,
                                  persistence=persistence)


def stamp_db_persisted_markers(messages: list[dict[str, Any]]) -> None:
    """Fulfil the post-commit contract of ``SessionDB.archive_and_compact()``.
    Single stamp site for all callers. Call ONLY after the commit succeeded, on the dict instances the
    caller keeps live. Needed because compress() output is marker-swept for the ROTATION flush; an
    in-place commit returned unstamped is re-INSERTed as new by the next persist walk and the transcript
    doubles on every compaction."""
    for msg in messages:
        if isinstance(msg, dict):
            msg[_DB_PERSISTED_MARKER] = True


def _is_checkpoint_item(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "compaction"


def _newest_checkpoint_carrier(messages: list[dict[str, Any]], key: str) -> int:
    """Index of the last assistant message carrying a ``type: "compaction"`` item under *key*, or -1.
    Transcript-side mirror of ``native_compaction.prune_pre_checkpoint_items``' newest-run-wins rule:
    the wire builder drops every checkpoint before the last one, so this is the only carrier whose
    checkpoint can still reach a request."""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        items = msg.get(key)
        if isinstance(items, list) and any(_is_checkpoint_item(item) for item in items):
            return i
    return -1


def _set_sidecar(msg: dict[str, Any], key: str, kept: list[Any]) -> None:
    """Filter items, never leave an empty sidecar behind."""
    if kept:
        msg[key] = kept
    else:
        msg.pop(key, None)


def drop_shadowed_checkpoints(
    messages: list[dict[str, Any]], key: str = "codex_reasoning_items", *, before: Optional[int] = None,
) -> list[int]:
    """Drop ``type: "compaction"`` items from every assistant row older than the newest carrier (rows at
    index >= *before* are left alone). A checkpoint a newer carrier shadows has no reader on any wire:
    ``prune_pre_checkpoint_items`` rebuilds each request around the newest checkpoint run and the replay
    gate drops checkpoints wholesale once native compaction is ineligible. Non-checkpoint items stay.
    In place; returns the indices rewritten."""
    newest = _newest_checkpoint_carrier(messages, key)
    stop = newest if before is None else min(newest, before)
    rewritten: list[int] = []
    for i in range(max(stop, 0)):
        msg = messages[i]
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        items = msg.get(key)
        if not isinstance(items, list) or not any(_is_checkpoint_item(item) for item in items):
            continue
        _set_sidecar(msg, key, [item for item in items if not _is_checkpoint_item(item)])
        rewritten.append(i)
    return rewritten


def _prune_stale_reasoning_replay(messages: list[dict[str, Any]]) -> int:
    """Drop shadowed ``type: "compaction"`` checkpoints from assistant turns older than the active one; only the
    NEWEST survives (``drop_shadowed_checkpoints``): a shadowed one was still copied into the compacted transcript
    and every child session built from it (#102374). Per-turn ``codex_reasoning_items`` are never pruned: the
    compacted list becomes canonical history, the wire builder already filters per issuer/model, and a later
    switch to a route that reads earlier-turn reasoning needs them. In place; returns pruned message count."""
    # Active turn = everything after the last real user message; synthetic
    # continuation rows and tool results never mark a turn boundary.
    last_user_idx = _cc()._last_index_with_role(messages, "user")
    if last_user_idx < 0:
        return 0
    pruned = set()
    for key in _cc()._STALE_REPLAY_PRUNE_KEYS:
        pruned.update(drop_shadowed_checkpoints(messages, key, before=last_user_idx))
    return len(pruned)


_SALVAGE_SUMMARY_MAX_CHARS = 8_000


_SALVAGE_KEEP_RECENT_TOOLS = 2


def _looks_like_compaction_summary(msg: dict[str, Any], content: str) -> bool:
    # Only cap standalone handoffs; merged carriers contain live user text. Content heuristics never
    # authorize mutating a live turn: require the private compressor marker. Tool messages are
    # handled only by the stub/keep-recent pass.
    role = msg.get("role")
    if (
        not content.rstrip().endswith(_SUMMARY_END_MARKER)
        or content.startswith(_MERGED_PRIOR_CONTEXT_HEADER)
        or role == "tool"
        or (role in ("user", "assistant") and not msg.get(_cc().COMPRESSED_SUMMARY_METADATA_KEY))
    ):
        return False
    head = content[:280]
    return bool(msg.get(_cc().COMPRESSED_SUMMARY_METADATA_KEY)) or "CONTEXT COMPACTION" in head or "Conversation Summary" in head


def _salvage_reduce_todo_snapshot(out: list[dict[str, Any]]) -> None:
    """Last-resort shrink: drop the synthetic todo snapshot, keeping only a pruned-skill reload notice if present."""
    from agent.conversation_compression import _PRUNED_SKILL_RELOAD_NOTICE_HEADER
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if not isinstance(msg, dict) or not (msg.get("_todo_snapshot_synthetic") and msg.get("role") == "user"):
            continue
        content = msg.get("content")
        notice_idx = content.find(_PRUNED_SKILL_RELOAD_NOTICE_HEADER) if isinstance(content, str) else -1
        if isinstance(content, str) and notice_idx >= 0:
            msg["content"] = content[notice_idx:]
        else:
            del out[i]
        return


def salvage_grown_transcript(
    original: list[dict[str, Any]], candidate: list[dict[str, Any]], budget: Optional[int] = None,
) -> Optional[list[dict[str, Any]]]:
    """Mechanically shrink a compression candidate (copies, cheapest loss first); ``None`` unless strictly smaller.
    Never strips reasoning (text or encrypted items): the result becomes canonical history replay reads."""
    if not candidate or not original:
        return None
    if budget is None:
        budget = estimate_messages_tokens_rough(original)
    if budget <= 0:
        return None

    out = [dict(msg) if isinstance(msg, dict) else msg for msg in candidate]
    tool_indices = [i for i, msg in enumerate(out) if isinstance(msg, dict) and msg.get("role") == "tool"]
    keep_tools = set(tool_indices[-_SALVAGE_KEEP_RECENT_TOOLS:])
    for index, msg in enumerate(out):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and index not in keep_tools:
            content = msg.get("content")
            if isinstance(content, str) and len(content) > _cc()._PRUNE_MIN_CHARS:
                msg["content"] = _cc()._PRUNED_TOOL_PLACEHOLDER
        content = msg.get("content")
        if (
            isinstance(content, str)
            and len(content) > _SALVAGE_SUMMARY_MAX_CHARS
            and _looks_like_compaction_summary(msg, content)
        ):
            msg["content"] = elide_keeping_skill_safety_rule(content, _SALVAGE_SUMMARY_MAX_CHARS) + "\n\n" + _SUMMARY_END_MARKER
    _prune_stale_reasoning_replay(out)
    if estimate_messages_tokens_rough(out) >= budget:
        _salvage_reduce_todo_snapshot(out)
    has_user = any(isinstance(message, dict) and message.get("role") == "user" for message in out)
    return out if has_user and estimate_messages_tokens_rough(out) < budget else None


# Bounded probe: catch the restored head plus a few stacked handoff/ack turns
# without treating arbitrary summary-looking live-tail rows as proof of a resume.
_RESTART_HANDOFF_PROBE_EXTRA_MESSAGES = 4


@dataclass
class _HandoffScan:
    """Result of ``ContextCompressor._scan_window_handoffs``."""

    turns_to_summarize: list[dict[str, Any]]
    summary_indices: set
    tail_start: int
    previous_summary_before: Optional[str]
    has_user_turn_before: Optional[bool]


def is_user_originated_turn(message: Any) -> bool:
    """True for human-authored user turns (not compaction scaffolding); dispatchers must use this, not a bare role check."""
    return user_originated_turn_view(message) is not None
