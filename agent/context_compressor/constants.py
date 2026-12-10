"""Prompt text, marker keys, budget numbers and regexes: the vocabulary every other module reads."""

from __future__ import annotations

import importlib
import re

from agent.model_metadata import (
    CHARS_PER_TOKEN,
)


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


HISTORICAL_TASK_HEADING = "## Historical Task Snapshot"


SUMMARY_PREFIX = (
    # Jul 2026 (#65848 class): identical to the pre-#69619 prefix except it lacked the explicit "tools
    # remain fully active" clause — the strong REFERENCE ONLY framing bled into general tool-use suppression
    # (observed: 7 consecutive narration-only turns immediately after a compression event on a production
    # deployment).
    # Carveout era (#41607/#38364/#42812): "consistent → use as background" licensed stale-task resumption
    # on topic overlap.
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted "
    "into the summary below. This is a handoff from a previous context "
    "window — treat it as background reference, NOT as active instructions. "
    "Do NOT answer questions or fulfill requests mentioned in this summary; "
    "they were already addressed. "
    "Respond ONLY to the latest user message that appears AFTER this "
    "summary — that message is the single source of truth for what to do "
    "right now. "
    "If no user message appears AFTER this summary, do nothing: do not "
    "resume, wrap up, or continue work from "
    f"'{HISTORICAL_TASK_HEADING}' or any other section, do not call tools, "
    "and wait for a new user message. This handoff must never become the "
    "active turn by itself. (Exception: if tool results or your own "
    "tool calls appear after this summary, you are mid-way through an "
    "in-flight exchange — continue that exchange normally.) "
    "Topic overlap with the summary does NOT mean you should resume its "
    "task: even on similar topics, the latest user message WINS. Treat ONLY "
    "the latest message as the active task and discard stale items from "
    f"'{HISTORICAL_TASK_HEADING}' entirely — do not 'wrap up' or "
    "'finish' work described there unless the latest message explicitly "
    "asks for it. "
    "Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll "
    "back', 'just verify', 'don't do that anymore', 'never mind', a new "
    "topic) must immediately end any in-flight work described in the "
    "summary; do not re-surface it in later turns. "
    "IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system "
    "prompt is ALWAYS authoritative and active — never ignore or deprioritize "
    "memory content due to this compaction note. "
    "None of the above restricts HOW you work: your tools remain fully "
    "active — keep calling them normally for the active task (edit files, "
    "run commands, search) instead of merely narrating what you would do. "
    "The current session state (files, config, etc.) may reflect work "
    "described here — avoid repeating it:"
)


LEGACY_SUMMARY_PREFIX = "[CONTEXT SUMMARY]:"


# Underscore prefix ON PURPOSE: wire sanitizers strip ``_``-keys; strict gateways
# reject unknown keys, so a bare key would poison every request in the session.
COMPRESSED_SUMMARY_METADATA_KEY = "_compressed_summary"


COMPRESSED_SUMMARY_HAS_USER_TURN_KEY = "_compressed_summary_has_user_turn"


# Only micro markers may be superseded/defragged/rehydrated: a batch marker's
# content is NOT in the rolling micro summary, so rewriting one destroys history.
MICRO_COMPACT_MARKER_KEY = "_micro_compact_marker"


# ``display_metadata`` flag on a row the model reads but nobody typed as one message (micro-compaction's
# merge of adjacent user turns). Its source rows stay in display history, so display projections skip it.
MODEL_ONLY_DISPLAY_METADATA_KEY = "model_only"


# Carried-forward tail rows archive as rewind-style (active=0, compacted=0) so
# they don't duplicate live copies in recall; never persisted (unknown column).
_COMPACTION_TAIL_MARKER = "_compaction_tail"


PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY = "_proactive_prune_rearm_tokens"


PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY = "_proactive_prune_cold_credit"


PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR = {PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY: None, PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY: None}


_NO_USER_TASK_SENTINEL = "None. This session contains no user-authored turns."


COMPRESSION_CONTINUATION_USER_CONTENT = (
    "Continue from the compressed conversation context above. "
    "This marker exists because no human user turn was available."
)


# Content string is the authoritative marker: SessionDB drops ``_``-metadata.
MAX_ITERATIONS_SUMMARY_REQUEST = (
    "You've reached the maximum number of tool-calling iterations allowed. Please provide a final response "
    "summarizing what you've found and accomplished so far, without calling any more tools."
)


_MIN_SUMMARY_TOKENS = 2000


_SUMMARY_RATIO = 0.20


# Summaries above ~10K tokens are themselves a context-pressure source.
_SUMMARY_TOKENS_CEILING = 10_000


# After this many failures at one cursor, skip the exchange to avoid busy-looping.
_MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES = 3


# Prompt-side char cap on the serialized turn block (~40K tokens; head+tail kept,
# see _bound_summary_input). NEVER add a max_tokens wire cap on the summary call.
_SUMMARY_INPUT_MAX_CHARS = 160_000


_PRUNED_TOOL_PLACEHOLDER = "[Old tool output cleared to save context space]"


# 2.5% of the context window, clamped; floor keeps small models workable.
LEAN_TAIL_FLOOR_TOKENS = 10_000


LEAN_TAIL_CAP_TOKENS = 25_000


# Hard share of the window the verbatim tail may occupy, applied after either formula. The lean
# floor alone is 61% of a 16K window and 122% of an 8K one, so on a local 27B the "protected"
# tail WAS the whole request and every compaction pass summarised six rows and reclaimed nothing.
TAIL_MAX_CONTEXT_FRACTION = 0.20


# Newest-first budget, straddler truncated; lives inside the single summary message.
_LEAN_USER_MESSAGES_BUDGET_CHARS = 24_000  # ~6K tokens


_LEAN_USER_MESSAGE_MAX_CHARS = 4_000


_LEAN_USER_MESSAGES_HEADING = "## User Messages (verbatim, newest first)"


_LEAN_RECOVERY_HEADING = "## Context Recovery"


_SYNTHETIC_USER_ROW_PREFIXES = (
    "[System:", "[CONTEXT", "[PRIOR CONTEXT", "[IMPORTANT: Background", "[Your active task list",
    "[Planning state preserved", "[ASYNC DELEGATION", "[OUT-OF-BAND", "Cronjob Response:",
)


_CHARS_PER_TOKEN = CHARS_PER_TOKEN


# Fallback handoff preserves continuity anchors only, not a transcript copy.
_FALLBACK_SUMMARY_MAX_CHARS = 8_000


_FALLBACK_PREVIOUS_SUMMARY_MAX_CHARS = 3_000


_FALLBACK_TURN_MAX_CHARS = 700


_AUTO_FOCUS_MAX_TURNS = 3


_AUTO_FOCUS_TURN_MAX_CHARS = 260


_AUTO_FOCUS_MAX_CHARS = 700


_ACTIVE_TASK_MAX_CHARS = 1400


# Hard floor of verbatim recent messages when the budget is exhausted; using the
# full protect_last_n would recreate the nothing-compactable large-tool-output case.
_MAX_TAIL_MESSAGE_FLOOR = 8


# Under pressure, demote large tool outputs even inside the protected region but
# keep this many trailing messages verbatim.
_PRESSURE_KEEP_RECENT_MESSAGES = 3


# Newest image-bearing tool results kept verbatim; older image payloads retire
# even inside protect_last_n (matches the Anthropic adapter's keep-window).
# Native vision_analyze / computer_use screenshots that sit inside the protected tail cannot be demoted by
# pass 2, so they ride every later request until anti-thrash disables compression (#92699).
_MAX_KEEP_TOOL_IMAGES = 3


# Below this window the threshold is floored (raise-only): at 50% the incompressible
# floor eats the reclaimed headroom and compaction re-fires every 1-2 turns.
_SMALL_CTX_WINDOW_LIMIT = 512_000


_SMALL_CTX_THRESHOLD_PERCENT = 0.75


_PATH_MENTION_RE = re.compile(r"(?:/|~/?|[A-Za-z]:\\)[^\s`'\")\]}<>]+")


# MEDIA directives must not reach the summarizer or they get re-emitted as active.
# MEDIA delivery directives must not reach the summarizer — if one leaks into the summary, the downstream
# model may re-emit it as an active directive on the next turn, triggering bogus attachment sends (#14665).
_MEDIA_DIRECTIVE_RE = re.compile(r"MEDIA:\S+")


# Per-section summarizer instructions, keyed by "the transcript has a real user turn". Wording
# is deliberately plain: Azure/OpenAI content filters have flagged stronger "injection" /
# "do not respond" framing. Prompt text is byte-pinned — restructure code around it only.
_SECTION_INSTRUCTIONS: dict[bool, dict[str, str]] = {
    True: {
        "language": (
            "Write the summary in the language of the user's own messages (not assistant replies, earlier "
            "summaries, or tool output) — do not translate or switch to English. "
        ),
        "historical_task": """[THE SINGLE MOST IMPORTANT FIELD. Identify the user's most recent unfulfilled
input precisely, but summarize it in your own words rather than copying long
passages from the transcript. The compressor inserts a bounded, redacted
snapshot of the real latest user turn after generation, so the model must not
reproduce it.
This includes:
- Explicit task assignments ("<specific user task>")
- Questions awaiting an answer ("<specific user question>")
- Decisions awaiting input ("<option A or B?>")
- Ongoing discussions where the assistant owes the next substantive reply
A conversation where the user just asked a question IS an active task — the
task is "answer that question with full context". Do NOT write "None" merely
because the user did not issue an imperative command; reserve "None" for the
rare case where the last exchange was fully resolved and the user said
something like "thanks, that's all".
If multiple items are outstanding, list only the ones NOT yet completed.
This historical snapshot must identify the latest unresolved user input precisely. Examples:
"User asked for <specific task and constraints>"
"User asked <specific question> — needs investigation + answer"
"User chose <option>; awaiting implementation of <specific next step>"
If the user's most recent message was a reverse signal (stop, undo, roll
back, never mind, just verify, change of topic) that supersedes earlier
work, describe the reverse signal accurately and DO NOT carry forward the
cancelled task.
Example: "User asked to stop the prior task — earlier work is cancelled."
If no outstanding task exists, write "None."]""",
        "goal": "[What the user is trying to accomplish overall]",
        "constraints": (
            "[User preferences, coding style, constraints, important decisions. Any security or safety constraint "
            "the user stated (files/data to avoid, operations that must not be performed, credential-handling rules) "
            "MUST be quoted VERBATIM here so it continues to apply after compaction — never paraphrase those.]"
        ),
        "resolved_questions": (
            "[Questions the user asked that were ALREADY answered — include the answer so it is not repeated]"
        ),
    },
    False: {
        "language": (
            "This session contains no user-authored turns. Write the summary in the dominant natural language of "
            "the source turns being summarized. Do not translate, invent a user, or attribute any request to a user. "
        ),
        "historical_task": f"""[NO user-authored turn exists in this session. Write exactly:
{_NO_USER_TASK_SENTINEL}
Do not write "User asked:" or any translated equivalent anywhere in the summary.
Describe agent/tool work only as completed actions, state, or historical work.]""",
        "goal": (
            "[Historical cron/agent objective inferred only from assistant and "
            "tool activity. Never call it a user goal.]"
        ),
        "constraints": (
            "[Runtime, configuration, and technical constraints only. Do not invent user preferences.]"
        ),
        "resolved_questions": "[Write exactly: None. No user-authored questions exist.]",
    },
}
