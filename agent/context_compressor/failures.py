"""Telling a stalled, refused, over-quota or cancelled summary apart, and the cooldown ladder a
failure buys."""

from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from agent.auxiliary_client import (
    CODEX_STREAM_STALL_MARKER,
    _coerce_llm_message,
    _message_field,
)
from agent.error_classifier import ClassifiedError, FailoverReason, classify_api_error


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


_SUMMARY_PERMANENT_QUOTA_MARKERS: tuple[str, ...] = (
    "insufficient_quota", "quota exceeded", "quota_exceeded", "out of funds", "out of credits",
    "out of credit", "out of extra usage",
)


_SUMMARY_MISSING_CREDENTIAL_MARKERS: tuple[str, ...] = (
    "no api key was found", "no api key found", "no credentials were found",
)


_HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS: tuple[str, ...] = (
    "session hygiene compression timed out", "hygiene compression deferred: turn-hold budget expired",
)


def _is_hygiene_preagent_only_cooldown(error: object) -> bool:
    """Return True for a cooldown that belongs only to pre-agent hygiene.
    Hygiene watchdog timeouts / turn-hold deferrals are not evidence of an auxiliary-model failure and
    must never block the in-agent compressor.

    See #74136, #86972.
    """
    text = str(error or "").strip().casefold()
    return any(marker in text for marker in _HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS)


def _response_finish_reason(response: Any) -> str:
    """Lowercased ``choices[0].finish_reason`` of a dict- or object-shaped response; ``""`` when unreadable."""
    try:
        if isinstance(response, dict):
            first = (response.get("choices") or [{}])[0]
            reason = first.get("finish_reason") if isinstance(first, dict) else getattr(first, "finish_reason", None)
        else:
            choices = getattr(response, "choices", None) or []
            reason = getattr(choices[0], "finish_reason", None) if choices else None
        return str(reason).strip().lower() if reason else ""
    except Exception:
        return ""


# Marker for a length-stopped (PARTIAL) summary; the except-branch classifier keys
# on this exact substring, so keep raise sites and classifier in sync.
# RuntimeError marker raised when the summarizer's generation stopped on the output-token cap
# (``finish_reason == "length"``). A length stop means the summary text is PARTIAL — persisting it as a
# compaction checkpoint would silently truncate the conversation's memory and feed the cut-off text back
# into every subsequent iterative-update prompt. (Ported from earendil-works/pi#7048 / commit 97fa14e39.)
_TRUNCATED_SUMMARY_MARKER = "finish_reason=length"


# A provider can return a natural-language refusal with finish_reason="stop". It is
# non-empty, so the usual response validation accepts it, but it contains none of
# the checkpoint needed to safely replace the compacted turns. Keep this narrow:
# a real summary may mention a refusal in a recorded turn, while a refusal as the
# whole response begins with one of these phrases and refers to the requested
# summary/checkpoint.
_SUMMARY_REFUSAL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:sorry|i(?:['’]m| am)\s+sorry|i\s+apologi[sz]e|as\s+an\s+ai)"
    r"\s*[,;:]?\s*(?:but\s+)?)?(?:i|we)\s+"
    r"(?:can(?:\s*not|['’]t)|could\s*not|couldn['’]t|won['’]t|will\s+not|must\s+decline|"
    r"refuse\s+to|am\s+unable\s+to|am\s+not\s+able\s+to)\b"
    r"|^\s*(?:i['’]?m|i\s+am)\s+(?:unable|not\s+able)\b",
    re.IGNORECASE,
)


def _is_summary_refusal(content: str) -> bool:
    """Return whether a complete response is a refusal instead of a summary."""
    normalized = " ".join(content.split())
    if not _SUMMARY_REFUSAL_PREFIX_RE.match(normalized):
        return False
    # A refusal-only body never carries the template's "## " section headings; a real summary
    # that merely opens with a hedging preamble ("I cannot see earlier turns, but here is...") does.
    if re.search(r"(?m)^##\s", content):
        return False
    # Limit the search to the opener so a structured checkpoint that records a
    # historical refusal elsewhere is not rejected. Stems catch summary/summarize/summarise.
    return any(term in normalized[:400].casefold() for term in ("summar", "checkpoint"))


def _response_refusal_text(response: Any) -> str:
    """Explicit provider ``choices[0].message.refusal`` (str, or dict with message/reason/text); ``""`` when absent.

    OpenAI-style structured-output refusals put the refusal here and leave ``content`` as filler or
    empty, so the prose detector never sees it.
    """
    refusal = _message_field(_coerce_llm_message(response), "refusal")
    if isinstance(refusal, dict):
        refusal = refusal.get("message") or refusal.get("reason") or refusal.get("text")
    return refusal.strip() if isinstance(refusal, str) else ""


def _is_refusal_response(response: Any, content: str) -> bool:
    """Single refusal predicate for both summarizer paths.

    An explicit provider ``message.refusal`` wins even when ``content`` looks like a
    summary; otherwise fall back to the prose detector on the extracted content.
    """
    return bool(_response_refusal_text(response)) or _is_summary_refusal(content)


def _is_summary_access_or_quota_error(exc: Exception, verdict: Optional[ClassifiedError] = None) -> bool:
    """Return True for non-retryable summary auth, permission, or quota errors."""

    # No active secret scope is a missing-credential failure of our own making;
    # classify as credential so compress() preserves the session unchanged.
    try:
        # A credential read that failed closed because no profile secret scope was active (multiplexed
        # gateway, worker thread without the caller's ContextVars) is a missing-credential failure of our
        # own making: the summary model cannot be reached until the spawn site is fixed, and a placeholder
        # summary would only destroy the middle window for nothing. Classify it with the credential class so
        # compress() preserves the session unchanged (#100849 bundle: every hygiene pass truncated).
        from agent.secret_scope import UnscopedSecretError
    except Exception:  # pragma: no cover - import guard
        UnscopedSecretError = ()  # type: ignore[assignment]
    if UnscopedSecretError and isinstance(exc, UnscopedSecretError):
        return True
    reason = (verdict or classify_api_error(exc)).reason
    if reason is FailoverReason.rate_limit:
        return False
    if reason in {FailoverReason.auth, FailoverReason.auth_permanent}:
        return True
    err_text = str(exc).lower()
    return (
        any(marker in err_text for marker in _SUMMARY_MISSING_CREDENTIAL_MARKERS)
        or _exc_status_code(exc) in {401, 402, 403}
        or any(marker in err_text for marker in _SUMMARY_PERMANENT_QUOTA_MARKERS)
    )


def _exc_status_code(exc: Exception) -> Any:
    """HTTP status carried on the exception itself or on its ``response``."""
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)


def _short_error_text(e: Exception, limit: int = 220) -> str:
    """Error text (or class name) capped for durable cooldown rows and telemetry."""
    text = str(e).strip() or e.__class__.__name__
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


@dataclass
class _SummaryFailureKind:
    """Transient-failure classes of a summary call (several may hold at once)."""

    model_not_found: bool
    timeout: bool
    json_decode: bool
    streaming_closed: bool
    empty_content: bool
    truncated: bool
    overloaded: bool

    def fallback_reason(self) -> str:
        """Reason string for the one-shot main-model retry log line, most specific first."""
        reasons = (
            (self.json_decode, "returned invalid JSON"), (self.truncated, "returned a truncated summary (output token cap)"),
            (self.empty_content, "returned empty content"), (self.overloaded, "was overloaded"),
            (self.model_not_found, "unavailable"),
            (self.streaming_closed, "closed stream prematurely"), (self.timeout, "timed out"),
        )
        return next((reason for flagged, reason in reasons if flagged), "failed")


def _classify_summary_failure(e: Exception, verdict: ClassifiedError) -> _SummaryFailureKind:
    """Classify a summary-call exception by status code / message shape.

    A "refusal content" RuntimeError (prose or provider ``refusal`` field) deliberately rides the
    ``empty_content`` class — cooldown + main-model fallback + abort — so the "returned empty content"
    fallback log line is expected for refusals.
    """
    status = _exc_status_code(e)
    err = str(e).lower()
    # #124077: only the Codex aux stream guard's mid-stream stall is a retry-ladder timeout; real
    # transport timeouts and the guard's no-progress/hard-ceiling timeouts stay terminal
    # network failures (#29559/#94448).
    stall = isinstance(e, TimeoutError) and CODEX_STREAM_STALL_MARKER in str(e)
    return _SummaryFailureKind(
        # Permanent-looking error on a distinct summary model: fall back to main instead of cooldown.
        model_not_found=status in {404, 503}
        or any(m in err for m in ("model_not_found", "does not exist", "no available channel")),
        timeout=stall or status in {408, 429, 502, 504} or "timeout" in err or "timed out" in err,
        # Malformed/non-JSON bodies (HTML 502 as application/json) surface as JSONDecodeError or
        # APIResponseValidationError "expecting value"; treat as transient.
        json_decode=isinstance(e, json.JSONDecodeError) or "expecting value" in err,
        # Premature-close / dead-network errors (a TLS certificate failure too): short cooldown, then abort.
        streaming_closed=(verdict.reason is FailoverReason.ssl_cert_verification or bool(verdict.error_context.get("transport"))) and not stall,
        # HTTP 200 with empty body from a degraded provider, the sibling "no usable response" shapes from
        # _validate_llm_response, and Gemini's prompt block of the summary request (once empty content).
        empty_content=getattr(e, "code", None) == "gemini_prompt_blocked" or (isinstance(e, RuntimeError) and any(
            m in err for m in (
                "empty content", "refusal content", "llm returned none response", "llm returned invalid response",
            )
        )),
        # Truncated summary: one main-model retry, then ABORT preserving the session.
        truncated=isinstance(e, RuntimeError) and _TRUNCATED_SUMMARY_MARKER in err,
        overloaded=verdict.reason is FailoverReason.overloaded
        or any(marker in err for marker in ("overloaded", "at capacity", "over capacity")),
    )


# Summary failures that abort compress() regardless of abort_on_summary_failure, in precedence
# order: (flag attribute, telemetry failure_class, user-facing warning with %d preserved messages).
_TERMINAL_SUMMARY_FAILURES = (
    (
        "_last_summary_auth_failure",
        "summary_auth_failure",
        "Summary generation failed with a terminal access or quota error — aborting compression. %d "
        "message(s) preserved unchanged; the session was NOT rotated. Check the provider credential, "
        "permission, quota, or inference endpoint, then retry with /compress or start fresh with /new.",
    ),
    (
        "_last_summary_network_failure",
        "summary_network_failure",
        "Summary generation failed with a network/connection error — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. This is transient: retry with /compress once "
        "connectivity recovers, or continue the conversation as-is.",
    ),
    (
        "_last_summary_truncated_failure",
        "summary_truncated_failure",
        "Summary generation failed (output hit the token cap; summary is incomplete) — aborting compression. "
        "%d message(s) preserved unchanged; the session was NOT rotated. A truncated summary would silently "
        "lose context: retry with /compress, or raise the summarizer's output budget.",
    ),
    (
        "_last_summary_empty_content_failure",
        "summary_empty_content_failure",
        "Summary generation failed (LLM returned empty content) — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. This indicates upstream provider degradation: "
        "retry with /compress once the provider recovers, or continue the conversation as-is.",
    ),
    (
        "_last_summary_overload_failure",
        "summary_overload_failure",
        "Summary generation failed because the provider is overloaded — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. Retry with /compress once capacity recovers, "
        "or continue the conversation as-is.",
    ),
)


# Timeouts escalate 60s -> 300s -> 900s: structural repeat offenders back off longer. Truncated summaries
# (finish_reason=length) walk the same rungs on their own counter: the output cap is deterministic for an
# unchanged route and prompt, so a flat 30s cooldown let every async-completion turn re-issue the same
# capped request after its per-turn attempt budget was refilled (#69637).
_TIMEOUT_COOLDOWN_LADDER = (60, 300, 900)


# Sustained-overload escalation (#123167): ONE overload aborts so a later retry can still win (#115906),
# but if every summary attempt keeps aborting the transcript only grows until the session exits
# compression_exhausted and the gateway auto-resets — bounded middle-window loss becomes a total
# session wipe, just deferred. After this many consecutive overload aborts in one session the overload
# stops counting as terminal and compress() commits the deterministic fallback instead — the same
# bounded degrade the repeated-stall ladder takes (#112420). abort_on_summary_failure=true still
# hard-aborts every attempt. The streak is durable per session (the gateway binds a fresh compressor on
# every turn / cache eviction, so a memory-only budget restarted at zero); a successful summary, a
# completed boundary (incl. the degraded fallback, else recovery stays degraded) or a runtime switch
# resets it.
_CONSECUTIVE_OVERLOAD_ABORT_ESCALATION = 3


def _next_timeout_cooldown(compressor: Any, counter: str = "_consecutive_timeout_failures") -> int:
    """Bump ``compressor.<counter>`` and return the ladder rung for it.
    Module-level (not a method) so callers that bind a single real method onto a stub still exercise the ladder.
    ``counter`` stays separate per failure class: the timeout streak also arms the deterministic stall fallback
    (``_prior_timeout_failures``), which a truncation must not trigger."""
    n = getattr(compressor, counter, 0) + 1
    setattr(compressor, counter, n)
    return _TIMEOUT_COOLDOWN_LADDER[min(n, len(_TIMEOUT_COOLDOWN_LADDER)) - 1]


_SUMMARY_FAILURE_COOLDOWN_SECONDS = 600
