"""Which rows are demotable, the pruned-skill markers and the ghosted-skill reinjection."""

from __future__ import annotations

import importlib
import re
from typing import Any, Optional

from agent.context_compressor_tail import (
    is_demoted_stub,
    skill_view_names_by_call_id,
    without_skill_safety_rule,
)
from session_rules.turns import (
    _content_text_for_contains,
)


def _cc():
    """The package facade, resolved at call time: origin-module names are read through it so a patch on ``agent.context_compressor.X`` still lands on the code that uses it."""
    return importlib.import_module('agent.context_compressor')


def _is_summary_stub(content: str) -> bool:
    """True for a ``[tool] ... (N chars)`` summary (a prune-only one may carry the rule) or a lean-tail demotion stub."""
    return (s := without_skill_safety_rule(content)).startswith("[") and (" chars)" in s or " chars result)" in s) and len(s) < 400 or is_demoted_stub(s)


def _is_demotable_text(content: Any, min_prune_chars: int) -> bool:
    """A string tool body the prune may still shorten: not empty, not already a placeholder or stub."""
    return (
        isinstance(content, str) and len(content) > min_prune_chars and content != _cc()._PRUNED_TOOL_PLACEHOLDER
        and not content.startswith(("[Duplicate tool output", "[screenshot removed")) and not _is_summary_stub(content)
    )


def _is_protected_skill_row(tool_name: str, tool_args: str, protected_skills: Optional[set[str]]) -> bool:
    """A skill_view result whose skill (lower-cased) is in ``protected_skills``; None protects nothing."""
    return bool(protected_skills) and tool_name == "skill_view" and isinstance(
        skill := _cc()._json_dict(tool_args).get("name", ""), str) and bool(skill) and skill.lower() in protected_skills


# Shared floor; the clarify summary cap must stay strictly BELOW it so a preserved
# user answer is never re-summarized away on a later prune pass.
_PRUNE_MIN_CHARS = 200


# Ghost-skill defense: the ONE canonical prune marker; emit sites and presence
# checks must use the same string so they cannot drift.
# Ghost-skill defense (#32106): when compaction reduces an old ``skill_view`` result to a 1-line metadata
# summary, the model still believes the skill is loaded even though its instructions are gone. The marker
# below is the ONE canonical prune signal — ``_skill_pruned_marker()`` builds it and every presence check
# matches against the same string, so the emit side and the check side can never drift apart (the original
# PR #44166 emitted ``[SKILL_PRUNED:`` but presence-checked ``[SKILL_PRUNED]``, making re-injection fire
# even when the marker had survived).
SKILL_PRUNED_MARKER_PREFIX = "[SKILL_PRUNED:"


# Bounds the re-injected "## Pruned Skills" block; newest-referenced win.
_MAX_PRUNED_SKILL_MARKERS = 20


def _skill_pruned_marker(skill_name: str) -> str:
    """Return the canonical prune marker for *skill_name* (shared by emit and check sites)."""
    return (
        f"{SKILL_PRUNED_MARKER_PREFIX} content lost in compression; "
        f"reload with skill_view(name='{skill_name}')]"
    )


# Anchored on the shared prefix so marker wording changes stay in sync.
_SKILL_PRUNED_MARKER_RE = re.compile(
    re.escape(SKILL_PRUNED_MARKER_PREFIX) + r"[^\]]*?reload with skill_view\(name='([^']+)'\)",
)


def _extract_pruned_skill_names(text: str) -> list[str]:
    """Return skill names referenced by prune markers in *text*, in order."""
    return list(dict.fromkeys(m.group(1) for m in _SKILL_PRUNED_MARKER_RE.finditer(text or "")))


def _skill_view_failed(content: Any) -> bool:
    """True for a ``skill_view`` that loaded nothing: the raw failure payload or its ``[skill_view] … FAILED`` stub."""
    if not isinstance(content, str):
        return False
    return bool(_cc()._result_failure_suffix(content)) or (
        content.startswith("[skill_view] ") and " FAILED" in content.split(" (", 1)[0])


def _collect_ghosted_skill_names(turns: list[dict[str, Any]]) -> list[str]:
    """Skills about to be lost in compaction, whatever their size: marked or plain ``skill_view`` stubs, raw
    ``skill_view`` bodies, and skills a ``/skill``, bundle or auto-load turn carried inline."""
    from agent.skill_commands import skills_loaded_by_scaffold
    call_id_to_skill = skill_view_names_by_call_id(turns)
    names: list[str] = []
    for msg in turns:
        content = msg.get("content")
        text = _content_text_for_contains(content)
        names += _extract_pruned_skill_names(text)
        if msg.get("role") == "user":
            names += skills_loaded_by_scaffold(text)
        elif msg.get("role") == "tool" and not _skill_view_failed(content) and not is_demoted_stub(text):
            names.append(call_id_to_skill.get(str(msg.get("tool_call_id") or ""), ""))
    return [name for name in dict.fromkeys(names) if name]


_PRUNED_SKILLS_SECTION_HEADING = "## Pruned Skills"


def _reinject_pruned_skill_markers(summary: str, skill_names: list[str]) -> str:
    """Deterministically restore prune markers the summarizer dropped.
    Presence is checked against the canonical marker string; the appended block is plain body text (no
    handoff prefix/scaffolding) and is redacted like all others."""
    missing = [_skill_pruned_marker(name) for name in skill_names if _skill_pruned_marker(name) not in summary]
    if not missing:
        return summary
    # How to react to the markers is the handoff's Skill Safety Rule (``with_skill_safety_rule``), not repeated here.
    return summary + _cc()._redact_compaction_text("\n\n" + _PRUNED_SKILLS_SECTION_HEADING + "\n" + "\n".join(missing))
