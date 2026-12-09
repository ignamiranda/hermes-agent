"""Hints for a tool name this session does not offer: the alias table an invented name folds
onto, the fold rule the "Did you mean" scorer shares, and the bound on the catalog an
unknown-tool error may repeat.

An alias is a lookup, and it resolves only when the session offers the target: a tool that is
really named ``shell`` (a plugin, an MCP server) is a valid name and never reaches the miss
path, and an alias whose target this session withholds resolves to None so the ordinary miss
error — with its "Did you mean" hint — still fires.
"""

from __future__ import annotations

import re

# Invented names whose intent is unambiguous -> the tool that does the job. The measured class:
# `shell` (24), `load_skill` (1) and `list_folder` (1) were 26 of 594 tool calls in one session
# (2026-12-08, `local-40ff13a4…`), and `shell` ended a scheduled run (`cron/executions.db`,
# job f256bfe5b26b). An entry earns its place only when no other tool plausibly means the same
# thing — anything less certain is a "Did you mean" hint, never an execution.
TOOL_NAME_ALIASES: dict[str, str] = {
    "shell": "terminal",
    "bash": "terminal",
    "load_skill": "skill_view",
    "read_skill": "skill_view",
    "list_folder": "search_files",
    "list_dir": "search_files",
}

# Longest catalog an unknown-tool error repeats. The full list is already in the request's
# `tools[]`, so a longer tail buys the model nothing and costs the context it is trying to
# conserve.
CATALOG_MAX_CHARS = 400


def fold_tool_name(name: str) -> str:
    """``name`` as ``repair_tool_call`` first reads it: the XML-attribute leak trimmed (a quote or
    angle bracket past index 0), lowercased, ``-`` and space folded to ``_``."""
    return (re.split(r"[\"'<>]", name, maxsplit=1)[0] or name).lower().replace("-", "_").replace(" ", "_")


def resolve_tool_alias(name: str, valid_tool_names) -> str | None:
    """The tool this session offers that ``name`` unambiguously means, else None. Only an exact
    folded-table hit resolves: a merely similar name stays an error with its hint, because a
    guessed execution can be a different (even opposite) operation."""
    target = TOOL_NAME_ALIASES.get(fold_tool_name(name))
    return target if target in valid_tool_names else None


def bounded_tool_catalog(valid_tool_names) -> str:
    """This session's tool names, sorted, cut at a name boundary past ``CATALOG_MAX_CHARS``."""
    names = sorted(valid_tool_names)
    joined = ", ".join(names)
    if len(joined) <= CATALOG_MAX_CHARS:
        return joined
    shown: list[str] = []
    used = 0
    for name in names:
        if used + len(name) > CATALOG_MAX_CHARS:
            break
        shown.append(name)
        used += len(name) + 2
    return f"{', '.join(shown)}, … and {len(names) - len(shown)} more"
