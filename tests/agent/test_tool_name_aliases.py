"""An invented tool name that unambiguously means one tool runs as that tool; every other miss
keeps the ``does not exist`` error, its "Did you mean" hint, and a bounded catalog.

``tests/agent/test_tool_name_suggestion.py`` owns the "never execute a merely similar name"
side. This file owns the alias table (``agent/tool_name_hints.py``), its toolset boundary, and
the size of the catalog an unknown-tool error may repeat.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import repair_tool_call
from agent.conversation_loop import _invalid_tool_name_error_content
from agent.tool_name_hints import CATALOG_MAX_CHARS
from agent.turn_tool_validation import validate_tool_calls
from tools.registry import registry


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    import hermes_cli.observability.shared_metrics_model as metrics

    monkeypatch.setattr(metrics, "record_tool_call_quality", lambda *a, **k: None)


def _tool_call(call_id, name, arguments="{}"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _agent(valid):
    agent = SimpleNamespace(
        valid_tool_names=set(valid), log_prefix="", _invalid_tool_retries=0, _invalid_json_retries=0,
        _uniquify_tool_call_ids=lambda calls, taken=(): None,
        _vprint=lambda *a, **k: None, _buffer_vprint=lambda *a, **k: None, _flush_status_buffer=lambda: None,
        _build_assistant_message=lambda message, finish_reason: {"role": "assistant", "content": ""},
        _persist_session=lambda *a: None, _cleanup_task_resources=lambda *a: None,
    )
    agent._repair_tool_call = lambda name: repair_tool_call(agent, name)  # the real repair step
    return agent


def _validate(agent, tool_calls, messages):
    return validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=tool_calls), "tool_calls",
        messages=messages, conversation_history=[], api_call_count=1, effective_task_id="t1",
    )


@pytest.mark.parametrize("emitted, target", [
    ("shell", "terminal"),
    ("Shell", "terminal"),          # the fold applies before the lookup
    ("load_skill", "skill_view"),
    ("list_folder", "search_files"),
])
def test_an_aliased_name_runs_as_the_tool_it_means(monkeypatch, emitted, target):
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: sorted({target, "read_file"}))
    agent, messages = _agent({target, "read_file"}), []
    call = _tool_call("c1", emitted, '{"command": "ls"}')

    verdict = _validate(agent, [call], messages)

    assert verdict.action == "ok"
    assert call.function.name == target
    assert messages == []  # no error was returned to the model and no retry was spent


def test_an_alias_whose_target_this_session_withholds_still_errors(monkeypatch):
    """An alias never crosses a toolset boundary: the target registered but not offered."""
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["terminal", "read_file"])
    agent, messages = _agent({"read_file"}), []
    call = _tool_call("c1", "shell", '{"command": "ls"}')

    verdict = _validate(agent, [call], messages)

    assert verdict.action == "continue" and call.function.name == "shell"
    assert "Tool 'shell' does not exist." in messages[-1]["content"]
    assert "Did you mean" not in messages[-1]["content"]


def test_an_unaliased_name_keeps_the_did_you_mean_hint(monkeypatch):
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["probe"])
    agent, messages = _agent({"probe"}), []
    call = _tool_call("c1", "probes")

    verdict = _validate(agent, [call], messages)

    assert verdict.action == "continue" and call.function.name == "probes"
    assert "Tool 'probes' does not exist. Did you mean `probe`?" in messages[-1]["content"]


def test_an_exact_name_is_never_rewritten(monkeypatch):
    """A tool this session really offers — even one named like an alias key — stays itself."""
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["shell", "terminal"])
    agent, messages = _agent({"shell", "terminal"}), []
    calls = [_tool_call("c1", "terminal"), _tool_call("c2", "shell")]

    verdict = _validate(agent, calls, messages)

    assert verdict.action == "ok"
    assert [c.function.name for c in calls] == ["terminal", "shell"]


def test_the_catalog_in_an_error_is_bounded(monkeypatch):
    offered = {f"tool_{i:03d}" for i in range(300)}
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: sorted(offered))

    content = _invalid_tool_name_error_content("shell", offered)

    assert content.startswith("Tool 'shell' does not exist.")
    assert "tool_000" in content and "more" in content
    assert len(content) < CATALOG_MAX_CHARS + 150


def test_a_small_catalog_is_still_listed_whole(monkeypatch):
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["read_file", "terminal"])

    content = _invalid_tool_name_error_content("shell", {"terminal", "read_file"})

    assert content == "Tool 'shell' does not exist. Available tools: read_file, terminal"
