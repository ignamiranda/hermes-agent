"""Gateway-only model-facing skills-index filter for bundled skills.

``skills.gateway_index_exclude_bundled`` hides names from ``.bundled_manifest``
on messaging gateway sessions (prompt index + slash discovery). CLI/local
sessions keep the full index. ``skill_view`` is not blocked.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent.skill_commands as skill_commands_module
import tools.skills_tool as skills_tool_module
from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache
from agent.skill_commands import scan_skill_commands
from agent.skill_utils import get_gateway_index_excluded_skill_names
from tools.skills_tool import skill_view


def _write_skill(skills_root: Path, name: str, category: str = "tools") -> Path:
    skill_dir = skills_root / category / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Desc for {name}\n---\n\nBody.\n",
        encoding="utf-8",
    )
    return skill_dir


def _write_manifest(skills_root: Path, names: list[str]) -> None:
    (skills_root / ".bundled_manifest").write_text(
        "".join(f"{n}:abc123\n" for n in names),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_skills_system_prompt_cache(clear_snapshot=True)
    skills_tool_module._SKILLS_CACHE.clear()
    skill_commands_module._skill_commands_by_key.clear()
    yield
    clear_skills_system_prompt_cache(clear_snapshot=True)
    skills_tool_module._SKILLS_CACHE.clear()
    skill_commands_module._skill_commands_by_key.clear()


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    skills = home / "skills"
    skills.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    return home


def test_gateway_index_hides_bundled_skills(hermes_home, monkeypatch):
    skills = hermes_home / "skills"
    _write_skill(skills, "bundled-one")
    _write_skill(skills, "local-two")
    _write_manifest(skills, ["bundled-one"])
    (hermes_home / "config.yaml").write_text(
        "skills:\n  gateway_index_exclude_bundled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "telegram")

    prompt = build_skills_system_prompt()
    assert "bundled-one" not in prompt
    assert "local-two" in prompt

    with patch("tools.skills_tool.SKILLS_DIR", skills):
        cmds = scan_skill_commands()
    assert "/bundled-one" not in cmds
    assert "/local-two" in cmds


def test_non_gateway_index_keeps_bundled_skills(hermes_home, monkeypatch):
    skills = hermes_home / "skills"
    _write_skill(skills, "bundled-one")
    _write_manifest(skills, ["bundled-one"])
    (hermes_home / "config.yaml").write_text(
        "skills:\n  gateway_index_exclude_bundled: true\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)

    with patch("gateway.session_context.session_is_messaging_surface", return_value=False):
        assert get_gateway_index_excluded_skill_names() == set()
        prompt = build_skills_system_prompt()
    assert "bundled-one" in prompt

    with patch("tools.skills_tool.SKILLS_DIR", skills):
        cmds = scan_skill_commands()
    assert "/bundled-one" in cmds


def test_skill_view_still_loads_when_gateway_index_excludes(hermes_home, monkeypatch):
    skills = hermes_home / "skills"
    _write_skill(skills, "bundled-one")
    _write_manifest(skills, ["bundled-one"])
    (hermes_home / "config.yaml").write_text(
        "skills:\n  gateway_index_exclude_bundled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "telegram")

    assert "bundled-one" not in build_skills_system_prompt()
    with patch("tools.skills_tool.SKILLS_DIR", skills):
        result = json.loads(skill_view("bundled-one"))
    assert result["success"] is True
    assert result["name"] == "bundled-one"


def test_flag_off_shows_bundled_on_gateway(hermes_home, monkeypatch):
    skills = hermes_home / "skills"
    _write_skill(skills, "bundled-one")
    _write_manifest(skills, ["bundled-one"])
    (hermes_home / "config.yaml").write_text(
        "skills:\n  gateway_index_exclude_bundled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "telegram")
    assert "bundled-one" in build_skills_system_prompt()
