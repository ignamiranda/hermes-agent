"""A ``cache/pruned`` miss names the call's surviving archive instead of denying the bytes.

A read of a prune pointer that is not on disk gets ``expired`` plus a hint. That hint used to say the
full output was unrecoverable from the path alone; a model then re-issued the identical read until the
loop steer stopped it. The short id in the name is ``sha256(tool_call_id)[:8]``, so a file that agrees
on session, tool and short id is the same call's original under the stamp it was written with — the
hint names it, and only claims the output is gone when nothing remains.
"""

import pytest

from tools.results import expired_archive_fields, write_pruned_original

EMPTY_CALL_SHORT_ID = "e3b0c442"  # sha256("")[:8]: what a row with no tool_call_id is filed under
STAMP = "20991231T235959Z"  # a stamp no write in this test ever makes


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _name(stub: str) -> str:
    return stub.rsplit("/", 1)[1]


def _miss(name: str, prefix: str = "~/.hermes/cache/pruned/") -> str:
    """*name* filed under :data:`STAMP`, i.e. what a composed or stale pointer names."""
    session, _stamp, rest = name.split("_", 2)
    return f"{prefix}{session}_{STAMP}_{rest}"


def test_a_miss_names_the_archive_of_the_same_call_under_its_own_stamp(home):
    written = write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert written is not None
    fields = expired_archive_fields(_miss(_name(written[1])))
    assert fields["expired"] is True
    assert _name(written[1]) in fields["hint"]
    assert "no longer recoverable" not in fields["hint"]


def test_the_named_survivor_keeps_the_dialect_of_the_path_the_model_asked_for(home):
    written = write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert written is not None
    for prefix in ("~/.hermes/cache/pruned/", "/root/.hermes/cache/pruned/", "C:\\h\\cache\\pruned\\"):
        hint = expired_archive_fields(_miss(_name(written[1]), prefix))["hint"]
        assert f"{prefix}{_name(written[1])}" in hint


def test_a_second_archive_of_the_same_call_is_found_from_either_side(home):
    first = write_pruned_original('{"output": 1}', "s1", "terminal", "call-abc")
    second = write_pruned_original('{"output": 2}', "s1", "terminal", "call-abc")
    assert first is not None and second is not None and first[1] != second[1]
    names = {_name(first[1]), _name(second[1])}
    for written in (first, second):
        miss = _miss(_name(written[1]))
        hint = expired_archive_fields(miss)["hint"]
        assert [n for n in names if n in hint], f"{miss} -> {hint}"
        assert "no longer recoverable" not in hint


def test_nothing_remains_keeps_the_unrecoverable_wording(home):
    written = write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert written is not None
    fields = expired_archive_fields(f"~/.hermes/cache/pruned/s1_{STAMP}_terminal_deadbeef.json")
    assert fields["expired"] is True
    assert "no longer recoverable" in fields["hint"]


def test_a_row_with_no_call_id_never_matches_an_unrelated_archive(home):
    write_pruned_original("plain text", "s1", "terminal", "")
    miss = f"~/.hermes/cache/pruned/s1_{STAMP}_terminal_{EMPTY_CALL_SHORT_ID}.json"
    assert "no longer recoverable" in expired_archive_fields(miss)["hint"]


def test_spillover_and_plain_paths_are_untouched(home):
    write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert "no longer recoverable" in expired_archive_fields(
        f"~/.hermes/cache/spillover/s1_{STAMP}_terminal_abc12345.json")["hint"]
    assert expired_archive_fields("C:/Users/x/notes/todo.md") == {}
