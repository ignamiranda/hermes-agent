"""The Anchor Index names a ``cache/pruned`` archive only when the file is there.

``_build_anchor_index`` harvests identifiers out of the compacted turns with regexes, so its ``files:``
category also picks up a ``cache/pruned`` path a failed ``read_file`` echoed back — a name the model
composed, never written. Printed under "Anchor Index (mechanically extracted, exact)" next to real
identifiers, that path is handed back to the model at every later compaction, which is the same miss the
archive list no longer makes. Disk presence is the only honest signal; other anchor categories (commits,
errors, URLs) are untouched.
"""

import pytest

from tools.results import write_pruned_original

PHANTOM = "cache/pruned/s1_20261207T000608Z_terminal_ddebc9b7.json"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _anchor(contents: list[str]) -> str:
    from agent.context_compressor import _build_anchor_index
    return _build_anchor_index([{"role": "tool", "content": text} for text in contents])


def _files_anchor(out: str) -> str:
    for line in out.splitlines():
        if line.startswith("files: "):
            return line.removeprefix("files: ")
    return ""


def test_a_failed_reads_echoed_path_is_not_a_file_anchor(home):
    out = _anchor([f"[read_file] read ~/.hermes/{PHANTOM} (0 lines) FAILED"])
    assert PHANTOM.rsplit("/", 1)[1] not in out


def test_a_files_anchor_is_absent_when_only_the_phantom_was_harvested(home):
    out = _anchor([f"File not found: ~/.hermes/{PHANTOM}"])
    assert "files:" not in out


def test_an_archive_that_exists_is_kept_as_a_file_anchor(home):
    written = write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert written is not None
    name = written[0].replace("\\", "/").rsplit("/", 1)[1]
    out = _anchor([f"[read_file] read ~/.hermes/cache/pruned/{name} (4 lines)"])
    assert name in _files_anchor(out)


def test_a_non_archive_path_is_kept_as_a_file_anchor(home):
    out = _anchor(["the fix is in tools/results.py and agent/context_compressor.py"])
    files = _files_anchor(out)
    assert "tools/results.py" in files and "agent/context_compressor.py" in files


def test_other_categories_are_not_filtered(home):
    """Only ``files:`` is gated on disk presence: the reviewer asked for every other category untouched."""
    out = _anchor([f"FileNotFoundError: cache/pruned/{PHANTOM.rsplit('/', 1)[1]}"])
    assert "errors:" in out and PHANTOM.rsplit("/", 1)[1] in out
