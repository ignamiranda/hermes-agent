"""The compaction summary lists an archive only when the file is there.

``archive_list_for_summary`` builds its list from a text scrape (``pruned_archive_refs``), and a failed
``read_file`` echoes the path it was handed: a model that composes a plausible ``cache/pruned`` name, or
quotes one out of a document, turns its own miss into a reference. Under a heading that promises "exact
originals", that path is handed back at every compaction and the miss sustains itself. Disk presence is
the only honest signal — the name carries no marker of who wrote it.
"""

import pytest

from tools.results import ARCHIVE_LIST_HEADING, archive_list_for_summary, write_pruned_original

MISSING = "cache/pruned/s1_20261207T000608Z_terminal_ddebc9b7.json"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _real_ref() -> str:
    written = write_pruned_original('{"output": "the bytes"}', "s1", "terminal", "call-abc")
    assert written is not None
    return "cache/pruned/" + written[0].replace("\\", "/").rsplit("/", 1)[1]


def _listed(block: str) -> list[str]:
    return [line.removeprefix("- ").rsplit("/", 1)[1] for line in block.splitlines() if line.startswith("- ")]


def test_a_name_with_no_file_is_not_listed_next_to_one_that_exists(home):
    real = _real_ref()
    block = archive_list_for_summary({real, MISSING}, [])
    assert block.startswith("\n\n" + ARCHIVE_LIST_HEADING)
    assert _listed(block) == [real.rsplit("/", 1)[1]]


def test_a_quoted_example_is_not_an_archive(home):
    """``cache/pruned/...`` scraped out of a document is a name a writer never made."""
    real = _real_ref()
    block = archive_list_for_summary({f"cache/pruned/...", real}, [])
    assert _listed(block) == [real.rsplit("/", 1)[1]]


def test_no_file_at_all_prints_no_heading(home):
    assert archive_list_for_summary({MISSING}, []) == ""


def test_a_reference_the_kept_transcript_still_names_is_not_repeated(home):
    real = _real_ref()
    kept = [{"content": f"[read_file] read ~/.hermes/{real} (4 lines)"}]
    assert archive_list_for_summary({real}, kept) == ""


def test_a_file_removed_after_the_scrape_is_not_listed(home):
    """The sweep may take an archive between the message that named it and this list."""
    real = _real_ref()
    (home / real).unlink()
    assert archive_list_for_summary({real}, []) == ""
