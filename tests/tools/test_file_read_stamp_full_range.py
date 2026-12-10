#!/usr/bin/env python3
"""The read stamp says "there are more pages", never "the bytes were not round-trippable".

Regression for the refusal loop in which an agent re-reads a file in full and is refused again
with the same advice ("Read the remaining pages") for a file that has no remaining pages:

  * the stamp was derived from write-completeness, so a masked page or a version that could not
    be pinned left ``partial`` set on a read that served every line;
  * ``_file_version`` built its tuple from ``os.fstat`` while every staleness comparison used
    ``os.stat``; on Windows the two report ``st_ctime`` from different clocks, so a file modified
    after its creation never produced a version at all — no write baseline was ever recorded and
    every overwrite was refused however many times the file was read.

The file operations are backed by real host files instead of a terminal session: building a
shell env reads the machine's own package facts, which the test-home guard refuses in a test.

Run:  scripts/run_tests.sh tests/tools/test_file_read_stamp_full_range.py
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import file_state
from tools.file_tools import read_file_tool, write_file_tool
from tools.file_tools_read_tracking import _file_metadata, _file_version

NINE_LINES = "".join(f"line {i}\n" for i in range(1, 10))


class _ReadResult:
    def __init__(self, content: str, total_lines: int, file_size: int, truncated: bool):
        self.content = content
        self._dict = {"content": content, "total_lines": total_lines, "file_size": file_size,
                      "truncated": truncated, "is_binary": False, "is_image": False,
                      "not_found": False}

    def to_dict(self) -> dict:
        return dict(self._dict)


class _WriteResult:
    def __init__(self, path: str, size: int, sha: str):
        self._content_sha256 = sha
        self._path = path
        self._size = size

    def to_dict(self) -> dict:
        return {"bytes_written": self._size, "path": self._path, "success": True}


class _HostFiles:
    """Files on this host, no terminal session (``env=None`` = host paths)."""

    env = None

    def read_file(self, path, offset=1, limit=2000):
        text = Path(path).read_text(encoding="utf-8")
        lines = text.splitlines()
        page = lines[offset - 1:offset - 1 + limit]
        return _ReadResult("\n".join(page), len(lines), len(text.encode("utf-8")),
                           offset - 1 + len(page) < len(lines))

    def write_file(self, path, content):
        data = content.encode("utf-8")
        Path(path).write_bytes(data)
        return _WriteResult(path, len(data), hashlib.sha256(data).hexdigest())


class FullReadStampTests(unittest.TestCase):
    """A read that reaches the last line ends the paging instruction."""

    def setUp(self) -> None:
        file_state.get_registry().clear()
        self._tmpdir = tempfile.mkdtemp(prefix="hermes_read_stamp_")
        patcher = patch("tools.file_tools._get_file_ops", return_value=_HostFiles())
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)
        file_state.get_registry().clear()

    def _seed(self, name: str, content: str) -> str:
        p = os.path.join(self._tmpdir, name)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        return p

    def _seed_modified(self, name: str, content: str) -> str:
        """A file written after its creation — what every file an agent edits looks like.

        Windows reports a different ``st_ctime`` through a handle than through the path for
        such a file, which is the clock the version tuple used to be built from.
        """
        p = self._seed(name, content)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        return p

    def _read(self, path: str, task_id: str, **kwargs) -> dict:
        return json.loads(read_file_tool(path=path, task_id=task_id, **kwargs))

    def _write(self, path: str, task_id: str, content: str = "rewritten\n") -> dict:
        return json.loads(write_file_tool(path=path, content=content, task_id=task_id))

    def test_partial_then_full_read_clears_the_stamp_and_the_write_lands(self):
        """limit=2, then the default-limit re-read an agent actually performs: the write lands."""
        p = self._seed_modified("partial_then_full.txt", NINE_LINES)
        task = "stamp-partial-then-full"

        self.assertTrue(self._read(p, task, limit=2).get("truncated"))
        first = self._write(p, task)
        self.assertTrue(first.get("stale_write_blocked"), first)
        self.assertIn("offset/limit pagination", first["error"])

        whole = self._read(p, task, limit=2000)
        self.assertFalse(whole["truncated"])
        self.assertEqual(whole["total_lines"], 9)
        self.assertNotIn("error", self._write(p, task))
        with open(p, encoding="utf-8") as f:
            self.assertEqual(f.read(), "rewritten\n")

    def test_partial_read_alone_still_refuses(self):
        """A genuinely narrower view keeps asking for the rest, and the file is untouched."""
        p = self._seed("partial_only.txt", NINE_LINES)
        task = "stamp-partial-only"
        self._read(p, task, limit=2)

        refused = self._write(p, task)
        self.assertTrue(refused.get("stale_write_blocked"), refused)
        self.assertIn("offset/limit pagination", refused["error"])
        with open(p, encoding="utf-8") as f:
            self.assertEqual(f.read(), NINE_LINES)

    def test_single_full_read_of_a_fresh_file_still_allows_the_write(self):
        p = self._seed("full_only.txt", NINE_LINES)
        task = "stamp-full-only"
        self._read(p, task, limit=2000)
        self.assertNotIn("error", self._write(p, task))

    def test_paging_to_the_last_line_clears_the_stamp(self):
        """Pages that together cover the file count as whole knowledge, as before."""
        p = self._seed_modified("paged.txt", NINE_LINES)
        task = "stamp-paged"
        self._read(p, task, limit=2)
        self.assertFalse(self._read(p, task, offset=3)["truncated"])
        self.assertNotIn("error", self._write(p, task))

    def test_a_masked_full_read_refuses_for_the_mask_not_for_pages(self):
        """Masked bytes must still block the overwrite — with a remedy that can be carried out."""
        secret = NINE_LINES.replace(
            "line 5\n", 'token = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"\n')
        p = self._seed("masked.txt", secret)
        task = "stamp-masked"
        self.assertFalse(self._read(p, task, limit=2000)["truncated"])

        refused = self._write(p, task)
        self.assertTrue(refused.get("stale_write_blocked"), refused)
        self.assertIn("masked", refused["error"])
        self.assertIn("patch", refused["error"])
        self.assertNotIn("Read the remaining pages", refused["error"],
                         "a fully-read file has no remaining pages to offer")
        with open(p, encoding="utf-8") as f:
            self.assertEqual(f.read(), secret)

    def test_a_file_modified_after_creation_still_gets_a_version(self):
        """``_file_version`` describes the path (os.stat), not a handle that reports another clock."""
        p = self._seed("modified.txt", NINE_LINES)
        with open(p, "a", encoding="utf-8", newline="\n") as f:
            f.write("line 10\n")

        version = _file_version(p)
        self.assertIsNotNone(version, "a readable regular file must have a version")
        assert version is not None
        self.assertEqual(version[:-1], _file_metadata(p))
        self.assertEqual(version, _file_version(p))

        # …and the whole read-then-write path works on a file that has been written before.
        task = "stamp-modified"
        self._read(p, task)
        self.assertNotIn("error", self._write(p, task))


if __name__ == "__main__":
    unittest.main()
