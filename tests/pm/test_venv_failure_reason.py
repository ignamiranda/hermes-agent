"""A failed `uv venv` names a reason instead of printing a bare colon.

``create()`` built its message from ``result.stderr`` alone. A streamed run hands the
merged tail back as ``stderr``, but a captured run can carry uv's reason on **stdout**,
and a run that was killed before it wrote anything carries nothing at all. Both printed
``uv venv failed:`` with nothing after the colon, so the operator retried blind while the
fleet stayed on pre-update code.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from pm import environment
from pm.environment import PythonEnvironment
from pm.package import InstallError

_NO_INTERPRETER = "error: No interpreter found for Python 3.13 in managed installations"


def _env(tmp_path: Path, output=None) -> PythonEnvironment:
    return PythonEnvironment(
        uv=tmp_path / "uv",
        python=tmp_path / "python",
        destination=tmp_path / "venv",
        cache=tmp_path / "cache",
        env={},
        output=output,
    )


def test_streamed_venv_failure_reports_the_tail_uv_printed(tmp_path, monkeypatch):
    """The streamed tail is the only copy of uv's reason, so it must reach the error."""
    fake_uv = tmp_path / "fake_uv.py"
    fake_uv.write_text(
        "import sys\n"
        f"print({_NO_INTERPRETER!r})\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    real_stream = environment._run_streaming

    def spawn_fake_uv(command, **kwargs):
        return real_stream([sys.executable, str(fake_uv), *command[1:]], **kwargs)

    monkeypatch.setattr(environment, "_run_streaming", spawn_fake_uv)
    monkeypatch.setattr(environment, "verbose_output", lambda: False)
    with pytest.raises(InstallError) as failure:
        _env(tmp_path, output=io.StringIO()).create()

    assert _NO_INTERPRETER in failure.value.cause


def test_venv_failure_falls_back_to_stdout_when_stderr_is_empty(tmp_path, monkeypatch):
    """A captured run keeps uv's reason on stdout; an empty stderr must not hide it."""

    def fake_run(self, args, *, cwd, timeout):
        return subprocess.CompletedProcess(args, 1, stdout=_NO_INTERPRETER, stderr="")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(InstallError) as failure:
        _env(tmp_path).create()

    assert _NO_INTERPRETER in failure.value.cause


def test_venv_failure_with_no_output_names_the_exit_code(tmp_path, monkeypatch):
    """uv can exit non-zero having printed nothing; the error still says what happened."""

    def fake_run(self, args, *, cwd, timeout):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="")

    monkeypatch.setattr(PythonEnvironment, "_run", fake_run)
    with pytest.raises(InstallError) as failure:
        _env(tmp_path).create()

    assert "exit 1" in failure.value.cause
    assert not failure.value.cause.rstrip().endswith("uv venv failed:")
