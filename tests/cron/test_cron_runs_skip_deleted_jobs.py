"""``hermes cron runs`` names only jobs that still exist in jobs.json.

The executions ledger is durable history and is never pruned, so a deleted job's
rows outlive the job. Reading the whole ledger therefore reports activity for
jobs that no longer exist; the default read filters to the live ids instead,
while naming a job explicitly still reaches its history for an audit.
"""

from __future__ import annotations


def _point_ledger(monkeypatch, tmp_path):
    from cron import executions

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return executions


def test_list_executions_filters_to_known_job_ids(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    live = executions.create_execution("live-job", source="builtin")
    gone = executions.create_execution("deleted-job", source="builtin")
    other = executions.create_execution("other-live", source="builtin")

    rows = executions.list_executions(job_ids=["live-job", "other-live"])
    assert {r["id"] for r in rows} == {live["id"], other["id"]}
    assert gone["id"] not in {r["id"] for r in rows}

    # No filter at all still returns the whole ledger: history is left alone.
    assert len(executions.list_executions()) == 3

    # Duplicate and blank ids collapse instead of widening or breaking the query.
    only_live = executions.list_executions(job_ids=["live-job", "live-job", ""])
    assert [r["id"] for r in only_live] == [live["id"]]


def test_cron_runs_skips_executions_of_deleted_jobs(monkeypatch, tmp_path, capsys):
    from cron import jobs as jobs_module
    from hermes_cli import cron as cli

    executions = _point_ledger(monkeypatch, tmp_path)
    live = executions.create_execution("live-job", source="builtin")
    gone = executions.create_execution("deleted-job", source="builtin")
    monkeypatch.setattr(jobs_module, "load_jobs", lambda: [{"id": "live-job", "name": "Live"}])

    cli.cron_runs(limit=20)
    out = capsys.readouterr().out
    assert live["id"] in out
    assert gone["id"] not in out
    assert "deleted-job" not in out

    # Naming the job explicitly still reads its history (the audit path stays reachable).
    cli.cron_runs(job_id="deleted-job", limit=20)
    assert gone["id"] in capsys.readouterr().out


def test_cron_runs_with_no_live_jobs_reports_nothing(monkeypatch, tmp_path, capsys):
    from cron import jobs as jobs_module
    from hermes_cli import cron as cli

    executions = _point_ledger(monkeypatch, tmp_path)
    executions.create_execution("deleted-job", source="builtin")
    monkeypatch.setattr(jobs_module, "load_jobs", lambda: [])

    cli.cron_runs(limit=20)
    out = capsys.readouterr().out
    assert "No cron execution attempts recorded." in out
    assert "deleted-job" not in out
