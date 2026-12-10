"""One cron run's local delivery is committed once, however many attempts race.

``_deliver_result`` gives a local target the run's durable ``execution_id`` as the admission
request id, so the authority's replay dedupe decides whether a second attempt commits. That
replay is atomic: the duplicate rows this fixes came from concurrent deliveries of one run, a
race no read-then-write pre-read can win.
"""

from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

SESSION = "local-chat"
JOB = {"id": "nightly-report"}


def _key(job, execution_id):
    from cron.scheduler_delivery import local_delivery_request_id
    return local_delivery_request_id({**job, "execution_id": execution_id}, SESSION, ".", SESSION)


def _store(tmp_path):
    store = storage_handle(tmp_path)
    seed_session(store, SESSION, "local")
    return store


def _rows(store, request_id):
    return store.admissions.match(session_id=SESSION, request_id=request_id)


def test_one_run_delivers_once(tmp_path):
    store = _store(tmp_path)
    epoch = store.runtime.begin_epoch(instance_id="first")
    request_id = _key(JOB, "exec-1")

    first, created = store.admissions.admit(epoch=epoch, principal_id="local", session_id=SESSION,
                                            request_id=request_id, payload={"text": "the report"})
    second, again = store.admissions.admit(epoch=epoch, principal_id="local", session_id=SESSION,
                                           request_id=request_id, payload={"text": "the report"})

    assert created is True
    assert again is False
    assert second.admission_id == first.admission_id
    assert len(_rows(store, request_id)) == 1


def test_next_run_of_unchanged_output_still_delivers(tmp_path):
    store = _store(tmp_path)
    epoch = store.runtime.begin_epoch(instance_id="first")

    first, _ = store.admissions.admit(epoch=epoch, principal_id="local", session_id=SESSION,
                                      request_id=_key(JOB, "exec-1"), payload={"text": "the report"})
    later, created = store.admissions.admit(epoch=epoch, principal_id="local", session_id=SESSION,
                                            request_id=_key(JOB, "exec-2"), payload={"text": "the report"})

    assert created is True
    assert later.admission_id != first.admission_id


def test_concurrent_attempts_of_one_run_commit_one_row(tmp_path):
    import threading

    store = _store(tmp_path)
    epoch = store.runtime.begin_epoch(instance_id="first")
    request_id = _key(JOB, "exec-race")
    outcomes = []
    lock = threading.Lock()

    def attempt():
        query = storage_handle(tmp_path)
        row, created = query.admissions.admit(epoch=epoch, principal_id="local", session_id=SESSION,
                                             request_id=request_id, payload={"text": "the report"})
        with lock:
            outcomes.append((row.admission_id, created))

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len({admission_id for admission_id, _ in outcomes}) == 1
    assert sum(1 for _, created in outcomes if created) == 1
    assert len(_rows(store, request_id)) == 1


def test_without_execution_id_a_call_is_never_deduped():
    from cron.scheduler_delivery import local_delivery_request_id
    job = dict(JOB)

    first = local_delivery_request_id(job, SESSION, ".", SESSION)
    second = local_delivery_request_id(job, SESSION, ".", SESSION)

    # Without execution_id, each call generates a new UUID, so keys differ
    assert first != second
    assert job == JOB  # no transient key rides into jobs.json
