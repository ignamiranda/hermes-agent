"""Per-target delivery bookkeeping and the ``_deliver_result`` aggregate: lane values, the job
snapshot, unresolved outcomes and the request-id that makes one run's local delivery commit
once."""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
from collections.abc import Mapping
from typing import Any, Optional

from cron import inbox as _inbox
from cron import scheduler as _sched
from cron import scheduler_delivery_unloaded as _unloaded
from cron.scheduler_delivery_room import (
    ROOM_PLATFORM,
    deliver_to_room,
)

logger = logging.getLogger("cron.scheduler")


def _sd():
    """The package facade, resolved at call time: cron delivery is monkeypatched at
    ``cron.scheduler_delivery.<name>`` (and reached late-bound from ``cron.scheduler``), so
    cross-module reads go through the facade and land on the patched definition."""
    return importlib.import_module('cron.scheduler_delivery')


def _expand_routing_tokens(part: str) -> list[str]:
    """Expand ``all`` to every home-target platform with a configured chat_id; non-tokens pass
    through as a single-element list."""
    if part.lower() not in _sd()._ROUTING_TOKENS:
        return [part]
    return [p for p in _sd()._iter_home_target_platforms() if _sd()._get_home_target_chat_id(p)]


def _delivery_lane_value(job: dict, *, for_failure: bool = False):
    """Raw deliver-lane value for a run outcome: the failure lane when ``for_failure`` and the job
    overrides it, else ``deliver``. Bookkeeping (outcome classification, unresolved-origin, incident
    'alerted' marking) must read the SAME lane the notice was routed through (NS-788)."""
    if for_failure:
        failure_deliver = job.get("failure_deliver")
        if failure_deliver is not None and str(failure_deliver).strip():
            return failure_deliver
    return job.get("deliver", "local")


def _snapshot_delivery_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Capture the fields used by normal target resolution so mid-run edits do not affect hooks."""
    snapshot: dict[str, Any] = {
        "id": str(job["id"]),
        "name": str(job.get("name") or job["id"]),
    }
    if "deliver" in job:
        deliver = job["deliver"]
        snapshot["deliver"] = list(deliver) if isinstance(deliver, (list, tuple)) else deliver
    if "origin" in job:
        origin = job["origin"]
        snapshot["origin"] = dict(origin) if isinstance(origin, Mapping) else origin
    return snapshot


def _resolve_delivery_targets(
    job: dict, *, for_failure: bool = False, skipped: Optional[list] = None
) -> list[dict]:
    """Resolve auto-delivery targets from comma-separated ``deliver``; ``all`` expands to every
    platform with a home channel and combines with explicit targets. Dedup by (platform, chat_id,
    thread_id). ``for_failure=True`` (failure summaries, interrupted-run notices, drift/preflight
    alerts) resolves from ``failure_deliver`` INSTEAD when the job carries one —
    ``failure_deliver: local`` is the structural opt-out; absent, failures follow ``deliver``.
    ``skipped`` collects, once each, the error of every destination its platform plugin not being loaded
    left unreached: a saved home channel ``all``/``origin`` could not reach, and a destination whose platform
    left core with no route serving it (it names the install), so a run that reached the others reports it."""
    deliver = _sd()._normalize_deliver_value(_delivery_lane_value(job, for_failure=for_failure))
    if deliver == "local":
        return []

    seen = {}
    targets = []
    for raw in deliver.split(","):
        raw = raw.strip()
        if not raw:
            continue
        from_broadcast = raw.lower() in _sd()._ROUTING_TOKENS
        if from_broadcast:
            _unloaded._note_unloaded_homes(_unloaded._unloaded_home_platforms(), skipped)
        for part in _expand_routing_tokens(raw):
            target, error = _sd().resolve_cron_destination(job, part, from_broadcast=from_broadcast, skipped=skipped)
            if error and skipped is not None and error not in skipped:
                skipped.append(error)
            if not target:
                continue
            key = (target["platform"].lower(), str(target["chat_id"]), target.get("thread_id"))
            kept = seen.get(key)
            if kept is None:
                seen[key] = target
                targets.append(target)
            elif (
                # Keep origin/origin_fallback/home provenance regardless of broadcast token order.
                _sd()._MIRROR_PROVENANCE_RANK.get(str(target.get("_resolved_from") or ""), 0)
                > _sd()._MIRROR_PROVENANCE_RANK.get(str(kept.get("_resolved_from") or ""), 0)
            ):
                kept["_resolved_from"] = target.get("_resolved_from")
    return targets


def _unresolved_delivery_outcome(job: dict, for_failure: bool, skipped: list) -> Optional[str]:
    """``_deliver_result`` outcome when no target resolved: None (not a failure) for ``local`` and
    origin-less ``origin`` (CLI jobs never capture an origin — a spurious error every run), else
    an error string carrying ``skipped`` (destinations whose platform plugin is not loaded)."""
    deliver_value = _sd()._normalize_deliver_value(_delivery_lane_value(job, for_failure=for_failure))
    if deliver_value == "local":
        return None
    if deliver_value == "origin" and not skipped:
        logger.info(
            # deliver=origin with no resolvable origin and no configured home channels: treat as local
            # rather than reporting an error. CLI-created jobs never capture a {platform, chat_id} origin,
            # so failing here would make every CLI `deliver=origin` (or auto-detect) job emit a spurious "no
            # delivery target resolved" error on every run (#43014). The output is still persisted in
            # last_output for `cron list`/resume.
            "Job '%s': deliver=origin but no origin or home channels — "
            "skipping delivery (output saved in last_output)",
            job.get("name", job.get("id", "?")))
        return None
    msg = "; ".join([f"no delivery target resolved for deliver={deliver_value}", *skipped])
    logger.warning("Job '%s': %s", job["id"], msg)
    return msg


def _should_wrap_cron_response(job: dict, user_cfg: Any) -> bool:
    """Whether to wrap delivered output in the cron header/footer. A bool per-job
    ``wrap_response`` overrides the global ``cron.wrap_response`` (read from the active
    profile); an unreadable or malformed config falls back to the default (wrap)."""
    if isinstance(job.get("wrap_response"), bool):
        return job["wrap_response"]
    cron_cfg = user_cfg.get("cron") if isinstance(user_cfg, dict) else None
    if not isinstance(cron_cfg, dict):
        return True
    # Truthiness, as the inline check this replaces used; YAML yields real bools here.
    return bool(cron_cfg.get("wrap_response", True))


def local_delivery_request_id(job: Mapping[str, Any], chat_id: str, home: Any, source_home: Any) -> str:
    """The admission request id that makes one cron run's local delivery idempotent.
    ``run_one_job``/``claim_fire`` attach a durable ``execution_id`` before delivery, so every
    attempt inside one run derives the same id and the second one replays the first instead of
    committing another row: ``admissions.admit`` keys on (principal, target, request), and an
    exact live replay returns ``created`` False. That replay is the atomic guard, which is why
    there is no read-then-write check in front of it -- the duplicate rows this fixes were
    committed by concurrent deliveries of the same run, and a pre-read loses that race.
    Dedupe keys on the run, never on the output: a recurring job whose text never changes must
    still deliver on its next run. The fallback for a caller that has no ``execution_id`` is a
    fresh id per call -- no dedupe, and no mutation of the job dict, so no transient key can
    ride into ``jobs.json``."""
    import hashlib
    import json
    import uuid
    run_id = job.get("execution_id") or uuid.uuid4().hex
    home_path = home.resolve() if hasattr(home, "resolve") else home
    source_home_path = source_home.resolve() if hasattr(source_home, "resolve") else source_home
    return hashlib.sha256(json.dumps(
        [str(source_home_path), str(job.get("id", "?")), str(run_id), str(home_path), str(chat_id)],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _deliver_result(
    job: dict, content: str, adapters=None, loop=None, *, for_failure: bool = False
) -> Optional[str]:
    """Deliver job output to the configured target(s). With ``adapters``/``loop`` (gateway
    running) the live adapter is tried first (E2EE rooms can't use the standalone HTTP path), then
    standalone fallback. ``for_failure=True`` routes failure-category notices through the job's
    ``failure_deliver`` override when present (NS-788). Returns None on success, else an error."""
    job.pop("_bot_chat_delivery_receipts", None)
    job.pop("_notification_all_targets_suppressed", None)
    skipped: list = []
    targets = _resolve_delivery_targets(job, for_failure=for_failure, skipped=skipped)
    if not targets:
        job["_delivery_reached_none"] = (
            outcome := _unresolved_delivery_outcome(job, for_failure, skipped)) is not None
        _sd()._record_delivery_verification(job, [])
        return outcome

    # Restart-safe workers have no live gateway adapters: hand the send back through a durable
    # queue so the current or replacement gateway performs it with relay/E2EE parity. The execution
    # id is the idempotency key (the queue never retries an uncertain claimed send). Match on THIS
    # job's own attempt: a worker's script may dispatch another job in-process (`hermes cron run`),
    # and that nested delivery must not be keyed under the outer execution id.
    external_execution = os.environ.get("_HERMES_CRON_EXTERNAL_WORKER", "")
    if (external_execution and adapters is None
            and external_execution == str(job.get("execution_id") or "")
            and any(target["platform"] not in (_sd().BOT_CHAT_PLATFORM, ROOM_PLATFORM, _inbox.INBOX_PLATFORM) for target in targets)):
        from cron.delivery_queue import enqueue_and_wait, get_status
        _sd()._record_delivery_verification(job, [])
        error = enqueue_and_wait(external_execution, job, content, for_failure=for_failure)
        delivery_status = get_status(external_execution)
        if delivery_status and delivery_status["status"] == "suppressed":
            job["_notification_all_targets_suppressed"] = True
        from cron.jobs import get_job
        refreshed = get_job(job["id"]) or {}
        job["last_delivery_queued"] = refreshed.get("last_delivery_queued")
        return error

    from gateway.config import load_gateway_config

    # source_home is the hermes home directory, used for deterministic delivery key computation
    from hermes_constants import get_hermes_home
    source_home = get_hermes_home().resolve()

    # user_cfg is loaded either way: the wrap decision and the delivery settings below reuse it.
    user_cfg = None
    with contextlib.suppress(Exception):
        user_cfg = _sched.load_config()
    wrap_response = _should_wrap_cron_response(job, user_cfg)
    # Mark live sends FINAL so the platform pushes them (Telegram "important" mode mutes otherwise).
    notify_delivery = _sd()._cron_delivery_notify_enabled(user_cfg)
    # Targets acked with NO evidence (bare SendResult(success=True) — Slack/Matrix/Mattermost);
    # persisted as ``last_delivery_unverified`` so `hermes cron list` shows it.
    unverified_targets: list = []
    if wrap_response:
        task_name = job.get("name", job["id"])
        delivery_content = (
            f"Cronjob Response: {task_name}\n"
            f"(job_id: {job.get('id', '')})\n"
            f"-------------\n\n"
            f"{content}\n\n"
            "To stop or manage this job, send me a new message "
            f"(e.g. \"stop reminder {task_name}\").\n"
        )
    else:
        delivery_content = content

    # Bridge media-policy config into the env vars the path validator reads. The gateway does this
    # at boot; standalone runs (`hermes cron run`) did not, silently dropping files. Idempotent.
    from gateway.media_policy import apply_media_policy_env
    from gateway.platforms.base import BasePlatformAdapter
    apply_media_policy_env(user_cfg)
    media_files, cleaned_delivery_content = BasePlatformAdapter.extract_media(delivery_content)
    # Redact at this single chokepoint, BEFORE the live-adapter / standalone send lanes below.
    # Shell-job stdout/stderr is already redacted where it is captured, but an LLM cron job's
    # response text reaches delivery unscanned — so a job that surfaced a credential (echoed a
    # failing curl with an API key, summarised a config file) sent it verbatim to the chat.
    cleaned_delivery_content = _sd()._redact_cron_payload(cleaned_delivery_content, "delivery content")
    requested_media = len(media_files)
    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
    # Policy-dropped attachments will never be sent on ANY lane — record them in run status.
    _policy_dropped = requested_media - len(media_files)
    policy_drop_errors = [
        f"{_policy_dropped} media attachment(s) dropped by media path "
        "policy (missing file, denied prefix, or strict-mode miss); "
        "see gateway.strict / media_delivery_allow_dirs in config.yaml"
    ] if _policy_dropped > 0 else []

    # Resolve the mirror gate ONCE (default off): successful deliveries are appended to the target
    # chat's session transcript. Mirror the CLEAN, unwrapped output (not the header/footer).
    try:
        mirror_enabled = _sd()._cron_mirror_delivery_enabled(job, user_cfg)
    except Exception:
        mirror_enabled = False
    # Independent of the mirror knob: continuable surfaces (in_channel) must seed even when
    # attach_to_session=false and cron.mirror_delivery=false, else the seed gets "" and fails.
    _, mirror_text = BasePlatformAdapter.extract_media(content)
    # Derived from the raw `content`, so it does NOT inherit the redaction above. Without this,
    # enabling the mirror writes an unredacted credential into the session transcript even though
    # the chat message itself was clean — and a transcript outlives the message.
    mirror_text = _sd()._redact_cron_payload((mirror_text or "").strip(), "mirror payload")

    try:
        config = load_gateway_config()
    except Exception as e:
        msg = f"failed to load gateway config: {e}"
        logger.error("Job '%s': %s", job["id"], msg)
        return msg

    for error in skipped:
        logger.warning("Job '%s': %s", job["id"], error)
    delivery_errors = list(skipped)
    reached = 0  # targets that received the text (bot chat / room / local count when error-free)
    suppressed_targets = 0  # local: `job` is snapshotted into durable deferred records mid-loop
    for target in targets:
        # A failure notice for a platform that hides warning notifications is a suppressed
        # disposition, not a send; requested (non-failure) results are never gated.
        from gateway.warning_notifications import warning_notifications_enabled
        if (for_failure and target["platform"] != _sd().BOT_CHAT_PLATFORM
                and not warning_notifications_enabled(target["platform"], user_cfg)):
            suppressed_targets += 1
            continue
        # Bot Chat owns admission; never concurrently resume a live owner's transcript.
        if target["platform"] == _sd().BOT_CHAT_PLATFORM:
            bot_chat_error = _sd()._deliver_to_bot_chat(job, content, target["chat_id"], for_failure=for_failure)
            suppressed_targets += job.pop("_notification_all_targets_suppressed", False)
            receipt = None
            if bot_chat_error:
                receipt_target = f"bot-chat:{target['chat_id'] or '(own)'}"
                receipt = job.get("_bot_chat_delivery_receipts", {}).get(receipt_target)
                if not receipt or receipt["status"] not in ("queued", "claimed"):
                    delivery_errors.append(bot_chat_error)
                if receipt and receipt["status"] == "ambiguous":
                    unverified_targets.append(bot_chat_error)
            # A queued, claimed or ambiguous send may still arrive; anything else reached nobody.
            reached += not bot_chat_error or bool(receipt and receipt["status"] in ("queued", "claimed", "ambiguous"))
            continue
        if target["platform"] in (ROOM_PLATFORM, _inbox.INBOX_PLATFORM):  # local stores, no adapter
            store_error = (deliver_to_room(job, content, target["chat_id"], for_failure=for_failure)
                           if target["platform"] == ROOM_PLATFORM else _inbox.file_run(job, mirror_text))
            delivery_errors.extend([store_error] if store_error else [])
            reached += not store_error
            continue
        if target["platform"] == "local":
            from gateway.session_cron import deliver_to_local_chat
            home = get_hermes_home().resolve()
            local_error = deliver_to_local_chat(home, target["chat_id"], cleaned_delivery_content,
                                                diagnostic=for_failure,
                                                request_id=local_delivery_request_id(job, target["chat_id"], home, source_home))
            delivery_errors.extend([local_error] if local_error else [])
            reached += not local_error
            continue

        t = _sd()._prepare_target_delivery(
            job, target, adapters=adapters, loop=loop, config=config,
            notify_delivery=notify_delivery,
            mirror_enabled=mirror_enabled, mirror_text=mirror_text, delivery_errors=delivery_errors)
        if t is None:
            continue
        t.force_document = "[[as_document]]" in content  # the job output, never the wrapped job name
        t.run_session_id = None if for_failure else job.get("_run_session_id")  # a notice is not the run's text
        target_errors: list = []
        delivered = t.live_adapter_ready and _sd()._deliver_via_live_adapter(
            t, cleaned_delivery_content, media_files, target_errors=target_errors,
            delivery_errors=delivery_errors, unverified_targets=unverified_targets)
        reached += bool(delivered or _sd()._deliver_standalone(t, cleaned_delivery_content, media_files, target_errors, delivery_errors))

    # Filter-time drops apply to every target; report them once. A run whose every target was
    # suppressed sent nothing, so there is no drop to report.
    if suppressed_targets == len(targets):
        job["_notification_all_targets_suppressed"] = True
    else:
        delivery_errors.extend(policy_drop_errors)
    job["_delivery_reached_none"] = bool(delivery_errors) and not reached
    _sd()._record_delivery_verification(job, unverified_targets)
    return "; ".join(delivery_errors) if delivery_errors else None