"""The bot-chat send lane: the ``bot_chat`` deliver token, its target resolution and the send."""

from __future__ import annotations

import importlib
import logging
from typing import Optional

logger = logging.getLogger("cron.scheduler")


def _sd():
    """The package facade, resolved at call time: cron delivery is monkeypatched at
    ``cron.scheduler_delivery.<name>`` (and reached late-bound from ``cron.scheduler``), so
    cross-module reads go through the facade and land on the patched definition."""
    return importlib.import_module('cron.scheduler_delivery')


def bot_chat_message(job: dict, content: str) -> str:
    """The inbound Bot Chat turn text for one cron output.

    Outward lane: this text becomes an inbound turn in another profile's Bot Chat through the
    live owner's durable admission record, so it gets the same fail-closed scrub as the chat
    message and the session mirror; the admitted record carries the scrubbed copy, never the raw
    output.
    """
    content = _sd()._redact_cron_payload(content, "bot-chat payload")
    job_name = _sd()._redact_cron_payload(job.get("name", job.get("id", "?")), "job name")
    return (
        f'[Cronjob "{job_name}" output — '
        f"scheduled job, not the user. Review it, act on anything that needs action, and "
        f"summarize for the chat.]\n\n{content}"
    )


def _deliver_to_bot_chat(job: dict, content: str, profile: str, *,
                         for_failure: bool = False) -> Optional[str]:
    """Admit job output to the target profile's authority as a real inbound Bot Chat turn.

    None means the target's durable receipt is settled (or a failure notice was recorded as
    ``suppressed`` — a durable disposition, never a send — and flagged on the job); anything
    else is an explicit unverified status string so Optional[str] callers cannot misreport
    admission as delivery. ``profile`` is ``""`` for the job's own profile. No second writer: a payload
    nothing admitted is parked under its delivery id (``cron.bot_chat_legacy.park``) for a later tick.
    """
    import hashlib
    import json
    import uuid

    from bots.live_delivery import (
        deliver_to_live_owner,
        find_canonical_live_owner,
        read_delivery_result,
    )
    from cron.bot_chat_legacy import deferrable_failure, park
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    job_id = job.get("id", "?")
    profile_label = profile or "(own)"
    message = bot_chat_message(job, content)
    try:
        source_home = get_hermes_home().resolve()
        home = (get_profile_dir(profile) if profile else source_home).resolve()
        from gateway.warning_notifications import warning_notifications_enabled
        from hermes_cli.config_effective import load_user_config_effective
        suppress_notification = for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml"))
        # run_one_job/claim_fire attach the durable execution id before delivery. The
        # transient fallback supports direct helper callers, never deduping recurring
        # runs by their (potentially identical) output or previous last_run timestamp.
        run_id = job.get("execution_id")
        if not run_id:
            run_id = job.setdefault("_bot_chat_run_id", uuid.uuid4().hex)
        key = hashlib.sha256(json.dumps(
            [str(source_home), job_id, str(run_id), str(home)],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        # Read BEFORE discovery: the previous owner may have exited after accepting.
        receipt = read_delivery_result(home, key)
        target = f"bot-chat:{profile_label}"
        if receipt is None and suppress_notification:
            # Suppression is a durable disposition, not a send: the failure notice is booked
            # against the job and never handed to the owner (the target profile hides
            # warning notifications).
            job.setdefault("_bot_chat_delivery_receipts", {})[target] = {
                "status": "suppressed", "delivery_id": key}
            job["_notification_all_targets_suppressed"] = True
            return None
        if receipt is None:
            try:
                owner = find_canonical_live_owner(home)
            except ValueError:  # the target's gateway is down or starting: not a disposition
                return park(job, key, content, home, target, for_failure=for_failure, why="target profile not running")
            if owner is None:
                return f"bot-chat delivery to profile '{profile_label}' unverified: no canonical Bot Chat"
            try:  # A failure notice rides as ``diagnostic`` so the target's reply stays muted.
                receipt = deliver_to_live_owner(home, owner, message, delivery_id=key,
                    **({"notification_category": "diagnostic"} if for_failure else {}))
            except Exception as exc:
                if (why := deferrable_failure(exc)) is None:
                    raise  # possibly admitted: keeps the unverified outcome
                return park(job, key, content, home, target, for_failure=for_failure, why=why)
        if (receipt["message"] != message
                or receipt.get("notification_category", "result") != ("diagnostic" if for_failure else "result")):
            raise ValueError("delivery id already belongs to a different payload")
        status = receipt["status"]
        receipts = job.setdefault("_bot_chat_delivery_receipts", {})
        receipts[target] = {"status": status, "delivery_id": key}
        logger.info("Job '%s': Bot Chat %s receipt=%s status=%s",
                    job_id, profile_label, key, status)
        if status == "settled":
            return None
        detail = ("completion unverified; do not resend" if status in ("queued", "claimed")
                  else receipt.get("error") or receipt.get("reason") or "not completed")
        return f"{target} {status} (receipt {key}): {detail}"
    except Exception as exc:
        return f"bot-chat delivery to profile '{profile_label}' unverified: {exc}"


def _normalize_deliver_value(deliver) -> str:
    """Normalize ``deliver`` to its canonical comma-separated string; ``"local"`` when falsy.
    Lists/tuples (MCP clients, hand-edited jobs.json) are flattened — ``str(["telegram"])`` would
    yield ``"['telegram']"`` and fail resolution silently."""
    if deliver is None or deliver == "":
        return "local"
    if isinstance(deliver, (list, tuple)):
        parts = [str(p).strip() for p in deliver if str(p).strip()]
        return ",".join(parts) if parts else "local"
    return str(deliver)


# Routing tokens resolve at fire time (a job outlives platform wiring). ``all`` = platforms with a
# configured home chat_id (_expand_routing_tokens); ``bot-chat`` is NOT in ``all`` (costs a turn).
_ROUTING_TOKENS = frozenset({"all"})


# Pseudo-platform: deliver output as a real inbound turn into a profile's "Bot Chat" (not a mirror).
# ``bot-chat`` = own profile; ``bot-chat:<name>`` = named profile on THIS machine.
BOT_CHAT_PLATFORM = "bot-chat"


# Bot Chat is the TUI/Desktop transcript, so its warning policy is display.platforms.tui.
BOT_CHAT_POLICY_PLATFORM = "tui"


def parse_bot_chat_deliver_token(part: str) -> Optional[str]:
    """``bot-chat[:<name>]`` → ``""`` (own profile), the name, or ``None`` if not a bot-chat
    token. Token is case-insensitive; the name is normalized later by the profile layer."""
    raw = (part or "").strip()
    lowered = raw.lower()
    if lowered == BOT_CHAT_PLATFORM:
        return ""
    prefix = BOT_CHAT_PLATFORM + ":"
    if lowered.startswith(prefix):
        return raw[len(prefix):].strip()
    return None


def _resolve_bot_chat_target(job: dict, profile_arg: str) -> Optional[dict]:
    """Resolve a bot-chat token to a delivery target. ``""`` = own profile (no ``-p`` needed);
    otherwise the profile must exist locally — cross-machine delivery is intentionally unsupported
    so same-named profiles on other gateways can never be targeted by accident."""
    if not profile_arg:
        return {"platform": BOT_CHAT_PLATFORM, "chat_id": "", "thread_id": None}
    try:
        from hermes_cli.profiles import normalize_profile_name, profile_exists
        canon = normalize_profile_name(profile_arg)
        if not profile_exists(canon):
            logger.warning(
                "Job '%s': bot-chat delivery profile '%s' not found on this "
                "machine — skipping target",
                job.get("id", "?"), profile_arg)
            return None
        return {"platform": BOT_CHAT_PLATFORM, "chat_id": canon, "thread_id": None}
    except Exception:
        logger.warning(
            "Job '%s': failed to resolve bot-chat profile '%s'", job.get("id", "?"), profile_arg,
            exc_info=True,
        )
        return None
