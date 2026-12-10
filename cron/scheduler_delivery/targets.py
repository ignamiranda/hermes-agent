"""Where a run's report goes: origin (the session that scheduled it), home channel, explicit
platform/target tokens, bot-chat and room routing."""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
from typing import Optional

from cron import inbox as _inbox
from cron import scheduler as _sched
from cron import scheduler_delivery_unloaded as _unloaded
from cron import scheduler_preflight as _preflight
from cron.scheduler_delivery_room import (
    parse_room_deliver_token,
    resolve_room_target,
)
from gateway.outbound.targets import unknown_platform_error

logger = logging.getLogger("cron.scheduler")


def _sd():
    """The package facade, resolved at call time: cron delivery is monkeypatched at
    ``cron.scheduler_delivery.<name>`` (and reached late-bound from ``cron.scheduler``), so
    cross-module reads go through the facade and land on the patched definition."""
    return importlib.import_module('cron.scheduler_delivery')


def _resolve_cron_surface_mode(pconfig, logical_platform_name: str) -> str:
    """Return ``"in_channel"`` or ``"thread"`` (default) for a platform config.

    Native: flat ``platforms.<p>.extra.cron_continuable_surface``. Relay-fronted:
    ``platforms.relay.extra.<logical>.cron_continuable_surface`` (same sub-block as the relay's
    Slack knobs); the sub-block wins and is scoped to its logical platform. Unlike
    _relay_slack_extra, a sub-block that omits the knob falls back to the flat key (deliberate —
    the flat key must keep working), so a flat value applies to EVERY platform the relay fronts.
    """
    with contextlib.suppress(Exception):
        extra = getattr(pconfig, "extra", None) or {}
        sub = extra.get(str(logical_platform_name or "").lower())
        raw = sub.get("cron_continuable_surface") if isinstance(sub, dict) else None
        if raw is None:
            raw = extra.get("cron_continuable_surface")
        if raw is not None and str(raw).strip().lower() == "in_channel":
            return "in_channel"
    return "thread"


def _fresh_thread_overrides_origin_topic(pconfig) -> bool:
    """``platforms.<p>.extra.cron_fresh_thread_per_run: true``: a continuable job created inside a
    topic/thread opens a fresh thread per run instead of delivering back to its origin topic
    (#76548). Off by default; any value but a boolean ``true`` keeps the origin topic and warns."""
    extra = getattr(pconfig, "extra", None) or {}
    raw = extra.get("cron_fresh_thread_per_run", False) if isinstance(extra, dict) else False
    if isinstance(raw, bool):
        return raw
    logger.warning("cron_fresh_thread_per_run must be true or false, got %r; keeping the origin topic", raw)
    return False


def _origin_thread_is(job: dict, thread_id) -> bool:
    """Whether ``thread_id`` is the thread/topic recorded on the job's own origin."""
    origin_thread = (_resolve_origin(job) or {}).get("thread_id")
    return origin_thread is not None and str(origin_thread) == str(thread_id)


def _resolve_origin(job: dict) -> Optional[dict]:
    """Extract origin info from a job. Non-dict origins (provenance strings, hand-edited
    jobs.json) are treated as missing — otherwise every fire crashed on ``origin.get``.

    Without this guard, a job tagged with e.g. ``"combined-digest-replaces-x-and-y"`` crashed every fire
    attempt with ``'str' object has no attribute 'get'`` — ``mark_job_run`` recorded the failure, but the
    next tick re-loaded the same poisoned origin and crashed identically until the field was patched
    manually (#18722).
    """
    origin = job.get("origin")
    if isinstance(origin, dict) and origin.get("platform") and origin.get("chat_id"):
        # Jobs stamped before non-push origins stopped being captured (#69304): the api_server
        # adapter's send() is a stub, so honouring this origin fails every fire with
        # last_status=ok. Treat it as missing so deliver=origin takes the home-channel fallback.
        if str(origin["platform"]).lower() in _sd()._NON_PUSH_ORIGIN_PLATFORMS:
            return None
        return origin
    return None


def _cron_mirror_delivery_enabled(job: dict, cfg: Optional[dict] = None) -> bool:
    """Whether a cron delivery is also mirrored into the target chat's session transcript.

    Default OFF. Precedence: per-job ``attach_to_session`` (bool) → global
    ``cron.mirror_delivery`` → False. CARVE-OUT: the ``in_channel`` surface seeds its session
    independently of this knob (the seed IS that feature) — this governs only the thread-surface
    mirror. ``mirror_to_session`` runs at a turn boundary, so it is alternation- and cache-safe.
    """
    per_job = job.get("attach_to_session")
    if isinstance(per_job, bool):
        return per_job
    try:
        if cfg is None:
            cfg = _sched.load_config() or {}
        return bool((cfg.get("cron", {}) or {}).get("mirror_delivery", False))
    except Exception:
        return False


def _target_matches_origin(origin: dict, platform_name: str, chat_id: str,
                           thread_id: Optional[str]) -> bool:
    """True when a delivery target is the job's own origin conversation. A pinned origin
    thread_id must match — a target without it is a different lane. Mirror eligibility for
    non-origin targets is decided by ``_target_mirror_eligible``."""
    if (
        not origin
        or str(origin.get("platform", "")).lower() != str(platform_name).lower()
        or str(origin.get("chat_id", "")) != str(chat_id)
    ):
        return False
    origin_thread = origin.get("thread_id")
    return origin_thread is None or str(origin_thread) == str(thread_id or "")


# Provenance rank for the dedup OR-merge in _resolve_delivery_targets (higher = stronger mirror
# claim). Broadcasts rank 0 so "origin,all"/"all,origin" keep the origin tag regardless of order.
_MIRROR_PROVENANCE_RANK = {"origin": 3, "origin_fallback": 2, "home": 2, "explicit": 1}


def _target_mirror_eligible(
    job: dict, target: dict, *, global_mirror: bool, origin_match: Optional[bool] = None) -> bool:
    """Whether a resolved delivery target may receive the transcript mirror. Origin targets:
    always. ``origin_fallback`` (deliver=origin with no captured origin → home channel, standing
    in for the primary conversation) and ``home`` (user-written bare-platform token, e.g.
    ``deliver: slack`` — deliberately addresses that platform's home channel): same flags as a
    true origin. ``explicit`` ``platform:chat_id``: ONLY with per-job ``attach_to_session: true``
    — the global flag must never write transcripts into arbitrary explicitly-addressed chats.
    Untagged broadcast expansions (``all``) are never eligible. ``origin_match`` may be
    precomputed."""
    if origin_match is None:
        origin = _resolve_origin(job) or {}
        origin_match = _target_matches_origin(
            origin, target.get("platform", ""), target.get("chat_id", ""), target.get("thread_id"))
    if origin_match:
        return True
    resolved_from = target.get("_resolved_from")
    if resolved_from in ("origin_fallback", "home"):
        # Same precedence as _cron_mirror_delivery_enabled (keep in sync): a per-job False must
        # beat a global True even for callers that don't pre-merge `global_mirror`.
        per_job = job.get("attach_to_session")
        return per_job if isinstance(per_job, bool) else bool(global_mirror)
    if resolved_from == "explicit":
        return job.get("attach_to_session") is True
    return False


def _inchannel_seed_allowed(*, is_dm: bool, user_id: Optional[str]) -> bool:
    """Whether the flat in_channel seed may run. Group keys are user-isolated
    (``…:group:<chat_id>:<user_id>``): seeding without a real user_id creates an orphan session no
    reply resolves to — worse than no seed. DM keys omit user_id, so DMs are always seedable."""
    return bool(is_dm or user_id)


def _redact_cron_payload(text: str, what: str) -> str:
    """Fail-closed secret redaction for anything a cron job emits outward.

    Every outward lane — chat message, session mirror, bot-chat turn — must apply the same policy,
    so the policy lives in one place. ``force=True`` because this is a safety boundary, not
    logging: the ``security.redact_secrets`` preference governs how much is scrubbed from the
    user's own logs and must not be able to turn scrubbing off on the way out to a chat (same
    reasoning as ``agent/subagents/live_log.py``). Empty input is returned as-is; any failure
    inside the redactor replaces the payload entirely rather than letting an unscanned value out.
    """
    if not text:
        return text
    try:
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(text, force=True)
    except Exception as e:
        logger.warning("Failed to redact secrets from cron %s: %s", what, e)
        return "[REDACTED - redaction failed]"


def _cron_job_origin_log_suffix(job: dict) -> str:
    """Secret-free provenance suffix (origin platform/chat/source-IP fields) for security warnings
    about a bad stored ``context_from`` reference, where no live request object exists."""
    origin = job.get("origin")
    if not isinstance(origin, dict):
        return ""
    fields = []
    for key in ("platform", "chat_id", "thread_id", "source_ip", "remote", "forwarded_for"):
        value = origin.get(key)
        if value is None:
            continue
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
        if text:
            fields.append(f"origin_{key}={text[:200]!r}")
    return " " + " ".join(fields) if fields else ""


def _registry_entry(platform_name: str):
    """The ``PlatformEntry`` registered for *platform_name* (plugins discovered first), else ``None``."""
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        return platform_registry.get(platform_name.lower())
    return None


def _plugin_cron_env_var(platform_name: str) -> str:
    """Cron home-channel env var registered by a plugin ``PlatformEntry.cron_deliver_env_var``."""
    return getattr(_registry_entry(platform_name), "cron_deliver_env_var", None) or ""


def _is_known_delivery_platform(platform_name: str) -> bool:
    """Valid cron delivery platform: built-in, a plugin with a ``cron_deliver_env_var`` (read via the primary's
    registration for a moved platform), or a registered plugin platform (its home target then comes from
    config.yaml only)."""
    name = platform_name.lower()
    return (name in _sd()._KNOWN_DELIVERY_PLATFORMS or bool(_resolve_home_env_var(name))
            or getattr(_registry_entry(platform_name), "source", None) == "plugin")


def resolve_cron_destination(
    job: dict, deliver_value: str, *, from_broadcast: bool = False, skipped: Optional[list] = None
) -> tuple[Optional[dict], Optional[str]]:
    """``(target, error)`` for one destination: delivery's resolver, and preflight's dry run of it.
    A platform that left core and whose plugin is not loaded here is served only by the primary's
    bot through an exact route on the parsed chat; when none serves it the error names the install.
    A bare token for such a platform whose home is saved in config.yaml is that saved home, so its error
    is the skipped-home one ``all``/``origin`` add to *skipped* (:func:`_note_unloaded_homes`): one per home."""
    target = _resolve_single_delivery_target(job, deliver_value, from_broadcast=from_broadcast, skipped=skipped)
    platform_name = str(target["platform"] if target else deliver_value.split(":", 1)[0]).strip()
    if not _unloaded.moved_platform_hint(platform_name) or (target and _preflight.shared_route_serves(target)):
        return target, None
    if ":" not in deliver_value and platform_name.lower() in _unloaded._unloaded_home_platforms():
        return None, _unloaded._unloaded_home_error(platform_name.lower())
    return None, unknown_platform_error(platform_name)


def _resolve_home_env_var(platform_name: str) -> str:
    """Env var name for a platform's cron home channel (``PlatformEntry.cron_deliver_env_var``). A moved
    platform whose plugin is not loaded here takes the name from the primary's registration, else from what core
    read (a managed worker has no registration), so its home address resolves like an explicit chat and
    ``resolve_cron_destination`` sends it only where a route serves it."""
    name = platform_name.lower()
    env_var = _plugin_cron_env_var(name)
    if env_var or not _unloaded.moved_platform_hint(name):
        return env_var
    from hermes_cli.left_core_migration import platform_home_env_var
    return getattr(_unloaded._primary_registration(name), "cron_deliver_env_var", None) or platform_home_env_var(name)


def _get_config_home_channel(platform_name: str):
    """Persisted ``HomeChannel`` from gateway config — the canonical store ``/sethome`` writes.
    The ``<PLATFORM>_HOME_CHANNEL`` env var is only a best-effort mirror; relay-fronted platforms
    may exist solely in config.yaml, so reading only the env mirror would drop their delivery."""
    try:
        from gateway.config import Platform, load_gateway_config
        return load_gateway_config().get_home_channel(Platform(platform_name.lower()))
    except Exception:
        logger.debug(
            "config home_channel lookup failed for platform %r", platform_name, exc_info=True)
        return None


def _home_env_lookup(env_var: str, suffix: str = "", *, strip: bool = False) -> str:
    """Value of ``<env_var><suffix>``, falling back to the legacy name (same suffix) when unset.
    Reads via ``get_secret``, not ``os.getenv``: in a multiplex gateway the tick runs with the
    job-owning profile's secret scope (run_one_job sets it), so this resolves the OWNING profile's
    value, not the host environ. ``os.getenv`` only if the scope module is missing."""
    try:
        from agent.secret_scope import get_secret
    except Exception:
        get_secret = None  # type: ignore

    def read(name: str) -> str:
        value = (get_secret(name, "") or "") if get_secret is not None else os.getenv(name, "")
        return value.strip() if strip else value

    value = read(env_var + suffix)
    legacy = _sd()._LEGACY_HOME_TARGET_ENV_VARS.get(env_var)
    if not value and legacy:
        value = read(legacy + suffix)
    return value


def _env_home_target_chat_id(platform_name: str) -> str:
    """Home chat id from the env mirror only (no config).

    Reads through ``get_secret`` (not raw ``os.getenv``) so a profile-scoped secret scope wins in a
    multiplex gateway. ``DISCORD_HOME_CHANNEL`` lives in each profile's ``.env``; in a multiplex process the
    winning cron tick runs with the job-owning profile's scope installed (run_one_job sets it), so reading
    via ``get_secret`` resolves the OWNING profile's chat id rather than the host process's ``os.environ``
    (#83182, chat-id leg — the token leg was fixed earlier; chat id / thread id resolve through the same
    leak).
    """
    env_var = _resolve_home_env_var(platform_name)
    return _home_env_lookup(env_var) if env_var else ""


def _get_home_target_chat_id(platform_name: str) -> str:
    """Home target chat id: env var (first, so operator overrides win) → legacy env var →
    config.yaml ``home_channel``."""
    value = _env_home_target_chat_id(platform_name)
    if value:
        return value
    home = _get_config_home_channel(platform_name)
    if home is None and _unloaded.moved_platform_hint(platform_name):
        return str(_unloaded._saved_home_channel(platform_name).get("chat_id") or "")
    return str(home.chat_id) if home is not None and home.chat_id else ""


def _get_home_target_thread_id(platform_name: str) -> Optional[str]:
    """Optional thread/topic id for a platform home target. Telegram: ``TELEGRAM_CRON_THREAD_ID``
    overrides ``TELEGRAM_HOME_CHANNEL_THREAD_ID`` — in topic mode a root-DM delivery lands in the
    system-only lobby where the user cannot reply.

    When topic mode is enabled, deliveries that land in the root DM (thread_id unset) end up in the
    system-only lobby where the user cannot reply — the gateway returns the lobby reminder and drops
    ``reply_to_message_id`` (#24409). Pointing cron at a dedicated topic via this env var lets replies work
    as expected without changing the lobby invariant.
    """
    if platform_name.lower() == "telegram":
        cron_thread = _home_env_lookup("TELEGRAM_CRON_THREAD_ID", strip=True)
        if cron_thread:
            return cron_thread
    env_var = _resolve_home_env_var(platform_name)
    value = _home_env_lookup(env_var, "_THREAD_ID", strip=True) if env_var else ""
    if value:
        return value
    # config.yaml fallback only when the chat id also came from config (an env-provided chat id
    # keeps its env-provided thread semantics).
    if not _env_home_target_chat_id(platform_name):
        home = _get_config_home_channel(platform_name)
        if home is None and _unloaded.moved_platform_hint(platform_name):
            return str(_unloaded._saved_home_channel(platform_name).get("thread_id") or "") or None
        if home is not None and home.thread_id:
            return str(home.thread_id)
    return None


def _home_target_order(named: list) -> list:
    """*named* with ``_HOME_TARGET_PRIORITY`` members first, the rest in their given order."""
    return [n for n in _sd()._HOME_TARGET_PRIORITY if n in named] + [n for n in named if n not in _sd()._HOME_TARGET_PRIORITY]


def _iter_home_target_platforms():
    """Iterate plugin platform names that expose a home channel, ``_HOME_TARGET_PRIORITY`` first."""
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        yield from _home_target_order([e.name for e in platform_registry.plugin_entries() if e.cron_deliver_env_var])


def _relay_fronted_delivery_platforms(connected: set) -> set:
    """Logical platforms deliverable through a connected relay. ``get_connected_platforms()`` only
    sees native platforms; fronted ones come from the same ``GATEWAY_RELAY_PLATFORMS`` stamp
    fire-time routing uses (validation symmetric with routing). No relay -> empty set."""
    if "relay" not in connected:
        return set()
    try:
        from gateway.relay import relay_fronted_platforms
        return relay_fronted_platforms()
    except Exception:
        logger.debug("relay fronted-platform lookup failed", exc_info=True)
        return set()


def cron_delivery_targets() -> list[dict]:
    """Platforms a cron job can auto-deliver to (single source of truth for UIs): valid delivery
    platform AND gateway-configured; ``home_target_set`` flags whether the home channel exists.
    ``{"id", "name", "home_target_set", "home_env_var"}`` dicts in canonical order; callers
    prepend the implicit ``local`` option themselves."""
    targets: list[dict] = []
    try:
        from gateway.config import load_gateway_config
        connected = {p.value for p in load_gateway_config().get_connected_platforms()}
        connected |= _relay_fronted_delivery_platforms(connected)
    except Exception:
        logger.debug("cron_delivery_targets: gateway config unavailable", exc_info=True)
        connected = set()

    for name in _iter_home_target_platforms():
        if name not in connected or not _is_known_delivery_platform(name):
            continue
        targets.append({
            "id": name,
            "name": name.replace("_", " ").title(),
            "home_target_set": bool(_get_home_target_chat_id(name)),
            "home_env_var": _resolve_home_env_var(name) or None})

    # Bot Chat targets: one per local profile (machine-local; no gateway config or home channel).
    try:
        from hermes_cli.profiles import list_profile_names
        for profile_name in list_profile_names():
            targets.append({
                "id": f"{_sd().BOT_CHAT_PLATFORM}:{profile_name}",
                "name": f"Bot Chat ({profile_name})",
                "home_target_set": True,
                "home_env_var": None})
    except Exception:
        logger.debug("cron_delivery_targets: profile listing unavailable", exc_info=True)
    return targets


def _origin_thread_is_stale(origin: dict) -> bool:
    """True when a Slack origin's thread is a stale creation-turn artifact. Thread-per-message
    Slack stamps each top-level message id as the session thread (a KEY, not a location); old jobs
    carry it as ``origin.thread_id``. Heuristic: if the origin chat IS the Slack home chat, the
    pinned thread is that artifact and delivery goes top-level (or to the home target's thread)."""
    if str(origin.get("platform") or "").lower() != "slack" or not origin.get("thread_id"):
        return False
    home_chat = _get_home_target_chat_id("slack")
    return bool(home_chat) and str(origin.get("chat_id")) == str(home_chat)


def _origin_delivery_thread(origin: dict):
    """The thread a deliver=origin job should use, stale stamps dropped."""
    if _origin_thread_is_stale(origin):
        return _get_home_target_thread_id("slack") or None
    return origin.get("thread_id")


def _home_target(platform_name: str, chat_id: str, resolved_from: Optional[str] = None) -> dict:
    """Target dict for a platform's configured home channel (+ optional mirror provenance)."""
    target = {
        "platform": platform_name,
        "chat_id": chat_id,
        "thread_id": _get_home_target_thread_id(platform_name)}
    if resolved_from:
        target["_resolved_from"] = resolved_from
    return target


def _resolve_single_delivery_target(
    job: dict, deliver_value: str, *, from_broadcast: bool = False, skipped: Optional[list] = None
) -> Optional[dict]:
    """Resolve one concrete auto-delivery target for a cron job.

    ``from_broadcast`` marks a bare-platform token that was produced by expanding a broadcast
    token (``all``) rather than written by the user; broadcast expansions carry no mirror
    provenance (fan-out is never continuable), while a user-written bare platform token is a
    deliberate home-channel address and gets the ``home`` tag. ``skipped`` collects the error of
    each saved home the origin fallback passed over because its platform plugin is not loaded."""
    origin = _resolve_origin(job)
    if deliver_value == "local":
        return None
    if _inbox.is_inbox_token(deliver_value):
        return _inbox.target_for(job, lambda: _resolve_single_delivery_target(job, "origin", skipped=skipped))
    room_address = parse_room_deliver_token(deliver_value)
    if room_address is not None:
        return resolve_room_target(job, room_address)
    # Must precede the generic platform:chat_id split so the profile name isn't parsed as chat_id.
    bot_chat_profile = _sd().parse_bot_chat_deliver_token(deliver_value)
    if bot_chat_profile is not None:
        return _sd()._resolve_bot_chat_target(job, bot_chat_profile)

    if deliver_value == "origin":
        if origin:
            return {
                "platform": origin["platform"],
                "chat_id": str(origin["chat_id"]),
                "thread_id": _origin_delivery_thread(origin),
                "_resolved_from": "origin",  # provenance for _target_mirror_eligible
            }
        # No origin (API/script job): fall back to a home channel instead of silently dropping. A saved
        # home ranked ahead of the one chosen but whose plugin is not loaded is reported, not skipped silently.
        deliverable = list(_iter_home_target_platforms())
        unloaded = [n for n in _unloaded._unloaded_home_platforms() if n not in deliverable]
        for platform_name in _home_target_order(deliverable + unloaded):
            if platform_name in unloaded:
                _unloaded._note_unloaded_homes([platform_name], skipped)
                continue
            chat_id = _get_home_target_chat_id(platform_name)
            if chat_id:
                logger.info(
                    "Job '%s' has deliver=origin but no origin; falling back to %s home channel",
                    job.get("name", job.get("id", "?")), platform_name)
                # Stands in for the primary conversation (NOT a broadcast): mirror-eligible.
                return _home_target(platform_name, chat_id, "origin_fallback")
        return None

    if ":" in deliver_value:
        platform_name, rest = deliver_value.split(":", 1)
        platform_key = platform_name.lower()
        from gateway.outbound.send import (
            prepare_send_message_platforms,
            resolve_send_target,
        )
        prepare_send_message_platforms()
        # pass_unresolved_references: no model in the loop to react; an unknown-to-directory target
        # must reach the adapter as written or the job's output is silently lost.
        chat_id, thread_id, resolution_error = resolve_send_target(
            platform_key, rest, pass_unresolved_references=True)
        if resolution_error and _unloaded.moved_platform_hint(platform_key):
            # No plugin here to parse it; resolve_cron_destination sends it only where a route serves it.
            chat_id, thread_id, resolution_error = _unloaded._moved_platform_ref(platform_key, rest)
        if resolution_error:
            # Recorded in the run result, not only logged: another target reaching its chat must not
            # hide this one (a saved route to a platform that left core carries its install command).
            logger.warning("Invalid cron delivery target '%s': %s", deliver_value, resolution_error)
            if skipped is not None:
                skipped.append(f"delivery target '{deliver_value}' skipped: {resolution_error}")
            return None
        # Chat-only target on the origin chat adopts the origin lane where it is a durable place
        # (Telegram topic, Slack thread); Matrix/Mattermost threads are per-message ids -> top-level.
        if (
            thread_id is None and platform_key in ("telegram", "slack")
            and origin
            and str(origin.get("platform") or "").lower() == platform_key
            and str(origin.get("chat_id")) == str(chat_id)
            and origin.get("thread_id")
            and not _origin_thread_is_stale(origin)
        ):
            thread_id = origin.get("thread_id")
        return {
            "platform": platform_name,
            "chat_id": chat_id,
            "thread_id": thread_id,
            "_resolved_from": "explicit",  # mirror-eligible only under attach_to_session opt-in
        }
    platform_name = deliver_value
    home_provenance = None if from_broadcast else "home"
    if origin and origin.get("platform") == platform_name:
        chat_id = _get_home_target_chat_id(platform_name)
        if chat_id:
            return _home_target(platform_name, chat_id, home_provenance)
        # No home configured: falls back to the origin chat. No tag needed — the
        # origin-match check in _target_mirror_eligible already covers this target.
        return {
            "platform": platform_name,
            "chat_id": str(origin["chat_id"]),
            "thread_id": origin.get("thread_id"),
        }
    if not _is_known_delivery_platform(platform_name):
        if saved := [n for n in _unloaded._unloaded_home_platforms() if n == platform_name.lower()]:
            _unloaded._note_unloaded_homes(saved, skipped)
        elif (hint := _unloaded.moved_platform_hint(platform_name)) and skipped is not None:
            # A bare route to a moved platform (home in its *_HOME_CHANNEL env) is reported, never dropped.
            skipped.append(f"delivery target '{deliver_value}' skipped: no loaded plugin provides it{hint}")
        return None
    chat_id = _get_home_target_chat_id(platform_name)
    return _home_target(platform_name, chat_id, home_provenance) if chat_id else None


def _origin_unresolved(job: dict, *, for_failure: bool = False) -> bool:
    """``deliver: origin`` with nothing to deliver to (no origin, no home): not a failure. An origin
    ``resolve_cron_destination`` refused (its platform left core, no route serves it) is not this
    case, nor a saved home skipped because its platform plugin is not loaded; the run still reports it."""
    skipped: list = []
    return (_sd()._normalize_deliver_value(_sd()._delivery_lane_value(job, for_failure=for_failure)) == "origin"
            and not _sd()._resolve_delivery_targets(job, for_failure=for_failure, skipped=skipped)
            and not skipped)


def _resolve_delivery_target(job: dict) -> Optional[dict]:
    """Resolve the concrete auto-delivery target for a cron job, if any."""
    targets = _sd()._resolve_delivery_targets(job)
    return targets[0] if targets else None


def _result_field(send_result, key: str, default=None):
    """Read ``key`` from a SendResult-like object or the plain dict the silence filter returns."""
    if isinstance(send_result, dict):
        return send_result.get(key, default)
    return getattr(send_result, key, default)
