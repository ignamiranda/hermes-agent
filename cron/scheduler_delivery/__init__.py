"""Cron delivery: target resolution (origin/home/explicit/bot-chat/room), transcript mirroring and
session seeding, live-adapter / relay / standalone send lanes, and ``_deliver_result``.

Split out of ``cron.scheduler``; this facade is the seam every caller imports from (``cron.scheduler``
only imports the few names it calls itself). Each module owns one job: ``constants`` the platform
tables and env-var maps; ``targets`` origin/home/explicit/bot-chat/room resolution; ``mirror`` the
transcript mirror and its session seeding; ``botchat`` the bot-chat send lane and its token parser;
``lanes`` the live-adapter, relay and standalone send lanes plus their target transport; and
``deliver`` the per-target outcome bookkeeping and ``_deliver_result``.

Cross-module reads go through ``_sd()`` at call time, so patching ``cron.scheduler_delivery.<name>``
still lands wherever the code moved."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, List, Optional

from cron import inbox as _inbox
from cron import scheduler as _sched
from cron import scheduler_delivery_origin as _origin
from cron import scheduler_delivery_unloaded as _unloaded
from cron import scheduler_preflight as _preflight
from cron import scheduler_script as _script
from cron.scheduler_delivery.botchat import (
    _ROUTING_TOKENS,
    BOT_CHAT_PLATFORM,
    BOT_CHAT_POLICY_PLATFORM,
    _deliver_to_bot_chat,
    _normalize_deliver_value,
    _resolve_bot_chat_target,
    bot_chat_message,
    parse_bot_chat_deliver_token,
)
from cron.scheduler_delivery.constants import (
    _HOME_TARGET_PRIORITY,
    _KNOWN_DELIVERY_PLATFORMS,
    _LEGACY_HOME_TARGET_ENV_VARS,
    _NON_PUSH_ORIGIN_PLATFORMS,
)
from cron.scheduler_delivery.deliver import (
    _deliver_result,
    _delivery_lane_value,
    _expand_routing_tokens,
    _resolve_delivery_targets,
    _should_wrap_cron_response,
    _snapshot_delivery_job,
    _unresolved_delivery_outcome,
    local_delivery_request_id,
)
from cron.scheduler_delivery.lanes import (
    _LIVE_SEND_CONFIRM_TIMEOUT_SECS,
    _confirm_adapter_delivery,
    _cron_delivery_notify_enabled,
    _deliver_standalone,
    _deliver_via_live_adapter,
    _get_standalone_send_timeout,
    _inchannel_surface_supported,
    _is_channel_dm_topic,
    _live_route_metadata,
    _live_send_media,
    _live_send_text,
    _named_dm_topic,
    _note_target_error,
    _prepare_target_delivery,
    _record_delivery_verification,
    _resolve_named_dm_topic,
    _resolve_target_transport,
    _TargetDelivery,
    _warn_live_lane_failure,
)
from cron.scheduler_delivery.mirror import (
    _THREAD_REPLY_CHAT_TYPE,
    _cron_display_name,
    _cron_mirror_message,
    _maybe_mirror_cron_delivery,
    _open_continuable_cron_thread,
    _seed_cron_channel_session,
    _seed_cron_session,
    _seed_cron_thread_session,
    _seed_live_delivery_sessions,
)
from cron.scheduler_delivery.targets import (
    _MIRROR_PROVENANCE_RANK,
    _cron_job_origin_log_suffix,
    _cron_mirror_delivery_enabled,
    _env_home_target_chat_id,
    _fresh_thread_overrides_origin_topic,
    _get_config_home_channel,
    _get_home_target_chat_id,
    _get_home_target_thread_id,
    _home_env_lookup,
    _home_target,
    _home_target_order,
    _inchannel_seed_allowed,
    _is_known_delivery_platform,
    _iter_home_target_platforms,
    _origin_delivery_thread,
    _origin_thread_is,
    _origin_thread_is_stale,
    _origin_unresolved,
    _plugin_cron_env_var,
    _redact_cron_payload,
    _registry_entry,
    _relay_fronted_delivery_platforms,
    _resolve_cron_surface_mode,
    _resolve_delivery_target,
    _resolve_home_env_var,
    _resolve_origin,
    _resolve_single_delivery_target,
    _result_field,
    _target_matches_origin,
    _target_mirror_eligible,
    cron_delivery_targets,
    resolve_cron_destination,
)
from cron.scheduler_delivery_media import _send_media_via_adapter
from cron.scheduler_delivery_room import (
    ROOM_PLATFORM,
    deliver_to_room,
    parse_room_deliver_token,
    resolve_room_target,
)
from cron.scheduler_delivery_standalone import (
    _queue_for_live_reconnect,
    _standalone_send,
)
from gateway.inbound_reply_context import record_cron_delivery, recording_cron_delivery
from gateway.outbound.targets import unknown_platform_error

__all__ = [
    "BOT_CHAT_PLATFORM",
    "BOT_CHAT_POLICY_PLATFORM",
    "ROOM_PLATFORM",
    "_HOME_TARGET_PRIORITY",
    "_KNOWN_DELIVERY_PLATFORMS",
    "_LEGACY_HOME_TARGET_ENV_VARS",
    "_LIVE_SEND_CONFIRM_TIMEOUT_SECS",
    "_MIRROR_PROVENANCE_RANK",
    "_NON_PUSH_ORIGIN_PLATFORMS",
    "_ROUTING_TOKENS",
    "_THREAD_REPLY_CHAT_TYPE",
    "Any",
    "List",
    "Mapping",
    "Optional",
    "_TargetDelivery",
    "_confirm_adapter_delivery",
    "_cron_delivery_notify_enabled",
    "_cron_display_name",
    "_cron_job_origin_log_suffix",
    "_cron_mirror_delivery_enabled",
    "_cron_mirror_message",
    "_deliver_result",
    "_deliver_standalone",
    "_deliver_to_bot_chat",
    "_deliver_via_live_adapter",
    "_delivery_lane_value",
    "_env_home_target_chat_id",
    "_expand_routing_tokens",
    "_fresh_thread_overrides_origin_topic",
    "_get_config_home_channel",
    "_get_home_target_chat_id",
    "_get_home_target_thread_id",
    "_get_standalone_send_timeout",
    "_home_env_lookup",
    "_home_target",
    "_home_target_order",
    "_inbox",
    "_inchannel_seed_allowed",
    "_inchannel_surface_supported",
    "_is_channel_dm_topic",
    "_is_known_delivery_platform",
    "_iter_home_target_platforms",
    "_live_route_metadata",
    "_live_send_media",
    "_live_send_text",
    "_maybe_mirror_cron_delivery",
    "_named_dm_topic",
    "_normalize_deliver_value",
    "_note_target_error",
    "_open_continuable_cron_thread",
    "_origin",
    "_origin_delivery_thread",
    "_origin_thread_is",
    "_origin_thread_is_stale",
    "_origin_unresolved",
    "_plugin_cron_env_var",
    "_preflight",
    "_prepare_target_delivery",
    "_queue_for_live_reconnect",
    "_record_delivery_verification",
    "_redact_cron_payload",
    "_registry_entry",
    "_relay_fronted_delivery_platforms",
    "_resolve_bot_chat_target",
    "_resolve_cron_surface_mode",
    "_resolve_delivery_target",
    "_resolve_delivery_targets",
    "_resolve_home_env_var",
    "_resolve_named_dm_topic",
    "_resolve_origin",
    "_resolve_single_delivery_target",
    "_resolve_target_transport",
    "_result_field",
    "_sched",
    "_script",
    "_seed_cron_channel_session",
    "_seed_cron_session",
    "_seed_cron_thread_session",
    "_seed_live_delivery_sessions",
    "_send_media_via_adapter",
    "_should_wrap_cron_response",
    "_snapshot_delivery_job",
    "_standalone_send",
    "_target_matches_origin",
    "_target_mirror_eligible",
    "_unloaded",
    "_unresolved_delivery_outcome",
    "_warn_live_lane_failure",
    "annotations",
    "asyncio",
    "bot_chat_message",
    "contextlib",
    "cron_delivery_targets",
    "dataclass",
    "deliver_to_room",
    "local_delivery_request_id",
    "logging",
    "os",
    "parse_bot_chat_deliver_token",
    "parse_room_deliver_token",
    "record_cron_delivery",
    "recording_cron_delivery",
    "resolve_cron_destination",
    "resolve_room_target",
    "threading",
    "unknown_platform_error",
]
