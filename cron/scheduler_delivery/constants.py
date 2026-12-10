"""Delivery platform tables, home-target priority and the env-var maps target resolution reads."""

from __future__ import annotations

import importlib


def _sd():
    """The package facade, resolved at call time: cron delivery is monkeypatched at
    ``cron.scheduler_delivery.<name>`` (and reached late-bound from ``cron.scheduler``), so
    cross-module reads go through the facade and land on the patched definition."""
    return importlib.import_module('cron.scheduler_delivery')


# Validates user-supplied delivery platform names, preventing env-var enumeration via crafted names.
# Plugin platforms are known through ``PlatformEntry.cron_deliver_env_var``, or as registered plugin
# platforms that deliver only to their config.yaml ``home_channel`` (WeCom callback); ``webhook`` is
# core-only and has neither.
_KNOWN_DELIVERY_PLATFORMS = frozenset({"webhook"})


# Gateway platforms whose adapter declares ``supports_async_delivery = False`` (request/response
# only, ``send()`` is a stub) — a cron report can never reach them, so they are never a
# deliver=origin destination.
_NON_PUSH_ORIGIN_PLATFORMS = frozenset({"api_server"})


# Home-target platforms tried first, in this order, by ``deliver=origin`` with no origin (first
# platform with a home chat wins) and ``deliver=all``; their env var is the plugin's
# ``cron_deliver_env_var``. Other plugin platforms follow by name (a fresh process loads deferred
# entries in name order, so this is the order they had when they trailed a static table).
_HOME_TARGET_PRIORITY = (
    "matrix", "telegram", "discord", "slack", "signal", "mattermost", "sms", "email", "dingtalk",
    "feishu", "wecom", "weixin", "bluebubbles", "qqbot", "whatsapp", "whatsapp_cloud",
)


# Back-compat: primary env var -> previous name, consulted when the primary is unset.
_LEGACY_HOME_TARGET_ENV_VARS = {"QQBOT_HOME_CHANNEL": "QQ_HOME_CHANNEL"}
