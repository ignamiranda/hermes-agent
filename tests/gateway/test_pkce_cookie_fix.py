"""Unit tests for PKCE cookie fix and listener_public_url binding in gateway/run_api.py."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from gateway.run_api import GatewayDashboardMount, _listener_public_url


def test_listener_public_url_returns_none_for_none_webapp():
    """_listener_public_url returns None when webapp is None."""
    assert _listener_public_url(None) is None


def test_listener_public_url_returns_empty_string_for_empty_webapp_url():
    """_listener_public_url passes the empty string through unchanged."""
    assert _listener_public_url(SimpleNamespace(public_url="")) == ""


def test_listener_public_url_returns_url_for_valid_webapp_url():
    """_listener_public_url returns webapp.public_url when it is set."""
    webapp = SimpleNamespace(public_url="https://dashboard.example.net")
    assert _listener_public_url(webapp) == "https://dashboard.example.net"


def _make_mount(webapp):
    mount = GatewayDashboardMount.__new__(GatewayDashboardMount)
    mount._state = SimpleNamespace(
        webapp=webapp,
        bound_host="127.0.0.1",
        bound_port=8080,
    )
    mount._undo_own_sign_in = None
    mount._web_import_error = None
    mount.runner = None
    return mount


def _make_web(state_kwargs=None):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(**(state_kwargs or {}))),
        _SESSION_TOKEN="test-token",
        _configure_auth_gate=MagicMock(),
    )


def test_bind_state_empty_public_url_clears_listener_public_url():
    """An empty webapp.public_url is falsy, so the stale listener_public_url is deleted.

    The fix changed `if own_url is not None:` to `if own_url:`; with the old check an
    empty string took the set-branch and a stale URL stayed on app.state.
    """
    mount = _make_mount(SimpleNamespace(public_url="", home=None, dist=None))
    web = _make_web({"listener_public_url": "https://old.example.net"})

    with patch("gateway.webapp_listener.browser_session_token", return_value="test-token"), \
         patch("gateway.webapp_listener.use_own_sign_in", return_value=False):
        mount._bind_state(web)

    assert not hasattr(web.app.state, "listener_public_url")


def test_bind_state_valid_public_url_sets_listener_public_url():
    """A valid webapp.public_url is published to app.state.listener_public_url."""
    mount = _make_mount(SimpleNamespace(
        public_url="https://dashboard.example.net", home=None, dist=None,
    ))
    web = _make_web()

    with patch("gateway.webapp_listener.browser_session_token", return_value="test-token"), \
         patch("gateway.webapp_listener.use_own_sign_in", return_value=False):
        mount._bind_state(web)

    assert web.app.state.listener_public_url == "https://dashboard.example.net"


def test_bind_state_no_webapp_deletes_prior_listener_public_url():
    """With no webapp, _listener_public_url returns None; the stale attribute is deleted.

    None is falsy too, so the same elif-branch that clears an empty-string URL also
    clears a leftover listener_public_url when the webapp listener is absent.
    """
    mount = _make_mount(None)
    web = _make_web({"listener_public_url": "https://leftover.example.net"})

    mount._bind_state(web)

    assert not hasattr(web.app.state, "listener_public_url")
