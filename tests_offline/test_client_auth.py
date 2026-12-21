"""SletClient: sign-in/up, token refresh (proactive, reactive, concurrent), WS handshake auth."""
from __future__ import annotations

import asyncio

import pytest

from _fakes import (
    FakeWebSocket,
    Reply,
    error_reply,
    make_jwt,
    reply,
    ws_rejection,
)
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode

SIGNIN = "/identify/v1/signin"
SIGNUP = "/identify/v1/signup"
REFRESH = "/identify/v1/refresh"
PING = "/ping"


def tokens(access: str | None = None, refresh: str = "refresh-new", **extra):
    return {
        "access_token": access if access is not None else make_jwt(3600),
        "refresh_token": refresh,
        "token_type": "bearer",
        **extra,
    }


def auth_body(access: str | None = None, refresh: str = "refresh-new", status: int = 200):
    return {
        "status": status,
        "message": "Success",
        "user": {"id": 7, "name": "Ann", "email": "ann@example.com"},
        **tokens(access, refresh),
    }


# --------------------------------------------------------------- signin / signup


async def test_signin_stores_tokens_and_returns_user(anon_client, server):
    token = make_jwt()
    server.on("POST", SIGNIN, reply(auth_body(token, "r1")))
    data = await anon_client.signin("ann@example.com", "Secret123")
    assert anon_client.access_token == token
    assert anon_client.refresh_token == "r1"
    assert data.user.email == "ann@example.com"
    assert server.requests[0].json == {"email": "ann@example.com", "password": "Secret123"}


async def test_signup_sends_all_fields_and_stores_tokens(anon_client, server):
    token = make_jwt()
    server.on("POST", SIGNUP, reply(auth_body(token, "r2", status=201), status=201))
    data = await anon_client.signup("Ann", "ann@example.com", "Secret123")
    assert data.status == 201
    assert anon_client.access_token == token
    assert server.requests[0].json == {
        "name": "Ann",
        "email": "ann@example.com",
        "password": "Secret123",
    }


@pytest.mark.parametrize("call", ["signin", "signup"])
async def test_empty_tokens_in_auth_response_are_rejected(anon_client, server, call):
    body = auth_body("", "")
    server.on("POST", SIGNIN, reply(body))
    server.on("POST", SIGNUP, reply(body))
    args = ("ann@example.com", "Secret123") if call == "signin" else ("Ann", "ann@example.com", "Secret123")
    with pytest.raises(SletClientError) as exc:
        await getattr(anon_client, call)(*args)
    assert "Missing tokens" in exc.value.message


async def test_failed_signin_leaves_tokens_untouched(client, server):
    old = client.access_token
    server.on("POST", SIGNIN, error_reply(401, "invalid_credentials", "Invalid Credentials"))
    with pytest.raises(SletClientError) as exc:
        await client.signin("ann@example.com", "wrong")
    assert exc.value.status == 401 and exc.value.error == "invalid_credentials"
    assert client.access_token == old and client.refresh_token == "refresh-0"


async def test_signin_never_refreshes_even_with_expired_stored_token(client, server):
    client.access_token = make_jwt(-3600)
    server.on("POST", SIGNIN, reply(auth_body()))
    server.on("POST", REFRESH, reply(tokens()))
    await client.signin("ann@example.com", "Secret123")
    assert not server.calls("POST", REFRESH)


# ------------------------------------------------------------- proactive refresh


async def test_expired_token_is_refreshed_before_the_request(client, server):
    new = make_jwt()
    client.access_token = make_jwt(-60)
    server.on("POST", REFRESH, reply(tokens(new, "refresh-1")))
    server.on("GET", PING, reply({"ok": True}))

    assert await client.request("GET", PING) == {"ok": True}

    assert [r.path for r in server.requests] == [REFRESH, PING]
    assert server.requests[0].json == {"refresh_token": "refresh-0"}
    assert server.requests[1].auth == f"Bearer {new}"
    assert client.refresh_token == "refresh-1"


async def test_token_inside_leeway_window_counts_as_expired(client, server):
    client.token_leeway = 30
    client.access_token = make_jwt(10)  # expires in 10s < leeway
    server.on("POST", REFRESH, reply(tokens()))
    server.on("GET", PING, reply({}))
    await client.request("GET", PING)
    assert server.calls("POST", REFRESH)


async def test_fresh_token_is_not_refreshed(client, server):
    server.on("GET", PING, reply({}))
    await client.request("GET", PING)
    assert not server.calls("POST", REFRESH)


async def test_opaque_token_is_never_proactively_refreshed(client, server):
    client.access_token = "not-a-jwt"
    server.on("GET", PING, reply({}))
    await client.request("GET", PING)
    assert [r.path for r in server.requests] == [PING]
    assert server.requests[0].auth == "Bearer not-a-jwt"


async def test_expired_token_without_refresh_token_is_sent_as_is(client, server):
    client.access_token = make_jwt(-60)
    client.refresh_token = None
    server.on("GET", PING, reply({}))
    await client.request("GET", PING)
    assert not server.calls("POST", REFRESH)


def test_jwt_exp_parsing(client):
    assert client._jwt_exp(make_jwt(100)) > 0
    assert client._jwt_exp("garbage") is None
    assert client._jwt_exp("a.b.c") is None


# ------------------------------------------------------------- reactive refresh


async def test_401_invalid_access_token_refreshes_and_retries_once(client, server):
    new = make_jwt()
    old = client.access_token
    server.on(
        "GET",
        PING,
        error_reply(401, ErrorCode.INVALID_ACCESS_TOKEN),
        reply({"ok": True}),
    )
    server.on("POST", REFRESH, reply(tokens(new, "refresh-1")))

    assert await client.request("GET", PING) == {"ok": True}

    pings = server.calls("GET", PING)
    assert pings[0].auth == f"Bearer {old}"
    assert pings[1].auth == f"Bearer {new}"
    assert len(server.calls("POST", REFRESH)) == 1


async def test_401_with_other_error_code_does_not_refresh(client, server):
    server.on("GET", PING, error_reply(401, "unauthorized"))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", PING)
    assert exc.value.status == 401
    assert not server.calls("POST", REFRESH)


async def test_401_without_refresh_token_does_not_refresh(client, server):
    client.refresh_token = None
    server.on("GET", PING, error_reply(401, ErrorCode.INVALID_ACCESS_TOKEN))
    with pytest.raises(SletClientError):
        await client.request("GET", PING)
    assert not server.calls("POST", REFRESH)


async def test_second_401_after_refresh_is_returned_not_looped(client, server):
    server.on("GET", PING, error_reply(401, ErrorCode.INVALID_ACCESS_TOKEN))
    server.on("POST", REFRESH, reply(tokens()))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", PING)
    assert exc.value.error == ErrorCode.INVALID_ACCESS_TOKEN
    assert len(server.calls("GET", PING)) == 2
    assert len(server.calls("POST", REFRESH)) == 1


async def test_refresh_failure_is_propagated_and_request_not_retried(client, server):
    server.on("GET", PING, error_reply(401, ErrorCode.INVALID_ACCESS_TOKEN))
    server.on("POST", REFRESH, error_reply(401, ErrorCode.TOKEN_REFRESH_ERROR, "dead"))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", PING)
    assert exc.value.error == ErrorCode.TOKEN_REFRESH_ERROR
    assert len(server.calls("GET", PING)) == 1


# -------------------------------------------------------- refresh helpers / races


async def test_concurrent_requests_share_a_single_refresh(client, server):
    new = make_jwt()
    client.access_token = make_jwt(-60)
    server.on("POST", REFRESH, Reply(json=tokens(new, "refresh-1"), delay=0.05))
    server.on("GET", PING, reply({"ok": True}))

    results = await asyncio.gather(*(client.request("GET", PING) for _ in range(5)))

    assert results == [{"ok": True}] * 5
    assert len(server.calls("POST", REFRESH)) == 1
    assert {r.auth for r in server.calls("GET", PING)} == {f"Bearer {new}"}


async def test_refresh_if_stale_is_a_noop_when_token_already_changed(client, server):
    server.on("POST", REFRESH, reply(tokens()))
    await client.refresh_if_stale("some-older-token")
    assert not server.calls("POST", REFRESH)


async def test_refresh_tokens_with_explicit_token(client, server):
    new = make_jwt()
    server.on("POST", REFRESH, reply(tokens(new, "rotated")))
    await client.refresh_tokens("custom-refresh")
    assert server.requests[0].json == {"refresh_token": "custom-refresh"}
    assert (client.access_token, client.refresh_token) == (new, "rotated")


async def test_get_access_token_refreshes_only_when_needed(client, server):
    server.on("POST", REFRESH, reply(tokens()))
    fresh = client.access_token
    assert await client.get_access_token() == fresh
    assert not server.calls("POST", REFRESH)

    client.access_token = make_jwt(-60)
    token = await client.get_access_token()
    assert token == client.access_token != fresh
    assert len(server.calls("POST", REFRESH)) == 1


# ---------------------------------------------------------------- WS handshake


async def test_ws_handshake_carries_bearer_token_and_kwargs(client, ws):
    sock = await client.aelite._connect_ws("ws://slet.test/x", max_size=None, headers={"X-A": "1"})
    assert isinstance(sock, FakeWebSocket)
    call = ws.connect_calls[0]
    assert call.headers == {"X-A": "1", "Authorization": f"Bearer {client.access_token}"}
    assert call.kwargs["max_size"] is None


async def test_ws_expired_token_is_refreshed_before_connecting(client, server, ws):
    new = make_jwt()
    client.access_token = make_jwt(-60)
    server.on("POST", REFRESH, reply(tokens(new, "r1")))
    await client.aelite._connect_ws("ws://slet.test/x")
    assert ws.connect_calls[0].headers["Authorization"] == f"Bearer {new}"


async def test_ws_handshake_403_refreshes_and_retries_once(client, server, ws):
    new = make_jwt()
    server.on("POST", REFRESH, reply(tokens(new, "r1")))
    ws.plan(ws_rejection(403))
    await client.aelite._connect_ws("ws://slet.test/x")
    assert len(ws.connect_calls) == 2
    assert ws.connect_calls[1].headers["Authorization"] == f"Bearer {new}"


async def test_ws_handshake_rejected_twice_raises(client, server, ws):
    server.on("POST", REFRESH, reply(tokens()))
    ws.plan(ws_rejection(401), ws_rejection(401))
    with pytest.raises(Exception) as exc:
        await client.aelite._connect_ws("ws://slet.test/x")
    assert type(exc.value).__name__ == "InvalidStatus"
    assert len(ws.connect_calls) == 2


async def test_ws_handshake_403_without_refresh_token_raises_immediately(client, ws):
    client.refresh_token = None
    ws.plan(ws_rejection(403))
    with pytest.raises(Exception) as exc:
        await client.aelite._connect_ws("ws://slet.test/x")
    assert type(exc.value).__name__ == "InvalidStatus"
    assert len(ws.connect_calls) == 1


async def test_ws_handshake_500_is_not_retried(client, server, ws):
    ws.plan(ws_rejection(500))
    with pytest.raises(Exception):
        await client.aelite._connect_ws("ws://slet.test/x")
    assert len(ws.connect_calls) == 1
    assert not server.calls("POST", REFRESH)
