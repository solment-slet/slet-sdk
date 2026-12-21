"""SletClient: request building, response handling, error mapping."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import UUID

import httpx
import pytest
from pydantic import BaseModel

from _fakes import BASE_URL, Reply, error_reply, make_jwt, reply
from slet_sdk import SletClient
from slet_sdk.aelite.types import StreamMode
from slet_sdk.config import ApiPrefixes
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode
from slet_sdk.schemas.auth import UserRefreshResponse


class Item(BaseModel):
    name: str
    note: str | None = None


# ---------------------------------------------------------------- construction


def test_trailing_slash_is_removed_and_ws_url_derived():
    http = SletClient("http://host.test/")
    https = SletClient("https://host.test")
    assert http.base_url == "http://host.test"
    assert http.base_ws_url == "ws://host.test"
    assert https.base_ws_url == "wss://host.test"


def test_default_prefixes():
    c = SletClient(BASE_URL)
    assert c.api_versions.identify == "identify/v1"
    assert c.api_versions.aelite == "aelite/v1"
    assert c.aelite.base_url == f"{BASE_URL}/aelite/v1"
    assert c.aelite.base_ws_url == "ws://slet.test/aelite/v1"


def test_api_prefixes_are_normalised():
    p = ApiPrefixes(identify=" /id/v2/ ", aelite="/ae/", ocr="plain")
    assert (p.identify, p.aelite, p.ocr) == ("id/v2", "ae", "plain")


async def test_custom_prefix_is_used_for_routes(server):
    server.on("GET", "/custom/ping", reply({"ok": True}))
    async with SletClient(
        BASE_URL,
        transport=server.transport,
        api_versions=ApiPrefixes(aelite="custom"),
    ) as c:
        assert await c.aelite._request("GET", "/ping") == {"ok": True}


async def test_context_manager_closes_http_client(server):
    async with SletClient(BASE_URL, transport=server.transport) as c:
        inner = c._client
        assert not inner.is_closed
    assert inner.is_closed


async def test_external_httpx_client_is_used(server):
    server.on("GET", "/ping", reply({"pong": 1}))
    external = httpx.AsyncClient(base_url=BASE_URL, transport=server.transport)
    c = SletClient(BASE_URL, client=external)
    assert await c.request("GET", "/ping") == {"pong": 1}
    await external.aclose()


# --------------------------------------------------------------------- headers


async def test_authorization_header_uses_current_access_token(client, server):
    server.on("GET", "/ping", reply({}))
    await client.request("GET", "/ping")
    assert server.requests[0].auth == f"Bearer {client.access_token}"


async def test_request_without_token_is_sent_without_authorization(anon_client, server):
    server.on("GET", "/public", reply({"ok": True}))
    assert await anon_client.request("GET", "/public") == {"ok": True}
    assert server.requests[0].auth is None


async def test_get_access_token_without_login_raises(anon_client):
    with pytest.raises(SletClientError) as exc:
        await anon_client.get_access_token()
    assert "Access token is missing" in exc.value.message


# ------------------------------------------------------------------ request body


async def test_body_and_json_are_mutually_exclusive(client):
    with pytest.raises(ValueError, match="either 'body' or 'json'"):
        await client.request("POST", "/x", body={"a": 1}, json={"b": 2})


async def test_dict_body_is_sent_as_json(client, server):
    server.on("POST", "/x", reply({"ok": True}))
    await client.request("POST", "/x", body={"a": 1})
    req = server.requests[0]
    assert req.json == {"a": 1}
    assert req.headers["content-type"] == "application/json"


async def test_json_kwarg_serialises_rich_types(client, server):
    server.on("POST", "/x", reply({}))
    uid = UUID("12345678-1234-5678-1234-567812345678")
    await client.request(
        "POST",
        "/x",
        json={
            "id": uid,
            "when": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            "day": date(2026, 1, 2),
            "price": Decimal("1.50"),
            "mode": StreamMode.tokens,
        },
    )
    assert server.requests[0].json == {
        "id": "12345678-1234-5678-1234-567812345678",
        "when": "2026-01-02T03:04:05+00:00",
        "day": "2026-01-02",
        "price": "1.50",
        "mode": "tokens",
    }


async def test_unserialisable_json_value_raises_type_error(client):
    with pytest.raises(TypeError, match="not JSON serializable"):
        await client.request("POST", "/x", json={"x": object()})


async def test_pydantic_body_drops_none_fields(client, server):
    server.on("POST", "/x", reply({}))
    await client.request("POST", "/x", body=Item(name="a"))
    assert server.requests[0].json == {"name": "a"}


async def test_json_kwarg_keeps_none_values(client, server):
    """Unlike ``body=<model>``, the raw ``json=`` path sends explicit nulls."""
    server.on("POST", "/x", reply({}))
    await client.request("POST", "/x", json={"name": "a", "note": None})
    assert server.requests[0].json == {"name": "a", "note": None}


# -------------------------------------------------------------------- responses


async def test_success_without_schema_returns_dict(client, server):
    server.on("GET", "/x", reply({"a": 1}))
    assert await client.request("GET", "/x") == {"a": 1}


async def test_success_with_schema_returns_model(client, server):
    server.on("GET", "/x", reply({"name": "n"}))
    item = await client.request("GET", "/x", schema=Item)
    assert isinstance(item, Item) and item.name == "n"


async def test_schema_mismatch_becomes_validation_error(client, server):
    server.on("GET", "/x", reply({"wrong": 1}))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x", schema=Item)
    assert exc.value.status == 200
    assert exc.value.error == ErrorCode.VALIDATION_ERROR
    assert exc.value.message == "Response does not match schema"
    assert exc.value.extra["validation_errors"]


@pytest.mark.parametrize(
    "response",
    [Reply(status=204), Reply(status=200, content=b"")],
    ids=["204", "empty-200"],
)
async def test_empty_body_returns_none(client, server, response):
    server.on("GET", "/x", response)
    assert await client.request("GET", "/x") is None


async def test_empty_body_with_schema_is_an_error(client, server):
    server.on("GET", "/x", Reply(status=204))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x", schema=Item)
    assert "empty body" in exc.value.message


async def test_head_request_never_parses_body(client, server):
    server.on("HEAD", "/x", Reply(status=200))
    assert await client.request("HEAD", "/x") is None


async def test_invalid_json_in_success_response(client, server):
    server.on("GET", "/x", Reply(status=200, content=b"<html>nope</html>"))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x")
    assert exc.value.error == ErrorCode.VALIDATION_ERROR
    assert "Invalid JSON response" in exc.value.message
    assert "exception" in exc.value.extra


# ------------------------------------------------------------------------ errors


async def test_error_response_fields_are_mapped(client, server):
    server.on(
        "GET",
        "/x",
        error_reply(
            409,
            "conflict",
            "Already there",
            extra={"limit": 3},
            trace_id="trace-123",
        ),
    )
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x")
    e = exc.value
    assert (e.status, e.error, e.message) == (409, "conflict", "Already there")
    assert e.extra == {"limit": 3}
    assert e.trace_id == "trace-123"


async def test_non_json_error_body_falls_back_to_text(client, server):
    server.on("GET", "/x", Reply(status=502, content=b"Bad gateway"))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x")
    assert exc.value.status == 502
    assert exc.value.error == ErrorCode.VALIDATION_ERROR
    assert exc.value.message == "Bad gateway"


async def test_unknown_route_is_reported_as_404(client, server):
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/nothing-here")
    assert exc.value.status == 404
    assert server.unmatched


async def test_transport_failure_becomes_network_error(client, server):
    server.on("GET", "/x", Reply(raises=httpx.ConnectError("refused")))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x")
    assert exc.value.status == 599
    assert exc.value.error == ErrorCode.NETWORK_ERROR
    assert "refused" in exc.value.message


async def test_timeout_becomes_network_error(client, server):
    server.on("GET", "/x", Reply(raises=httpx.ReadTimeout("too slow")))
    with pytest.raises(SletClientError) as exc:
        await client.request("GET", "/x")
    assert exc.value.status == 599


async def test_non_401_errors_never_trigger_refresh(client, server):
    server.on("GET", "/x", error_reply(500, "internal_server_error"))
    server.on("POST", "/identify/v1/refresh", reply({}))
    with pytest.raises(SletClientError):
        await client.request("GET", "/x")
    assert not server.calls("POST", "/identify/v1/refresh")
