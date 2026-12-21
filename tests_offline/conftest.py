"""Shared fixtures for the offline test-suite (see README.md)."""
from __future__ import annotations

import pytest
import pytest_asyncio

from _fakes import (
    BASE_URL,
    FakeServer,
    FakeWebsocketsModule,
    RecordingLogger,
    make_jwt,
)
from slet_sdk import SletClient
from slet_sdk.aelite.agent import AgentSession


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def ws() -> FakeWebsocketsModule:
    return FakeWebsocketsModule()


@pytest.fixture
def logger() -> RecordingLogger:
    return RecordingLogger()


@pytest_asyncio.fixture
async def anon_client(server, ws, logger):
    """A client that has not signed in (no tokens)."""
    c = SletClient(
        BASE_URL,
        transport=server.transport,
        websockets_module=ws,
        logger=logger,
    )
    yield c
    await c.close()


@pytest_asyncio.fixture
async def client(anon_client):
    """A signed-in client with a fresh JWT and a refresh token."""
    anon_client.access_token = make_jwt(3600)
    anon_client.refresh_token = "refresh-0"
    return anon_client


@pytest_asyncio.fixture
async def open_session(client, ws):
    """
    Factory for ``AgentSession`` objects wired to the fake WebSocket module.

    ``await open_session(manifest, responder=answer_with("Hi"))`` returns a
    connected session; everything is disconnected again on teardown.
    """
    sessions: list[AgentSession] = []

    async def _open(
        manifest=None,
        *,
        thread_id: str = "thread-1",
        connect: bool = True,
        responder=None,
        **kwargs,
    ) -> AgentSession:
        if responder is not None:
            ws.default_responder = responder
        kwargs.setdefault("device", "test-device")
        session = AgentSession(
            thread_id=thread_id,
            manifest=manifest,
            resource=client.aelite,
            **kwargs,
        )
        session.reconnect_delay = 0
        sessions.append(session)
        if connect:
            await session.connect()
        return session

    yield _open

    for s in sessions:
        try:
            await s.disconnect_all()
        except Exception:
            pass


@pytest_asyncio.fixture
async def track():
    """``track(session)`` -> session; the whole tree is disconnected on teardown."""
    sessions: list[AgentSession] = []

    def _track(session: AgentSession) -> AgentSession:
        sessions.append(session)
        return session

    yield _track

    for s in sessions:
        try:
            await s.disconnect_all()
        except Exception:
            pass
