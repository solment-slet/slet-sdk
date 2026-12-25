"""AgentSession: device identity, device_hello and device-only tools."""
from __future__ import annotations

from _fakes import manifest, wait_until
from slet_sdk.aelite.devices import Device
from slet_sdk.aelite.tools import tool


@tool
def open_app(name: str) -> str:
    """Open an app."""
    return f"opened {name}"


def of_type(ws, kind):
    return [m for m in ws.last.sent_json if m["type"] == kind]


async def test_a_plain_session_sends_no_hello(open_session, ws):
    await open_session(manifest())
    assert of_type(ws, "device_hello") == []


async def test_device_and_its_tools_are_announced(open_session, ws):
    s = await open_session(manifest(), device=Device(id="tv", name="tv", tags=["guest"]))
    assert ws.connect_calls[0].query["device_id"] == ["tv"]
    s.register_device_tools([open_app])
    await wait_until(lambda: of_type(ws, "device_hello")[-1]["payload"]["tools"])
    payload = of_type(ws, "device_hello")[-1]["payload"]
    assert payload["tags"] == ["guest"] and payload["persistent"] is True
    assert payload["tools"][0]["name"] == "open_app"


async def test_device_tool_call_is_dispatched_and_pod_id_echoed(open_session, ws):
    s = await open_session(manifest())
    s.register_device_tools([open_app])
    ws.last.push({"type": "client_tool_call", "payload": {
        "name": "open_app", "args": {"name": "x"}, "tool_call_id": "1",
        "device_tool": True, "pod_id": "p",
    }})
    await wait_until(lambda: of_type(ws, "client_tool_result"))
    assert of_type(ws, "client_tool_result")[0]["payload"] == {
        "tool_call_id": "1", "result": "opened x", "pod_id": "p",
    }