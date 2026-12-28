"""Trusted devices of the current user."""
from __future__ import annotations

from urllib.parse import quote
from uuid import UUID

from slet_sdk.aelite.schemas.devices import (
    ConnectedDeviceInfo,
    TrustedDeviceInfo,
    TrustRequestInfo,
)
from slet_sdk.core.mixins import BaseResource
from slet_sdk.schemas.auth import StepUpResponse


class DevicesResource(BaseResource):
    """
    Trust is bound to your account, not to a thread. Connect sessions *after*
    the device got its secret.
    """

    def _proof(self) -> dict[str, str]:
        secret = self._client.device_store.load()
        return {"X-Device-Secret": secret} if secret else {}

    async def connected(self, thread_id: UUID | str) -> list[ConnectedDeviceInfo]:
        """Devices the thread remembers, online and offline."""
        data = await self._request("GET", f"/threads/{thread_id}/devices")
        return [ConnectedDeviceInfo(**d) for d in data["devices"]]

    async def forget(self, thread_id: UUID | str, key: str) -> None:
        """Removes one offline device from the thread. Does not revoke its trust."""
        await self._request("DELETE", f"/threads/{thread_id}/devices?key={quote(key, safe='')}")

    async def forget_offline(self, thread_id: UUID | str) -> int:
        """Removes all offline devices (the owner: everybody's, others: their own)."""
        data = await self._request("DELETE", f"/threads/{thread_id}/devices")
        return data["removed"]

    async def trust_this_device(self, *, name: str, password: str, tags: list[str] | None = None) -> str:
        """
        Trusts this device by re-entering the password (e.g. your first one).
        It may then manage other devices. Returns its id.
        """
        step_up = await self._client.request(
            "POST",
            self._client.api_versions.identify + "/account/step-up",
            schema=StepUpResponse,
            body={"password": password},
        )
        data = await self._request(
            "POST",
            "/devices/trust",
            body={"name": name, "tags": tags or [], "step_up_token": step_up.step_up_token},
        )
        self._client.device_store.save(data["secret"])
        return data["device_id"]

    async def request_trust(self, *, name: str) -> TrustRequestInfo:
        """Asks a trusted device to approve this one. Show ``.code`` to the user."""
        data = await self._request("POST", "/devices/requests", body={"name": name})
        # без одобрения секрет ничего не даёт
        self._client.device_store.save(data["secret"])
        return TrustRequestInfo(code=data["code"], expires_in=data["expires_in"])

    async def approve(self, code: str, *, tags: list[str] | None = None, can_manage: bool = False) -> str:
        """
        From a managing device: approves the device that shows ``code``.
        ``can_manage=True`` lets it approve and revoke devices too.
        """
        data = await self._request(
            "POST", "/devices/requests/approve",
            body={"code": code, "tags": tags or [], "can_manage": can_manage},
            headers=self._proof(),
        )
        return data["name"]

    async def list(self) -> list[TrustedDeviceInfo]:
        data = await self._request("GET", "/devices", headers=self._proof())
        return [TrustedDeviceInfo(**d) for d in data["devices"]]

    async def set_name(self, device_id: str, name: str) -> None:
        await self._request("PATCH", f"/devices/{device_id}", body={"name": name}, headers=self._proof())

    async def set_tags(self, device_id: str, tags: list[str]) -> None:
        """Replaces the tags. Takes effect from the device's next request."""
        await self._request("PATCH", f"/devices/{device_id}", body={"tags": tags}, headers=self._proof())

    async def set_can_manage(self, device_id: str, can_manage: bool) -> None:
        """Gives or takes away the right to approve, change and revoke devices."""
        await self._request(
            "PATCH", f"/devices/{device_id}", body={"can_manage": can_manage}, headers=self._proof()
        )

    async def revoke(self, device_id: str) -> None:
        await self._request("DELETE", f"/devices/{device_id}", headers=self._proof())
