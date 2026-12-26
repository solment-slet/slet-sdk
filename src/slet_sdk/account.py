"""Settings of your own account (identify-service)."""
from __future__ import annotations

from slet_sdk.core.mixins import BaseResource
from slet_sdk.schemas.auth import UserInfo, UserRefreshResponse


class AccountResource(BaseResource):
    async def get(self) -> UserInfo:
        return await self._request("GET", "/account", schema=UserInfo)

    async def update(self, *, name: str) -> UserInfo:
        """
        Renames the account. Agents see the new name after the next token
        refresh: the name is stored inside the access token.
        """
        user = await self._request("PATCH", "/account", schema=UserInfo, body={"name": name})
        if self._client.refresh_token:
            await self._client.refresh_tokens()
        return user

    async def change_password(self, *, current: str, new: str) -> None:
        """Signs out all other sessions. API keys stay valid."""
        self._store(await self._request(
            "POST", "/account/password", schema=UserRefreshResponse,
            body={"current_password": current, "new_password": new},
        ))

    async def change_email(self, *, new: str, password: str) -> None:
        """Signs out all other sessions. The address is not verified by mail."""
        self._store(await self._request(
            "POST", "/account/email", schema=UserRefreshResponse,
            body={"new_email": new, "password": password},
        ))

    def _store(self, tokens: UserRefreshResponse) -> None:
        self._client.access_token = tokens.access_token
        self._client.refresh_token = tokens.refresh_token
