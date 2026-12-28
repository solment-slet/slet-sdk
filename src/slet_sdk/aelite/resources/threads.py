from uuid import UUID
from typing import overload

from slet_sdk.aelite.manifest import AgentManifest
from slet_sdk.aelite.schemas.agents import AgentInfo
from slet_sdk.core.mixins import BaseResource
from slet_sdk.aelite.schemas.threads import (
    GetUserThreadsResponse,
    ThreadInfo,
    ThreadWithHistory,
    ThreadWithManifest,
    ThreadPermissions,
    ThreadCreate,
    ThreadUpdate,
    ThreadCreateResponse,
)
from slet_sdk.aelite.manifest_edit import ManifestEdit
from slet_sdk.aelite.exceptions import ManifestNotAvailableError
from slet_sdk.aelite.schemas.manifest import (
    AgentUpdateMode,
    ThreadConnectionInfo,
    ThreadManifestPatchRequest,
    ThreadManifestPatchResponse,
)


class ThreadsResource(BaseResource):

    async def _request(self, method: str, url: str, schema=None, *, body=None, **kwargs):
        # A thread whose access rules tell devices apart is managed only from
        # a trusted one, see AgentManifest.access.
        store = getattr(self._client, "device_store", None)
        secret = store.load() if store else None
        if secret:
            kwargs["headers"] = {**kwargs.get("headers", {}), "X-Device-Secret": secret}
        return await super()._request(method, url, schema, body=body, **kwargs)

    @overload
    async def create_thread(
        self,
        agent: UUID | AgentInfo,
        title: str | None = None,
        permissions: ThreadPermissions | None = None,
    ) -> ThreadCreateResponse: ...

    @overload
    async def create_thread(
        self,
        *,
        manifest: AgentManifest,
        title: str | None = None,
        permissions: ThreadPermissions | None = None,
    ) -> ThreadCreateResponse: ...

    @overload
    async def create_thread(
        self, *, payload: ThreadCreate,
    ) -> ThreadCreateResponse: ...

    async def create_thread(
        self,
        agent: UUID | AgentInfo | None = None,
        title: str | None = None,
        permissions: ThreadPermissions | None = None,
        *,
        manifest: AgentManifest | None = None,
        payload: ThreadCreate | None = None,
    ) -> ThreadCreateResponse:
        """Create a new thread."""
        if payload is None:
            payload = ThreadCreate(
                title=title,
                manifest=manifest,
                permissions=permissions,
                agent_id=agent.id if isinstance(agent, AgentInfo) else agent,
            )
        elif any(v is not None for v in (agent, title, permissions, manifest)):
            raise TypeError("'payload' cannot be combined with other arguments.")

        return await self._request(
            "POST",
            "/threads/",
            body=payload,
            schema=ThreadCreateResponse,
        )

    @overload
    async def update_thread(
        self,
        thread_id: UUID,
        *,
        agent_id: UUID | None = None,
        title: str | None = None,
        manifest: AgentManifest | None = None,
        permissions: ThreadPermissions | None = None,
    ) -> ThreadInfo: ...

    @overload
    async def update_thread(
        self, thread_id: UUID, *, payload: ThreadUpdate,
    ) -> ThreadInfo: ...

    async def update_thread(
        self,
        thread_id: UUID,
        *,
        title: str | None = None,
        manifest: AgentManifest | None = None,
        permissions: ThreadPermissions | None = None,
        agent_id: UUID | None = None,
        payload: ThreadUpdate | None = None,
    ) -> ThreadInfo:
        """Updating an existing thread."""
        if payload is not None:
            return await self._request(
                "PUT",
                f"/threads/{thread_id}",
                body=payload,
                schema=ThreadInfo,
            )
        if agent_id is not None or title is not None or manifest is not None or permissions is not None:
            return await self._request(
                "PUT",
                f"/threads/{thread_id}",
                json={
                    "title": title,
                    "manifest": manifest.model_dump(mode="json") if manifest is not None else None,
                    "permissions": permissions.model_dump(mode="json") if permissions is not None else None,
                    "agent_id": agent_id,
                },
                schema=ThreadInfo,
            )

        raise ValueError("Either 'agent', 'title', 'manifest', 'permissions' or 'payload' must be provided.")

    async def delete_thread(self, thread_id: UUID) -> None:
        """Permanent deletion of the thread along with the entire message history."""
        return await self._request(
            "DELETE",
            f"/threads/{thread_id}",
        )

    async def list_threads(self) -> list[ThreadInfo]:
        """List of current user's threads."""
        response: GetUserThreadsResponse = await self._request(
            "GET",
            "/threads/",
            schema=GetUserThreadsResponse,
        )
        return response.threads

    async def get_thread(self, thread_id: UUID) -> ThreadWithManifest:
        """Getting a thread with a manifest."""
        return await self._request(
            "GET",
            f"/threads/{thread_id}",
            schema=ThreadWithManifest,
        )

    async def get_thread_with_history(self, thread_id: UUID) -> ThreadWithHistory:
        """Getting a thread with a full message history."""
        return await self._request(
            "GET",
            f"/threads/{thread_id}/history",
            schema=ThreadWithHistory,
        )

    async def get_connection_info(self, thread_id: UUID, agent: str | None = None) -> ThreadConnectionInfo:
        """Minimal manifest needed to connect. Requires only 'connect'."""
        return await self._request(
            "GET",
            f"/threads/{thread_id}/connection" + (f"?agent={agent}" if agent else ""),
            schema=ThreadConnectionInfo,
        )

    async def patch_manifest(
        self, thread_id: UUID, payload: ThreadManifestPatchRequest,
    ) -> ThreadManifestPatchResponse:
        """Low-level partial update; prefer ``edit_manifest``."""
        return await self._request(
            "PATCH",
            f"/threads/{thread_id}/manifest",
            body=payload.model_dump(mode="json"),  # keep explicit nulls in ops
            schema=ThreadManifestPatchResponse,
        )

    def edit_manifest(
        self, thread_id: UUID, *, agent: AgentUpdateMode = "skip",
    ) -> ManifestEdit[ThreadManifestPatchResponse]:
        """
        Edit a thread manifest without a session. Requires 'edit' and the right
        to read the manifest. ``agent`` controls whether the same changes are
        also applied to the source agent.
        """
        current: dict = {}

        async def load():
            thread = await self.get_thread(thread_id)
            if thread.manifest is None:
                raise ManifestNotAvailableError(thread_id)
            current["thread"] = thread
            return thread.manifest, thread.manifest_version

        async def save(ops, version, functions):
            return await self.patch_manifest(
                thread_id,
                ThreadManifestPatchRequest(ops=ops, base_version=version, agent=agent),
            )

        def unchanged():
            thread = current["thread"]
            return ThreadManifestPatchResponse(
                manifest=thread.manifest, manifest_version=thread.manifest_version,
            )

        return ManifestEdit(load, save, unchanged)