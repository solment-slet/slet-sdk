from uuid import UUID

from slet_sdk.aelite.manifest import AgentManifest
from slet_sdk.core.mixins import BaseResource
from slet_sdk.aelite.schemas.agents import (
    AgentInfo,
    AgentInfoWithManifest,
    GetUserAgentsResponse,
)
from slet_sdk.aelite.manifest_edit import ManifestEdit
from slet_sdk.aelite.schemas.manifest import AgentManifestPatchRequest


class AgentsResource(BaseResource):

    async def create_agent(self, agent_manifest: AgentManifest) -> AgentInfo:
        """Create new agent."""
        return await self._request(
            "POST",
            "/agents/",
            schema=AgentInfo,
            body=agent_manifest,
        )

    async def update_agent(self, agent_id: UUID, agent_manifest: AgentManifest) -> AgentInfo:
        """Updating an existing agent."""
        return await self._request(
            "PUT",
            f"/agents/{agent_id}",
            body=agent_manifest,
            schema=AgentInfo,
        )

    async def delete_agent(self, agent_id: UUID) -> None:
        """Complete removal of the agent along with all threads created on its basis."""
        return await self._request(
            "DELETE",
            f"/agents/{agent_id}",
        )

    async def list_agents(self) -> list[AgentInfo]:
        """The list of agents owned by the user."""
        response = await self._request(
            "GET",
            "/agents/",
            schema=GetUserAgentsResponse,
        )
        return response.agents

    async def get_agent(self, agent_id: UUID) -> AgentInfoWithManifest:
        """Receiving an agent with his manifest."""
        return await self._request(
            "GET",
            f"/agents/{agent_id}",
            schema=AgentInfoWithManifest,
        )

    async def patch_manifest(
        self, agent_id: UUID, payload: AgentManifestPatchRequest,
    ) -> AgentInfoWithManifest:
        """Low-level partial update; prefer ``edit_manifest``."""
        return await self._request(
            "PATCH",
            f"/agents/{agent_id}/manifest",
            body=payload.model_dump(mode="json"),  # keep explicit nulls in ops
            schema=AgentInfoWithManifest,
        )

    def edit_manifest(self, agent_id: UUID) -> ManifestEdit[AgentInfoWithManifest]:
        """Edit an agent manifest. Requires 'deploy' and 'view_manifest'."""
        current: dict = {}

        async def load():
            agent = current["agent"] = await self.get_agent(agent_id)
            return agent.manifest, agent.version

        async def save(ops, version, functions):
            return await self.patch_manifest(
                agent_id, AgentManifestPatchRequest(ops=ops, base_version=version),
            )

        return ManifestEdit(load, save, lambda: current["agent"])