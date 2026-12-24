"""``async with ...edit_manifest() as edit:`` - mutate a copy, send only the difference."""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Generic, TypeVar

from slet_sdk.aelite.manifest import AgentManifest
from slet_sdk.aelite.manifest_patch import PatchOp, check_allowed, diff, prepare_edited

R = TypeVar("R")


class ManifestEdit(Generic[R]):
    """
    Attributes
    ----------
    manifest:
        A fresh copy of the manifest; change it freely inside the block.
    result:
        Server response, available after the block. Stays None if the block
        raised, or if nothing changed and there is no result to report.
    """

    def __init__(
        self,
        load: Callable[[], Awaitable[tuple[AgentManifest, str | None]]],
        save: Callable[[list[PatchOp], str | None, list], Awaitable[R]],
        unchanged: Callable[[], R | None] = lambda: None,
    ) -> None:
        self._load = load
        self._save = save
        self._unchanged = unchanged
        self.manifest: AgentManifest = None  # type: ignore[assignment]
        self.result: R | None = None

    async def __aenter__(self) -> "ManifestEdit[R]":
        current, self._version = await self._load()
        self._before = current.model_dump(mode="json")
        self.manifest = current.model_copy(deep=True)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            return
        edited, functions = prepare_edited(self.manifest)
        ops = diff(self._before, edited.model_dump(mode="json"))
        if not ops:
            self.result = self._unchanged()
            return
        check_allowed(ops)
        self.result = await self._save(ops, self._version, functions)