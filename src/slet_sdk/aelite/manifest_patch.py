"""
Partial manifest updates, shared by the SDK and the server.

``diff`` turns "manifest before / manifest after" into a list of operations,
``apply_ops`` applies them to another manifest dump. Operations address items of
keyed lists (tools, sub-agents, ...) by name/id rather than by index, so the
same operations can be applied to a thread and to the agent it came from.

The order of items in keyed lists is not tracked: new items are appended.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from slet_sdk.aelite.manifest import AgentManifest
from slet_sdk.aelite.tools import ToolBelt


class PatchOp(BaseModel):
    op: Literal["set", "add", "remove"]
    path: list[str] = Field(min_length=1, max_length=64)
    value: Any = None


class PatchError(ValueError):
    """The operations are forbidden or cannot be applied to this manifest."""


_KEYED_LISTS: dict[tuple[str, ...], str] = {
    ("tools",): "name",
    ("sub_agents",): "id",
    ("mcp_servers",): "id",
    ("triggers",): "name",
    ("rag", "sources"): "name",
}
_FORBIDDEN_ROOT_FIELDS = {"id", "permissions"}


def _list_key(path: list[str]) -> str | None:
    """Key field of the list located at ``path``, or None for an ordinary value."""
    i = 0
    while len(path) - i > 2 and path[i] == "sub_agents":
        i += 2  # ("sub_agents", <id>) - descend into a sub-agent
    return _KEYED_LISTS.get(tuple(path[i:]))


def _unique_keys(items: list, key: str) -> bool:
    keys = [i.get(key) for i in items if isinstance(i, dict)]
    return len(keys) == len(items) and len(set(keys)) == len(keys)


def diff(before: Any, after: Any, path: list[str] | None = None) -> list[PatchOp]:
    path = path or []
    if before == after:
        return []

    if isinstance(before, dict) and isinstance(after, dict):
        ops = [PatchOp(op="remove", path=[*path, k]) for k in before if k not in after]
        for k, value in after.items():
            if k not in before:
                ops.append(PatchOp(op="set", path=[*path, k], value=value))
            else:
                ops += diff(before[k], value, [*path, k])
        return ops

    key = _list_key(path)
    if (
        key
        and isinstance(before, list)
        and isinstance(after, list)
        and _unique_keys(before, key)
        and _unique_keys(after, key)
    ):
        old = {i[key]: i for i in before}
        new = {i[key]: i for i in after}
        ops = [PatchOp(op="remove", path=[*path, k]) for k in old if k not in new]
        for k, item in new.items():
            if k not in old:
                ops.append(PatchOp(op="add", path=path, value=item))
            else:
                ops += diff(old[k], item, [*path, k])
        return ops

    return [PatchOp(op="set", path=path, value=after)]


def check_allowed(ops: list[PatchOp]) -> None:
    for op in ops:
        if op.path[0] in _FORBIDDEN_ROOT_FIELDS:
            raise PatchError(f"'{op.path[0]}' cannot be changed by a partial update.")
        if len(op.path) >= 3 and _list_key(op.path[:-2]) == op.path[-1]:
            raise PatchError(f"'{'.'.join(op.path)}': an item key cannot be changed.")


def _find(items: list, key: str, value: str) -> int | None:
    return next(
        (n for n, i in enumerate(items) if isinstance(i, dict) and i.get(key) == value),
        None,
    )


def _child(node: Any, walked: list[str], segment: str) -> Any:
    """Returns the dict key or list index of ``segment`` inside ``node``."""
    where = ".".join([*walked, segment])
    if isinstance(node, dict) and segment in node:
        return segment
    if isinstance(node, list) and (key := _list_key(walked)):
        index = _find(node, key, segment)
        if index is not None:
            return index
    raise PatchError(f"'{where}' does not exist in the manifest.")


def apply_ops(data: dict, ops: list[PatchOp]) -> dict:
    """Returns a patched copy of a manifest dump. ``data`` is not modified."""
    check_allowed(ops)
    result = deepcopy(data)

    for op in ops:
        node: Any = result
        walked: list[str] = []
        for segment in op.path[:-1]:
            node = node[_child(node, walked, segment)]
            walked.append(segment)
        last = op.path[-1]

        if op.op == "add":
            target = node[_child(node, walked, last)]
            if not isinstance(target, list):
                raise PatchError(f"'{'.'.join(op.path)}' is not a list.")
            key = _list_key(op.path)
            if key:
                if not isinstance(op.value, dict) or key not in op.value:
                    raise PatchError(f"An item of '{'.'.join(op.path)}' needs '{key}'.")
                if _find(target, key, op.value[key]) is not None:
                    raise PatchError(f"'{op.value[key]}' already exists in '{'.'.join(op.path)}'.")
            target.append(deepcopy(op.value))
        elif op.op == "set" and isinstance(node, dict):
            node[last] = deepcopy(op.value)  # may introduce a new key (params, headers)
        elif op.op == "set":
            node[_child(node, walked, last)] = deepcopy(op.value)
        else:
            del node[_child(node, walked, last)]

    return result


def patch_manifest(stored: dict, ops: list[PatchOp]) -> dict:
    """Applies ``ops`` to a stored manifest and validates the result as a whole."""
    current = AgentManifest.model_validate(stored).model_dump(mode="json")
    patched = apply_ops(current, ops)

    try:
        result = AgentManifest.model_validate(patched).model_dump(mode="json")
    except ValidationError as e:
        # Never echo input values: a manifest carries credentials.
        raise PatchError("; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'manifest'}: {err['msg']}"
            for err in e.errors(include_input=False, include_url=False, include_context=False)
        )) from None

    # Pydantic silently drops unknown fields - report them instead.
    for op in ops:
        if op.op != "set":
            continue
        node: Any = result
        walked: list[str] = []
        for segment in op.path:
            node = node[_child(node, walked, segment)]
            walked.append(segment)

    return result


def prepare_edited(
    manifest: AgentManifest,
) -> tuple[AgentManifest, list[tuple[list[str], Callable]]]:
    """
    Revalidates a manifest that was mutated in place.

    ``list.append`` bypasses pydantic validators, so functions and ToolBelts
    added to ``tools`` are converted here. Also returns those functions with the
    sub-agent ids leading to them, so the session can register them.
    The passed objects are not modified.
    """
    functions: list[tuple[list[str], Callable]] = []

    def normalize(node: AgentManifest, path: list[str]) -> AgentManifest:
        tools = []
        for entry in node.tools:
            configs = AgentManifest._normalize_tools([entry])
            tools += configs
            if isinstance(entry, ToolBelt):
                functions.extend((path, fn) for fn in entry)
            elif callable(entry):
                functions.append((path, entry))
        subs = [normalize(s, [*path, s.id]) for s in node.sub_agents]
        return node.model_copy(update={"tools": tools, "sub_agents": subs})

    normalized = normalize(manifest, [])
    return AgentManifest.model_validate(normalized.model_dump(mode="json")), functions