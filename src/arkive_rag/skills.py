"""Static SEP-2640 manifests and their exact, in-memory MCP resources."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from collections.abc import Sequence
from typing import Any, ClassVar
from urllib.parse import quote

import yaml
from mcp.server.context import ServerRequestContext
from mcp.server.extension import Extension, MethodBinding, ResourceBinding
from mcp.server.mcpserver.resources import BinaryResource, Resource, TextResource
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, PaginatedRequestParams, RequestParams

from arkive_rag.models import ArkiveError
from arkive_rag.skill_sources import Source, read_skill_sources


class _CoreSchemaLoader(yaml.SafeLoader):  # type: ignore[misc]
    """Types plain scalars by the YAML 1.2 core schema, as MCP skill clients do: `on`, `no`
    and dates stay strings, and `017` is decimal."""

    yaml_implicit_resolvers: ClassVar[dict[Any, Any]] = {}

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        value = str(self.construct_scalar(node))
        base = {"0o": 8, "0x": 16}.get(value[:2])
        return int(value[2:], base) if base else int(value)


for _tag, _pattern, _first in [
    ("null", r"~|null|Null|NULL|", "~nN"),
    ("bool", r"true|True|TRUE|false|False|FALSE", "tTfF"),
    ("int", r"[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+", "-+0123456789"),
    ("float", r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?", "-+.0123456789"),
    ("float", r"[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)", "-+."),
]:
    _CoreSchemaLoader.add_implicit_resolver(
        f"tag:yaml.org,2002:{_tag}", re.compile(rf"(?:{_pattern})\Z"), [*_first, ""]
    )
_CoreSchemaLoader.add_constructor("tag:yaml.org,2002:int", _CoreSchemaLoader.construct_yaml_int)


def _yaml_object(header: bytes) -> dict[str, Any]:
    """Accept JSON-representable frontmatter, rejecting duplicate keys and alias expansion."""
    loader = _CoreSchemaLoader(header)
    seen: set[int] = set()

    def visit(node: Any, depth: int) -> Any:
        if id(node) in seen or depth > 32:
            raise ValueError("alias or excessive nesting")
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode) and node.tag == "tag:yaml.org,2002:map":
            mapping = {}
            for key, child in node.value:
                name = visit(key, depth + 1)
                if not isinstance(name, str) or name in mapping:
                    raise ValueError("non-string or duplicate key")
                mapping[name] = visit(child, depth + 1)
            return mapping
        if isinstance(node, yaml.SequenceNode) and node.tag == "tag:yaml.org,2002:seq":
            return [visit(child, depth + 1) for child in node.value]
        if isinstance(node, yaml.ScalarNode):
            return loader.construct_object(node)
        raise ValueError("invalid frontmatter node")

    try:
        values = visit(loader.get_single_node(), 0)
        if not isinstance(values, dict):
            raise ValueError("not a mapping")
        json.dumps(values, allow_nan=False, ensure_ascii=False).encode()
        return values
    finally:
        loader.dispose()


def _frontmatter(name: str, files: dict[str, bytes]) -> dict[str, Any]:
    if not 1 <= len(name) <= 64 or not all(
        part and all(c.isalnum() and c == c.lower() for c in part) for part in name.split("-")
    ):
        raise ArkiveError("invalid skill directory name")
    if "SKILL.md" not in files:
        raise ArkiveError(f"{name}: skill directory has no root SKILL.md")
    try:
        data = files["SKILL.md"]
        data.decode("utf-8")
        header = re.match(
            rb"\A(?:\xef\xbb\xbf)?---[ \t]*\r?\n(.*?)^---[ \t]*\r?(?:\n|\Z)",
            data[:65537],
            re.M | re.S,
        )
        if header is None or header.end() > 65536:
            raise ValueError("missing or oversized frontmatter")
        values = _yaml_object(header[1])
    except ValueError, TypeError, yaml.YAMLError, RecursionError, OverflowError:
        raise ArkiveError(f"{name}: invalid SKILL.md UTF-8 or YAML frontmatter") from None
    if values.get("name") != name:
        raise ArkiveError(f"{name}: SKILL.md name must match its directory")
    description = values.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ArkiveError(f"{name}: expected a non-empty description of at most 1024 characters")
    for key in ("license", "compatibility", "allowed-tools"):
        if key in values and not isinstance(values[key], str):
            raise ArkiveError(f"{name}: {key} must be a string")
    if "compatibility" in values and not 1 <= len(values["compatibility"]) <= 500:
        raise ArkiveError(f"{name}: compatibility must have 1 to 500 characters")
    if "metadata" in values and not (
        isinstance(values["metadata"], dict)
        and all(isinstance(v, str) for v in values["metadata"].values())
    ):
        raise ArkiveError(f"{name}: metadata must map string keys to string values")
    return values


def _resource(uri: str, path: str, data: bytes, name: str, description: str | None) -> Resource:
    mime, encoding = mimetypes.guess_file_type(path)
    # A compressed file's bytes are not its inner type, such as text/markdown for `notes.md.gz`.
    mime = mime if mime and not encoding else "application/octet-stream"
    if mime.startswith("text/") or mime in {"application/json", "application/xml"}:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            return TextResource(
                uri=uri, name=name, description=description, mime_type=mime, text=text
            )
    return BinaryResource(uri=uri, name=name, description=description, mime_type=mime, data=data)


class _GetParams(RequestParams):
    uri: str


class SkillsExtension(Extension):
    identifier = "io.modelcontextprotocol/skills"

    def __init__(self, sources: Sequence[Source]) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._resources: list[ResourceBinding] = []
        for name, files in sorted(read_skill_sources(sources)):
            base = f"skill://{quote(name)}/"
            entry = base + "SKILL.md"
            frontmatter = _frontmatter(name, files)
            manifest = []
            for path, data in sorted(files.items()):
                uri = base + quote(path)
                # Resource-only clients see the entry file under the skill's own name.
                if path == "SKILL.md":
                    resource = _resource(uri, path, data, name, frontmatter["description"])
                else:
                    resource = _resource(uri, path, data, path, None)
                self._resources.append(ResourceBinding(resource))
                manifest.append(
                    {
                        "uri": uri,
                        "digest": f"sha256:{hashlib.sha256(data).hexdigest()}",
                        "size": len(data),
                    }
                )
            self._entries[entry] = {"uri": entry, "frontmatter": frontmatter, "resources": manifest}

    @property
    def instructions(self) -> str:
        return "Attached skills (read on this MCP server): " + ", ".join(self._entries) + ".\n"

    def resources(self) -> Sequence[ResourceBinding]:
        return self._resources

    def methods(self) -> Sequence[MethodBinding]:
        return (
            MethodBinding("skills/list", PaginatedRequestParams, self._list),
            MethodBinding("skills/get", _GetParams, self._get),
        )

    async def _list(
        self, ctx: ServerRequestContext, params: PaginatedRequestParams
    ) -> dict[str, Any]:
        if params.cursor is not None:
            raise MCPError(INVALID_PARAMS, "Unknown skills/list cursor")
        return {"skills": list(self._entries.values()), **_cache_fields(ctx)}

    async def _get(self, ctx: ServerRequestContext, params: _GetParams) -> dict[str, Any]:
        if params.uri not in self._entries:
            raise MCPError(INVALID_PARAMS, "No skill is served at this URI")
        return {"skill": self._entries[params.uri], **_cache_fields(ctx)}


def _cache_fields(ctx: ServerRequestContext) -> dict[str, object]:
    # The SDK adds `resultType` to modern results but cache hints only to core methods.
    if ctx.protocol_version >= "2026-07-28":
        return {"ttlMs": 0, "cacheScope": "private"}
    return {}
