"""Read explicit skill roots once, with no credentials or file execution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import httpx2
from pydantic import BaseModel, ValidationError

from arkive_rag.models import ArkiveError

MAX_FILES = 512
MAX_SKILL_BYTES = 16 * 1024**2
MAX_CATALOG_BYTES = 64 * 1024**2
MAX_SOURCES = 16
GITHUB_DEADLINE = 120
_SHA = re.compile(r"[0-9a-f]{40}")
_COMPONENT = re.compile(r"[A-Za-z0-9_.-]{1,255}")
# One Git ref name component (git check-ref-format), so a ref never spans URL path segments.
_UNSAFE_REF = re.compile(r"[\x00-\x20\x7f~^:?*\[\\/]|\.\.|@\{|^\.|\.$|\.lock$|^@$")
logger = logging.getLogger(__name__)


def _check_path(path: str) -> None:
    parts = path.split("/")
    if (
        not path.isprintable()
        or len(parts) > 64
        or len(path.encode("utf-8")) > 4096
        or any(part in {"", ".", "..", ".git"} for part in parts)
        or "\\" in path
    ):
        raise ArkiveError("unsafe or oversized path in skill source")


@dataclass(frozen=True)
class GitHubSkill:
    """`ref` is one ref name component, optionally qualified as `refs/heads/` or `refs/tags/`."""

    repo: str
    ref: str
    directory: str

    @property
    def name(self) -> str:
        return (self.directory or self.repo).rsplit("/", 1)[-1]

    @property
    def pin(self) -> str | None:
        """The commit a bare 40-digit hexadecimal ref names; a qualified ref is a branch or tag."""
        return self.ref.lower() if re.fullmatch("[0-9a-fA-F]{40}", self.ref) else None

    @classmethod
    def parse(cls, url: str) -> GitHubSkill:
        """Accept `tree`, `blob` and `raw` links on github.com and raw.githubusercontent.com
        links. The first path segment after an optional `refs/heads/` or `refs/tags/` is the
        ref; a ref containing `/` cannot be told apart from the directory, so it is unsupported."""
        refusal = ArkiveError("expected a public GitHub skill folder or SKILL.md URL")
        if len(url) > 8192 or not url.isprintable() or "?" in url or "#" in url:
            raise refusal
        try:
            parts = urlsplit(url)
            owner, repo, rest = parts.path.removeprefix("/").split("/", 2)
            if parts.scheme != "https" or not all(_COMPONENT.fullmatch(s) for s in (owner, repo)):
                raise refusal
            _check_path(f"{owner}/{repo}")
            if parts.netloc == "github.com":
                kind, rest = rest.split("/", 1)
                if kind not in {"blob", "raw", "tree"}:
                    raise refusal
            elif parts.netloc == "raw.githubusercontent.com":
                kind = "raw"
            else:
                raise refusal
            qualified = re.match("refs/(?:heads|tags)/", rest)
            qualifier = qualified[0] if qualified else ""
            ref, _, path = rest.removeprefix(qualifier).partition("/")
            ref = unquote(ref, errors="strict")
            if not ref or len(ref) > 255 or not ref.isprintable() or _UNSAFE_REF.search(ref):
                raise refusal
            path = unquote(path, errors="strict")
            if kind != "tree":
                path, slash, filename = path.rpartition("/")
                if filename != "SKILL.md" or (slash and not path):
                    raise refusal
            elif path.endswith("/"):
                path = path.removesuffix("/")
                if not path:  # `tree/main//` is malformed, not the repository root
                    raise refusal
            if path:
                _check_path(path)
        except ValueError:
            raise refusal from None
        return cls(f"{owner}/{repo}".lower(), qualifier + ref, path)


def remote_skill_sources(value: str) -> tuple[GitHubSkill, ...]:
    refusal = ArkiveError("ARKIVE_SKILL_URLS must be a JSON list of up to 16 public GitHub URLs")
    if len(value) > MAX_SOURCES * 8200:
        raise refusal
    try:
        urls = json.loads(value)
    except ValueError, RecursionError:
        raise refusal from None
    if (
        not isinstance(urls, list)
        or len(urls) > MAX_SOURCES
        or not all(isinstance(url, str) for url in urls)
    ):
        raise refusal
    try:
        return tuple(GitHubSkill.parse(url) for url in urls)
    except ArkiveError:
        raise refusal from None


@contextmanager
def _open_at(name: str | Path, flags: int, parent_fd: int | None = None) -> Iterator[int]:
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    try:
        yield fd
    finally:
        os.close(fd)


def _read_regular_file(directory: int, entry: os.DirEntry[str], limit: int) -> bytes:
    if not entry.is_file(follow_symlinks=False):
        raise ArkiveError("skill may contain only regular files and directories")
    with _open_at(entry.name, os.O_RDONLY, directory) as fd:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ArkiveError("skill file changed during startup")
        if info.st_size > limit:
            raise ArkiveError("skill exceeds byte limit")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise ArkiveError("skill file changed during startup")
    return data


def _local_files(root: Path, limit: int) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    visited = 0

    def walk(directory: int, prefix: str) -> None:
        nonlocal limit, visited
        with os.scandir(directory) as entries:
            for entry in entries:
                visited += 1
                path = prefix + entry.name
                _check_path(path)
                if visited > 2048:
                    raise ArkiveError("skill has too many filesystem entries")
                if entry.is_dir(follow_symlinks=False):
                    with _open_at(entry.name, os.O_DIRECTORY, directory) as child:
                        walk(child, path + "/")
                    continue
                if len(files) >= MAX_FILES:
                    raise ArkiveError("skill exceeds file count limit")
                data = _read_regular_file(directory, entry, limit)
                files[path] = data
                limit -= len(data)

    try:
        absolute = root.absolute()
        with ExitStack() as stack:
            directory = stack.enter_context(_open_at(absolute.anchor, os.O_DIRECTORY))
            for component in absolute.parts[1:]:
                directory = stack.enter_context(_open_at(component, os.O_DIRECTORY, directory))
            walk(directory, "")
    except OSError as exc:
        raise ArkiveError(
            "cannot open local skill directory or file without following links"
        ) from exc
    return files


class _TreeEntry(BaseModel):
    path: str
    mode: str
    type: str
    sha: str
    size: int | None = None


class _GitTree(BaseModel):
    tree: list[_TreeEntry]
    truncated: bool


async def _fetch(client: httpx2.AsyncClient, url: str, limit: int, accept: str) -> bytes:
    client.cookies.clear()
    async with client.stream("GET", url, headers={"Accept": accept}) as response:
        if response.status_code != 200:
            raise ArkiveError(f"public GitHub skill fetch failed (HTTP {response.status_code})")
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ArkiveError("expected an uncompressed GitHub response")
        data = bytearray()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > limit:
                raise ArkiveError("public GitHub response exceeds the startup byte limit")
            data.extend(chunk)
    return bytes(data)


async def _github_files(
    client: httpx2.AsyncClient, source: GitHubSkill, revision: str, tree: _GitTree, limit: int
) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    prefix = source.directory + "/" if source.directory else ""
    for entry in tree.tree:
        if not entry.path.startswith(prefix):
            continue
        path = entry.path.removeprefix(prefix)
        _check_path(path)
        if entry.type == "tree" and entry.mode == "040000":
            continue
        if entry.type != "blob" or entry.mode not in {"100644", "100755"}:
            raise ArkiveError("GitHub skill contains a symlink, submodule or special entry")
        if path in files or not _SHA.fullmatch(entry.sha):
            raise ArkiveError("invalid or duplicate file in GitHub tree")
        if len(files) >= MAX_FILES or entry.size is None or not 0 <= entry.size <= limit:
            raise ArkiveError("skill exceeds file count or byte limit")
        raw = f"https://raw.githubusercontent.com/{source.repo}/{revision}/{quote(entry.path)}"
        data = await _fetch(client, raw, entry.size, "application/octet-stream")
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
        if len(data) != entry.size or digest.hexdigest() != entry.sha:
            raise ArkiveError("GitHub file does not match the resolved tree")
        files[path] = data
        limit -= len(data)
    return files


type Source = Path | GitHubSkill
type SkillDirectory = tuple[str, dict[str, bytes]]


async def _read_github_sources(
    groups: dict[tuple[str, str], list[GitHubSkill]], remaining: int
) -> list[SkillDirectory]:
    """Resolve each distinct repository and ref once, then read every root at that commit."""
    directories: list[SkillDirectory] = []
    async with (
        asyncio.timeout(GITHUB_DEADLINE),
        httpx2.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=10,
            headers={"Accept-Encoding": "identity", "Cache-Control": "no-cache"},
        ) as client,
    ):
        for (repo, ref), roots in groups.items():
            api = f"https://api.github.com/repos/{repo}"
            # The commits API takes `heads/<name>` or `tags/<name>` for a qualified ref.
            commit = f"{api}/commits/{quote(ref.removeprefix('refs/'), safe='')}"
            body = await _fetch(client, commit, 64, "application/vnd.github.sha")
            revision = body.decode("ascii").strip()
            pin = roots[0].pin
            if not _SHA.fullmatch(revision) or (pin and pin != revision):
                raise ArkiveError("GitHub did not resolve the requested commit SHA")
            url = f"{api}/git/trees/{revision}?recursive=1"
            body = await _fetch(client, url, 8 * 1024**2, "application/vnd.github+json")
            tree = _GitTree.model_validate_json(body, strict=True)
            if tree.truncated:
                raise ArkiveError("GitHub returned a truncated repository tree")
            for root in roots:
                files = await _github_files(
                    client, root, revision, tree, min(remaining, MAX_SKILL_BYTES)
                )
                remaining -= sum(map(len, files.values()))
                directories.append((root.name, files))
                logger.info("resolved skill %s/%s at %s to %s", repo, root.directory, ref, revision)
    return directories


def read_skill_sources(sources: Sequence[Source]) -> list[SkillDirectory]:
    if len(sources) > MAX_SOURCES:
        raise ArkiveError(f"configure at most {MAX_SOURCES} skills")
    names: set[str] = set()
    remote: defaultdict[tuple[str, str], list[GitHubSkill]] = defaultdict(list)
    directories: list[SkillDirectory] = []
    remaining = MAX_CATALOG_BYTES
    for source in sources:
        name = source.name
        if name in names:
            raise ArkiveError("each attached skill must have a distinct directory name")
        names.add(name)
        if isinstance(source, GitHubSkill):
            remote[source.repo, source.ref].append(source)
            continue
        files = _local_files(source, min(MAX_SKILL_BYTES, remaining))
        remaining -= sum(map(len, files.values()))
        directories.append((name, files))

    if remote:
        try:
            directories.extend(asyncio.run(_read_github_sources(remote, remaining)))
        except (httpx2.HTTPError, TimeoutError, ValidationError, UnicodeError) as exc:
            raise ArkiveError(f"public GitHub skill fetch failed ({type(exc).__name__})") from None
    return directories
