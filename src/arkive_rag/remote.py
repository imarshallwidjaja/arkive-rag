"""`arkive-rag-remote`: one digest-pinned snapshot from S3-compatible storage, served over
authenticated streamable HTTP.

Configuration comes from the process environment only; unlike `arkive-rag`, this entry point
never reads a `.env` file. The snapshot is fetched and opened before the listener starts, so a
missing, oversized, altered or invalid object stops the process instead of serving anything.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import stat
import sys
import tempfile
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from arkive_rag.cli import query_embedder_for
from arkive_rag.models import ArkiveError, SnapshotIntegrityError
from arkive_rag.pinned_snapshot import (
    SHA256_PATTERN,
    ObjectStore,
    ObjectStream,
    SnapshotFetchError,
    SnapshotPin,
    prepare_pinned_snapshot,
)
from arkive_rag.server import TopicCatalog, create_mcp_server
from arkive_rag.skill_sources import GitHubSkill, remote_skill_sources

logger = logging.getLogger(__name__)

HEALTH_PATH = "/healthz"
MCP_PATH = "/mcp"
LISTEN_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
MIN_TOKEN_CHARS = 32
DEFAULT_SNAPSHOT_MAX_BYTES = 1024**3
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
APPLICATION_LOGGER = "arkive_rag"


@dataclass(frozen=True)
class RequestLimits:
    """The resource envelope of one server process: the largest request body it reads and how
    many authenticated requests it handles at once. Requests beyond either get 413 or 503."""

    max_request_bytes: int = 1024 * 1024
    max_in_flight: int = 8


DEFAULT_LIMITS = RequestLimits()


_ORIGIN_NETLOC = re.compile(r"(?P<host>[a-z0-9.-]+|\[[0-9a-f:.]+\])(?::(?P<port>[0-9]{1,5}))?")


def _https_origin(name: str, url: str, example: str) -> str:
    """The canonical `host[:port]` of `url`, which must name an https:// origin and nothing
    else: the host lowercased and the port as a plain number, omitted when it is the default
    443, as HTTP clients write the Host and Origin headers. The value is never echoed back,
    because a malformed one may hold credentials."""
    refusal = ArkiveError(
        f"{name} must be an https:// origin such as {example}: a host and optional port,"
        " with no credentials, path, query or fragment"
    )
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        raise refusal from None
    shape = _ORIGIN_NETLOC.fullmatch(parts.netloc.lower())
    port = int(shape["port"]) if shape and shape["port"] else None
    if (
        parts.scheme != "https"
        or shape is None
        or (port is not None and not 1 <= port <= 65_535)
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise refusal
    host = shape["host"]
    return host if port in (None, 443) else f"{host}:{port}"


@dataclass(frozen=True)
class PublicOrigin:
    """The HTTPS origin clients reach the server at; its host is the only Host accepted."""

    netloc: str

    @classmethod
    def parse(cls, url: str) -> PublicOrigin:
        return cls(_https_origin("ARKIVE_PUBLIC_URL", url, "https://arkive.example.com"))

    @property
    def origin(self) -> str:
        return f"https://{self.netloc}"


@dataclass(frozen=True)
class S3Location:
    """Where the snapshot object lives and the credentials that read it. `endpoint` is an
    https:// origin with no credentials, path or query."""

    endpoint: str
    region: str
    bucket: str
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    addressing_style: str = "virtual"


@dataclass(frozen=True)
class RemoteSettings:
    token: str = field(repr=False)
    public_origin: PublicOrigin
    storage: S3Location
    pin: SnapshotPin
    snapshot_dir: Path | None
    port: int
    skill_urls: tuple[GitHubSkill, ...] = ()

    @classmethod
    def from_environ(cls, env: Mapping[str, str]) -> RemoteSettings:
        def required(name: str) -> str:
            value = env.get(name, "").strip()
            if not value:
                raise ArkiveError(f"{name} is required")
            return value

        token = env.get("ARKIVE_MCP_TOKEN", "")
        if len(token) < MIN_TOKEN_CHARS or not all("!" <= c <= "~" for c in token):
            raise ArkiveError(
                f"ARKIVE_MCP_TOKEN must be at least {MIN_TOKEN_CHARS} printable ASCII characters"
                " with no spaces"
            )
        endpoint = _https_origin(
            "ARKIVE_S3_ENDPOINT", required("ARKIVE_S3_ENDPOINT"), "https://storage.example.com"
        )
        addressing_style = env.get("ARKIVE_S3_ADDRESSING_STYLE", "virtual").strip()
        if addressing_style not in ("virtual", "path"):
            raise ArkiveError("ARKIVE_S3_ADDRESSING_STYLE must be virtual or path")
        sha256 = required("ARKIVE_SNAPSHOT_SHA256")
        if not SHA256_PATTERN.fullmatch(sha256):
            raise ArkiveError("ARKIVE_SNAPSHOT_SHA256 must be 64 lowercase hexadecimal characters")
        snapshot_dir = env.get("ARKIVE_SNAPSHOT_DIR", "").strip()
        return cls(
            token=token,
            public_origin=PublicOrigin.parse(required("ARKIVE_PUBLIC_URL")),
            storage=S3Location(
                endpoint=f"https://{endpoint}",
                region=required("ARKIVE_S3_REGION"),
                bucket=required("ARKIVE_S3_BUCKET"),
                access_key_id=required("ARKIVE_S3_ACCESS_KEY_ID"),
                secret_access_key=required("ARKIVE_S3_SECRET_ACCESS_KEY"),
                addressing_style=addressing_style,
            ),
            pin=SnapshotPin(
                key=required("ARKIVE_S3_KEY"),
                sha256=sha256,
                max_bytes=_integer(env, "ARKIVE_SNAPSHOT_MAX_BYTES", DEFAULT_SNAPSHOT_MAX_BYTES),
            ),
            snapshot_dir=Path(snapshot_dir) if snapshot_dir else None,
            port=_integer(env, "PORT", DEFAULT_PORT, maximum=65_535),
            skill_urls=remote_skill_sources(env.get("ARKIVE_SKILL_URLS", "[]")),
        )


_WHOLE_NUMBER = re.compile(r"[0-9]{1,18}")


def _integer(env: Mapping[str, str], name: str, default: int, maximum: int | None = None) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    value = int(raw) if _WHOLE_NUMBER.fullmatch(raw) else None
    if value is None or value < 1 or (maximum is not None and value > maximum):
        bound = f" no larger than {maximum}" if maximum is not None else ""
        raise ArkiveError(f"{name} must be a positive whole number{bound}")
    return value


class BearerGate:
    """Pure ASGI gate in front of the whole MCP application.

    Exactly one `Authorization: Bearer <token>` header must match before the request reaches
    the application, so a rejected request is answered without its body being read. Only
    `GET /healthz` is open, and it says nothing but that the process is serving. At most
    `max_in_flight` authenticated requests run at once; the next is refused with 503.
    """

    def __init__(self, app: ASGIApp, token: str, max_in_flight: int) -> None:
        self._app = app
        self._token = token.encode("ascii")
        self._max_in_flight = max_in_flight
        self._in_flight = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["method"] == "GET" and scope["path"] == HEALTH_PATH:
            await PlainTextResponse("ok", headers={"cache-control": "no-store"})(
                scope, receive, send
            )
            return
        if not self._authorized(scope["headers"]):
            response = PlainTextResponse(
                "unauthorized", status_code=401, headers={"www-authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return
        if self._in_flight >= self._max_in_flight:
            await PlainTextResponse("busy", status_code=503, headers={"retry-after": "1"})(
                scope, receive, send
            )
            return
        self._in_flight += 1
        try:
            await self._app(scope, receive, send)
        finally:
            self._in_flight -= 1

    def _authorized(self, headers: list[tuple[bytes, bytes]]) -> bool:
        values = [value for name, value in headers if name == b"authorization"]
        if len(values) != 1:
            return False
        scheme, _, credentials = values[0].partition(b" ")
        if scheme.lower() != b"bearer":
            return False
        return hmac.compare_digest(credentials, self._token)


def remote_app(
    server: MCPServer, public_origin: PublicOrigin, token: str, limits: RequestLimits
) -> ASGIApp:
    """The served application: stateless JSON-response MCP at `/mcp` that accepts only the
    public Host and Origin, behind the bearer gate."""
    mcp_app = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        json_response=True,
        stateless_http=True,
        max_request_body_size=limits.max_request_bytes,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[public_origin.netloc],
            allowed_origins=[public_origin.origin],
        ),
    )
    # `/mcp/` gets 404. Starlette would otherwise redirect it to `/mcp` with a Location built
    # from the request's Host header, before the transport's Host check runs.
    mcp_app.router.redirect_slashes = False

    async def without_event_stream(scope: Scope, receive: Receive, send: Send) -> None:
        # A stateless server never sends unprompted messages, and an idle GET event stream
        # would hold an in-flight slot open indefinitely.
        if scope["type"] == "http" and scope["method"] == "GET" and scope["path"] == MCP_PATH:
            response = PlainTextResponse(
                "method not allowed", status_code=405, headers={"allow": "POST"}
            )
            await response(scope, receive, send)
            return
        await mcp_app(scope, receive, send)

    return BearerGate(without_event_stream, token, limits.max_in_flight)


class S3ObjectStore:
    """`ObjectStore` over one S3-compatible bucket through botocore."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def connect(cls, location: S3Location) -> S3ObjectStore:
        """A client that uses only the given endpoint and keys: AWS profiles, shared config
        and credential files, and instance roles are never consulted."""
        try:
            import botocore.session
            from botocore.config import Config
        except ImportError as exc:
            raise ArkiveError(
                "arkive-rag-remote needs the remote extra: install arkive-rag[remote]"
            ) from exc
        from botocore.exceptions import BotoCoreError

        session = botocore.session.Session(
            session_vars={
                "profile": (None, None, None, None),
                "config_file": (None, None, os.devnull, None),
                "credentials_file": (None, None, os.devnull, None),
            }
        )
        try:
            client = session.create_client(
                "s3",
                endpoint_url=location.endpoint,
                region_name=location.region,
                aws_access_key_id=location.access_key_id,
                aws_secret_access_key=location.secret_access_key,
                config=Config(
                    connect_timeout=10,
                    read_timeout=60,
                    retries={"mode": "standard", "max_attempts": 3},
                    s3={"addressing_style": location.addressing_style},
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                ),
            )
        except (BotoCoreError, ValueError) as exc:
            raise ArkiveError(
                "cannot set up the storage client from ARKIVE_S3_ENDPOINT and ARKIVE_S3_REGION"
                f" ({type(exc).__name__})"
            ) from None
        return cls(client, location.bucket)

    @contextmanager
    def stream(self, key: str) -> Iterator[ObjectStream]:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
        except (BotoCoreError, ClientError) as exc:
            raise SnapshotFetchError(
                f"cannot read the snapshot object: {_storage_failure(exc)}"
            ) from None
        body = response["Body"]
        try:
            yield ObjectStream(int(response["ContentLength"]), _body_chunks(body))
        finally:
            body.close()


def _body_chunks(body: Any) -> Iterator[bytes]:
    from botocore.exceptions import BotoCoreError

    try:
        yield from body.iter_chunks(DOWNLOAD_CHUNK_BYTES)
    except BotoCoreError as exc:
        raise SnapshotFetchError(f"snapshot transfer failed: {_storage_failure(exc)}") from None


# Storage error codes reported by name; any other code is reported by HTTP status only.
_STORAGE_ERROR_CODES = {
    "NoSuchKey": "the object does not exist",
    "NoSuchBucket": "the bucket does not exist",
    "AccessDenied": "the credentials may not read the object",
    "InvalidAccessKeyId": "the access key is not recognised",
    "SignatureDoesNotMatch": "the secret key does not match the access key",
}


def _storage_failure(exc: Exception) -> str:
    """A fixed description of a botocore failure. Its own message is never used: it can quote
    the endpoint, the request or text chosen by the storage service."""
    from botocore.exceptions import (
        ClientError,
        ConnectionError,
        ConnectTimeoutError,
        ReadTimeoutError,
        SSLError,
    )

    if isinstance(exc, ClientError):
        error = exc.response.get("Error", {})
        code = error.get("Code")
        if code in _STORAGE_ERROR_CODES:
            return f"{_STORAGE_ERROR_CODES[code]} ({code})"
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if isinstance(status, int):
            return f"the storage service refused the request with HTTP status {status}"
        return "the storage service refused the request"
    if isinstance(exc, SSLError):
        return "the TLS connection to the storage endpoint failed"
    if isinstance(exc, (ConnectTimeoutError, ReadTimeoutError)):
        return "the storage endpoint timed out"
    if isinstance(exc, ConnectionError):
        return "the storage endpoint cannot be reached"
    return f"storage client error ({type(exc).__name__})"


type ServerRunner = Callable[[ASGIApp, int], None]


def serve_remote(
    settings: RemoteSettings,
    store: ObjectStore,
    run_server: ServerRunner,
    limits: RequestLimits = DEFAULT_LIMITS,
) -> None:
    """Fetch and open the pinned snapshot, then hand the application to `run_server`.

    `run_server` is called only once the catalog is open, and the catalog closes when it
    returns. Without `ARKIVE_SNAPSHOT_DIR` the snapshot lives in a private temporary directory
    removed on exit. On Linux, once the catalog is open, the kernel is advised that the page
    cache the download or digest check left behind is no longer needed.
    """
    with _snapshot_directory(settings.snapshot_dir) as directory:
        path = prepare_pinned_snapshot(settings.pin, store, directory)
        sha256 = settings.pin.sha256
        with _snapshot_descriptor(path, sha256) as descriptor, TopicCatalog([path]) as catalog:
            if descriptor is not None:
                _advise_page_cache_unneeded(descriptor, path, sha256)
            # The catalog never changes while serving, so there is nothing to subscribe to.
            server = create_mcp_server(
                catalog,
                query_embedder_for(catalog.snapshots),
                change_notifications=False,
                skill_sources=settings.skill_urls,
            )
            app = remote_app(server, settings.public_origin, settings.token, limits)
            run_server(app, settings.port)


@contextmanager
def _snapshot_directory(configured: Path | None) -> Iterator[Path]:
    if configured is not None:
        yield configured
        return
    with tempfile.TemporaryDirectory(prefix="arkive-snapshot-") as directory:
        yield Path(directory)


@contextmanager
def _snapshot_descriptor(path: Path, sha256: str) -> Iterator[int | None]:
    """A read-only descriptor of the published snapshot when page cache advice is available
    (Linux, with `os.posix_fadvise` and `POSIX_FADV_DONTNEED`), else None.

    It is opened before the catalog and closed after it: closing any descriptor of a file
    drops every POSIX lock this process holds on it, including the read locks of SQLite's
    connection to the same file. `O_NONBLOCK` keeps this open from blocking when a FIFO has
    been swapped in under the name.
    """
    if not (
        sys.platform == "linux"
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_DONTNEED")
    ):
        yield None
        return
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        logger.warning("snapshot %s: no page cache advice: %s", sha256, exc.strerror)
        yield None
        return
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _advise_page_cache_unneeded(descriptor: int, path: Path, sha256: str) -> None:
    """Advise the kernel that the cached pages of the open snapshot are no longer needed.

    Downloading or rehashing the file reads all of it, and a container's memory limit counts
    those cached pages. The kernel may drop them or keep some; nothing checks which. Only a
    regular file with no other name, still named by `path`, is advised, so the advice never
    reaches another file. A failure is logged and serving goes on unchanged.
    """
    try:
        opened = os.fstat(descriptor)
        named = os.stat(path, follow_symlinks=False)
        if not (
            stat.S_ISREG(opened.st_mode)
            and opened.st_nlink == 1
            and os.path.samestat(opened, named)
        ):
            logger.warning(
                "snapshot %s: no page cache advice: the file has other links or was replaced",
                sha256,
            )
            return
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError as exc:
        logger.warning("snapshot %s: no page cache advice: %s", sha256, exc.strerror)
        return
    logger.info("snapshot %s: advised the kernel that its cached pages are not needed", sha256)


def run_uvicorn(app: ASGIApp, port: int) -> None:
    import uvicorn

    logger.info("serving on port %d", port)
    # No access log: request lines would record paths and any query a client sends. No log
    # config: uvicorn's records go to the root handler that `main` installs.
    # Forwarded headers are not trusted; nothing here depends on the client address.
    uvicorn.run(
        app,
        host=LISTEN_HOST,
        port=port,
        lifespan="on",
        access_log=False,
        log_config=None,
        proxy_headers=False,
        server_header=False,
    )


class WithholdDependencyMessages(logging.Filter):
    """Passes `arkive_rag` records unchanged and replaces every other record of WARNING or
    above with its logger, level and exception type; lower dependency records are dropped.

    Dependencies log caller input: the MCP SDK records tool error text and rejected Host and
    Origin values, and exception messages can quote URLs, headers or request content.
    """

    def filter(self, record: logging.LogRecord) -> bool | logging.LogRecord:
        if record.name == APPLICATION_LOGGER or record.name.startswith(f"{APPLICATION_LOGGER}."):
            return True
        if record.levelno < logging.WARNING:
            return False
        exception = record.exc_info[1] if record.exc_info else record.msg
        kind = f" ({type(exception).__name__})" if isinstance(exception, BaseException) else ""
        return logging.makeLogRecord(
            {
                "name": record.name,
                "levelno": record.levelno,
                "levelname": record.levelname,
                "msg": f"message withheld{kind}",
                "created": record.created,
            }
        )


def remote_log_handler(stream: TextIO) -> logging.Handler:
    """The one log handler of `arkive-rag-remote`, writing to `stream`."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    handler.addFilter(WithholdDependencyMessages())
    return handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, handlers=[remote_log_handler(sys.stderr)], force=True)
    logging.captureWarnings(True)
    try:
        settings = RemoteSettings.from_environ(os.environ)
        serve_remote(settings, S3ObjectStore.connect(settings.storage), run_uvicorn)
    except SnapshotIntegrityError:
        # Its message quotes the local path and values read from the snapshot's own tables.
        print(
            "error: the pinned object is not a snapshot this Arkive version can serve; run"
            " `arkive-rag inspect` on a copy for details, or rebuild it and pin the new digest",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    except ArkiveError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as exc:
        # A traceback could quote settings, URLs or request content.
        print(f"error: stopped by an unexpected {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
