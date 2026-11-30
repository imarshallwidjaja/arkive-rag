"""Startup copy of one snapshot object, pinned by its SHA-256, into a local directory.

The object store is a narrow protocol, so this module makes no network call itself and the
composition root (`remote`) decides which client, credentials and timeouts reach the store.
A published file is named by its digest and holds exactly the pinned bytes; whether those
bytes are a valid snapshot is decided by `TopicSnapshot.open` when the catalog opens it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

from arkive_rag.models import ArkiveError

logger = logging.getLogger(__name__)

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
HASH_CHUNK_BYTES = 1024 * 1024
PARTIAL_PREFIX = ".arkive-download-"
PARTIAL_SUFFIX = ".partial"


class SnapshotFetchError(ArkiveError):
    """The pinned snapshot could not be fetched, or the fetched bytes are not the pinned ones."""


@dataclass(frozen=True)
class SnapshotPin:
    """Which object to fetch, the digest its bytes must have, and the most bytes to accept."""

    key: str
    sha256: str
    max_bytes: int

    def __post_init__(self) -> None:
        if not self.key:
            raise ArkiveError("snapshot object key must not be empty")
        if not SHA256_PATTERN.fullmatch(self.sha256):
            raise ArkiveError("snapshot sha256 must be 64 lowercase hexadecimal characters")
        if self.max_bytes <= 0:
            raise ArkiveError("snapshot byte limit must be a positive number of bytes")

    @property
    def file_name(self) -> str:
        return f"{self.sha256}.arkive.db"


@dataclass(frozen=True)
class ObjectStream:
    """An open object: the length its store declares and its bytes in order."""

    declared_bytes: int
    chunks: Iterator[bytes]


class ObjectStore(Protocol):
    def stream(self, key: str) -> AbstractContextManager[ObjectStream]:
        """Open `key` for reading; raise `SnapshotFetchError` when the store refuses or fails."""
        ...


def prepare_pinned_snapshot(pin: SnapshotPin, store: ObjectStore, directory: Path) -> Path:
    """The path of a file in `directory` holding exactly the pinned bytes.

    A file already published there is hashed again and reused only when it still matches, with
    no call to the store. Otherwise the object is streamed into a private temporary file in the
    same directory, checked against the declared length, the byte limit and the digest, and
    renamed into place. Any failure leaves no new file behind. One process at a time may use a
    directory: leftover partial downloads from an earlier crash are removed.
    """
    if not directory.is_dir():
        raise SnapshotFetchError("the snapshot directory does not exist")
    for stale in directory.glob(f"{PARTIAL_PREFIX}*{PARTIAL_SUFFIX}"):
        stale.unlink()
    target = directory / pin.file_name
    if target.is_file() and not target.is_symlink():
        if _file_matches(target, pin):
            logger.info("snapshot %s: reusing the verified local copy", pin.sha256)
            return target
        logger.warning("snapshot %s: local copy fails its digest check; fetching again", pin.sha256)
        target.unlink()
    elif target.exists() or target.is_symlink():
        raise SnapshotFetchError(
            f"{pin.file_name} in the snapshot directory exists and is not a regular file"
        )
    _download(pin, store, target)
    logger.info("snapshot %s: fetched and verified", pin.sha256)
    return target


def _file_matches(path: Path, pin: SnapshotPin) -> bool:
    if path.stat().st_size > pin.max_bytes:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest() == pin.sha256


def _download(pin: SnapshotPin, store: ObjectStore, target: Path) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=PARTIAL_PREFIX, suffix=PARTIAL_SUFFIX
    )
    partial = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as file:
            _copy_verified(pin, store, file)
            file.flush()
            os.fsync(file.fileno())
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    directory_fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _copy_verified(pin: SnapshotPin, store: ObjectStore, file: BinaryIO) -> None:
    digest = hashlib.sha256()
    received = 0
    with store.stream(pin.key) as stream:
        if stream.declared_bytes > pin.max_bytes:
            raise SnapshotFetchError(
                f"snapshot object declares {stream.declared_bytes} bytes, above the limit of"
                f" {pin.max_bytes}"
            )
        for chunk in stream.chunks:
            received += len(chunk)
            if received > pin.max_bytes:
                raise SnapshotFetchError(
                    f"snapshot object sent more than the limit of {pin.max_bytes} bytes"
                )
            digest.update(chunk)
            file.write(chunk)
    if received != stream.declared_bytes:
        raise SnapshotFetchError(
            f"snapshot transfer ended after {received} of {stream.declared_bytes} declared bytes"
        )
    if digest.hexdigest() != pin.sha256:
        raise SnapshotFetchError(
            f"snapshot object has sha256 {digest.hexdigest()}, not the pinned {pin.sha256}"
        )
