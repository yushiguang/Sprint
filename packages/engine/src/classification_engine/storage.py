"""Task storage protocol, persistence errors, and in-memory test adapter.

Business applications implement :class:`TaskStorage` to back
``OptimizationEngine`` tasks with their own database/object store and access
controls. The engine owns serialization, schema versioning, integrity checks,
and catalog indexing on top of this protocol.
"""

from __future__ import annotations

from threading import RLock
from typing import Protocol, runtime_checkable

__all__ = [
    "AccessDeniedError",
    "CommitConflictError",
    "CommitUnconfirmed",
    "CursorError",
    "MemoryTaskStorage",
    "ObjectNotFoundError",
    "RevisionConflictError",
    "SerializationError",
    "StorageCorruptionError",
    "StorageError",
    "TaskNotFoundError",
    "TaskStorage",
]


class StorageError(Exception):
    """Base error for task persistence, validation, and query failures."""


class TaskNotFoundError(StorageError, LookupError):
    """Raised when a task or requested task revision does not exist."""

    def __init__(
        self,
        task_id: str,
        *,
        revision: int | None = None,
        message: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.revision = revision
        if message is None:
            if revision is None:
                message = f"Task {task_id!r} not found"
            else:
                message = f"Task {task_id!r} at revision {revision} not found"
        super().__init__(message)


class ObjectNotFoundError(StorageError, LookupError):
    """Raised when an immutable object or catalog entry cannot be found."""

    def __init__(
        self,
        task_id: str,
        key: str,
        message: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.key = key
        super().__init__(message or f"Object {key!r} not found for task {task_id!r}")


class RevisionConflictError(StorageError):
    """Raised on compare-and-swap failure during ``commit_root``."""

    def __init__(
        self,
        task_id: str,
        expected_revision: int,
        actual_revision: int | None = None,
        message: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        if message is None:
            if actual_revision is None:
                message = (
                    f"Revision conflict for task {task_id!r}: "
                    f"expected revision {expected_revision}"
                )
            else:
                message = (
                    f"Revision conflict for task {task_id!r}: "
                    f"expected revision {expected_revision}, actual revision {actual_revision}"
                )
        super().__init__(message)


class CommitConflictError(StorageError):
    """Raised when an immutable object key or ``commit_id`` is reused with different data."""

    def __init__(
        self,
        task_id: str,
        identifier: str,
        message: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.identifier = identifier
        super().__init__(
            message or f"Conflicting immutable write for task {task_id!r}: {identifier!r}"
        )


class CommitUnconfirmed(StorageError):
    """Raised when a root commit could not be confirmed after transient storage failures.

    This is not a confirmed terminal failure: the commit may still have landed
    or be in flight. Callers should query ``resolve_commit`` after storage
    recovers before taking corrective action.
    """

    def __init__(
        self,
        task_id: str,
        commit_id: str,
        *,
        run_id: str | None = None,
        message: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.commit_id = commit_id
        self.run_id = run_id
        super().__init__(
            message
            or (
                f"Commit {commit_id!r} for task {task_id!r} could not be confirmed "
                f"(run_id={run_id!r})"
            )
        )


class StorageCorruptionError(StorageError):
    """Raised when stored bytes fail envelope, digest, schema, or allowlist validation."""


class SerializationError(StorageError, TypeError):
    """Raised when an object contains unsupported or disallowed types for persistence."""


class CursorError(StorageError, ValueError):
    """Raised when a pagination cursor is malformed or does not match the query context."""


class AccessDeniedError(StorageError, PermissionError):
    """Raised when a read attempts to dereference an unreachable or unauthorized reference."""


def _require_nonblank(name: str, value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")


def _require_nonneg_int(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_pos_int(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _require_bytes(name: str, value: bytes) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes")


@runtime_checkable
class TaskStorage(Protocol):
    """Low-level storage protocol implemented by business adapters.

    The engine encodes all domain structures, indices, and catalogs into
    versioned UTF-8 byte payloads. Adapters are responsible for:

    - Tenant and task isolation (keys from task A must never be readable from task B).
    - Immutable object writes (:meth:`put_object`): idempotent for identical
      ``(task_id, key, data)``; reject different bytes for an existing key with
      :class:`CommitConflictError` (or ``ValueError``).
    - Atomic compare-and-swap root commits (:meth:`commit_root`):
      ``expected_revision == 0`` creates a new task (rejecting duplicates).
      Re-submitting the same ``(task_id, commit_id)`` with identical
      ``expected_revision`` and ``data`` returns the originally committed
      revision; different ``expected_revision`` or ``data`` raises
      :class:`CommitConflictError`. Stale ``expected_revision`` raises
      :class:`RevisionConflictError`.
    - Commit lookup (:meth:`find_commit`) to recover from lost acknowledgments.
    """

    def read_root(
        self, task_id: str, *, revision: int | None = None
    ) -> tuple[int, bytes] | None:
        """Read the latest committed root (``revision=None``) or a specific revision.

        Returns ``(revision, data)`` or ``None`` if the task or revision does not exist.
        """
        ...

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        """Persist immutable ``data`` under ``(task_id, key)``.

        Re-putting identical ``data`` under the same ``(task_id, key)`` is a no-op.
        Re-putting different ``data`` under an existing ``(task_id, key)`` must raise
        :class:`CommitConflictError`.
        """
        ...

    def read_object(self, task_id: str, key: str) -> bytes:
        """Read immutable bytes stored under ``(task_id, key)``.

        Must enforce task isolation and raise :class:`ObjectNotFoundError` (or
        ``LookupError``) if missing.
        """
        ...

    def commit_root(
        self,
        task_id: str,
        *,
        expected_revision: int,
        commit_id: str,
        data: bytes,
    ) -> int:
        """Atomically append a new root revision when current revision equals ``expected_revision``.

        Returns the new revision number (``expected_revision + 1``), or the
        original revision number on an idempotent ``commit_id`` retry.
        """
        ...

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        """Return the committed revision number for ``(task_id, commit_id)``, or ``None``."""
        ...


class MemoryTaskStorage:
    """Thread-safe in-memory :class:`TaskStorage` adapter for tests and local experiments.

    Not intended for production durability. Enforces all protocol invariants:
    task isolation, immutable object writes, compare-and-swap root commits,
    historical revision reads, and idempotent ``commit_id`` retries.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        # task_id -> {revision: root_bytes}
        self._roots: dict[str, dict[int, bytes]] = {}
        # task_id -> {commit_id: (committed_revision, expected_revision, root_bytes)}
        self._commits: dict[str, dict[str, tuple[int, int, bytes]]] = {}
        # task_id -> {key: object_bytes}
        self._objects: dict[str, dict[str, bytes]] = {}

    def read_root(
        self, task_id: str, *, revision: int | None = None
    ) -> tuple[int, bytes] | None:
        _require_nonblank("task_id", task_id)
        if revision is not None:
            _require_pos_int("revision", revision)
        with self._lock:
            task_roots = self._roots.get(task_id)
            if not task_roots:
                return None
            if revision is None:
                latest = max(task_roots)
                return latest, task_roots[latest]
            data = task_roots.get(revision)
            if data is None:
                return None
            return revision, data

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        _require_nonblank("task_id", task_id)
        _require_nonblank("key", key)
        _require_bytes("data", data)
        with self._lock:
            bucket = self._objects.setdefault(task_id, {})
            existing = bucket.get(key)
            if existing is not None:
                if existing != data:
                    raise CommitConflictError(
                        task_id,
                        key,
                        f"Object {key!r} already exists in task {task_id!r} with different content",
                    )
                return
            bucket[key] = data

    def read_object(self, task_id: str, key: str) -> bytes:
        _require_nonblank("task_id", task_id)
        _require_nonblank("key", key)
        with self._lock:
            bucket = self._objects.get(task_id)
            if bucket is None or key not in bucket:
                raise ObjectNotFoundError(task_id, key)
            return bucket[key]

    def commit_root(
        self,
        task_id: str,
        *,
        expected_revision: int,
        commit_id: str,
        data: bytes,
    ) -> int:
        _require_nonblank("task_id", task_id)
        _require_nonneg_int("expected_revision", expected_revision)
        _require_nonblank("commit_id", commit_id)
        _require_bytes("data", data)
        with self._lock:
            task_commits = self._commits.setdefault(task_id, {})
            existing_commit = task_commits.get(commit_id)
            if existing_commit is not None:
                committed_rev, orig_expected, orig_data = existing_commit
                if orig_expected == expected_revision and orig_data == data:
                    return committed_rev
                raise CommitConflictError(
                    task_id,
                    commit_id,
                    (
                        f"Commit {commit_id!r} already exists for task {task_id!r} "
                        "with different revision or payload"
                    ),
                )

            task_roots = self._roots.setdefault(task_id, {})
            current_rev = max(task_roots, default=0)
            if current_rev != expected_revision:
                raise RevisionConflictError(task_id, expected_revision, current_rev)

            new_rev = expected_revision + 1
            task_roots[new_rev] = data
            task_commits[commit_id] = (new_rev, expected_revision, data)
            return new_rev

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        _require_nonblank("task_id", task_id)
        _require_nonblank("commit_id", commit_id)
        with self._lock:
            task_commits = self._commits.get(task_id)
            if not task_commits or commit_id not in task_commits:
                return None
            return task_commits[commit_id][0]
