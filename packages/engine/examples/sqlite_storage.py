"""Example SQLite TaskStorage adapter for local development and tests.

WARNING: This adapter is a reference example for offline experiments and test
suites, not a production multi-tenant database deployment.
"""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Self

from sprint.engine.storage import (
    CommitConflictError,
    CursorError,
    ObjectNotFoundError,
    RevisionConflictError,
)

__all__ = ["SQLiteStorage"]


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


def _encode_task_list_cursor(after: str) -> str:
    payload = json.dumps(
        {"v": 2, "scope": "tasks", "after": after},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_task_list_cursor(cursor: str | None) -> str | None:
    if cursor is None:
        return None
    if type(cursor) is not str or not cursor:
        raise CursorError("Cursor must be a non-empty string")
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CursorError("Malformed task list cursor") from exc
    if type(data) is not dict or set(data.keys()) != {"v", "scope", "after"}:
        raise CursorError("Task list cursor has invalid structure")
    if data["v"] != 2 or data["scope"] != "tasks":
        raise CursorError("Task list cursor does not match scope or version")
    after = data["after"]
    if type(after) is not str or not after.strip():
        raise CursorError("Task list cursor 'after' must be a nonblank string")
    return after


class SQLiteStorage:
    """File- or memory-backed SQLite implementation of :class:`TaskStorage`.

    Uses ``BEGIN IMMEDIATE`` transactions to guarantee atomic compare-and-swap
    root commits, idempotent ``commit_id`` retries, immutable object writes,
    and strict per-task key isolation.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._lock = RLock()
        self._conn = sqlite3.connect(
            self._path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS roots (
                        task_id TEXT NOT NULL,
                        revision INTEGER NOT NULL,
                        expected_revision INTEGER NOT NULL,
                        commit_id TEXT NOT NULL,
                        data BLOB NOT NULL,
                        PRIMARY KEY (task_id, revision),
                        UNIQUE (task_id, commit_id)
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS objects (
                        task_id TEXT NOT NULL,
                        obj_key TEXT NOT NULL,
                        data BLOB NOT NULL,
                        PRIMARY KEY (task_id, obj_key)
                    )
                    """
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @property
    def path(self) -> str:
        return self._path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def read_root(
        self, task_id: str, *, revision: int | None = None
    ) -> tuple[int, bytes] | None:
        _require_nonblank("task_id", task_id)
        if revision is not None:
            _require_pos_int("revision", revision)
        with self._lock:
            if revision is None:
                row = self._conn.execute(
                    "SELECT revision, data FROM roots "
                    "WHERE task_id = ? ORDER BY revision DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT revision, data FROM roots WHERE task_id = ? AND revision = ?",
                    (task_id, revision),
                ).fetchone()
            if row is None:
                return None
            return int(row[0]), bytes(row[1])

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        _require_nonblank("task_id", task_id)
        _require_nonblank("key", key)
        _require_bytes("data", data)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT data FROM objects WHERE task_id = ? AND obj_key = ?",
                    (task_id, key),
                ).fetchone()
                if row is not None:
                    if bytes(row[0]) != data:
                        raise CommitConflictError(
                            task_id,
                            key,
                            f"Object {key!r} already exists in task {task_id!r} "
                            "with different content",
                        )
                    self._conn.execute("COMMIT")
                    return
                self._conn.execute(
                    "INSERT INTO objects (task_id, obj_key, data) VALUES (?, ?, ?)",
                    (task_id, key, sqlite3.Binary(data)),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def read_object(self, task_id: str, key: str) -> bytes:
        _require_nonblank("task_id", task_id)
        _require_nonblank("key", key)
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM objects WHERE task_id = ? AND obj_key = ?",
                (task_id, key),
            ).fetchone()
            if row is None:
                raise ObjectNotFoundError(task_id, key)
            return bytes(row[0])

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
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT revision, expected_revision, data FROM roots "
                    "WHERE task_id = ? AND commit_id = ?",
                    (task_id, commit_id),
                ).fetchone()
                if existing is not None:
                    committed_rev, orig_expected, orig_data = existing
                    if int(orig_expected) == expected_revision and bytes(orig_data) == data:
                        self._conn.execute("COMMIT")
                        return int(committed_rev)
                    raise CommitConflictError(
                        task_id,
                        commit_id,
                        (
                            f"Commit {commit_id!r} already exists for task {task_id!r} "
                            "with different revision or payload"
                        ),
                    )

                current_row = self._conn.execute(
                    "SELECT COALESCE(MAX(revision), 0) FROM roots WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                current_rev = int(current_row[0]) if current_row is not None else 0
                if current_rev != expected_revision:
                    raise RevisionConflictError(task_id, expected_revision, current_rev)

                new_rev = expected_revision + 1
                self._conn.execute(
                    "INSERT INTO roots (task_id, revision, expected_revision, commit_id, data) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (task_id, new_rev, expected_revision, commit_id, sqlite3.Binary(data)),
                )
                self._conn.execute("COMMIT")
                return new_rev
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        _require_nonblank("task_id", task_id)
        _require_nonblank("commit_id", commit_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT revision FROM roots WHERE task_id = ? AND commit_id = ?",
                (task_id, commit_id),
            ).fetchone()
            return int(row[0]) if row is not None else None

    def list_tasks(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> tuple[tuple[str, ...], str | None]:
        _require_pos_int("limit", limit)
        after = _decode_task_list_cursor(cursor)
        with self._lock:
            if after is None:
                rows = self._conn.execute(
                    "SELECT DISTINCT task_id FROM roots ORDER BY task_id ASC LIMIT ?",
                    (limit + 1,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT task_id FROM roots "
                    "WHERE task_id > ? ORDER BY task_id ASC LIMIT ?",
                    (after, limit + 1),
                ).fetchall()
        task_ids = [str(row[0]) for row in rows]
        page = tuple(task_ids[:limit])
        next_cursor = _encode_task_list_cursor(page[-1]) if len(task_ids) > limit else None
        return page, next_cursor


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    import dspy

    from sprint.engine._contracts import ClassificationTarget, Dataset
    from sprint.engine._persistence import Repository
    from sprint.engine.tasks import RunRecord, load_task

    with TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "tasks.db"
        with SQLiteStorage(db_path) as writer_storage:
            repo = Repository(writer_storage, "book-review")
            target = ClassificationTarget("completeness", ("A", "B", "C"))
            dataset = Dataset(
                train=[dspy.Example(sample_id="s1", review="Great read.", label="A").with_inputs("review")],
                validation=[dspy.Example(sample_id="v1", review="Needs context.", label="B").with_inputs("review")],
                version="v1",
            )
            repo.root["definition"] = repo.put({"targets": (target,)})
            repo.root["datasets"]["v1"] = repo.put(dataset)
            repo.root["runs"]["run-1"] = repo.put(
                RunRecord(run_id="run-1", mode="search", status="SUCCEEDED", dataset_version="v1")
            )
            rev = repo.commit(0, commit_id="create-book-review")
            assert rev == 1

        # Reopen in a fresh connection using only task_id (no LLM client needed).
        with SQLiteStorage(db_path) as reader_storage:
            task = load_task(reader_storage, "book-review")
            assert task.revision == 1
            assert task.datasets.get("v1").train[0].inputs().toDict() == {"review": "Great read."}
            assert task.runs.get("run-1").status == "SUCCEEDED"
            print(f"Verified SQLiteStorage round-trip at revision {task.revision}")
