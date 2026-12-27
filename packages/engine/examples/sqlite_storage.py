"""Example SQLite TaskStorage adapter for local development and tests.

WARNING: This adapter is a reference example for offline experiments and test
suites, not a production multi-tenant database deployment.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import RLock
from typing import Self

from classification_engine.storage import (
    CommitConflictError,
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


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    import dspy

    from classification_engine._contracts import ClassificationTarget, Dataset
    from classification_engine._persistence import Repository
    from classification_engine.tasks import RunRecord, load_task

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
