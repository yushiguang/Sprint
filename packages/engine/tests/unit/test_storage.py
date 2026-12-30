"""Unit tests for TaskStorage adapters, Repository CAS, commit recovery, and isolation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import dspy
import pytest

from sprint.engine._contracts import ClassificationTarget, Dataset
from sprint.engine._persistence import Repository, resolve_commit
from sprint.engine.storage import (
    CommitConflictError,
    CommitUnconfirmed,
    CursorError,
    ListableTaskStorage,
    MemoryTaskStorage,
    ObjectNotFoundError,
    RevisionConflictError,
    StorageCorruptionError,
    TaskNotFoundError,
    TaskStorage,
)
from sprint.engine.tasks import RunRecord, load_task


def _load_sqlite_storage_cls() -> type:
    example_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("sqlite_storage_example", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLiteStorage


SQLiteStorage = _load_sqlite_storage_cls()


@pytest.fixture(params=["memory", "sqlite_memory", "sqlite_file"])
def storage(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "memory":
        yield MemoryTaskStorage()
    elif request.param == "sqlite_memory":
        with SQLiteStorage(":memory:") as adapter:
            yield adapter
    else:
        with SQLiteStorage(tmp_path / "tasks.db") as adapter:
            yield adapter


def test_adapter_conforms_to_protocol(storage: TaskStorage) -> None:
    assert isinstance(storage, TaskStorage)
    assert isinstance(storage, ListableTaskStorage)
    assert storage.read_root("missing") is None
    assert storage.find_commit("missing", "c1") is None


def test_list_tasks_protocol_and_pagination(storage: TaskStorage) -> None:
    assert isinstance(storage, ListableTaskStorage)
    assert storage.list_tasks() == ((), None)

    # Uncommitted objects alone do not appear as tasks.
    storage.put_object("uncommitted-only", "k1", b"data")
    assert storage.list_tasks() == ((), None)

    for task_id in ("task-c", "task-a", "task-e", "task-b", "task-d"):
        repo = Repository(storage, task_id)
        repo.root["definition"] = repo.put({"id": task_id})
        repo.commit(0, commit_id=f"init-{task_id}")

    all_ids, next_cursor = storage.list_tasks()
    assert all_ids == ("task-a", "task-b", "task-c", "task-d", "task-e")
    assert next_cursor is None

    collected: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        page, cursor = storage.list_tasks(cursor=cursor, limit=2)
        collected.extend(page)
        pages += 1
        if cursor is None:
            break
    assert pages == 3
    assert collected == ["task-a", "task-b", "task-c", "task-d", "task-e"]

    with pytest.raises(CursorError):
        storage.list_tasks(cursor="not-a-valid-cursor")
    with pytest.raises(ValueError):
        storage.list_tasks(limit=0)


def test_raw_adapter_immutability_cas_and_task_isolation(storage: TaskStorage) -> None:
    # Immutable object write semantics
    storage.put_object("task-a", "k1", b"payload-1")
    storage.put_object("task-a", "k1", b"payload-1")  # idempotent
    assert storage.read_object("task-a", "k1") == b"payload-1"

    with pytest.raises(CommitConflictError):
        storage.put_object("task-a", "k1", b"different-payload")

    # Task isolation for objects
    with pytest.raises(ObjectNotFoundError):
        storage.read_object("task-b", "k1")

    # CAS root creation and updates
    assert storage.commit_root("task-a", expected_revision=0, commit_id="op-1", data=b"r1") == 1
    # Idempotent retry of same commit_id
    assert storage.commit_root("task-a", expected_revision=0, commit_id="op-1", data=b"r1") == 1
    assert storage.find_commit("task-a", "op-1") == 1

    # Conflicting retry of same commit_id with different payload or expected_revision
    with pytest.raises(CommitConflictError):
        storage.commit_root("task-a", expected_revision=0, commit_id="op-1", data=b"r1-bad")
    with pytest.raises(CommitConflictError):
        storage.commit_root("task-a", expected_revision=1, commit_id="op-1", data=b"r1")

    # Duplicate create fails with RevisionConflictError
    with pytest.raises(RevisionConflictError) as exc_info:
        storage.commit_root("task-a", expected_revision=0, commit_id="op-dup-create", data=b"r1")
    assert exc_info.value.expected_revision == 0
    assert exc_info.value.actual_revision == 1

    # Advance to rev 2 and verify historical reads remain intact
    assert storage.commit_root("task-a", expected_revision=1, commit_id="op-2", data=b"r2") == 2
    assert storage.read_root("task-a") == (2, b"r2")
    assert storage.read_root("task-a", revision=1) == (1, b"r1")
    assert storage.read_root("task-a", revision=2) == (2, b"r2")
    assert storage.read_root("task-a", revision=3) is None

    # Stale write cannot overwrite history
    with pytest.raises(RevisionConflictError):
        storage.commit_root("task-a", expected_revision=1, commit_id="op-stale", data=b"r2-stale")

    # Task B remains completely isolated
    assert storage.read_root("task-b") is None
    assert storage.find_commit("task-b", "op-1") is None


def test_repository_lifecycle_revision_pinning_and_uncommitted_isolation(
    storage: TaskStorage,
) -> None:
    repo = Repository(storage, "book-task")
    assert repo.revision == 0
    assert repo.root["active"] is None
    with pytest.raises(TaskNotFoundError):
        repo.view()

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    ds_v1 = Dataset(
        train=[dspy.Example(sample_id="s1", review="good", label="A").with_inputs("review")],
        validation=[dspy.Example(sample_id="v1", review="ambig", label="B").with_inputs("review")],
        version="v1",
    )
    def_ref = repo.put({"targets": (target,)})
    ds_ref = repo.put(ds_v1)
    assert repo.get(def_ref) == {"targets": (target,)}
    assert repo.get(ds_ref) == ds_v1

    repo.root["definition"] = def_ref
    repo.root["datasets"]["v1"] = ds_ref
    rev1 = repo.commit(0, commit_id="init")
    assert rev1 == 1
    assert repo.revision == 1

    view_v1 = repo.view()
    assert view_v1.revision == 1

    # Uncommitted mutations in repo.root must not leak into repo.view().
    run1_ref = repo.put(
        RunRecord(run_id="run-1", mode="search", status="RUNNING", dataset_version="v1")
    )
    repo.root["runs"]["run-1"] = run1_ref
    repo.root["active"] = "run-1"
    assert repo.view().active_run_id is None
    assert repo.view().runs.list().items == ()

    # Commit rev 2; old view_v1 stays pinned to rev 1 without drifting!
    rev2 = repo.commit(1, commit_id="reserve-run-1")
    assert rev2 == 2
    assert repo.revision == 2
    assert view_v1.revision == 1
    assert view_v1.active_run_id is None
    assert view_v1.runs.list().items == ()

    view_v2 = repo.view()
    assert view_v2.revision == 2
    assert view_v2.active_run_id == "run-1"
    assert view_v2.runs.get("run-1").status == "RUNNING"

    # Historical revision reload works via Repository(..., revision=1) and load_task(..., revision=1).
    hist_repo = Repository(storage, "book-task", revision=1)
    assert hist_repo.revision == 1
    assert hist_repo.view().runs.list().items == ()
    assert load_task(storage, "book-task", revision=1).runs.list().items == ()

    # Stale commit from hist_repo fails with RevisionConflictError.
    hist_repo.root["active"] = "late-run"
    with pytest.raises(RevisionConflictError):
        hist_repo.commit(1)


def test_repository_rejects_dangling_and_cross_task_refs_before_commit(
    storage: TaskStorage,
) -> None:
    repo_a = Repository(storage, "task-a")
    ref_a = repo_a.put({"secret": "a-only"})
    repo_a.root["definition"] = ref_a
    assert repo_a.commit(0) == 1

    # Missing ref in task-b rejected before commit_root
    repo_b = Repository(storage, "task-b")
    repo_b.root["definition"] = "obj:v2:" + "f" * 64
    with pytest.raises(ObjectNotFoundError):
        repo_b.commit(0)
    assert storage.read_root("task-b") is None

    # Cross-task ref from task-a cannot be referenced in task-b
    repo_b.root["definition"] = ref_a
    with pytest.raises(ObjectNotFoundError):
        repo_b.commit(0)

    # Even if raw bytes from task-a were copied into task-b under the same key,
    # envelope task_id verification rejects it as corruption!
    raw_a = storage.read_object("task-a", ref_a)
    storage.put_object("task-b", ref_a, raw_a)
    with pytest.raises(StorageCorruptionError):
        repo_b.commit(0)


class _FaultyCommitStorage:
    """Wrapper simulating lost commit confirmations, transient write errors, and outages."""

    def __init__(
        self,
        inner: TaskStorage,
        *,
        drop_after_commit: int = 0,
        fail_before_commit: int = 0,
        fail_find_commit: bool = False,
        corrupt_found_root: bool = False,
    ) -> None:
        self.inner = inner
        self.drop_after_commit = drop_after_commit
        self.fail_before_commit = fail_before_commit
        self.fail_find_commit = fail_find_commit
        self.corrupt_found_root = corrupt_found_root
        self.commit_calls = 0
        self.find_calls = 0

    def read_root(self, task_id: str, *, revision: int | None = None) -> tuple[int, bytes] | None:
        row = self.inner.read_root(task_id, revision=revision)
        if row is not None and self.corrupt_found_root and revision is not None:
            return row[0], row[1] + b" "
        return row

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        self.inner.put_object(task_id, key, data)

    def read_object(self, task_id: str, key: str) -> bytes:
        return self.inner.read_object(task_id, key)

    def commit_root(
        self,
        task_id: str,
        *,
        expected_revision: int,
        commit_id: str,
        data: bytes,
    ) -> int:
        self.commit_calls += 1
        if self.fail_before_commit > 0:
            self.fail_before_commit -= 1
            raise TimeoutError("transient timeout before write landed")
        rev = self.inner.commit_root(
            task_id,
            expected_revision=expected_revision,
            commit_id=commit_id,
            data=data,
        )
        if self.drop_after_commit > 0:
            self.drop_after_commit -= 1
            raise ConnectionError("acknowledgment lost after commit succeeded")
        return rev

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        self.find_calls += 1
        if self.fail_find_commit:
            raise ConnectionError("storage unreachable during find_commit")
        return self.inner.find_commit(task_id, commit_id)


def test_commit_recovery_after_lost_confirmation(storage: TaskStorage) -> None:
    faulty = _FaultyCommitStorage(storage, drop_after_commit=1)
    repo = Repository(faulty, "task-recover")
    repo.root["definition"] = repo.put({"v": 1})

    # Write succeeds on backend, ack is lost, recovery confirms via find_commit + byte match!
    rev = repo.commit(0, commit_id="c-lost-ack", run_id="run-1")
    assert rev == 1
    assert repo.revision == 1
    assert faulty.commit_calls == 1
    assert faulty.find_calls == 1
    assert load_task(storage, "task-recover").definition == {"v": 1}


def test_commit_recovery_retries_when_not_yet_committed(storage: TaskStorage) -> None:
    faulty = _FaultyCommitStorage(storage, fail_before_commit=1)
    repo = Repository(faulty, "task-retry")
    repo.root["definition"] = repo.put({"v": 2})

    rev = repo.commit(0, commit_id="c-retry-once", run_id="run-2")
    assert rev == 1
    assert faulty.commit_calls == 2
    assert faulty.find_calls == 1
    assert resolve_commit(storage, "task-retry", "c-retry-once") == 1


def test_commit_unconfirmed_when_storage_stays_unreachable(storage: TaskStorage) -> None:
    # Case 1: find_commit fails after lost ack -> raises CommitUnconfirmed (never fabricates success)
    faulty_ack = _FaultyCommitStorage(storage, drop_after_commit=1, fail_find_commit=True)
    repo = Repository(faulty_ack, "task-outage")
    repo.root["definition"] = repo.put({"v": 3})

    with pytest.raises(CommitUnconfirmed) as exc_info:
        repo.commit(0, commit_id="c-outage", run_id="run-3")
    assert exc_info.value.task_id == "task-outage"
    assert exc_info.value.commit_id == "c-outage"
    assert exc_info.value.run_id == "run-3"
    assert repo.revision == 0

    # After storage recovers, resolve_commit finds the committed revision cleanly!
    assert resolve_commit(storage, "task-outage", "c-outage") == 1

    # Case 2: persistent failure before commit exhausts retries -> CommitUnconfirmed
    faulty_down = _FaultyCommitStorage(storage, fail_before_commit=5)
    repo2 = Repository(faulty_down, "task-down")
    repo2.root["definition"] = repo2.put({"v": 4})
    with pytest.raises(CommitUnconfirmed) as exc_info2:
        repo2.commit(0, commit_id="c-down", run_id="run-4", max_recovery_retries=1)
    assert exc_info2.value.commit_id == "c-down"
    assert resolve_commit(storage, "task-down", "c-down") is None


def test_commit_recovery_detects_conflicting_bytes(storage: TaskStorage) -> None:
    faulty = _FaultyCommitStorage(storage, drop_after_commit=1, corrupt_found_root=True)
    repo = Repository(faulty, "task-mismatch")
    repo.root["definition"] = repo.put({"v": 5})

    with pytest.raises(CommitConflictError):
        repo.commit(0, commit_id="c-mismatch")


def test_sqlite_reopen_in_separate_connection_by_task_id_only(tmp_path: Path) -> None:
    db_path = tmp_path / "reopen.db"
    with SQLiteStorage(db_path) as writer:
        repo = Repository(writer, "book")
        ds = Dataset(
            train=[dspy.Example(sample_id="r1", review="ok", label="A").with_inputs("review")],
            validation=[dspy.Example(sample_id="r2", review="bad", label="C").with_inputs("review")],
            version="v1",
        )
        repo.root["definition"] = repo.put({"name": "book-completeness"})
        repo.root["datasets"]["v1"] = repo.put(ds)
        repo.root["runs"]["run-1"] = repo.put(
            RunRecord(run_id="run-1", mode="search", status="SUCCEEDED", dataset_version="v1")
        )
        assert repo.commit(0, commit_id="create") == 1

    # Brand new SQLiteStorage instance pointing to the same file, no shared Python objects.
    with SQLiteStorage(db_path) as reader:
        task = load_task(reader, "book")
        assert task.revision == 1
        assert task.definition == {"name": "book-completeness"}
        loaded_ds = task.datasets.get("v1")
        assert loaded_ds.train[0].inputs().toDict() == {"review": "ok"}
        assert task.runs.get("run-1").status == "SUCCEEDED"
