"""Single-use cancellation and root publication for offline Plans."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from .._persistence import Repository
from .._runtime import ExecutionContext, ExecutionControl


@contextmanager
def offline_execution(control: ExecutionControl | None) -> Iterator[ExecutionContext | None]:
    if control is None:
        yield None
        return

    # Offline publications have no model bindings or managed run events. In particular,
    # losing a CAS acknowledgement must not announce a failed run to an observer.
    context = ExecutionContext(control=control, mode="evaluate")
    try:
        context.check()
        yield context
    except Exception as exc:
        # Close the local control but preserve the original exception (including
        # CommitUnconfirmed and its recovery identity) instead of wrapping it.
        context.fail(exc)
        raise
    else:
        # Also adjudicates cancellation for no-op returns that didn't need a CAS.
        context.finish()


def stage(context: ExecutionContext | None, repo: Repository, value: object) -> str:
    if context is not None:
        context.check()
    return repo.put(value)


def publish(
    context: ExecutionContext | None, repo: Repository, revision: int, commit_id: str
) -> None:
    if context is not None:
        context.prepare_success()
    repo.commit(revision, commit_id=commit_id, run_id=context.run_id if context else None)
