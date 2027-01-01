"""Join parallel DSPy Evaluate results to GEPA's official validation events."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from threading import Lock
from typing import Any

import dspy
from dspy.utils.callback import BaseCallback

from ..results import PredictionRecord, SearchCandidate
from .callbacks import ExecutionErrorTracker


class ValidationCapture(BaseCallback):
    def __init__(
        self,
        validation: Sequence[dspy.Example],
        sample_ids: tuple[str, ...],
        errors: ExecutionErrorTracker,
        *,
        precomputed_seed_records: Sequence[PredictionRecord] | None = None,
        budget_exhausted: Callable[[], bool] | None = None,
    ) -> None:
        self._validation = tuple(validation)
        self._ids = sample_ids
        self._errors = errors
        self._budget_exhausted = budget_exhausted
        # GEPA lifecycle events and Evaluate start/end run on the compile
        # thread. Only the active batch and metric map cross into workers.
        self._lock = Lock()
        self._proposal = False
        self._active: str | None = None
        self._metrics: dict[int, tuple[Any, Any, Any, PredictionRecord]] = {}
        self._pending: list[tuple[Any, PredictionRecord]] = []
        self._records: dict[str, tuple[PredictionRecord, ...]] = {}
        self._seed_consumed = False
        self._precomputed_seed: tuple[PredictionRecord, ...] | None = (
            self._validate_precomputed_seed(precomputed_seed_records)
            if precomputed_seed_records is not None
            else None
        )

    def _validate_precomputed_seed(
        self, records: Sequence[PredictionRecord]
    ) -> tuple[PredictionRecord, ...]:
        if isinstance(records, (str, bytes)):
            raise TypeError("Validation capture: invalid precomputed seed records")
        by_id: dict[str, PredictionRecord] = {}
        for record in records:
            if not isinstance(record, PredictionRecord):
                raise TypeError("Validation capture: precomputed seed must contain PredictionRecord")
            if record.sample_id in by_id:
                raise ValueError(
                    f"Validation capture: duplicate precomputed seed sample_id {record.sample_id!r}"
                )
            score = float(record.score)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Validation capture: invalid precomputed seed score for {record.sample_id!r}"
                )
            by_id[record.sample_id] = replace(record, candidate_id="0", rationale=None)
        if set(by_id.keys()) != set(self._ids):
            raise ValueError("Validation capture: precomputed seed sample coverage mismatch")
        return tuple(by_id[sid] for sid in self._ids)

    def _aborted(self) -> bool:
        return (
            self._errors.has_error
            or self._errors.is_cancelled
            or (self._budget_exhausted is not None and self._budget_exhausted())
        )

    def _fail(self, reason: str) -> None:
        # Both upstream callback dispatchers can swallow exceptions.
        self._errors.record(
            ValueError(f"Validation capture: {reason}"), code="INTEGRATION", source="capture"
        )

    def on_evaluation_start(self, event: Mapping[str, Any]) -> None:
        # GEPA wraps proposal minibatches (including potentially full-size
        # merge probes) in evaluation events, not official full validations.
        self._proposal = True

    def on_evaluation_end(self, event: Mapping[str, Any]) -> None:
        self._proposal = False

    def on_evaluate_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        if self._proposal:
            return
        batch = instance.devset
        if len(batch) != len(self._ids) or any(
            actual is not expected for actual, expected in zip(batch, self._validation)
        ):
            return
        with self._lock:
            if self._active is not None or self._pending:
                self._fail("ambiguous full validation")
                return
            self._active = call_id

    def remember(
        self,
        gold: dspy.Example,
        pred: dspy.Prediction,
        metric: dspy.Prediction,
        record: PredictionRecord,
    ) -> None:
        with self._lock:
            if self._active is None or self._aborted():
                return
            # A retry may score the same sample twice. Only Evaluate's adopted
            # result is authoritative, never the first or last metric call.
            self._metrics[id(metric)] = (gold, pred, metric, replace(record, rationale=None))

    def on_evaluate_end(
        self, call_id: str, outputs: Any, exception: BaseException | None = None
    ) -> None:
        with self._lock:
            if call_id != self._active:
                return
            self._active = None
            metrics, self._metrics = self._metrics, {}
        if self._aborted():
            self._pending.clear()
            return
        pending = []
        try:
            if exception is not None:
                self._fail("failed DSPy evaluation")
                return
            for example, sid, row in zip(self._validation, self._ids, outputs.results, strict=True):
                gold, output, metric = row
                # bootstrap_trace returns (prediction, trace) for non-seed programs.
                pred = output[0] if isinstance(output, tuple) else output
                seen_gold, seen_pred, seen_metric, record = metrics[id(metric)]
                if (
                    gold is not example
                    or gold is not seen_gold
                    or pred is not seen_pred
                    or metric is not seen_metric
                    or gold.sample_id != sid
                    or record.sample_id != sid
                    or record.score != metric.score
                ):
                    self._fail("DSPy adopted result mismatch")
                    return
                pending.append((pred, record))
            self._pending = pending
        except Exception:  # noqa: BLE001 - dispatch swallows errors; never log raw results
            self._fail("missing or malformed DSPy adopted result")

    def on_valset_evaluated(self, event: Mapping[str, Any]) -> None:
        if self._aborted():
            self._pending.clear()
            return
        try:
            idx = event["candidate_idx"]
            cid = str(idx)
            n = len(self._ids)
            scores = event["scores_by_val_id"]
            outputs = event["outputs_by_val_id"]
            positions = set(range(n))
            if (
                type(idx) is not int
                or idx < 0
                or cid in self._records
                or event["num_examples_evaluated"] != n
                or event["total_valset_size"] != n
                or set(scores) != positions
                or (idx != 0 and outputs is None)
                or (outputs is not None and set(outputs) != positions)
            ):
                self._fail("invalid candidate or validation coverage")
                return
            if idx == 0 and self._precomputed_seed is not None:
                if self._seed_consumed or self._active is not None or self._pending:
                    self._fail("invalid precomputed seed validation state")
                    return
                for pos, record in enumerate(self._precomputed_seed):
                    if scores[pos] != record.score:
                        self._fail("GEPA precomputed seed score mismatch")
                        return
                if not math.isclose(event["average_score"], sum(scores.values()) / n):
                    self._fail("GEPA validation average mismatch")
                    return
                self._records[cid] = self._precomputed_seed
                self._seed_consumed = True
                return
            if len(self._pending) != n:
                self._fail("invalid candidate or validation coverage")
                return
            for pos, (pred, record) in enumerate(self._pending):
                if scores[pos] != record.score or (
                    outputs is not None and outputs[pos] is not pred
                ):
                    self._fail("GEPA validation output or score mismatch")
                    return
            if not math.isclose(event["average_score"], sum(scores.values()) / n):
                self._fail("GEPA validation average mismatch")
                return
            self._records[cid] = tuple(
                replace(record, candidate_id=cid) for _, record in self._pending
            )
        except Exception:  # noqa: BLE001 - dispatch swallows errors; never log raw results
            self._fail("malformed GEPA validation event")
        finally:
            self._pending.clear()

    def finish(
        self, candidates: Sequence[SearchCandidate]
    ) -> dict[str, tuple[PredictionRecord, ...]]:
        self._errors.raise_if_failed()
        if (
            self._active is not None
            or self._pending
            or self._records.keys() != {c.candidate_id for c in candidates}
        ):
            raise ValueError("Validation capture: incomplete candidate coverage")
        for candidate in candidates:
            records = self._records[candidate.candidate_id]
            scores = {r.sample_id: r.score for r in records}
            if (
                scores != candidate.validation_sample_scores
                or candidate.validation_score is None
                or not math.isclose(candidate.validation_score, sum(scores.values()) / len(records))
            ):
                raise ValueError("Validation capture: detailed result score mismatch")
        return self._records
