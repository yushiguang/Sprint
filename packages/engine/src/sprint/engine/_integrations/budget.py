"""Whole-batch admission at GEPA 0.1.4's proposal and selection boundaries."""

from __future__ import annotations

import random
from threading import Lock
from typing import Any, cast

from gepa.core.data_loader import ListDataLoader
from gepa.core.engine import GEPAEngine
from gepa.core.result import GEPAResult
from gepa.logging.experiment_tracker import ExperimentTracker
from gepa.proposer.merge import MergeProposer
from gepa.proposer.reflective_mutation.reflective_mutation import ReflectiveMutationProposer
from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
from gepa.strategies.candidate_selector import CurrentBestCandidateSelector, ParetoCandidateSelector
from gepa.strategies.component_selector import (
    AllReflectionComponentSelector,
    RoundRobinReflectionComponentSelector,
)
from gepa.strategies.proposal_sampling import SingleMutationSampling
from gepa.strategies.proposal_selection import AllImprovements

from .._contracts import GEPAConfig


class SearchBudget:
    """Reserve on the coordinator thread before DSPy fans a batch out to workers.

    GEPA counts the initial validation even when injected. Only use that offset
    to reconcile upstream metadata; all admission is in new sample units.
    """

    def __init__(self, limit: int, validation_size: int, *, reuse_seed: bool) -> None:
        self.limit = limit
        self.validation_size = validation_size
        self.offset = validation_size if reuse_seed else 0
        self.used = 0
        self.blocked: str | None = None
        self._lock = Lock()

    def admit(self, size: int, branch: str, *, check_only: bool = False) -> bool:
        with self._lock:
            if self.blocked is not None:
                return False
            if self.used + size > self.limit:
                self.blocked = branch
                return False
            if not check_only:
                self.used += size
            return True

    def reconcile(self, upstream_total: int) -> int:
        if upstream_total != self.used + self.offset:
            raise RuntimeError("GEPA metric count disagrees with admitted sample batches")
        return self.used


class _Sampling(SingleMutationSampling):
    def __init__(self, budget: SearchBudget) -> None:
        self.budget = budget

    def sample_tasks(self, state, candidate_selector, batch_sampler, trainset):
        # GEPA falls through to reflection if a scheduled merge returns None.
        if self.budget.blocked:
            return []
        tasks = super().sample_tasks(state, candidate_selector, batch_sampler, trainset)
        if not self.budget.admit(len(tasks[0].minibatch), "REFLECTION"):
            return []
        return tasks


class _Selection(AllImprovements):
    def __init__(self, budget: SearchBudget) -> None:
        self.budget = budget

    def select(self, proposals, state, acceptance_criterion):
        selected = super().select(proposals, state, acceptance_criterion)
        if selected and not self.budget.admit(len(selected) * self.budget.validation_size, "REFLECTION"):
            return []
        return selected


class _Merge(MergeProposer):
    def __init__(self, budget: SearchBudget, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.budget = budget

    def select_eval_subsample_for_merged_program(self, *args, **kwargs):
        ids = super().select_eval_subsample_for_merged_program(*args, **kwargs)
        return ids if self.budget.admit(len(ids), "MERGE") else []

    def propose(self, state):
        proposal = super().propose(state)
        # Unlike reflection, the engine admits a tie and bypasses the
        # selection strategy. A losing probe needs no full validation.
        if (
            proposal is not None
            and sum(proposal.subsample_scores_after or []) >= max(proposal.subsample_scores_before or [])
            and not self.budget.admit(self.budget.validation_size, "MERGE")
        ):
            return None
        return proposal


def run_gepa(
    config: GEPAConfig,
    *,
    budget: SearchBudget,
    adapter: Any,
    seed_candidate: dict[str, str],
    trainset: list[Any],
    valset: list[Any],
    callbacks: list[Any],
    stopper: Any,
    logger: Any,
) -> GEPAResult:
    """Wire the official engine directly: api.optimize hardcodes MergeProposer."""
    rng = random.Random(config.seed)
    validation = ListDataLoader(valset)
    tracker = ExperimentTracker()
    reflection = ReflectiveMutationProposer(
        logger=logger,
        experiment_tracker=tracker,
        callbacks=callbacks,
        trainset=trainset,
        adapter=adapter,
        candidate_selector=(
            ParetoCandidateSelector(rng=rng)
            if config.candidate_selection_strategy == "pareto"
            else CurrentBestCandidateSelector()
        ),
        module_selector=(
            RoundRobinReflectionComponentSelector()
            if config.component_selector == "round_robin"
            else AllReflectionComponentSelector()
        ),
        batch_sampler=EpochShuffledBatchSampler(config.reflection_minibatch_size, rng=rng),
        sampling_strategy=_Sampling(budget),
        perfect_score=1.0,
        skip_perfect_score=True,
    )

    def probe(batch, candidate):
        result = adapter.evaluate(batch, candidate, capture_traces=False)
        return result.outputs, result.scores, result.objective_scores

    merge = None
    if config.use_merge:
        merge = _Merge(
            budget,
            logger=logger,
            valset=validation,
            evaluator=probe,
            use_merge=True,
            max_merge_invocations=config.max_merge_invocations,
            rng=rng,
            callbacks=callbacks,
        )
    engine = GEPAEngine(
        adapter=adapter,
        run_dir=None,
        valset=validation,
        seed_candidate=seed_candidate,
        perfect_score=1.0,
        seed=config.seed,
        reflective_proposer=reflection,
        merge_proposer=merge,
        frontier_type=cast(Any, config.frontier_type),
        logger=logger,
        experiment_tracker=tracker,
        callbacks=callbacks,
        stop_callback=stopper,
        selection_strategy=_Selection(budget),
        # GEPA defaults to strict improvement, full validation and no cache.
    )
    with tracker:
        state = engine.run()
    budget.reconcile(state.total_num_evals)
    return GEPAResult.from_state(state, seed=config.seed)
