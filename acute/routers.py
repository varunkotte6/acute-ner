"""Plug-point router implementations for ACUTE-NER cascades.

Each router decides whether a query should be answered by the small model
or escalated to the large model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from acute.semantic_entropy import compute_semantic_entropy


class BaseRouter(ABC):
    """Abstract base class for routing decisions."""

    @abstractmethod
    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        """Decide whether to escalate to the large model.

        Args:
            entity_sets: K sampled entity sets from the small model.

        Returns:
            True if the query should be routed to the large model.
        """
        ...


class EntropyRouter(BaseRouter):
    """Route based on entity-set semantic entropy threshold.

    This is the default router used in the ACUTE paper.
    """

    def __init__(self, threshold: float = 1.0):
        """Initialize with entropy threshold tau.

        Args:
            threshold: Entropy threshold. Queries with H_sem > threshold
                are escalated to the large model.
        """
        self.threshold = threshold

    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        """Escalate if semantic entropy exceeds threshold."""
        h_sem = compute_semantic_entropy(entity_sets)
        return h_sem > self.threshold


class AlwaysSmallRouter(BaseRouter):
    """Never escalate - always use the small model. Baseline."""

    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        return False


class AlwaysLargeRouter(BaseRouter):
    """Always escalate - always use the large model. Baseline."""

    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        return True


class OracleRouter(BaseRouter):
    """Oracle router that escalates only when the small model is wrong.

    Requires ground truth entities to be passed as 'gold_entities' kwarg.
    Used as an upper bound for routing performance.
    """

    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        """Escalate if majority vote disagrees with gold."""
        from acute.semantic_entropy import majority_vote
        from acute.normalizers import entity_set_normalize

        gold = kwargs.get("gold_entities", [])
        predicted = majority_vote(entity_sets)

        gold_norm = entity_set_normalize(gold)
        pred_norm = entity_set_normalize(predicted)

        return gold_norm != pred_norm


class ConfidenceRouter(BaseRouter):
    """Route based on agreement ratio among K samples.

    Escalates if the fraction of samples agreeing with the majority
    is below a confidence threshold.
    """

    def __init__(self, confidence_threshold: float = 0.6):
        """Initialize with confidence threshold.

        Args:
            confidence_threshold: Minimum fraction of samples that must
                agree with the majority to avoid escalation.
        """
        self.confidence_threshold = confidence_threshold

    def should_escalate(self, entity_sets: List[List[dict]], **kwargs) -> bool:
        """Escalate if majority agreement is below threshold."""
        from collections import Counter
        from acute.semantic_entropy import normalize_entity_set

        if not entity_sets:
            return True

        K = len(entity_sets)
        normalized = [normalize_entity_set(es) for es in entity_sets]
        counts = Counter(normalized)
        max_count = counts.most_common(1)[0][1]
        agreement = max_count / K

        return agreement < self.confidence_threshold
