"""Entity-set semantic entropy estimator.

Implements Equation 1 from the ACUTE paper:
  H_sem = -sum(|c|/K * log2(|c|/K))

where c ranges over clusters formed by normalizing and grouping entity sets.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Set, Tuple


def normalize_entity_set(entities: List[dict]) -> frozenset:
    """Normalize an entity set to a canonical form for clustering.

    Each entity is represented as (lowercase_text, type) and the entire
    set is converted to a frozenset for hashable comparison.

    Args:
        entities: List of entity dicts with 'text' and 'type' keys.

    Returns:
        A frozenset of (text_lower, entity_type) tuples.
    """
    normalized = set()
    for ent in entities:
        text = ent.get("text", "").strip().lower()
        etype = ent.get("type", "O").upper()
        if text:
            normalized.add((text, etype))
    return frozenset(normalized)


def cluster_entity_sets(
    entity_sets: List[List[dict]],
) -> List[frozenset]:
    """Cluster entity sets by exact equality after normalization.

    Args:
        entity_sets: K sampled entity sets from the model.

    Returns:
        List of unique normalized entity sets (cluster representatives).
    """
    normalized = [normalize_entity_set(es) for es in entity_sets]
    return normalized


def compute_semantic_entropy(entity_sets: List[List[dict]]) -> float:
    """Compute entity-set semantic entropy (Equation 1).

    Given K sampled entity sets, normalize each, cluster by exact equality,
    and compute:
        H_sem = -sum(|c|/K * log2(|c|/K))

    Args:
        entity_sets: K sampled entity set predictions, each a list of
            entity dicts with 'text' and 'type' keys.

    Returns:
        Semantic entropy value. 0.0 means perfect agreement across samples.
    """
    if not entity_sets:
        return 0.0

    K = len(entity_sets)
    normalized = [normalize_entity_set(es) for es in entity_sets]

    # Count occurrences of each unique normalized set
    counts = Counter(normalized)

    entropy = 0.0
    for cluster_set, count in counts.items():
        p = count / K
        if p > 0:
            entropy -= p * math.log2(p)

    return entropy


def majority_vote(entity_sets: List[List[dict]]) -> List[dict]:
    """Return the most common entity set from K samples.

    Ties are broken by first occurrence.

    Args:
        entity_sets: K sampled entity set predictions.

    Returns:
        The entity set (unnormalized) that appears most frequently.
    """
    if not entity_sets:
        return []

    normalized = [normalize_entity_set(es) for es in entity_sets]
    counts = Counter(normalized)
    most_common_norm = counts.most_common(1)[0][0]

    # Return the first raw entity set matching the most common normalization
    for es, norm in zip(entity_sets, normalized):
        if norm == most_common_norm:
            return es

    return entity_sets[0]
