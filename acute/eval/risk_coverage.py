"""Risk-coverage curve computation for NER cascade evaluation.

The risk-coverage curve shows how error rate (risk) decreases as we
reduce coverage (fraction of examples handled by the small model)
by escalating uncertain queries.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple

from acute.normalizers import entity_set_normalize


def compute_risk_coverage(
    gold_list: List[List[dict]],
    pred_small_list: List[List[dict]],
    pred_large_list: List[List[dict]],
    entropies: List[float],
    n_thresholds: int = 100,
) -> Dict[str, np.ndarray]:
    """Compute risk-coverage curve for entropy-based routing.

    For each threshold tau, queries with entropy <= tau are handled by
    the small model; the rest go to the large model.

    Args:
        gold_list: Ground truth entity sets.
        pred_small_list: Small-model predictions.
        pred_large_list: Large-model predictions.
        entropies: Semantic entropy for each query.
        n_thresholds: Number of threshold points.

    Returns:
        Dict with arrays: 'coverage', 'risk', 'f1', 'thresholds'.
    """
    n = len(gold_list)
    entropies = np.array(entropies)

    # Pre-compute per-example correctness for small and large models
    small_correct = np.array([
        entity_set_normalize(g) == entity_set_normalize(p)
        for g, p in zip(gold_list, pred_small_list)
    ])
    large_correct = np.array([
        entity_set_normalize(g) == entity_set_normalize(p)
        for g, p in zip(gold_list, pred_large_list)
    ])

    thresholds = np.linspace(0, entropies.max() + 0.01, n_thresholds)
    coverages = []
    risks = []
    f1s = []

    for tau in thresholds:
        use_small = entropies <= tau
        coverage = use_small.sum() / n

        # Cascade: small model for low-entropy, large model for high-entropy
        correct = np.where(use_small, small_correct, large_correct)
        risk = 1.0 - correct.mean()

        coverages.append(coverage)
        risks.append(risk)

    return {
        "coverage": np.array(coverages),
        "risk": np.array(risks),
        "thresholds": thresholds,
    }


def compute_auc_risk_coverage(
    coverage: np.ndarray,
    risk: np.ndarray,
) -> float:
    """Compute Area Under the Risk-Coverage Curve (AURCC).

    Lower is better. Measures overall quality of the routing strategy.

    Args:
        coverage: Coverage values (fraction of examples using small model).
        risk: Risk values (error rate at each coverage level).

    Returns:
        AURCC value.
    """
    # Sort by coverage
    sorted_idx = np.argsort(coverage)
    c_sorted = coverage[sorted_idx]
    r_sorted = risk[sorted_idx]

    return float(np.trapz(r_sorted, c_sorted))


def optimal_threshold(
    gold_list: List[List[dict]],
    pred_small_list: List[List[dict]],
    pred_large_list: List[List[dict]],
    entropies: List[float],
    target_f1_loss: float = 0.01,
    n_thresholds: int = 200,
) -> Tuple[float, float, float]:
    """Find optimal threshold that maximizes coverage with bounded F1 loss.

    Args:
        gold_list: Ground truth entity sets.
        pred_small_list: Small model predictions.
        pred_large_list: Large model predictions.
        entropies: Semantic entropy per query.
        target_f1_loss: Maximum allowed F1 drop relative to all-large.
        n_thresholds: Number of thresholds to try.

    Returns:
        Tuple of (optimal_threshold, coverage_at_threshold, f1_at_threshold).
    """
    n = len(gold_list)
    entropies_arr = np.array(entropies)

    small_correct = np.array([
        entity_set_normalize(g) == entity_set_normalize(p)
        for g, p in zip(gold_list, pred_small_list)
    ])
    large_correct = np.array([
        entity_set_normalize(g) == entity_set_normalize(p)
        for g, p in zip(gold_list, pred_large_list)
    ])

    # All-large baseline exact-match
    large_em = large_correct.mean()

    thresholds = np.linspace(0, entropies_arr.max() + 0.01, n_thresholds)
    best_tau = 0.0
    best_coverage = 0.0
    best_em = large_em

    for tau in thresholds:
        use_small = entropies_arr <= tau
        coverage = use_small.sum() / n
        correct = np.where(use_small, small_correct, large_correct)
        em = correct.mean()

        if (large_em - em) <= target_f1_loss and coverage > best_coverage:
            best_tau = tau
            best_coverage = coverage
            best_em = em

    return float(best_tau), float(best_coverage), float(best_em)
