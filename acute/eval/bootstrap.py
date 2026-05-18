"""Paired bootstrap significance testing for NER evaluation.

Implements the paired bootstrap resampling test following:
    Koehn (2004), "Statistical Significance Tests for Machine Translation Evaluation"
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple

from acute.normalizers import entity_set_normalize
from acute.eval.metrics import micro_f1


def paired_bootstrap_test(
    gold_list: List[List[dict]],
    pred_a_list: List[List[dict]],
    pred_b_list: List[List[dict]],
    n_resamples: int = 10000,
    seed: int = 42,
    metric: str = "micro_f1",
) -> Dict[str, float]:
    """Paired bootstrap significance test between two NER systems.

    Tests whether system B is significantly better than system A.

    Args:
        gold_list: Ground truth entity sets.
        pred_a_list: System A predictions (baseline).
        pred_b_list: System B predictions (proposed system).
        n_resamples: Number of bootstrap resamples.
        seed: Random seed for reproducibility.
        metric: Metric to compare ('micro_f1' or 'exact_match').

    Returns:
        Dict with 'delta' (B - A), 'p_value', 'ci_lower', 'ci_upper',
        'significant_at_05', 'significant_at_01'.
    """
    rng = np.random.RandomState(seed)
    n = len(gold_list)

    def score_fn(gold, pred):
        if metric == "micro_f1":
            return micro_f1(gold, pred)["f1"]
        elif metric == "exact_match":
            correct = sum(
                entity_set_normalize(g) == entity_set_normalize(p)
                for g, p in zip(gold, pred)
            )
            return correct / len(gold) if gold else 0.0
        else:
            raise ValueError(f"Unknown metric: {metric}")

    # Observed difference
    score_a = score_fn(gold_list, pred_a_list)
    score_b = score_fn(gold_list, pred_b_list)
    observed_delta = score_b - score_a

    # Bootstrap resampling
    deltas = np.zeros(n_resamples)
    count_b_wins = 0

    for i in range(n_resamples):
        indices = rng.randint(0, n, size=n)
        boot_gold = [gold_list[j] for j in indices]
        boot_a = [pred_a_list[j] for j in indices]
        boot_b = [pred_b_list[j] for j in indices]

        sa = score_fn(boot_gold, boot_a)
        sb = score_fn(boot_gold, boot_b)
        deltas[i] = sb - sa

        if sb > sa:
            count_b_wins += 1

    # Two-sided p-value: fraction of times the sign flipped
    p_value = 1.0 - (count_b_wins / n_resamples)

    # 95% confidence interval for the delta
    ci_lower = float(np.percentile(deltas, 2.5))
    ci_upper = float(np.percentile(deltas, 97.5))

    return {
        "score_a": score_a,
        "score_b": score_b,
        "delta": observed_delta,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "significant_at_05": p_value < 0.05,
        "significant_at_01": p_value < 0.01,
        "n_resamples": n_resamples,
        "metric": metric,
    }


def bootstrap_confidence_interval(
    gold_list: List[List[dict]],
    pred_list: List[List[dict]],
    n_resamples: int = 10000,
    seed: int = 42,
    metric: str = "micro_f1",
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute bootstrap confidence interval for a single system.

    Args:
        gold_list: Ground truth entity sets.
        pred_list: Predicted entity sets.
        n_resamples: Number of bootstrap resamples.
        seed: Random seed.
        metric: Metric to evaluate.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        Dict with 'score', 'ci_lower', 'ci_upper', 'std'.
    """
    rng = np.random.RandomState(seed)
    n = len(gold_list)

    def score_fn(gold, pred):
        if metric == "micro_f1":
            return micro_f1(gold, pred)["f1"]
        elif metric == "exact_match":
            correct = sum(
                entity_set_normalize(g) == entity_set_normalize(p)
                for g, p in zip(gold, pred)
            )
            return correct / len(gold) if gold else 0.0
        else:
            raise ValueError(f"Unknown metric: {metric}")

    observed = score_fn(gold_list, pred_list)

    scores = np.zeros(n_resamples)
    for i in range(n_resamples):
        indices = rng.randint(0, n, size=n)
        boot_gold = [gold_list[j] for j in indices]
        boot_pred = [pred_list[j] for j in indices]
        scores[i] = score_fn(boot_gold, boot_pred)

    ci_lower = float(np.percentile(scores, 100 * alpha / 2))
    ci_upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))

    return {
        "score": observed,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std": float(np.std(scores)),
        "metric": metric,
        "alpha": alpha,
    }
