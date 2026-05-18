"""Evaluation metrics for NER: micro/macro F1, exact-match, ECE."""

from __future__ import annotations

import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from acute.normalizers import entity_set_normalize


def _extract_tp_fp_fn(
    gold_entities: List[dict],
    pred_entities: List[dict],
) -> Tuple[int, int, int]:
    """Compute TP, FP, FN for a single example using set overlap.

    Entities are compared after normalization (lowercase, stripped).

    Args:
        gold_entities: Ground truth entity list.
        pred_entities: Predicted entity list.

    Returns:
        Tuple of (true_positives, false_positives, false_negatives).
    """
    gold_set = entity_set_normalize(gold_entities)
    pred_set = entity_set_normalize(pred_entities)

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    return tp, fp, fn


def micro_f1(
    gold_list: List[List[dict]],
    pred_list: List[List[dict]],
) -> Dict[str, float]:
    """Compute micro-averaged precision, recall, and F1.

    Args:
        gold_list: List of ground-truth entity sets per example.
        pred_list: List of predicted entity sets per example.

    Returns:
        Dict with 'precision', 'recall', 'f1' keys.
    """
    total_tp, total_fp, total_fn = 0, 0, 0

    for gold, pred in zip(gold_list, pred_list):
        tp, fp, fn = _extract_tp_fp_fn(gold, pred)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"precision": precision, "recall": recall, "f1": f1}


def macro_f1(
    gold_list: List[List[dict]],
    pred_list: List[List[dict]],
) -> Dict[str, float]:
    """Compute macro-averaged F1 across entity types.

    Args:
        gold_list: List of ground-truth entity sets per example.
        pred_list: List of predicted entity sets per example.

    Returns:
        Dict with per-type F1 and 'macro_f1'.
    """
    type_tp: Dict[str, int] = defaultdict(int)
    type_fp: Dict[str, int] = defaultdict(int)
    type_fn: Dict[str, int] = defaultdict(int)

    for gold, pred in zip(gold_list, pred_list):
        gold_set = entity_set_normalize(gold)
        pred_set = entity_set_normalize(pred)

        for text, etype in gold_set & pred_set:
            type_tp[etype] += 1
        for text, etype in pred_set - gold_set:
            type_fp[etype] += 1
        for text, etype in gold_set - pred_set:
            type_fn[etype] += 1

    all_types = set(type_tp) | set(type_fp) | set(type_fn)
    per_type = {}
    for etype in all_types:
        tp = type_tp[etype]
        fp = type_fp[etype]
        fn = type_fn[etype]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_type[etype] = f

    macro = np.mean(list(per_type.values())) if per_type else 0.0

    result = {"macro_f1": float(macro)}
    result.update({f"f1_{t}": v for t, v in sorted(per_type.items())})
    return result


def exact_match(
    gold_list: List[List[dict]],
    pred_list: List[List[dict]],
) -> float:
    """Compute exact-match accuracy: fraction of examples with perfect entity sets.

    Args:
        gold_list: List of ground-truth entity sets per example.
        pred_list: List of predicted entity sets per example.

    Returns:
        Exact-match accuracy in [0, 1].
    """
    if not gold_list:
        return 0.0

    correct = 0
    for gold, pred in zip(gold_list, pred_list):
        gold_set = entity_set_normalize(gold)
        pred_set = entity_set_normalize(pred)
        if gold_set == pred_set:
            correct += 1

    return correct / len(gold_list)


def expected_calibration_error(
    confidences: List[float],
    correct: List[bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        confidences: Predicted confidence for each example.
        correct: Whether each prediction is correct (exact match).
        n_bins: Number of bins for calibration.

    Returns:
        ECE value in [0, 1].
    """
    if not confidences:
        return 0.0

    confidences = np.array(confidences)
    correct = np.array(correct, dtype=float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(confidences)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)

        bin_size = mask.sum()
        if bin_size == 0:
            continue

        avg_confidence = confidences[mask].mean()
        avg_accuracy = correct[mask].mean()
        ece += (bin_size / total) * abs(avg_accuracy - avg_confidence)

    return float(ece)
