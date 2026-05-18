"""Three-signal viability predictor for NER cascades.

A dataset is predicted viable for LLM cascading if ALL three conditions hold:
  1. Small-model F1 >= 0.64
  2. (Large F1 - Small F1) < 0.085
  3. Normalized vocabulary entropy H_norm < 4.0
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional

# Default thresholds from the paper
DEFAULT_F1_MIN = 0.64
DEFAULT_GAP_MAX = 0.085
DEFAULT_ENTROPY_MAX = 4.0


def compute_vocabulary_entropy(texts: List[str]) -> float:
    """Compute normalized vocabulary entropy of entity surface forms.

    H_norm = H(tokens) / log2(|V|) where H is Shannon entropy over
    token frequencies and |V| is vocabulary size.

    Args:
        texts: List of entity surface form strings.

    Returns:
        Normalized vocabulary entropy. Lower means more predictable entities.
    """
    if not texts:
        return 0.0

    # Tokenize by whitespace and lowercase
    token_counts: Counter = Counter()
    for text in texts:
        tokens = text.lower().split()
        token_counts.update(tokens)

    total = sum(token_counts.values())
    vocab_size = len(token_counts)

    if vocab_size <= 1:
        return 0.0

    # Shannon entropy
    entropy = 0.0
    for count in token_counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)

    # Normalize by log2(vocab_size)
    h_norm = entropy / math.log2(vocab_size)
    return h_norm


def predict_viability(
    small_f1: float,
    large_f1: float,
    entity_texts: Optional[List[str]] = None,
    h_norm: Optional[float] = None,
    f1_min: float = DEFAULT_F1_MIN,
    gap_max: float = DEFAULT_GAP_MAX,
    entropy_max: float = DEFAULT_ENTROPY_MAX,
) -> dict:
    """Predict whether a dataset is viable for LLM cascading.

    Args:
        small_f1: Micro-F1 of the small model on this dataset.
        large_f1: Micro-F1 of the large model on this dataset.
        entity_texts: List of entity surface forms for entropy computation.
            Required if h_norm is not provided.
        h_norm: Pre-computed normalized vocabulary entropy. If None, will be
            computed from entity_texts.
        f1_min: Minimum small-model F1 threshold.
        gap_max: Maximum allowed F1 gap (large - small).
        entropy_max: Maximum normalized vocabulary entropy.

    Returns:
        Dict with keys: viable (bool), signals (dict of 3 signal values),
        and thresholds (dict of 3 threshold values).
    """
    if h_norm is None:
        if entity_texts is None:
            raise ValueError("Either entity_texts or h_norm must be provided")
        h_norm = compute_vocabulary_entropy(entity_texts)

    gap = large_f1 - small_f1

    signal_1 = small_f1 >= f1_min
    signal_2 = gap < gap_max
    signal_3 = h_norm < entropy_max

    viable = signal_1 and signal_2 and signal_3

    return {
        "viable": viable,
        "signals": {
            "small_f1": small_f1,
            "f1_gap": gap,
            "h_norm": h_norm,
        },
        "passes": {
            "signal_1_f1_min": signal_1,
            "signal_2_gap_max": signal_2,
            "signal_3_entropy_max": signal_3,
        },
        "thresholds": {
            "f1_min": f1_min,
            "gap_max": gap_max,
            "entropy_max": entropy_max,
        },
    }
