"""Text normalization utilities for NER outputs."""

from __future__ import annotations

from typing import List, Set, Tuple


def case_insensitive(text: str) -> str:
    """Normalize text to lowercase.

    Args:
        text: Input string.

    Returns:
        Lowercased string.
    """
    return text.lower()


def strip_whitespace(text: str) -> str:
    """Strip leading/trailing whitespace.

    Args:
        text: Input string.

    Returns:
        Stripped string.
    """
    return text.strip()


def entity_set_normalize(
    entities: List[dict],
) -> Set[Tuple[str, str]]:
    """Normalize an entity set to {(lower(span), type)} representation.

    Args:
        entities: List of entity dicts with 'text' and 'type' keys.

    Returns:
        Set of (lowercase_text, uppercase_type) tuples.
    """
    result = set()
    for ent in entities:
        text = strip_whitespace(case_insensitive(ent.get("text", "")))
        etype = ent.get("type", "O").upper()
        if text:
            result.add((text, etype))
    return result


def normalize_span(text: str) -> str:
    """Apply full span normalization: strip + lowercase.

    Args:
        text: Raw entity span text.

    Returns:
        Normalized span text.
    """
    return strip_whitespace(case_insensitive(text))
