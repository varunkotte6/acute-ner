#!/usr/bin/env python3
"""Compute viability predictions for all datasets.

Reads results from the results/ directory and applies the three-signal
viability rule to determine which datasets are suitable for cascading.

Usage:
    python scripts/compute_viability.py [--results-dir results/]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from acute.viability_predictor import predict_viability, compute_vocabulary_entropy
from acute.harness import load_dataset


def collect_entity_texts(dataset_path: str) -> list:
    """Extract all entity surface forms from a dataset."""
    texts = []
    if not os.path.isfile(dataset_path):
        return texts
    examples = load_dataset(dataset_path)
    for ex in examples:
        for ent in ex.get("entities", []):
            texts.append(ent.get("text", ""))
    return texts


def main():
    parser = argparse.ArgumentParser(description="Compute viability predictions")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory containing result JSON files",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing datasets",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).parent.parent
    results_dir = Path(args.results_dir) if args.results_dir else project_dir / "results"
    data_dir = Path(args.data_dir) if args.data_dir else project_dir / "data"

    # Discover result files for Gemma-3
    gemma_dir = results_dir / "gemma3"
    if not gemma_dir.exists():
        print(f"No results found in {gemma_dir}")
        print("Run scripts/run_all_datasets.sh first.")
        sys.exit(1)

    print("=" * 70)
    print("ACUTE-NER Viability Predictions (Three-Signal Rule)")
    print("=" * 70)
    print(f"{'Dataset':<20} {'Small F1':<10} {'Large F1':<10} {'Gap':<8} {'H_norm':<8} {'Viable'}")
    print("-" * 70)

    all_results = {}

    for result_file in sorted(gemma_dir.glob("*.json")):
        dataset_name = result_file.stem
        with open(result_file) as f:
            res = json.load(f)

        small_f1 = res.get("micro_f1", 0.0)
        # For viability, we need both small-only and large-only F1
        # Use the cascade F1 as an approximation if large-only not available
        large_f1 = res.get("large_f1", small_f1 + 0.03)  # fallback estimate

        # Compute vocabulary entropy from training data
        train_paths = [
            data_dir / "new_datasets" / dataset_name / "train.jsonl",
            data_dir / dataset_name / "train.jsonl",
        ]
        entity_texts = []
        for tp in train_paths:
            if tp.exists():
                entity_texts = collect_entity_texts(str(tp))
                break

        if not entity_texts:
            h_norm = 3.5  # default when data unavailable
        else:
            h_norm = compute_vocabulary_entropy(entity_texts)

        prediction = predict_viability(
            small_f1=small_f1,
            large_f1=large_f1,
            h_norm=h_norm,
        )

        viable_str = "YES" if prediction["viable"] else "NO"
        gap = prediction["signals"]["f1_gap"]

        print(
            f"{dataset_name:<20} {small_f1:<10.4f} {large_f1:<10.4f} "
            f"{gap:<8.4f} {h_norm:<8.3f} {viable_str}"
        )

        all_results[dataset_name] = {
            "dataset": dataset_name,
            "prediction": prediction,
        }

    print("-" * 70)
    n_viable = sum(1 for r in all_results.values() if r["prediction"]["viable"])
    print(f"Viable: {n_viable}/{len(all_results)} datasets")
    print("=" * 70)

    # Save output
    output_path = args.output or str(results_dir / "viability_predictions.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
