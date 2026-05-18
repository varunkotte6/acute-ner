"""Main routing harness for ACUTE-NER cascades.

Usage:
    python -m acute.harness \
        --small gemma-3-4b-it \
        --large gemma-3-12b-it \
        --dataset PRODUCT \
        --pilot 200 \
        --threshold 1.0 \
        --k 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from acute.semantic_entropy import compute_semantic_entropy, majority_vote
from acute.normalizers import entity_set_normalize
from acute.eval.metrics import micro_f1, exact_match
from acute.routers import EntropyRouter


def load_dataset(dataset_path: str) -> List[dict]:
    """Load a JSONL dataset.

    Args:
        dataset_path: Path to a .jsonl file.

    Returns:
        List of example dicts.
    """
    examples = []
    with open(dataset_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def build_ner_prompt(text: str, prompt_template: Optional[str] = None) -> str:
    """Build the NER extraction prompt for a given text.

    Args:
        text: Input text to extract entities from.
        prompt_template: Optional template string with {text} placeholder.

    Returns:
        Formatted prompt string.
    """
    if prompt_template is None:
        prompt_template = (
            "Extract all named entities from the following text. "
            "Return a JSON list of objects with 'text' and 'type' keys.\n"
            "Only return valid JSON. If no entities, return [].\n\n"
            "Text: {text}\n\n"
            "Entities:"
        )
    return prompt_template.format(text=text)


def parse_model_output(output: str) -> List[dict]:
    """Parse JSON entity list from model output.

    Handles common formatting issues (markdown code blocks, trailing text).

    Args:
        output: Raw model output string.

    Returns:
        List of entity dicts, or empty list on parse failure.
    """
    output = output.strip()

    # Strip markdown code blocks
    if output.startswith("```json"):
        output = output[7:]
    elif output.startswith("```"):
        output = output[3:]
    if output.endswith("```"):
        output = output[:-3]

    output = output.strip()

    # Try to find JSON array
    start = output.find("[")
    end = output.rfind("]")
    if start != -1 and end != -1:
        output = output[start : end + 1]

    try:
        entities = json.loads(output)
        if isinstance(entities, list):
            # Validate each entity has required keys
            valid = []
            for ent in entities:
                if isinstance(ent, dict) and "text" in ent and "type" in ent:
                    valid.append({"text": str(ent["text"]), "type": str(ent["type"])})
            return valid
    except (json.JSONDecodeError, ValueError):
        pass

    return []


class LLMBackend:
    """Abstract LLM backend for inference."""

    def __init__(self, model_name: str, backend: str = "vllm"):
        self.model_name = model_name
        self.backend = backend
        self._model = None

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        n: int = 1,
    ) -> List[str]:
        """Generate n completions for a prompt.

        Args:
            prompt: Input prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            n: Number of completions.

        Returns:
            List of n output strings.
        """
        if self.backend == "vllm":
            return self._generate_vllm(prompt, temperature, max_tokens, n)
        elif self.backend == "mock":
            return self._generate_mock(prompt, temperature, max_tokens, n)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _generate_vllm(
        self, prompt: str, temperature: float, max_tokens: int, n: int
    ) -> List[str]:
        """Generate using vLLM."""
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError(
                "vLLM is required for inference. Install with: pip install vllm"
            )

        if self._model is None:
            self._model = LLM(model=self.model_name, dtype="float16")

        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
        )
        outputs = self._model.generate([prompt], params)
        return [out.text for out in outputs[0].outputs]

    def _generate_mock(
        self, prompt: str, temperature: float, max_tokens: int, n: int
    ) -> List[str]:
        """Mock generation for testing without GPUs."""
        return ['[]'] * n


def run_cascade(
    small_model: LLMBackend,
    large_model: LLMBackend,
    examples: List[dict],
    threshold: float = 1.0,
    k_samples: int = 5,
    temperature: float = 0.8,
    prompt_template: Optional[str] = None,
    verbose: bool = False,
) -> Dict:
    """Run the entropy-based NER cascade on a dataset.

    Args:
        small_model: Small LLM backend.
        large_model: Large LLM backend.
        examples: Dataset examples with 'text' and 'entities' keys.
        threshold: Entropy threshold tau.
        k_samples: Number of samples K from small model.
        temperature: Sampling temperature for small model.
        prompt_template: NER prompt template.
        verbose: Print progress details.

    Returns:
        Dict with results: f1, exact_match, escalation_rate, per-example details.
    """
    router = EntropyRouter(threshold=threshold)

    gold_entities = []
    pred_entities = []
    entropies = []
    escalated = []
    timings = []

    for i, example in enumerate(tqdm(examples, desc="Cascade", disable=not verbose)):
        text = example["text"]
        gold = example.get("entities", [])
        gold_entities.append(gold)

        prompt = build_ner_prompt(text, prompt_template)

        # Sample K outputs from small model
        t0 = time.time()
        small_outputs = small_model.generate(
            prompt, temperature=temperature, n=k_samples
        )
        small_time = time.time() - t0

        # Parse entity sets
        entity_sets = [parse_model_output(out) for out in small_outputs]

        # Compute semantic entropy
        h_sem = compute_semantic_entropy(entity_sets)
        entropies.append(h_sem)

        # Route decision
        if router.should_escalate(entity_sets):
            # Escalate to large model (greedy)
            t0 = time.time()
            large_outputs = large_model.generate(prompt, temperature=0.0, n=1)
            large_time = time.time() - t0
            pred = parse_model_output(large_outputs[0])
            escalated.append(True)
            timings.append(small_time + large_time)
        else:
            # Use majority vote from small model
            pred = majority_vote(entity_sets)
            escalated.append(False)
            timings.append(small_time)

        pred_entities.append(pred)

    # Compute metrics
    metrics = micro_f1(gold_entities, pred_entities)
    em = exact_match(gold_entities, pred_entities)
    escalation_rate = sum(escalated) / len(escalated) if escalated else 0.0
    avg_time = np.mean(timings) if timings else 0.0

    # Estimate speedup vs all-large
    # Approximate: small model is ~K_ratio faster than large model
    # This is a rough estimate; actual speedup depends on model sizes
    small_only_fraction = 1.0 - escalation_rate

    results = {
        "micro_f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "exact_match": em,
        "escalation_rate": escalation_rate,
        "threshold": threshold,
        "k_samples": k_samples,
        "temperature": temperature,
        "n_examples": len(examples),
        "mean_entropy": float(np.mean(entropies)),
        "avg_time_per_example": avg_time,
    }

    return results


def optimize_threshold(
    small_model: LLMBackend,
    large_model: LLMBackend,
    pilot_examples: List[dict],
    k_samples: int = 5,
    temperature: float = 0.8,
    target_escalation: float = 0.25,
    prompt_template: Optional[str] = None,
) -> float:
    """Optimize threshold tau on a pilot set.

    Finds the threshold that achieves approximately target_escalation rate.

    Args:
        small_model: Small LLM backend.
        large_model: Large LLM backend.
        pilot_examples: Pilot/validation examples.
        k_samples: Number of samples K.
        temperature: Sampling temperature.
        target_escalation: Desired escalation rate.
        prompt_template: NER prompt template.

    Returns:
        Optimized threshold tau.
    """
    entropies = []

    for example in tqdm(pilot_examples, desc="Pilot sweep"):
        prompt = build_ner_prompt(example["text"], prompt_template)
        outputs = small_model.generate(prompt, temperature=temperature, n=k_samples)
        entity_sets = [parse_model_output(out) for out in outputs]
        h_sem = compute_semantic_entropy(entity_sets)
        entropies.append(h_sem)

    # Set threshold at (1 - target_escalation) percentile
    entropies = np.array(entropies)
    tau = float(np.percentile(entropies, 100 * (1 - target_escalation)))

    return tau


def main():
    """CLI entrypoint for the ACUTE harness."""
    parser = argparse.ArgumentParser(
        description="ACUTE-NER: Entropy-based LLM cascade for Named Entity Recognition"
    )
    parser.add_argument(
        "--small",
        type=str,
        required=True,
        help="Small model name/path (e.g., google/gemma-3-4b-it)",
    )
    parser.add_argument(
        "--large",
        type=str,
        required=True,
        help="Large model name/path (e.g., google/gemma-3-12b-it)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name (e.g., PRODUCT) or path to JSONL file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Entropy threshold tau. If not set, auto-optimizes on pilot.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of samples K from small model (default: 5)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature for small model (default: 0.8)",
    )
    parser.add_argument(
        "--pilot",
        type=int,
        default=200,
        help="Number of pilot examples for threshold optimization (default: 200)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm",
        choices=["vllm", "mock"],
        help="Inference backend (default: vllm)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress",
    )

    args = parser.parse_args()

    # Resolve dataset path
    if os.path.isfile(args.dataset):
        dataset_path = args.dataset
    else:
        # Look in data/new_datasets/<name>/
        base_dir = Path(__file__).parent.parent / "data" / "new_datasets"
        dataset_path = str(base_dir / args.dataset / f"{args.split}.jsonl")
        if not os.path.isfile(dataset_path):
            # Try public datasets
            dataset_path = str(
                Path(__file__).parent.parent / "data" / args.dataset / f"{args.split}.jsonl"
            )

    if not os.path.isfile(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading dataset: {dataset_path}")
    examples = load_dataset(dataset_path)
    print(f"Loaded {len(examples)} examples")

    # Initialize models
    small_model = LLMBackend(args.small, backend=args.backend)
    large_model = LLMBackend(args.large, backend=args.backend)

    # Optimize threshold if not provided
    if args.threshold is None:
        print(f"Optimizing threshold on {args.pilot} pilot examples...")
        pilot = examples[: args.pilot]
        threshold = optimize_threshold(
            small_model, large_model, pilot,
            k_samples=args.k, temperature=args.temperature,
        )
        print(f"Optimal threshold: {threshold:.4f}")
    else:
        threshold = args.threshold

    # Run cascade
    print(f"\nRunning cascade (tau={threshold:.4f}, K={args.k}, T={args.temperature})")
    results = run_cascade(
        small_model, large_model, examples,
        threshold=threshold,
        k_samples=args.k,
        temperature=args.temperature,
        verbose=args.verbose,
    )

    # Print results
    print("\n" + "=" * 60)
    print("ACUTE-NER Cascade Results")
    print("=" * 60)
    print(f"  Small model:      {args.small}")
    print(f"  Large model:      {args.large}")
    print(f"  Dataset:          {args.dataset}")
    print(f"  N examples:       {results['n_examples']}")
    print(f"  Threshold (tau):  {results['threshold']:.4f}")
    print(f"  K samples:        {results['k_samples']}")
    print(f"  Temperature:      {results['temperature']}")
    print("-" * 60)
    print(f"  Micro-F1:         {results['micro_f1']:.4f}")
    print(f"  Exact Match:      {results['exact_match']:.4f}")
    print(f"  Escalation Rate:  {results['escalation_rate']:.4f}")
    print(f"  Mean Entropy:     {results['mean_entropy']:.4f}")
    print("=" * 60)

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    return results


if __name__ == "__main__":
    main()
