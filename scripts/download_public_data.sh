#!/usr/bin/env bash
# Download and preprocess public NER datasets for ACUTE-NER evaluation.
# Converts each dataset into the unified JSONL format.
#
# Datasets:
#   - CoNLL-2003 (via HuggingFace datasets)
#   - OntoNotes 5.0 (requires LDC license - instructions provided)
#   - WNUT-17 (via HuggingFace datasets)
#   - FewNERD (via HuggingFace datasets)
#   - MultiCoNER v2 (via HuggingFace datasets)
#
# Usage: bash scripts/download_public_data.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${PROJECT_DIR}/data"

echo "=============================================="
echo "ACUTE-NER: Downloading public NER datasets"
echo "=============================================="

python3 - <<'PYTHON_SCRIPT'
import json
import os
import sys

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: 'datasets' library required. Install with: pip install datasets")
    sys.exit(1)

data_dir = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))

# Tag mappings for standard NER datasets
CONLL_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

def bio_to_entities(tokens, tags, tag_names):
    """Convert BIO-tagged token sequence to entity spans."""
    entities = []
    current_entity = None
    char_offset = 0

    for i, (token, tag_id) in enumerate(zip(tokens, tags)):
        if isinstance(tag_id, int):
            tag = tag_names[tag_id] if tag_id < len(tag_names) else "O"
        else:
            tag = tag_id

        if tag.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            etype = tag[2:]
            start = char_offset
            current_entity = {
                "text": token,
                "type": etype,
                "start": start,
                "end": start + len(token)
            }
        elif tag.startswith("I-") and current_entity:
            current_entity["text"] += " " + token
            current_entity["end"] = char_offset + len(token)
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None

        char_offset += len(token) + 1  # +1 for space

    if current_entity:
        entities.append(current_entity)

    return entities


def convert_dataset(name, hf_name, split_map, tag_names, tokens_key="tokens", tags_key="ner_tags"):
    """Download and convert a HuggingFace NER dataset."""
    out_dir = os.path.join(data_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n--- {name} ---")
    try:
        ds = load_dataset(hf_name, trust_remote_code=True)
    except Exception as e:
        print(f"  SKIP: Could not load {hf_name}: {e}")
        return

    for split_name, hf_split in split_map.items():
        if hf_split not in ds:
            print(f"  SKIP: split '{hf_split}' not in dataset")
            continue

        out_path = os.path.join(out_dir, f"{split_name}.jsonl")
        count = 0

        with open(out_path, "w") as f:
            for example in ds[hf_split]:
                tokens = example[tokens_key]
                tags = example[tags_key]
                text = " ".join(tokens)
                entities = bio_to_entities(tokens, tags, tag_names)

                record = {"text": text, "entities": entities}
                f.write(json.dumps(record) + "\n")
                count += 1

        print(f"  {split_name}: {count} examples -> {out_path}")


# CoNLL-2003
convert_dataset(
    "conll2003",
    "conll2003",
    {"train": "train", "test": "test"},
    CONLL_TAGS,
)

# WNUT-17
WNUT_TAGS = [
    "O", "B-corporation", "I-corporation", "B-creative-work", "I-creative-work",
    "B-group", "I-group", "B-location", "I-location", "B-person", "I-person",
    "B-product", "I-product",
]
convert_dataset(
    "wnut17",
    "wnut_17",
    {"train": "train", "test": "test"},
    WNUT_TAGS,
)

# FewNERD
try:
    convert_dataset(
        "fewnerd",
        "DFKI-SLT/few-nerd",
        {"train": "train", "test": "test"},
        [],  # FewNERD uses string tags directly
        tokens_key="tokens",
        tags_key="ner_tags",
    )
except Exception as e:
    print(f"  FewNERD: {e}")

print("\n==============================================")
print("Download complete. Check data/ directory.")
print("")
print("NOTE: OntoNotes 5.0 requires an LDC license.")
print("      Place processed files in data/ontonotes5/")
print("==============================================")
PYTHON_SCRIPT

echo "Done."
