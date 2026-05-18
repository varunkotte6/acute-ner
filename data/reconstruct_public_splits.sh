#!/usr/bin/env bash
# Reconstruct exact public dataset splits used in the ACUTE paper.
# This ensures reproducibility by downloading from canonical sources
# and applying the same preprocessing.
#
# Usage: bash data/reconstruct_public_splits.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Reconstructing public splits..."
echo "This script downloads and processes public NER datasets"
echo "to match the exact splits used in the ACUTE paper."
echo ""

# Use the download script for available datasets
bash "${PROJECT_DIR}/scripts/download_public_data.sh"

echo ""
echo "Public splits reconstructed. Verify checksums:"
echo ""

for f in "${SCRIPT_DIR}"/conll2003/*.jsonl "${SCRIPT_DIR}"/wnut17/*.jsonl; do
    if [ -f "$f" ]; then
        lines=$(wc -l < "$f")
        md5=$(md5sum "$f" | cut -d' ' -f1)
        echo "  ${f##*/data/}: ${lines} lines (md5: ${md5})"
    fi
done
