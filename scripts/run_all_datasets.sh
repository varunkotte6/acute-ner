#!/usr/bin/env bash
# Run ACUTE-NER cascade evaluation across all datasets.
# Usage: bash scripts/run_all_datasets.sh [--backend vllm|mock]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_DIR="${PROJECT_DIR}/results"
BACKEND="${1:-vllm}"

mkdir -p "${RESULTS_DIR}/gemma3" "${RESULTS_DIR}/mistral"

echo "=============================================="
echo "ACUTE-NER: Running all dataset evaluations"
echo "Backend: ${BACKEND}"
echo "=============================================="

# New e-commerce datasets
NEW_DATASETS=("PRODUCT" "BRAND" "MATERIAL")

# Public datasets (must be downloaded first)
PUBLIC_DATASETS=("conll2003" "ontonotes5" "wnut17" "fewnerd" "multiconer2")

# Gemma-3 pair
echo ""
echo ">>> Gemma-3 4B/12B cascade"
echo ""

for dataset in "${NEW_DATASETS[@]}"; do
    echo "--- ${dataset} ---"
    python -m acute.harness \
        --small google/gemma-3-4b-it \
        --large google/gemma-3-12b-it \
        --dataset "${dataset}" \
        --split test \
        --k 5 \
        --temperature 0.8 \
        --pilot 200 \
        --backend "${BACKEND}" \
        --output "${RESULTS_DIR}/gemma3/${dataset}.json" \
        --verbose
    echo ""
done

for dataset in "${PUBLIC_DATASETS[@]}"; do
    DPATH="${PROJECT_DIR}/data/${dataset}/test.jsonl"
    if [ -f "${DPATH}" ]; then
        echo "--- ${dataset} ---"
        python -m acute.harness \
            --small google/gemma-3-4b-it \
            --large google/gemma-3-12b-it \
            --dataset "${DPATH}" \
            --k 5 \
            --temperature 0.8 \
            --pilot 200 \
            --backend "${BACKEND}" \
            --output "${RESULTS_DIR}/gemma3/${dataset}.json" \
            --verbose
        echo ""
    else
        echo "SKIP: ${dataset} not found at ${DPATH}"
    fi
done

# Mistral pair
echo ""
echo ">>> Mistral 7B / Mixtral 8x7B cascade"
echo ""

for dataset in "${NEW_DATASETS[@]}"; do
    echo "--- ${dataset} ---"
    python -m acute.harness \
        --small mistralai/Mistral-7B-Instruct-v0.3 \
        --large mistralai/Mixtral-8x7B-Instruct-v0.1 \
        --dataset "${dataset}" \
        --split test \
        --k 5 \
        --temperature 0.8 \
        --pilot 200 \
        --backend "${BACKEND}" \
        --output "${RESULTS_DIR}/mistral/${dataset}.json" \
        --verbose
    echo ""
done

echo "=============================================="
echo "All evaluations complete. Results in: ${RESULTS_DIR}/"
echo "=============================================="
