.PHONY: reproduce install test lint clean

reproduce:
	@echo "Reproducing ACUTE benchmark results..."
	@echo "Step 1: Download public datasets"
	bash scripts/download_public_data.sh
	@echo "Step 2: Run Gemma-3 evaluation"
	bash scripts/run_all_datasets.sh
	@echo "Step 3: Compute viability predictions"
	python scripts/compute_viability.py
	@echo "Done. Results in results/"

install:
	pip install -e ".[inference,dev]"

test:
	python -m pytest tests/ -v

lint:
	ruff check acute/ scripts/
	black --check acute/ scripts/

format:
	black acute/ scripts/
	ruff check --fix acute/ scripts/

clean:
	rm -rf results/gemma3/ results/mistral/
	rm -f results/viability_predictions.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

mock:
	@echo "Running with mock backend (no GPU required)..."
	bash scripts/run_all_datasets.sh mock
