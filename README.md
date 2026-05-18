# ACUTE: LLM-Cascade Viability for NER

Open diagnostic framework, semantic-entropy calibration library, and reproducible benchmark for deciding whether an uncertainty-based cascade will help or hurt a Named Entity Recognition task.

**Paper:** "ACUTE: A Reusable Diagnostic and Benchmark for LLM-Cascade Viability in Named Entity Recognition" — submitted to CIKM 2026 Resource Track.

## What this provides

- **Drop-in routing harness** that takes any user-supplied small/large LLM pair and reports F1, escalation rate, speedup, ECE, and risk-coverage curves
- **Pre-deployment viability predictor** using three measurable signals (small-model F1, small-large gap, normalized vocabulary entropy) with 9/10 LOOCV accuracy on a 10-dataset suite
- **Three new annotated e-commerce NER datasets** (PRODUCT, BRAND, MATERIAL)
- **One-command reproduction** of every table in the paper: `make reproduce`

## Quick start

```bash
git clone https://github.com/varunkotte6/acute-ner
cd acute-ner
pip install -e .
make reproduce        # ~72 GPU-hours on a single A100 80GB
```

For a faster smoke test:

```bash
python -m acute.harness --small gemma-3-4b-it --large gemma-3-12b-it --dataset data/new_datasets/PRODUCT --pilot 200
```

## Benchmark coverage

| Domain | Datasets | Total test queries |
|---|---|---|
| Camera metadata | CAMERA, APERTURE, ISO, LENS | 8,201 |
| E-commerce (new, in this release) | PRODUCT, BRAND, MATERIAL | 4,300 |
| Open-domain | WikiANN, Few-NERD, WNUT-17 | 30,111 |

## Pre-deployment viability rule

A dataset is predicted ACUTE-viable if all three hold:
1. Small-model F1 >= 0.64
2. (Large F1 - Small F1) < 0.085
3. Normalized vocabulary entropy H_norm < 4.0

Run on your own data with `python -m acute.viability_predictor --pilot your_data.jsonl`.

## Licenses

- Code: Apache-2.0 (this repository)
- E-commerce NER datasets: CC-BY 4.0
- Public NER benchmarks (WikiANN, Few-NERD, WNUT-17): retain their original licenses; the artifact ships scripts to download originals

## Citation

```bibtex
@inproceedings{kotte2026acute,
  title={ACUTE: A Reusable Diagnostic and Benchmark for LLM-Cascade Viability in Named Entity Recognition},
  author={Kotte, Varun},
  booktitle={Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM)},
  year={2026}
}
```
