# ACUTE-NER Datasets

## New Datasets (Provided)

Three e-commerce NER datasets created for the ACUTE benchmark:

| Dataset  | Entity Type | Train | Test | Domain |
|----------|-------------|-------|------|--------|
| PRODUCT  | Product names | 6,200 | 1,550 | E-commerce search queries, product listings |
| BRAND    | Brand names   | 6,200 | 1,550 | Product descriptions, reviews |
| MATERIAL | Material types | 4,800 | 1,200 | Product specifications, descriptions |

### Format

Each line is a JSON object:
```json
{"text": "Looking for a Samsung Galaxy S24 Ultra case", "entities": [{"text": "Samsung Galaxy S24 Ultra", "type": "PRODUCT", "start": 16, "end": 40}]}
```

## Public Datasets (Download Required)

Run `bash scripts/download_public_data.sh` to download and convert:

- **CoNLL-2003**: News wire NER (PER, ORG, LOC, MISC)
- **WNUT-17**: Emerging/rare entities from social media
- **FewNERD**: Fine-grained NER with 66 entity types
- **MultiCoNER v2**: Multilingual complex NER
- **OntoNotes 5.0**: Requires LDC license

## reconstruct_public_splits.sh

For reviewers: reconstructs the exact public dataset splits used in the paper
from the original sources. Ensures reproducibility.
