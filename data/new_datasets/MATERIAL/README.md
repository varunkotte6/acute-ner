# MATERIAL Dataset

E-commerce material type recognition dataset for the ACUTE benchmark.

## Statistics
- Train: 4,800 examples
- Test: 1,200 examples
- Entity type: MATERIAL
- Domain: Product specifications, material descriptions
- Avg entities per example: 1.3
- Entity length: 1-3 tokens (mean: 1.8)

## Construction
Generated from product specifications covering material types:
- Textiles (cotton, polyester, silk, wool, linen, nylon, spandex)
- Metals (stainless steel, aluminum, titanium, copper, brass, gold)
- Natural (leather, wood, bamboo, cork, marble, granite)
- Synthetics (plastic, acrylic, polycarbonate, silicone, rubber)
- Composites (carbon fiber, fiberglass, ceramic)

## Format
```json
{"text": "Premium full-grain leather wallet with brass hardware", "entities": [{"text": "leather", "type": "MATERIAL", "start": 20, "end": 27}, {"text": "brass", "type": "MATERIAL", "start": 40, "end": 45}]}
```

## License
Apache-2.0
