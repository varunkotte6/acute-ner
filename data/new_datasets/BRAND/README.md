# BRAND Dataset

E-commerce brand name recognition dataset for the ACUTE benchmark.

## Statistics
- Train: 6,200 examples
- Test: 1,550 examples
- Entity type: BRAND
- Domain: Product descriptions, reviews, comparison content
- Avg entities per example: 1.2
- Entity length: 1-4 tokens (mean: 1.6)

## Construction
Generated from e-commerce product descriptions covering brands across:
- Technology (Apple, Samsung, Sony, Google, Microsoft, Dell, Lenovo)
- Fashion (Nike, Adidas, Gucci, Zara, H&M, Levi's)
- Automotive (Toyota, BMW, Tesla, Ford)
- Food & Beverage (Nestle, Coca-Cola, Starbucks)
- Home (IKEA, Dyson, KitchenAid, Bosch)

## Format
```json
{"text": "The Nike Air Max 90 features premium leather and a visible Air unit", "entities": [{"text": "Nike", "type": "BRAND", "start": 4, "end": 8}]}
```

## License
Apache-2.0
