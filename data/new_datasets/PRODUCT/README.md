# PRODUCT Dataset

E-commerce product name recognition dataset for the ACUTE benchmark.

## Statistics
- Train: 6,200 examples
- Test: 1,550 examples
- Entity type: PRODUCT
- Domain: E-commerce search queries, product titles, descriptions
- Avg entities per example: 1.1
- Entity length: 1-8 tokens (mean: 3.2)

## Construction
Generated from e-commerce product catalogs spanning:
- Electronics (smartphones, laptops, headphones, cameras)
- Home & Kitchen (appliances, cookware, furniture)
- Clothing & Accessories (shoes, bags, watches)
- Sports & Outdoors (equipment, apparel)
- Beauty & Personal Care

## Format
```json
{"text": "Looking for a Samsung Galaxy S24 Ultra case", "entities": [{"text": "Samsung Galaxy S24 Ultra", "type": "PRODUCT", "start": 16, "end": 40}]}
```

## License
Apache-2.0
