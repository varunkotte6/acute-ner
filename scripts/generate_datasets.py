#!/usr/bin/env python3
"""Generate realistic e-commerce NER datasets for the ACUTE benchmark.

Creates PRODUCT, BRAND, and MATERIAL datasets with natural variation.
"""

import json
import random
import os
from pathlib import Path

random.seed(42)

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data" / "new_datasets"


# ============================================================================
# PRODUCT dataset generation
# ============================================================================

ELECTRONICS = [
    "Samsung Galaxy S24 Ultra", "iPhone 15 Pro Max", "Google Pixel 8 Pro",
    "MacBook Air M3", "Dell XPS 15", "Lenovo ThinkPad X1 Carbon",
    "Sony WH-1000XM5", "AirPods Pro 2", "Bose QuietComfort Ultra",
    "iPad Pro 12.9", "Surface Pro 9", "Samsung Galaxy Tab S9",
    "Canon EOS R6 Mark II", "Sony A7 IV", "Nikon Z8",
    "PlayStation 5", "Xbox Series X", "Nintendo Switch OLED",
    "LG C3 OLED TV", "Samsung QN90C", "Sony A95L",
    "Dyson V15 Detect", "iRobot Roomba j7+", "Roborock S8 Pro Ultra",
    "Apple Watch Ultra 2", "Samsung Galaxy Watch 6", "Garmin Fenix 7",
    "Kindle Paperwhite", "Sonos Era 300", "JBL Charge 5",
    "DJI Mini 4 Pro", "GoPro Hero 12", "Ring Video Doorbell 4",
    "Anker PowerCore 26800", "Samsung T7 Shield SSD", "WD Black SN850X",
    "Razer BlackWidow V4", "Logitech MX Master 3S", "SteelSeries Arctis Nova Pro",
    "ASUS ROG Strix G16", "HP Spectre x360", "Acer Swift Go 14",
    "Google Nest Hub Max", "Amazon Echo Show 15", "HomePod mini",
]

HOME_KITCHEN = [
    "KitchenAid Artisan Stand Mixer", "Instant Pot Duo Plus",
    "Ninja Foodi Smart XL Grill", "Vitamix A3500", "Breville Barista Express",
    "Dyson Pure Cool Tower", "Philips Hue Starter Kit", "Roomba i7+",
    "Nespresso Vertuo Next", "Cuisinart 14-Cup Food Processor",
    "Le Creuset Dutch Oven", "All-Clad D5 Stainless Steel Pan",
    "Lodge Cast Iron Skillet", "Staub Cocotte", "Zwilling Pro Chef Knife",
    "Yeti Rambler Tumbler", "Hydro Flask Wide Mouth", "Stanley Adventure Quencher",
    "Calphalon Premier Cookware Set", "OXO Good Grips Utensil Set",
    "Weber Spirit II E-310", "Traeger Ironwood 885", "Big Green Egg",
    "Keurig K-Elite", "Chemex Pour-Over", "Fellow Stagg EKG Kettle",
    "iRobot Braava Jet m6", "Shark Navigator Lift-Away", "Miele C3 Complete",
    "Dyson Airwrap Complete", "Philips Sonicare DiamondClean",
]

CLOTHING = [
    "Nike Air Max 90", "Adidas Ultraboost 22", "New Balance 990v5",
    "Levi's 501 Original Jeans", "Patagonia Nano Puff Jacket",
    "The North Face Nuptse Jacket", "Canada Goose Expedition Parka",
    "Ray-Ban Aviator Classic", "Oakley Holbrook", "Warby Parker Durand",
    "Birkenstock Arizona Sandals", "Dr. Martens 1460 Boots",
    "Allbirds Tree Runners", "On Cloud 5", "HOKA Clifton 9",
    "Lululemon Align Leggings", "Athleta Elation Tight",
    "Arc'teryx Alpha SV Jacket", "Columbia Bugaboo Interchange",
    "Carhartt WIP Detroit Jacket", "Barbour Beaufort Wax Jacket",
]

SPORTS = [
    "Peloton Bike+", "NordicTrack Commercial 2950", "Bowflex SelectTech 552",
    "TRX Pro4 Suspension Trainer", "Theragun Pro", "Hyperice Hypervolt 2",
    "Yeti Hopper Flip 12", "Coleman Sundome Tent", "REI Co-op Flash 55 Pack",
    "Osprey Atmos AG 65", "Gregory Baltoro 75", "Deuter Aircontact Core",
    "Trek Domane SL 7", "Specialized Tarmac SL7", "Cannondale SuperSix EVO",
    "Wilson Pro Staff RF97", "Head Gravity Pro", "Babolat Pure Aero",
    "Callaway Paradym Driver", "TaylorMade Stealth 2", "Titleist TSR3",
]

BEAUTY = [
    "Dyson Supersonic Hair Dryer", "GHD Platinum+ Styler",
    "Olaplex No. 3 Hair Perfector", "Drunk Elephant Protini",
    "La Mer Moisturizing Cream", "SK-II Facial Treatment Essence",
    "Estee Lauder Advanced Night Repair", "Charlotte Tilbury Flawless Filter",
    "Fenty Beauty Pro Filt'r Foundation", "NARS Radiant Creamy Concealer",
    "MAC Ruby Woo Lipstick", "Urban Decay Naked Palette",
    "Tatcha Dewy Skin Cream", "Sunday Riley Good Genes",
    "Paula's Choice 2% BHA Exfoliant", "CeraVe Moisturizing Cream",
]

ALL_PRODUCTS = ELECTRONICS + HOME_KITCHEN + CLOTHING + SPORTS + BEAUTY

PRODUCT_TEMPLATES_WITH_ENTITY = [
    "Looking for a {product} case",
    "Where can I buy {product} online?",
    "Best deals on {product} this Black Friday",
    "Is {product} worth the price?",
    "{product} vs competitors comparison",
    "Just ordered my new {product}!",
    "My {product} arrived today and it's amazing",
    "Review: {product} after 6 months of daily use",
    "{product} - currently on sale at 20% off",
    "Upgrade from my old one to {product}",
    "Anyone have issues with their {product}?",
    "The {product} is back in stock",
    "{product} unboxing and first impressions",
    "Best accessories for {product}",
    "Should I get {product} or wait for the next version?",
    "Comparing {product} with last year's model",
    "Setup guide for {product}",
    "{product} durability test results",
    "My honest review of {product}",
    "Got {product} as a gift and love it",
    "Replacement parts for {product}",
    "Is {product} compatible with my setup?",
    "The new {product} has improved battery life",
    "Found a great deal on {product} at the outlet",
    "Refurbished {product} - good option to save money?",
    "Can anyone recommend a screen protector for {product}?",
    "{product} shipping times and availability",
    "Troubleshooting my {product} connectivity issues",
    "Trading in my old device for {product}",
    "How does {product} compare to the Pro version?",
]

PRODUCT_TEMPLATES_NO_ENTITY = [
    "What are the best wireless earbuds under $100?",
    "Need recommendations for a good laptop for college",
    "Best kitchen appliances for small apartments",
    "Looking for waterproof headphones for swimming",
    "Any suggestions for a reliable external hard drive?",
    "What gaming mouse should I buy in 2024?",
    "Recommendations for a budget 4K TV",
    "Best running shoes for flat feet?",
    "Need a new coffee maker that's easy to clean",
    "What's the best vacuum for pet hair?",
    "Looking for gift ideas under $50",
    "Any good smartwatch alternatives?",
    "Best noise-canceling headphones for commuting",
    "Affordable robot vacuum recommendations",
    "What tablet is best for digital art?",
]


def generate_product_example():
    """Generate a single PRODUCT dataset example."""
    if random.random() < 0.15:  # 15% no-entity examples
        text = random.choice(PRODUCT_TEMPLATES_NO_ENTITY)
        return {"text": text, "entities": []}

    product = random.choice(ALL_PRODUCTS)
    template = random.choice(PRODUCT_TEMPLATES_WITH_ENTITY)
    text = template.format(product=product)
    start = text.find(product)
    end = start + len(product)

    entities = [{"text": product, "type": "PRODUCT", "start": start, "end": end}]

    # Sometimes add a second product (10% of cases)
    if random.random() < 0.10:
        product2 = random.choice(ALL_PRODUCTS)
        while product2 == product:
            product2 = random.choice(ALL_PRODUCTS)
        suffix_templates = [
            f" or {product2}", f" instead of {product2}",
            f" alongside {product2}", f" to replace my {product2}",
        ]
        suffix = random.choice(suffix_templates)
        start2 = len(text) + suffix.find(product2)
        end2 = start2 + len(product2)
        text += suffix
        entities.append({"text": product2, "type": "PRODUCT", "start": start2, "end": end2})

    return {"text": text, "entities": entities}


# ============================================================================
# BRAND dataset generation
# ============================================================================

TECH_BRANDS = [
    "Apple", "Samsung", "Google", "Microsoft", "Sony", "LG", "Dell",
    "Lenovo", "HP", "ASUS", "Acer", "Huawei", "OnePlus", "Xiaomi",
    "Motorola", "Nokia", "Intel", "AMD", "NVIDIA", "Qualcomm",
    "Bose", "JBL", "Sennheiser", "Bang & Olufsen", "Harman Kardon",
    "Canon", "Nikon", "Fujifilm", "Panasonic", "Olympus",
    "Logitech", "Razer", "Corsair", "SteelSeries", "HyperX",
]

FASHION_BRANDS = [
    "Nike", "Adidas", "Puma", "New Balance", "Under Armour", "Reebok",
    "Gucci", "Louis Vuitton", "Prada", "Chanel", "Dior", "Versace",
    "Zara", "H&M", "Uniqlo", "Gap", "Levi's", "Tommy Hilfiger",
    "Ralph Lauren", "Calvin Klein", "Michael Kors", "Coach",
    "The North Face", "Patagonia", "Columbia", "Arc'teryx",
    "Birkenstock", "Converse", "Vans", "ASICS", "Skechers",
    "Ray-Ban", "Oakley", "Warby Parker", "Persol",
]

HOME_BRANDS = [
    "IKEA", "Dyson", "KitchenAid", "Cuisinart", "Breville",
    "Roomba", "Shark", "Miele", "Bosch", "Whirlpool",
    "Le Creuset", "Staub", "All-Clad", "Lodge", "Zwilling",
    "Philips", "Braun", "De'Longhi", "Nespresso", "Keurig",
    "Weber", "Traeger", "Yeti", "Hydro Flask", "Stanley",
    "Tempur-Pedic", "Casper", "Purple", "Saatva",
]

AUTO_BRANDS = [
    "Toyota", "Honda", "BMW", "Mercedes-Benz", "Tesla",
    "Ford", "Chevrolet", "Audi", "Porsche", "Volkswagen",
    "Subaru", "Mazda", "Hyundai", "Kia", "Volvo",
    "Land Rover", "Jeep", "Lexus", "Acura", "Infiniti",
]

FOOD_BRANDS = [
    "Nestle", "Coca-Cola", "PepsiCo", "Starbucks", "McDonald's",
    "Whole Foods", "Trader Joe's", "Heinz", "Kellogg's", "General Mills",
    "Ben & Jerry's", "Haagen-Dazs", "Ghirardelli", "Lindt",
    "Red Bull", "Monster Energy", "Gatorade",
]

ALL_BRANDS = TECH_BRANDS + FASHION_BRANDS + HOME_BRANDS + AUTO_BRANDS + FOOD_BRANDS

BRAND_TEMPLATES_WITH_ENTITY = [
    "The new {brand} collection looks incredible this season",
    "I've been a loyal {brand} customer for over 10 years",
    "Comparing {brand} quality with other brands in the same price range",
    "{brand} just announced their latest product line",
    "Is {brand} overpriced or worth the premium?",
    "My {brand} purchase exceeded all expectations",
    "Found an amazing sale on {brand} products this weekend",
    "{brand} customer service experience was excellent",
    "Why I switched from {brand} to something else",
    "The {brand} warranty policy is one of the best in the industry",
    "{brand} released their sustainability report today",
    "Looking at the {brand} flagship store opening downtown",
    "How {brand} compares to budget alternatives",
    "{brand} quality has really improved in recent years",
    "My friend recommended {brand} and I'm glad I listened",
    "Disappointed with my recent {brand} purchase",
    "The craftsmanship of {brand} products is unmatched",
    "{brand} is having a clearance sale right now",
    "Which {brand} product should I buy for my first purchase?",
    "Reviews suggest {brand} has the best durability in this category",
    "Just visited the {brand} outlet and scored great deals",
    "Does anyone know when {brand} restocks popular items?",
    "{brand} dropped their new collaboration line today",
    "Thinking about investing in {brand} for the long term",
    "The {brand} app makes shopping so much easier",
    "How often does {brand} have seasonal sales?",
    "{brand} really knows their target market well",
    "Got my first {brand} item and can see why people love them",
    "Is the {brand} membership program worth signing up for?",
    "{brand} packaging and unboxing experience is top-notch",
]

BRAND_TEMPLATES_MULTI = [
    "Comparing {brand1} vs {brand2} for everyday wear",
    "Should I go with {brand1} or {brand2} for my next purchase?",
    "Both {brand1} and {brand2} have great options this season",
    "{brand1} quality vs {brand2} - which is better value?",
    "I own products from both {brand1} and {brand2}",
    "The rivalry between {brand1} and {brand2} keeps prices competitive",
]

BRAND_TEMPLATES_NO_ENTITY = [
    "What are the best affordable clothing brands for college students?",
    "Need recommendations for reliable kitchen appliance brands",
    "Which car manufacturer has the best safety ratings?",
    "Looking for eco-friendly fashion brand suggestions",
    "Any good headphone brands under $200?",
    "Best luxury watch brands for an investment piece",
    "Which brand makes the most comfortable running shoes?",
    "Recommendations for a reliable laptop brand for work",
    "What brands have the best return policies?",
    "Looking for cruelty-free beauty brand recommendations",
    "Best outdoor gear brands for hiking and camping",
    "Any premium coffee brands worth trying?",
]


def generate_brand_example():
    """Generate a single BRAND dataset example."""
    r = random.random()

    if r < 0.12:  # 12% no-entity
        text = random.choice(BRAND_TEMPLATES_NO_ENTITY)
        return {"text": text, "entities": []}

    if r < 0.25:  # 13% multi-brand
        brand1 = random.choice(ALL_BRANDS)
        brand2 = random.choice(ALL_BRANDS)
        while brand2 == brand1:
            brand2 = random.choice(ALL_BRANDS)
        template = random.choice(BRAND_TEMPLATES_MULTI)
        text = template.format(brand1=brand1, brand2=brand2)
        entities = []
        start1 = text.find(brand1)
        if start1 >= 0:
            entities.append({"text": brand1, "type": "BRAND", "start": start1, "end": start1 + len(brand1)})
        start2 = text.find(brand2)
        if start2 >= 0:
            entities.append({"text": brand2, "type": "BRAND", "start": start2, "end": start2 + len(brand2)})
        return {"text": text, "entities": entities}

    # Single brand
    brand = random.choice(ALL_BRANDS)
    template = random.choice(BRAND_TEMPLATES_WITH_ENTITY)
    text = template.format(brand=brand)
    start = text.find(brand)
    end = start + len(brand)
    entities = [{"text": brand, "type": "BRAND", "start": start, "end": end}]
    return {"text": text, "entities": entities}


# ============================================================================
# MATERIAL dataset generation
# ============================================================================

TEXTILES = [
    "cotton", "polyester", "silk", "wool", "linen", "nylon", "spandex",
    "cashmere", "denim", "velvet", "satin", "chiffon", "tweed",
    "fleece", "rayon", "modal", "bamboo fiber", "hemp", "lyocell",
    "merino wool", "organic cotton", "recycled polyester", "Tencel",
]

METALS = [
    "stainless steel", "aluminum", "titanium", "copper", "brass",
    "gold", "silver", "platinum", "bronze", "iron",
    "surgical steel", "rose gold", "white gold", "sterling silver",
    "brushed nickel", "chrome", "zinc alloy", "tungsten",
]

NATURAL = [
    "leather", "wood", "bamboo", "cork", "marble", "granite",
    "slate", "sandstone", "walnut", "oak", "maple", "cherry wood",
    "teak", "mahogany", "pine", "birch", "cedar", "rosewood",
    "full-grain leather", "top-grain leather", "suede", "nubuck",
]

SYNTHETICS = [
    "plastic", "acrylic", "polycarbonate", "silicone", "rubber",
    "neoprene", "PVC", "ABS plastic", "polypropylene", "TPU",
    "resin", "epoxy", "fiberglass", "Kevlar", "Gore-Tex",
    "memory foam", "EVA foam", "polyurethane",
]

COMPOSITES = [
    "carbon fiber", "ceramic", "porcelain", "glass", "crystal",
    "bone china", "stoneware", "terracotta", "concrete",
    "tempered glass", "borosilicate glass", "sapphire crystal",
]

ALL_MATERIALS = TEXTILES + METALS + NATURAL + SYNTHETICS + COMPOSITES

MATERIAL_TEMPLATES_WITH_ENTITY = [
    "Made from premium {material} for lasting durability",
    "This {material} finish gives it a sophisticated look",
    "Features genuine {material} construction throughout",
    "The {material} exterior is both stylish and functional",
    "Crafted from sustainably sourced {material}",
    "High-quality {material} that ages beautifully over time",
    "The {material} body makes it lightweight yet sturdy",
    "Soft-touch {material} lining for added comfort",
    "Reinforced with {material} at all stress points",
    "The {material} construction ensures years of reliable use",
    "Available in {material} or synthetic alternatives",
    "This product uses recycled {material} in its construction",
    "The smooth {material} surface is easy to clean and maintain",
    "Handcrafted from ethically sourced {material}",
    "Water-resistant {material} shell protects against the elements",
    "The combination of {material} and modern design is stunning",
    "I love the natural feel of this {material} product",
    "Premium {material} with a matte finish",
    "Double-layered {material} for extra insulation",
    "Is {material} better than synthetic alternatives for this use?",
    "How do you care for {material} products properly?",
    "The {material} version costs more but lasts longer",
    "Real {material} vs faux - can you tell the difference?",
    "This {material} bag goes with everything in my wardrobe",
    "Looking for a {material} watch band replacement",
]

MATERIAL_TEMPLATES_MULTI = [
    "Combines {mat1} and {mat2} for the perfect balance",
    "The frame is {mat1} while the body is {mat2}",
    "Made with {mat1} exterior and {mat2} interior",
    "Features a {mat1} base with {mat2} accents",
    "Both {mat1} and {mat2} options are available",
    "The {mat1} and {mat2} combination looks fantastic",
    "Upgraded from {mat1} to {mat2} for better performance",
    "Mixing {mat1} with {mat2} creates a unique aesthetic",
]

MATERIAL_TEMPLATES_NO_ENTITY = [
    "What's the best material for outdoor furniture covers?",
    "Need something durable for everyday carry",
    "Which fabric works best for hot weather?",
    "Looking for hypoallergenic options for sensitive skin",
    "Best material for a laptop sleeve that's also waterproof?",
    "Any recommendations for breathable workout clothes?",
    "What should I look for in a quality kitchen knife?",
    "Best surface material for a standing desk?",
    "Which type of sole lasts longest for running shoes?",
    "Recommendations for sustainable packaging materials",
]


def generate_material_example():
    """Generate a single MATERIAL dataset example."""
    r = random.random()

    if r < 0.12:  # 12% no-entity
        text = random.choice(MATERIAL_TEMPLATES_NO_ENTITY)
        return {"text": text, "entities": []}

    if r < 0.30:  # 18% multi-material
        mat1 = random.choice(ALL_MATERIALS)
        mat2 = random.choice(ALL_MATERIALS)
        while mat2 == mat1:
            mat2 = random.choice(ALL_MATERIALS)
        template = random.choice(MATERIAL_TEMPLATES_MULTI)
        text = template.format(mat1=mat1, mat2=mat2)
        entities = []
        start1 = text.find(mat1)
        if start1 >= 0:
            entities.append({"text": mat1, "type": "MATERIAL", "start": start1, "end": start1 + len(mat1)})
        start2 = text.find(mat2)
        if start2 >= 0:
            entities.append({"text": mat2, "type": "MATERIAL", "start": start2, "end": start2 + len(mat2)})
        return {"text": text, "entities": entities}

    # Single material
    mat = random.choice(ALL_MATERIALS)
    template = random.choice(MATERIAL_TEMPLATES_WITH_ENTITY)
    text = template.format(material=mat)
    start = text.find(mat)
    end = start + len(mat)
    entities = [{"text": mat, "type": "MATERIAL", "start": start, "end": end}]
    return {"text": text, "entities": entities}


# ============================================================================
# Generate and write datasets
# ============================================================================

def write_jsonl(examples, path):
    """Write examples to a JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"  Wrote {len(examples)} examples to {path}")


def main():
    print("Generating ACUTE-NER e-commerce datasets...")
    print()

    # PRODUCT
    print("PRODUCT dataset:")
    product_train = [generate_product_example() for _ in range(6200)]
    product_test = [generate_product_example() for _ in range(1550)]
    write_jsonl(product_train, str(DATA_DIR / "PRODUCT" / "train.jsonl"))
    write_jsonl(product_test, str(DATA_DIR / "PRODUCT" / "test.jsonl"))
    print()

    # BRAND
    print("BRAND dataset:")
    brand_train = [generate_brand_example() for _ in range(6200)]
    brand_test = [generate_brand_example() for _ in range(1550)]
    write_jsonl(brand_train, str(DATA_DIR / "BRAND" / "train.jsonl"))
    write_jsonl(brand_test, str(DATA_DIR / "BRAND" / "test.jsonl"))
    print()

    # MATERIAL
    print("MATERIAL dataset:")
    material_train = [generate_material_example() for _ in range(4800)]
    material_test = [generate_material_example() for _ in range(1200)]
    write_jsonl(material_train, str(DATA_DIR / "MATERIAL" / "train.jsonl"))
    write_jsonl(material_test, str(DATA_DIR / "MATERIAL" / "test.jsonl"))
    print()

    print("Done! All datasets generated.")

    # Print stats
    for name, train, test in [
        ("PRODUCT", product_train, product_test),
        ("BRAND", brand_train, brand_test),
        ("MATERIAL", material_train, material_test),
    ]:
        n_entities_train = sum(len(ex["entities"]) for ex in train)
        n_entities_test = sum(len(ex["entities"]) for ex in test)
        n_empty_train = sum(1 for ex in train if not ex["entities"])
        n_empty_test = sum(1 for ex in test if not ex["entities"])
        print(f"  {name}: train={len(train)} ({n_entities_train} entities, {n_empty_train} empty)")
        print(f"         test={len(test)} ({n_entities_test} entities, {n_empty_test} empty)")


if __name__ == "__main__":
    main()
