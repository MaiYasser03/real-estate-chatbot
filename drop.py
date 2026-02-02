import pandas as pd

INPUT_PATH = r"E:\ojt\india_real_estate_merged.csv"
OUTPUT_PATH = r"E:\ojt\india_real_estate_rag_base.csv"

# -----------------------------
# Columns to KEEP
# -----------------------------
KEEP_COLUMNS = [
    # IDs
    "GLOBAL_PROP_ID", "PROP_ID", "SPID", "CITY",

    # Property structure
    "PROPERTY_TYPE", "PROPERTY_TYPE__U", "RES_COM",
    "BEDROOM_NUM", "BALCONY_NUM", "FLOOR_NUM", "TOTAL_FLOOR", "AGE",

    # Price
    "PRICE", "MIN_PRICE", "MAX_PRICE",
    "PRICE_SQFT", "PRICE_PER_UNIT_AREA",

    # Area
    "AREA", "MIN_AREA_SQFT", "MAX_AREA_SQFT", "SECONDARY_AREA",

    # Location
    "location", "SOCIETY_NAME", "BUILDING_NAME",
    "MAP_DETAILS", "FORMATTED_LANDMARK_DETAILS", "TOTAL_LANDMARK_COUNT",

    # Text semantics
    "DESCRIPTION", "PROP_HEADING",
    "FEATURES", "AMENITIES",
    "TOP_USPS", "PRIMARY_TAGS", "SECONDARY_TAGS",

    # Time
    "POSTING_DATE", "UPDATE_DATE", "REGISTERED_DAYS"
]

df = pd.read_csv(INPUT_PATH)

missing = [c for c in KEEP_COLUMNS if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

final = df[KEEP_COLUMNS].copy()

final.to_csv(OUTPUT_PATH, index=False)

print("✅ RAG base dataset saved to:", OUTPUT_PATH)
print("Final shape:", final.shape)
