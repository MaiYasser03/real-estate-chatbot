import pandas as pd
import os

# -----------------------------
# Paths
# -----------------------------
MUMBAI_PATH = r"E:\ojt\mumbai.csv"
HYDERABAD_PATH = r"E:\ojt\hyderabad.csv"
OUTPUT_PATH = r"E:\ojt\india_real_estate_merged.csv"

# -----------------------------
# Load data
# -----------------------------
mumbai_df = pd.read_csv(MUMBAI_PATH)
hyderabad_df = pd.read_csv(HYDERABAD_PATH)

print("Mumbai shape:", mumbai_df.shape)
print("Hyderabad shape:", hyderabad_df.shape)

# -----------------------------
# Schema validation
# -----------------------------
mumbai_cols = set(mumbai_df.columns)
hyderabad_cols = set(hyderabad_df.columns)

if mumbai_cols != hyderabad_cols:
    missing_in_mumbai = hyderabad_cols - mumbai_cols
    missing_in_hyderabad = mumbai_cols - hyderabad_cols

    raise ValueError(
        f"Schema mismatch detected!\n"
        f"Missing in Mumbai: {missing_in_mumbai}\n"
        f"Missing in Hyderabad: {missing_in_hyderabad}"
    )

print("✅ Schemas match perfectly")

# -----------------------------
# Normalize CITY column
# -----------------------------
mumbai_df["CITY"] = "mumbai"
hyderabad_df["CITY"] = "hyderabad"

# -----------------------------
# Add global unique ID (recommended for RAG)
# -----------------------------
mumbai_df["GLOBAL_PROP_ID"] = "MUM_" + mumbai_df["PROP_ID"].astype(str)
hyderabad_df["GLOBAL_PROP_ID"] = "HYD_" + hyderabad_df["PROP_ID"].astype(str)

# -----------------------------
# Merge
# -----------------------------
merged_df = pd.concat(
    [mumbai_df, hyderabad_df],
    axis=0,
    ignore_index=True
)

print("Merged shape:", merged_df.shape)

# -----------------------------
# Basic sanity checks
# -----------------------------
print("\nCity distribution:")
print(merged_df["CITY"].value_counts())

# -----------------------------
# Save merged dataset
# -----------------------------
merged_df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Merged dataset saved to: {OUTPUT_PATH}")
