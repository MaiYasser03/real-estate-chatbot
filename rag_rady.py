import pandas as pd
import json
import math
import ast
import re

INPUT_PATH = r"E:\ojt\india_real_estate_final.csv"
OUTPUT_PATH = r"E:\ojt\rag_documents.jsonl"

MAX_DESC_CHARS = 1200  # avoid huge chunks


def is_nan(val):
    return pd.isna(val) or str(val).lower() in ["nan", "none", ""]


def clean_text(val):
    if is_nan(val):
        return ""
    return str(val).strip()


def format_price(val):
    if is_nan(val):
        return ""
    try:
        val = float(val)
        if val >= 1e7:
            return f"₹{val/1e7:.2f} Cr"
        elif val >= 1e5:
            return f"₹{val/1e5:.2f} Lakh"
        return f"₹{int(val):,}"
    except:
        return ""


def format_area(val):
    if is_nan(val):
        return ""
    try:
        return f"{int(float(val)):,} sq ft"
    except:
        return ""


def parse_location(val):
    """Extract readable locality from dict-like string"""
    if is_nan(val):
        return ""
    try:
        loc = ast.literal_eval(val)
        return loc.get("LOCALITY_NAME") or loc.get("CITY_NAME", "")
    except:
        return str(val)


def to_int(val):
    if is_nan(val):
        return None
    try:
        return int(round(float(val)))
    except Exception:
        return None


def normalize_city(val):
    s = clean_text(val)
    return s.lower() if s else ""


def city_title(val):
    s = clean_text(val)
    return s.title() if s else ""


def get_transaction(row):
    s = clean_text(row.get("TRANSACT_TYPE")).lower()
    return s or "sale"


def normalize_property_type(row):
    s = clean_text(row.get("PROPERTY_TYPE")).lower()
    if s:
        s = re.sub(r"\s+", " ", s).strip()
        if s == "farm house":
            return "farmhouse"
        return s

    alt = clean_text(row.get("PROPERTY_TYPE__U")).lower()
    return alt or ""


def get_area_sqft(row):
    # preferred schema
    v = row.get("area_sqft")
    out = to_int(v)
    if out is not None and out > 0:
        return out

    # base schema
    for col in ("MIN_AREA_SQFT", "MAX_AREA_SQFT"):
        out = to_int(row.get(col))
        if out is not None and out > 0:
            return out

    # parse from strings like "74051 sq.ft."
    s = clean_text(row.get("AREA"))
    if s:
        m = re.search(r"([\d,.]+)", s)
        if m:
            try:
                return int(round(float(m.group(1).replace(",", ""))))
            except Exception:
                pass

    return None


def parse_price_string_to_inr(s: str):
    s = (s or "").strip()
    if not s:
        return None

    m = re.search(r"([\d,.]+)\s*(cr|crore|l|lac|lakh|k)?\b", s, flags=re.IGNORECASE)
    if not m:
        return None

    num = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    if unit in ("cr", "crore"):
        return int(round(num * 10_000_000))
    if unit in ("l", "lac", "lakh"):
        return int(round(num * 100_000))
    if unit == "k":
        return int(round(num * 1_000))
    return int(round(num))


def get_price_inr(row):
    # Prefer `price_inr` when it looks like a real INR amount.
    # (Some rows have a scaled value like 4.15 instead of 415000 — those are filtered out.)
    out = to_int(row.get("price_inr"))
    if out is not None and out >= 1000:
        return out

    # Otherwise, use explicit INR min/max columns when available.
    min_inr = to_int(row.get("min_price_inr")) or to_int(row.get("MIN_PRICE_INR"))
    max_inr = to_int(row.get("max_price_inr")) or to_int(row.get("MAX_PRICE_INR"))
    if min_inr is not None and min_inr > 0:
        return min_inr
    if max_inr is not None and max_inr > 0:
        return max_inr

    for col in ("MAX_PRICE", "MIN_PRICE"):
        out = to_int(row.get(col))
        if out is not None and out > 0:
            return out

    # parse from "PRICE" like "3.25 Cr"
    s = clean_text(row.get("PRICE"))
    out = parse_price_string_to_inr(s)
    if out is not None and out > 0:
        return out

    return None


def format_price_for_text(row):
    # Prefer PRICE string for human display (e.g., "3.25 Cr" -> "₹3.25 Crore")
    s = clean_text(row.get("PRICE"))
    if s:
        s = re.sub(r"\bCr\b", "Crore", s, flags=re.IGNORECASE)
        s = re.sub(r"\bL\b", "Lakh", s, flags=re.IGNORECASE)
        return f"₹{s}"

    # Fall back to numeric INR
    p = get_price_inr(row)
    if p is None:
        return ""
    if p >= 10_000_000:
        return f"₹{p/10_000_000:.2f} Crore"
    if p >= 100_000:
        return f"₹{p/100_000:.2f} Lakh"
    return f"₹{p:,}"


def summarize_landmarks(row):
    s = clean_text(row.get("FORMATTED_LANDMARK_DETAILS"))
    if not s:
        return "Landmarks not specified."
    if re.search(r"hospital", s, flags=re.IGNORECASE):
        return "Close to hospitals and essential services."
    return "Close to nearby landmarks and essential services."


def clean_description_for_text(row):
    s = clean_text(row.get("DESCRIPTION"))
    if not s:
        return "not specified"
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[0].isalpha():
        s = s[0].upper() + s[1:]
    if len(s) > MAX_DESC_CHARS:
        s = s[:MAX_DESC_CHARS].rstrip() + "..."
    return s


df = pd.read_csv(INPUT_PATH)

documents = []

for _, row in df.iterrows():

    city_disp = city_title(row.get("CITY")) or "not specified"
    transaction = get_transaction(row)  # sale / rent
    transaction_phrase = f"for {transaction}"

    location_name = parse_location(row.get("location"))
    bedrooms = to_int(row.get("BEDROOM_NUM"))
    balconies = to_int(row.get("BALCONY_NUM"))
    area_sqft = get_area_sqft(row)
    price_inr = get_price_inr(row)
    property_type = normalize_property_type(row)

    res_com = clean_text(row.get("RES_COM")).upper()
    res_label = "Residential" if res_com == "R" else ("Commercial" if res_com == "C" else "Property")

    overview_line = f"{res_label} property {transaction_phrase} in {city_disp}"
    if location_name:
        overview_line += f", located in {location_name}."
    else:
        overview_line += "."

    layout_prefix_parts = []
    if bedrooms is not None:
        layout_prefix_parts.append(f"{bedrooms} BHK")
    if property_type:
        layout_prefix_parts.append(property_type)
    layout_prefix = " ".join(layout_prefix_parts).strip() or "Property"
    if layout_prefix and layout_prefix[0].isalpha():
        layout_prefix = layout_prefix[0].upper() + layout_prefix[1:]

    if balconies is None:
        balcony_text = ""
    elif balconies == 1:
        balcony_text = " with 1 balcony"
    else:
        balcony_text = f" with {balconies} balconies"

    area_line = (
        f"Total area is approximately {area_sqft:,} square feet."
        if area_sqft is not None
        else "Total area is not specified."
    )

    asking_price = format_price_for_text(row)
    price_line = f"Asking price is {asking_price}." if asking_price else "Asking price is not specified."

    age = to_int(row.get("AGE"))
    age_line = f"The property is around {age} years old." if age is not None else "The property age is not specified."

    final_text = "\n".join([
        "Property Overview",
        overview_line,
        "",
        "Layout & Size",
        f"{layout_prefix}{balcony_text}.",
        area_line,
        "",
        "Pricing",
        price_line,
        "",
        "Property Details",
        age_line,
        "",
        "Nearby Landmarks",
        summarize_landmarks(row),
        "",
        "Description",
        clean_description_for_text(row),
    ]).strip()

    metadata = {
        "id": row.get("GLOBAL_PROP_ID") or row.get("PROP_ID"),
        "city": normalize_city(row.get("CITY")),
        "location": location_name,
        "bedrooms": bedrooms,
        "price_inr": price_inr,
        "area_sqft": area_sqft,
        "property_type": property_type,
        "transaction": transaction
    }

    documents.append({
        "id": row.get("GLOBAL_PROP_ID") or row.get("PROP_ID"),
        "text": final_text,
        "metadata": metadata
    })

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for doc in documents:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("RAG-ready documents created")
print("Saved to:", OUTPUT_PATH)
print("Total documents:", len(documents))
