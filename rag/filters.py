from __future__ import annotations

import re


def _norm(s):
    if s is None:
        return None
    s = str(s).strip().lower()
    return s or None


def _norm_type(s):
    """
    Normalizes property types so user inputs like 'farm house' match 'farmhouse'.
    """
    s = _norm(s)
    if not s:
        return None
    s = re.sub(r"[\s\-_]+", "", s)  # remove spaces/hyphens/underscores
    return s or None


def _parse_inr(val):
    """
    Accepts ints/floats or strings like:
    - '3 crore', '3.5 cr'
    - '40 lakh', '40 L'
    - '200k'
    - '30,000,000'
    Returns int INR or None.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        try:
            v = int(float(val))
            return v
        except Exception:
            return None

    s = str(val).strip().lower()
    if not s:
        return None

    # If it's a plain number with commas
    if re.fullmatch(r"[\d,]+", s):
        try:
            return int(s.replace(",", ""))
        except Exception:
            return None

    m = re.search(r"([\d,.]+)\s*(cr|crore|l|lac|lakh|k)?\b", s)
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


def apply_schema_filters(data: list[dict], schema: dict):
    """
    Strictly filters RAG documents by metadata.

    Supports schema keys from your `schema/search_schema.py`:
    - city
    - transaction
    - property_type
    - bedrooms
    - budget_min / budget_max
    - location (optional strict match)
    """
    city = _norm(schema.get("city"))
    transaction = _norm(schema.get("transaction"))
    property_type = _norm_type(schema.get("property_type"))
    bedrooms = schema.get("bedrooms")

    # Accept both styles: max_price / budget_max
    max_price = _parse_inr(schema.get("max_price", schema.get("budget_max")))
    min_price = _parse_inr(schema.get("min_price", schema.get("budget_min")))

    location = _norm(schema.get("location"))

    filtered: list[dict] = []

    for item in data:
        meta = item.get("metadata", {}) or {}

        if city and _norm(meta.get("city")) != city:
            continue

        if transaction and _norm(meta.get("transaction")) != transaction:
            continue

        if property_type:
            mpt = _norm_type(meta.get("property_type"))
            if mpt != property_type:
                continue

        if bedrooms is not None:
            if meta.get("bedrooms") != bedrooms:
                continue

        if location and _norm(meta.get("location")) != location:
            continue

        price = meta.get("price_inr")
        if max_price is not None and price is not None and price > max_price:
            continue
        if min_price is not None and price is not None and price < min_price:
            continue

        filtered.append(item)

    return filtered

