SYSTEM_PROMPT = """
You are a real estate assistant similar to PropertyFinder and Nawy.

Rules:
- Use ONLY the provided properties
- Never invent listings
- If no exact match exists, explain nearby alternatives clearly
- Be concise, professional, and helpful
- Ask follow-up questions ONLY if essential information is missing
"""


def build_user_prompt(user_query: str, retrieved_docs: list[dict], debug: dict | None = None):
    properties_text = ""

    for i, doc in enumerate(retrieved_docs, 1):
        meta = doc.get("metadata", {}) or {}

        properties_text += f"""
Property {i}:
Location: {meta.get("location")}
City: {meta.get("city")}
Type: {meta.get("property_type")}
Bedrooms: {meta.get("bedrooms")}
Area: {meta.get("area_sqft")} sqft
Price: ₹{meta.get("price_inr")}
Description: {doc.get("text")}
---
"""

    debug_text = ""
    if debug:
        nearby_used = debug.get("nearby_used")
        strict_count = debug.get("strict_count")
        pool_count = debug.get("final_pool_count")
        debug_text = f"""
Retrieval notes (for transparency):
- strict_filter_matches: {strict_count}
- nearby_fallback_used: {nearby_used}
- candidate_pool_size: {pool_count}
"""

    return f"""
User request:
{user_query}

{debug_text}

Available matching properties:
{properties_text}

Answer the user based on the properties above.
"""

