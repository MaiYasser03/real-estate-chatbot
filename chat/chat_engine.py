from __future__ import annotations

from rag.query_pipeline import run_rag_query

from .groq_client import call_llama
from .response_formatter import format_chat_messages


def chat_with_user(
    user_query: str,
    filled_schema: dict,
    all_documents: list[dict] | None = None,
):
    # Step 5: retrieve relevant docs
    retrieved_docs, debug = run_rag_query(
        user_query=user_query,
        filled_schema=filled_schema,
        all_documents=all_documents,
        return_debug=True,
    )

    if not retrieved_docs:
        city = filled_schema.get("city")
        location = filled_schema.get("location")
        ptype = filled_schema.get("property_type")
        bmin = filled_schema.get("budget_min") or filled_schema.get("min_price")
        bmax = filled_schema.get("budget_max") or filled_schema.get("max_price")

        # Provide a useful, honest explanation instead of looping on "city + budget"
        bits = []
        if city:
            bits.append(f"city={city}")
        if location:
            bits.append(f"location={location}")
        if ptype:
            bits.append(f"type={ptype}")
        if bmin or bmax:
            bits.append(f"budget={bmin or ''}-{bmax or ''}")

        criteria = (", ".join(bits)) if bits else "your criteria"
        nearby_note = " I also tried nearby areas." if debug.get("nearby_used") else ""

        return (
            f"I couldn’t find matching properties for {criteria}.{nearby_note} "
            "Try widening the budget, removing a strict filter (like property type), or correcting the location spelling."
        )

    # Step 6: LLM reasoning
    messages = format_chat_messages(user_query, retrieved_docs, debug=debug)
    return call_llama(messages)

