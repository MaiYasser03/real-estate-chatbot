# controllers/schema_controller.py

import json
import os
from groq import Groq


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


SYSTEM_PROMPT = load_prompt("prompts/schema_system_prompt.txt")
USER_PROMPT_TEMPLATE = load_prompt("prompts/schema_user_prompt.txt")


def get_groq_client() -> Groq:
    """
    Lazily create Groq client.
    This is REQUIRED for Streamlit Cloud.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment")
    return Groq(api_key=api_key)


def update_schema_with_llm(schema: dict, user_message: str) -> dict:
    client = get_groq_client()

    user_prompt = USER_PROMPT_TEMPLATE.format(
        schema=json.dumps(schema, indent=2),
        message=user_message
    )

    # Model selection (safe + current)
    preferred_model = os.getenv("GROQ_MODEL", "").strip()

    candidate_models = [
        preferred_model,
        "llama-3.3-70b-versatile",   # ✅ recommended
        "llama-3.1-8b-instant",      # fallback
    ]

    candidate_models = [m for m in candidate_models if m]

    last_err = None

    for model_name in candidate_models:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=512,
            )
            break
        except Exception as e:
            last_err = e
            continue
    else:
        raise last_err

    content = response.choices[0].message.content.strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON from LLM:\n{content}")
