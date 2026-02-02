import json
import os
from groq import Groq 

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


SYSTEM_PROMPT = load_prompt("prompts/schema_system_prompt.txt")
USER_PROMPT_TEMPLATE = load_prompt("prompts/schema_user_prompt.txt")


def update_schema_with_llm(schema: dict, user_message: str) -> dict:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        schema=json.dumps(schema, indent=2),
        message=user_message
    )

    # Prefer an env override; otherwise use a safe default.
    preferred_model = os.getenv("GROQ_MODEL", "").strip()
    candidate_models = [m for m in [
        preferred_model or None,
        # Known common Groq model ids (pick first accessible)
        "llama-3.1-70b-versatile",
        "llama-3.1-8b-instant",
        # If you intended this, note the correct spelling is "versatile"
        "llama-3.3-70b-versatile",
    ] if m]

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
