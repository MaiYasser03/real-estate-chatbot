import os

from groq import Groq


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set")
    return Groq(api_key=api_key)


def call_llama(messages, temperature=0.3):
    """
    Calls Groq chat completions.
    You can override the model with `GROQ_CHAT_MODEL`.
    """
    client = get_groq_client()
    model = os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile")

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )

    return response.choices[0].message.content

