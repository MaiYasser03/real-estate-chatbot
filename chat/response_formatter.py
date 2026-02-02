def format_chat_messages(user_query, retrieved_docs, debug=None):
    from .prompts import SYSTEM_PROMPT, build_user_prompt

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(user_query, retrieved_docs, debug=debug),
        },
    ]

