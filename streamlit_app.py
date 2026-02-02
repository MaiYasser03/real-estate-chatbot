import json
import os

import streamlit as st

from controllers.schema_controller import update_schema_with_llm
from chat.chat_engine import chat_with_user
from schema.search_schema import default_search_schema


st.set_page_config(page_title="Real Estate Assistant", page_icon="🏠", layout="wide")


def init_state():
    if "schema" not in st.session_state:
        st.session_state.schema = default_search_schema()
    if "messages" not in st.session_state:
        # Chat transcript for UI
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Tell me what kind of property you’re looking for (city + any preferences like budget, bedrooms, location).",
            }
        ]
    if "done" not in st.session_state:
        st.session_state.done = False
    if "mode" not in st.session_state:
        # "schema" -> collect requirements; "rag" -> answer using retrieved properties + Groq
        st.session_state.mode = "schema"


def reset():
    st.session_state.schema = default_search_schema()
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Tell me what kind of property you’re looking for (city + any preferences like budget, bedrooms, location).",
        }
    ]
    st.session_state.done = False
    st.session_state.mode = "schema"


init_state()


with st.sidebar:
    st.header("Settings")
    st.caption("Make sure `GROQ_API_KEY` is set in your environment.")
    if not os.getenv("GROQ_API_KEY"):
        st.warning("`GROQ_API_KEY` is not set. The chatbot won’t work until you set it.")

    st.subheader("Current schema")
    st.json(st.session_state.schema)

    cols = st.columns(2)
    with cols[0]:
        if st.button("Reset", use_container_width=True):
            reset()
            st.rerun()
    with cols[1]:
        if st.button("Copy schema JSON", use_container_width=True):
            st.code(json.dumps(st.session_state.schema, indent=2), language="json")


st.title("🏠 Real Estate Assistant")
st.caption("Fills a property search schema via LLM (Groq).")


# Render chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])


if st.session_state.done and st.session_state.mode == "schema":
    # move to RAG chat mode after schema is complete
    st.session_state.mode = "rag"


user_msg = st.chat_input("Describe what you want (e.g., '2 BHK in Mumbai under 1.5 Cr in Andheri').")
if user_msg:
    st.session_state.messages.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if st.session_state.mode == "schema":
                try:
                    result = update_schema_with_llm(st.session_state.schema, user_msg)
                except Exception as e:
                    st.error(f"LLM error: {e}")
                    st.stop()

                updated = result.get("updated_schema", {}) or {}
                for k, v in updated.items():
                    st.session_state.schema[k] = v

                next_q = result.get("next_question")
                if next_q:
                    bot_text = str(next_q).strip()
                    st.session_state.messages.append({"role": "assistant", "content": bot_text})
                    st.markdown(bot_text)
                else:
                    st.session_state.done = True
                    st.session_state.mode = "rag"
                    bot_text = "Thanks — I’ll now search matching properties and suggest the best options."
                    st.session_state.messages.append({"role": "assistant", "content": bot_text})
                    st.markdown(bot_text)

            else:
                # RAG chat mode: use filled schema + retrieval + Groq answer
                try:
                    # Allow the user to keep refining constraints in RAG mode too
                    result = update_schema_with_llm(st.session_state.schema, user_msg)
                    updated = result.get("updated_schema", {}) or {}
                    for k, v in updated.items():
                        st.session_state.schema[k] = v

                    # If required info becomes missing, ask follow-up instead of running RAG
                    next_q = result.get("next_question")
                    missing_required = result.get("missing_required") or []
                    if next_q and missing_required:
                        bot_text = str(next_q).strip()
                        st.session_state.messages.append({"role": "assistant", "content": bot_text})
                        st.markdown(bot_text)
                        st.rerun()

                    answer = chat_with_user(
                        user_query=user_msg,
                        filled_schema=st.session_state.schema,
                        all_documents=None,
                    )
                except Exception as e:
                    st.error(f"RAG/Groq error: {e}")
                    st.stop()

                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)

    st.rerun()

