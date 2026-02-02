import pickle

from chat.chat_engine import chat_with_user


def main():
    # Load all documents (same ones used in FAISS)
    with open("./vector_db/docs.pkl", "rb") as f:
        all_documents = pickle.load(f)

    # Example filled schema (from your chatbot memory)
    filled_schema = {
        "city": "mumbai",
        "transaction": "sale",
        "property_type": "farmhouse",
        "bedrooms": 3,
        "max_price": 35000000,
        "location": "karjat",
    }

    user_query = "I want a peaceful farmhouse near nature with good connectivity"

    response = chat_with_user(
        user_query=user_query,
        filled_schema=filled_schema,
        all_documents=all_documents,
    )

    print(response)


if __name__ == "__main__":
    main()

