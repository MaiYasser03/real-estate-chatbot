from schema.search_schema import default_search_schema
from controllers.schema_controller import update_schema_with_llm

schema = default_search_schema()

print("🏠 Real Estate Assistant\n")

while True:
    user_input = input("User: ")

    result = update_schema_with_llm(schema, user_input)

    # Update schema
    for k, v in result.get("updated_schema", {}).items():
        schema[k] = v

    print("\n🧠 Current Schema:")
    print(schema)

    # Ask next question or stop
    next_q = result.get("next_question")
    if not next_q:
        print("\n✅ Schema complete or user stopped.")
        break

    print(f"\nBot: {next_q}")
