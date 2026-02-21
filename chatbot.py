import os
import sys
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.groq import Groq
from index import build_index

# Load environment variables from .env file
load_dotenv()

def main():
    # --- Validate Groq API key ---
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        sys.exit(
            "Error: GROQ_API_KEY not found.\n"
            "Create a .env file (see .env.example) and add your Groq API key."
        )

    # --- Build the vector index ---
    print("Setting up the study assistant...\n")
    index, embed_model = build_index()

    # --- Configure LLM ---
    llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_api_key)

    Settings.llm = llm
    Settings.embed_model = embed_model

    # --- Create Chat Engine ---
    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        memory=ChatMemoryBuffer.from_defaults(token_limit=4000),
        system_prompt=(
            "You are a helpful study assistant. Answer questions based on the "
            "provided course notes and past exam papers. If the answer isn't in "
            "the notes, say so clearly."
        ),
        verbose=True,
    )

    # --- Interactive Chat Loop ---
    print("Study Assistant Ready! Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.strip().lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not question.strip():
            continue

        try:
            response = chat_engine.chat(question)
            print(f"Assistant: {response}\n")
        except Exception as e:
            print(f"Error generating response: {e}\n")

if __name__ == "__main__":
    main()