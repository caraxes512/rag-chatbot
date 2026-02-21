import os
import gradio as gr
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.groq import Groq
from index import load_index, build_index

load_dotenv()

# ---------------------------------------------------------------------------
# Startup: connect to or build the index
# ---------------------------------------------------------------------------
def initialize():
    """Load the vector index and create the chat engine."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not found. "
            "Set it in your .env file or as a HuggingFace Space secret."
        )

    # Try to connect to an existing Pinecone index first.
    # If you haven't ingested yet, run `python index.py` once beforehand.
    try:
        index, embed_model = load_index()
    except Exception:
        print("No existing index found — running full ingestion...")
        index, embed_model = build_index()

    llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
    Settings.llm = llm
    Settings.embed_model = embed_model

    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        memory=ChatMemoryBuffer.from_defaults(token_limit=4000),
        system_prompt=(
            "You are a helpful study assistant. Answer questions based on the "
            "provided course notes and past exam papers. If the answer isn't in "
            "the notes, say so clearly."
        ),
    )
    return chat_engine


print("⏳ Initializing Study Assistant...")
chat_engine = initialize()
print("✅ Ready!")

# ---------------------------------------------------------------------------
# Gradio Chat Interface
# ---------------------------------------------------------------------------
def respond(message, history):
    """Handle a single chat message and return the assistant's response."""
    if not message.strip():
        return ""
    try:
        response = chat_engine.chat(message)
        return str(response)
    except Exception as e:
        return f"⚠️ Error: {e}"


# --- Build the UI ---
demo = gr.ChatInterface(
    fn=respond,
    title="📚 Study Assistant",
    description="*Ask any question about your course notes — powered by RAG + LLaMA 3*",
    textbox=gr.Textbox(placeholder="Type your question here...", container=False, scale=7),
    examples=["Summarize Unit 1", "What are the key concepts?", "Explain the main topics"],
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="blue",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
    )
