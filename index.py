import os
import sys
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pinecone import Pinecone, ServerlessSpec

# Load environment variables from .env file
load_dotenv()

NOTES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_notes")
INDEX_NAME = "course-notes"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384


def _get_pinecone_index():
    """Connect to Pinecone and return the index object, creating it if needed."""
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError(
            "PINECONE_API_KEY not found. "
            "Set it in your .env file or as a HuggingFace Space secret."
        )

    pc = Pinecone(api_key=pinecone_api_key)

    existing_indexes = pc.list_indexes().names()
    if INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Using existing Pinecone index '{INDEX_NAME}'.")

    return pc.Index(INDEX_NAME)


def get_embed_model():
    """Load and return the HuggingFace embedding model."""
    print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
    return HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)


def build_index():
    """
    Full ingestion pipeline: loads documents from my_notes/, embeds them,
    and stores the vectors in Pinecone. Returns (index, embed_model).
    Use this when you want to ingest NEW documents.
    """
    # --- Validate notes directory ---
    if not os.path.isdir(NOTES_DIR):
        raise FileNotFoundError(
            f"Notes directory not found at '{NOTES_DIR}'. "
            "Create the 'my_notes/' folder and add your documents."
        )

    doc_files = [
        f for f in os.listdir(NOTES_DIR)
        if not f.startswith(".") and f != "README.md"
    ]
    if not doc_files:
        raise FileNotFoundError(
            "No documents found in 'my_notes/'. "
            "Add your PDFs, .txt, or .docx files and try again."
        )

    pinecone_index = _get_pinecone_index()
    embed_model = get_embed_model()

    # --- Load Documents ---
    print(f"Loading documents from '{NOTES_DIR}'...")
    documents = SimpleDirectoryReader(NOTES_DIR).load_data()
    print(f"Loaded {len(documents)} document chunk(s).")

    # --- Build Index & Store in Pinecone ---
    print("Building vector index (this may take a moment)...")
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
    )

    print("Index built successfully!\n")
    return index, embed_model


def load_index():
    """
    Query-only mode: connects to an EXISTING Pinecone index without
    re-ingesting documents. Use this for the chatbot / web UI.
    Returns (index, embed_model).
    """
    pinecone_index = _get_pinecone_index()
    embed_model = get_embed_model()

    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )

    print("Connected to existing index.\n")
    return index, embed_model


if __name__ == "__main__":
    build_index()
    print("Ingestion complete. You can now run: python chatbot.py")