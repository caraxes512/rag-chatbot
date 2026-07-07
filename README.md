# 📚 Study Assistant — RAG Chatbot

An intelligent, high-performance Retrieval-Augmented Generation (RAG) chatbot designed to act as a personal study companion. It ingests your course notes, textbooks, and past exam papers, allowing you to query them in natural language with sub-second response times.

Built with a fully decoupled pipeline, the app optimizes vector database usage by separating the document ingestion phase from the query-only chat interface.

---

## 🚀 Key Features

*   **Lightning-Fast Inference:** Powered by LLaMA 3.3 (70B) via Groq API for near-instant responses.
*   **Persistent Vector Storage:** Utilizes a cloud-based serverless Pinecone vector index.
*   **Dual Interfaces:** Includes a sleek Gradio Web UI for desktop/mobile and a clean CLI terminal mode for fast local testing[cite: 1, 2, 4].
*   **Context-Aware Chat:** Leverages `condense_plus_context` and a dynamic conversational memory buffer to handle multi-turn follow-up questions gracefully[cite: 1, 2].
*   **Cost-Efficient Embeddings:** Uses `bge-small-en-v1.5` locally, bypassing the need for paid embedding APIs.

---

## 🛠️ Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Framework** | LlamaIndex (`core`) | RAG orchestration & data management |
| **LLM Inference** | Groq (`llama-3.3-70b-versatile`) | Natural language understanding & generation |
| **Vector Database**| Pinecone | Serverless cloud indexing and semantic retrieval |
| **Embeddings** | HuggingFace (`BAAI/bge-small-en-v1.5`) | Local text chunk vectorization[cite: 3, 4] |
| **User Interface** | Gradio (v5+) / CLI Terminal | Web UI deployment and interactive CLI loop[cite: 1, 2, 4, 5] |

---

## 📂 Project Structure

```text
├── my_notes/           # Drop your PDFs, .txt, or .docx files here[cite: 3, 4]
├── app.py              # Gradio web application entrypoint
├── chatbot.py          # Terminal/CLI interactive chat interface
├── index.py            # Core logic: Ingests documents and loads vector store[cite: 1, 2, 3]
├── requirements.txt    # Python dependencies[cite: 4, 5]
└── .env.example        # Template for environment variables[cite: 2, 4]
# 📚 Study Assistant — RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions from your course notes and study materials.

## Tech Stack

- **LlamaIndex** — RAG orchestration
- **Pinecone** — Vector database (cloud)
- **HuggingFace `bge-small-en-v1.5`** — Embeddings (local)
- **Groq (LLaMA 3 70B)** — LLM inference
- **Gradio** — Web interface

## Setup

1. **Clone this Space** or push your code to a new HuggingFace Space.

2. **Add your secrets** in the Space Settings → Secrets:
   - `PINECONE_API_KEY`
   - `GROQ_API_KEY`

3. **Add your study materials** to the `my_notes/` folder (PDFs, .txt, .docx).

4. **Ingest your documents** — run `python index.py` locally once to upload vectors to Pinecone. The Space itself only queries the existing index.

## Local Development

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your API keys
python index.py         # ingest documents (once)
python app.py           # start web UI at http://localhost:7860
```

## CLI Mode

```bash
python chatbot.py       # terminal-based chat
```
