---
title: Study Assistant
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
---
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
