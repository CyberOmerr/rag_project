# RAG Chat API

Minimal Retrieval-Augmented-Generation (RAG) demo using FastAPI + LangChain components.

## What it is
- Loads documents from `./docs`, splits and embeds them, stores vectors in `./chroma_db`.
- Exposes a small FastAPI chat endpoint in `rag_api.py` that uses an Ollama LLM to answer questions with retrieval.

## Prerequisites
- Python 3.10+.
- System packages:
  - Tesseract OCR (for `pytesseract`).
  - Poppler (for `pdf2image`): on Debian/Ubuntu `sudo apt-get install -y poppler-utils`.
- Optional: Ollama running locally if you plan to use `langchain_ollama.ChatOllama`.

## Install
```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt# rag_project
