from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import os
import re
import json
from dotenv import load_dotenv
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
from docx import Document as DocxReader

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# -------------------------
# CONFIG
# -------------------------
DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"
MEMORY_FILE = "kv_memory.json"
SESSION_MAX_TURNS = 12
SPLIT_CHUNK_SIZE = 800
SPLIT_CHUNK_OVERLAP = 150

load_dotenv()
app = FastAPI(title="RAG Chat API", version="1.0")

# -------------------------
# Persistent Memory Helpers
# -------------------------
def load_kv_memory(path=MEMORY_FILE):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_kv_memory(mem, path=MEMORY_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)

kv_memory = load_kv_memory()

def parse_facts_from_text(text):
    facts = {}
    m = re.search(r"\bmy name is ([A-Z][a-zA-Z'-]+)\b", text, re.IGNORECASE)
    if not m:
        m = re.search(r"\bi am ([A-Z][a-zA-Z'-]+)\b", text, re.IGNORECASE)
    if not m:
        m = re.search(r"\bcall me ([A-Z][a-zA-Z'-]+)\b", text, re.IGNORECASE)
    if m:
        facts["name"] = m.group(1)
    m = re.search(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", text)
    if m:
        facts["email"] = m.group(1)
    m = re.search(r"\bremember that (.+)", text, re.IGNORECASE)
    if m:
        key = f"note_{len(kv_memory)}"
        facts[key] = m.group(1).strip()
    return facts

def update_kv_memory_from_text(text):
    facts = parse_facts_from_text(text)
    if not facts:
        return False
    updated = False
    for k, v in facts.items():
        if kv_memory.get(k) != v:
            kv_memory[k] = v
            updated = True
    if updated:
        save_kv_memory(kv_memory)
    return updated

# -------------------------
# OCR Helpers
# -------------------------
def extract_text_from_image(image_path):
    try:
        image = Image.open(image_path)
        return pytesseract.image_to_string(image)
    except Exception:
        return ""

def extract_text_from_pdf(pdf_path):
    try:
        pages = convert_from_path(pdf_path)
        text = ""
        for page in pages:
            text += pytesseract.image_to_string(page) + "\n"
        return text
    except Exception:
        return ""

# -------------------------
# Document Loading
# -------------------------
def load_all_documents(folder=DOCS_DIR):
    docs = []
    if not os.path.isdir(folder):
        return docs
    for filename in sorted(os.listdir(folder)):
        path = os.path.join(folder, filename)
        lower = filename.lower()
        try:
            if lower.endswith(".txt"):
                loader = TextLoader(path, encoding="utf-8")
                docs.extend(loader.load())
            elif lower.endswith(".pdf"):
                try:
                    loader = PyPDFLoader(path)
                    docs.extend(loader.load())
                except Exception:
                    text = extract_text_from_pdf(path)
                    if text.strip():
                        docs.append(Document(page_content=text, metadata={"source": filename}))
            elif lower.endswith((".jpg", ".jpeg", ".png", ".tiff")):
                text = extract_text_from_image(path)
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": filename}))
            elif lower.endswith(".csv"):
                loader = CSVLoader(path)
                docs.extend(loader.load())
            elif lower.endswith(".md"):
                loader = UnstructuredMarkdownLoader(path)
                docs.extend(loader.load())
            elif lower.endswith(".docx"):
                doc = DocxReader(path)
                text = "\n".join([p.text for p in doc.paragraphs])
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": filename}))
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    return docs

# -------------------------
# Load Docs + Embeddings
# -------------------------
print("Loading documents...")
documents = load_all_documents()
print(f"Loaded {len(documents)} documents.")

print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=SPLIT_CHUNK_SIZE, chunk_overlap=SPLIT_CHUNK_OVERLAP)
split_docs = splitter.split_documents(documents)
print(f"Created {len(split_docs)} chunks.")

print("Creating embeddings and vectorstore...")
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=split_docs, embedding=emb, persist_directory=CHROMA_DIR)

print("Loading DeepSeek model via Ollama...")
llm = ChatOllama(model="deepseek-r1:1.5b", base_url="http://127.0.0.1:11434", temperature=0.4)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

retriever_prompt = ChatPromptTemplate.from_template("""
Given the chat history and a new question, rephrase the question so it is standalone.
Chat history:
{chat_history}

Question:
{input}

Rephrased question:
""")

qa_prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Use the context below to answer the question clearly.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{input}

Answer:
""")

history_aware_retriever = create_history_aware_retriever(llm=llm, retriever=retriever, prompt=retriever_prompt)
document_chain = create_stuff_documents_chain(llm=llm, prompt=qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, document_chain)

session_buffer = []

def append_session(role, text):
    session_buffer.append({"role": role, "content": text})
    if len(session_buffer) > SESSION_MAX_TURNS * 2:
        session_buffer[:] = session_buffer[-SESSION_MAX_TURNS * 2 :]

def build_chat_history_for_retriever():
    return [(m["role"], m["content"]) for m in session_buffer]

# -------------------------
# API Endpoints
# -------------------------
class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    user_input = req.message.strip()
    if not user_input:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    update_kv_memory_from_text(user_input)
    chat_history = build_chat_history_for_retriever()

    try:
        result = rag_chain.invoke({"input": user_input, "chat_history": chat_history})
        answer = result.get("answer") or result.get("output") or ""
    except Exception as e:
        answer = f"Error during RAG: {e}"

    if "name" in kv_memory:
        answer = f"{kv_memory['name']}, {answer}"

    append_session("user", user_input)
    append_session("assistant", answer)
    return {"response": answer, "memory": kv_memory}

@app.get("/")
def root():
    return {"status": "RAG API is running", "docs_loaded": len(split_docs)}

# -------------------------
# Run server
# -------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
