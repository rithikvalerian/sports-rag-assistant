"""Core RAG logic: chunk -> embed -> store (ingest) and retrieve -> answer (query)."""
import os
from dotenv import load_dotenv
load_dotenv()  # reads keys from the .env file in this folder

import chromadb
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

EMB_MODEL = os.getenv("EMB_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-6-luna")  
CHAT_KWARGS = {}  # reasoning models reject a custom temperature, so none is set

llm = wrap_openai(OpenAI())  # wrapped so every call shows up in LangSmith
db = chromadb.PersistentClient(path="chroma_db")
col = db.get_or_create_collection("study", metadata={"hnsw:space": "cosine"})


def chunk_words(text: str, size: int = 200, overlap: int = 40):
    words = text.split()
    step = size - overlap
    for i in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[i:i + size])


def embed(texts):
    out = llm.embeddings.create(model=EMB_MODEL, input=texts)
    return [d.embedding for d in out.data]


@traceable(name="retrieve")
def retrieve(question: str, k: int = 8):
    res = col.query(query_embeddings=embed([question]), n_results=k)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


@traceable(name="answer")
def answer(question: str, k: int = 8):
    chunks = retrieve(question, k)
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    msg = [
        {"role": "system", "content": (
            "You are a study assistant. Answer ONLY from the context. "
            "If the context does not contain the answer, say you don't know. "
            "Mention the source names you used in square brackets.")},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    resp = llm.chat.completions.create(model=CHAT_MODEL, messages=msg, **CHAT_KWARGS)
    return {
        "answer": resp.choices[0].message.content,
        "sources": sorted({c["source"] for c in chunks}),
    }