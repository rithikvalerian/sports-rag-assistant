"""Run with: uvicorn app:app --reload   then open http://127.0.0.1:8000/docs"""
from fastapi import FastAPI
from pydantic import BaseModel
from rag import answer

app = FastAPI(title="Sports Knowledge Assistant")


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Ask):
    return answer(body.question)