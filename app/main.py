import logging
import os
import traceback

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)

load_dotenv()
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")

from app.chain import answer  # noqa: E402 — import after env is loaded

app = FastAPI(title="Hybrid RAG — LLM Research Assistant")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    route: str


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = answer(request.question)
        return QueryResponse(**result)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
