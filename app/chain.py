from app.router import route_query, Route
from app.retriever import retrieve
from app.table_agent import query_table
from langchain_anthropic import ChatAnthropic

ANSWER_SYSTEM = """You are a research assistant specializing in LLM efficiency.
Answer the question using ONLY the provided context.
Cite paper IDs (e.g. [2205.14135]) inline when referencing specific claims.
If the context does not contain enough information, say so explicitly."""

_llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
    max_tokens=1024,
)


def answer(question: str) -> dict:
    route = route_query(question)

    if route.route == Route.DOCUMENT:
        chunks = retrieve(question, k=5)
        context = "\n\n---\n\n".join([
            f"[{c.metadata['paper_id']}] {c.page_content}" for c in chunks
        ])
        sources = list(set(c.metadata["paper_id"] for c in chunks))
        response = _llm.invoke([
            {"role": "user", "content": f"{ANSWER_SYSTEM}\n\nContext:\n{context}\n\nQuestion: {question}"}
        ])
        return {
            "answer": response.content,
            "sources": sources,
            "route": route.route,
        }

    elif route.route == Route.TABLE:
        table_answer = query_table(question)
        return {
            "answer": table_answer,
            "sources": ["leaderboard.csv"],
            "route": route.route,
        }

    else:  # HYBRID
        chunks = retrieve(question, k=4)
        doc_context = "\n\n---\n\n".join([
            f"[{c.metadata['paper_id']}] {c.page_content}" for c in chunks
        ])
        table_answer = query_table(question)
        combined_context = f"PAPERS:\n{doc_context}\n\nBENCHMARK DATA:\n{table_answer}"
        sources = list(set(c.metadata["paper_id"] for c in chunks)) + ["leaderboard.csv"]
        response = _llm.invoke([
            {"role": "user", "content": f"{ANSWER_SYSTEM}\n\nContext:\n{combined_context}\n\nQuestion: {question}"}
        ])
        return {
            "answer": response.content,
            "sources": sources,
            "route": route.route,
        }
