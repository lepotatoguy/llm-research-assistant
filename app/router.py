import json
import re
from enum import Enum

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel


class Route(str, Enum):
    DOCUMENT = "document"
    TABLE = "table"
    HYBRID = "hybrid"


class RouterOutput(BaseModel):
    route: Route
    reason: str


ROUTER_SYSTEM = """You route research questions to the correct data source.

Available sources:
- document: arXiv papers on LLM efficiency (FlashAttention, vLLM, LoRA, QLoRA, quantization, speculative decoding, etc.)
- table: Open LLM Leaderboard data (model names, parameters, benchmark scores: MMLU, ARC, HellaSwag, TruthfulQA, GSM8K)
- hybrid: question needs both paper content AND benchmark scores

Return JSON only: {"route": "document"|"table"|"hybrid", "reason": "<one sentence>"}"""

_llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0,
    max_tokens=256,
)


def _extract_text(content) -> str:
    """Handle both string and list-of-blocks content from langchain-anthropic."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return next((b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"), "")
    return str(content)


def route_query(question: str) -> RouterOutput:
    response = _llm.invoke([
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user", "content": question},
    ])
    text = _extract_text(response.content).strip()

    # tolerate JSON wrapped in markdown code fences
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Router returned no JSON. Raw response: {text!r}")

    data = json.loads(match.group())
    return RouterOutput(**data)
