# Hybrid RAG — LLM Research Assistant

## Problem Statement

Research questions about LLMs rarely fit a single retrieval pattern. Some questions need a paper ("what is the key innovation of FlashAttention?") — answered by dense retrieval over PDFs. Others need benchmark data ("which sub-7B model scores highest on MMLU?") — answered by querying a structured leaderboard CSV. A standard RAG pipeline assumes one knowledge source and one retrieval strategy, so it either misses the structured data entirely or drowns numerical questions in prose from papers.

This system solves that by routing each query to the appropriate branch before retrieval: document-only, table-only, or hybrid when both paper context and benchmark scores are needed. Routing is decided by a fast LLM classifier, keeping the expensive Sonnet calls reserved for answer synthesis. The result is a single endpoint that handles the full range of LLM research queries without forcing every question through the same retrieval path.

## Overview

A hybrid RAG system that routes queries to one of two branches:

- **Document branch:** dense retrieval over arXiv LLM-efficiency PDFs → Claude Sonnet answer with citations
- **Table branch:** pandas agent over Open LLM Leaderboard CSV → Claude Haiku answer with data
- **Hybrid branch:** combines both when the question needs paper context and benchmark scores

One FastAPI endpoint. One Streamlit UI. LLM-as-judge evaluation on the document branch. LangSmith tracing throughout. Primarily built to assist on LLM efficiency based research papers (to change, go to app/chain.py to change the prompt)

## Architecture

```
User query
    │
    ▼
 Router (claude-haiku-4-5)
    │
    ├── document ──► ChromaDB (BGE-small embeddings) ──► Claude Sonnet answer + citations
    ├── table ─────► Pandas agent (claude-haiku-4-5) ──► data answer
    └── hybrid ────► ChromaDB + Pandas agent ──────────► Claude Sonnet combined answer
```

## Setup

### 1. Create environment

```bash
git clone <repo>
cd hybrid-rag
conda env create -f environment.yml
conda activate hybrid-rag
cp .env.example .env       # fill ANTHROPIC_API_KEY and LANGCHAIN_API_KEY
```

### 2. Add papers manually

Download PDFs from arXiv or Google Scholar and place them in `data/papers/`.
The paper list I used:

| Topic | Paper |
|---|---|
| Attention efficiency | FlashAttention, FlashAttention-2 |
| Inference serving | Efficient Memory Management for LLM Serving with PagedAttention |
| Fine-tuning | LoRA: Low-Rank Adaptation of Large Language Models |
| Fine-tuning | QLoRA: Efficient Finetuning of Quantized LLMs |
| Quantization | GPTQ: Accurate Post-Training Quantization for GPT |
| Quantization | AWQ: Activation-aware Weight Quantization |
| Quantization | LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale |
| Foundation model | LLaMA: Open and Efficient Foundation Language Models |
| Foundation model | Llama 2: Open Foundation and Fine-Tuned Chat Models |
| Foundation model | Mistral 7B |
| Foundation model | Mixtral of Experts |
| Foundation model | OLMo: Accelerating the Science of Language Models |
| Foundation model | Phi-3 Technical Report |
| Foundation model | Gemma 2: Improving Open Language Models at a Practical Size |
| Reasoning | Chain-of-Thought Prompting Elicits Reasoning in Large Language Models |
| Reasoning | Tree of Thoughts: Deliberate Problem Solving with Large Language Models |
| Reasoning | Toolformer: Language Models Can Teach Themselves to Use Tools |
| Long context | LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models |
| Compression | LLMLingua: Compressing Prompts for Accelerated Inference |
| Theory | Scaling Laws for Neural Language Models |

Minimum to get started: **5 PDFs** covering different topics.

### 3. Add leaderboard data

Export `leaderboard.csv` from the [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) and place it in `data/`.

Alternatively, fetch programmatically:
```bash
python -c "from datasets import load_dataset; load_dataset('open-llm-leaderboard/contents', split='train').to_pandas().to_csv('data/leaderboard.csv', index=False)"
```

### 4. Build the index and run

```bash
make ingest    # chunk PDFs → embed → ChromaDB (~2 min)
# now open two terminals and then open each one in each of the terminal 
make run       # FastAPI on :8000
make ui        # Streamlit on :8501 (separate terminal)
```

## Example Queries

| Query | Route |
|---|---|
| "What is the key innovation of FlashAttention?" | document 🔵 |
| "Which sub-7B model scores highest on MMLU?" | table 🟢 |
| "What quantization methods exist and how do they rank on ARC?" | hybrid 🟠 |

## API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does PagedAttention solve?"}'
```

Response:
```json
{
  "answer": "PagedAttention [2309.06180] eliminates memory fragmentation...",
  "sources": ["2309.06180"],
  "route": "document"
}
```

## Evaluation (LLM-as-judge)

Uses Claude Haiku to score three metrics on the 15 labeled questions in `eval/test_questions.json`:

```bash
make eval    # runs eval/evaluate.py → writes eval/eval_results.csv
```

Custom judge results are cached in `eval/judge_cache.json` after the first run — subsequent `make eval` calls skip straight to RAGAS. To force a full re-run (e.g. after adding more papers):

```bash
rm eval/judge_cache.json && make eval
```

| Metric | All questions (n=15) | Relevant only (n=6)* |
|---|---|---|
| Faithfulness | 0.93 | 0.83 |
| Answer Relevancy | 0.38 | 0.96 |
| Context Recall | 0.22 | 0.54 |

*Relevant only: excludes questions where no matching paper exists in the corpus. (I did this because I didn't download all the papers)

## Tests

```bash
make test                             # unit tests (no ChromaDB required)
pytest tests/ -v -m integration      # requires ingest + running API
```

## Tech Stack

| Category | Technology |
|---|---|
| **LLM** | Anthropic Claude API (`claude-sonnet-4-6`, `claude-haiku-4-5-20251001`) |
| **Embeddings** | `BAAI/bge-small-en-v1.5` via `sentence-transformers` (local, ~120MB) |
| **Vector store** | ChromaDB (local, no server needed) |
| **RAG framework** | LangChain (`langchain`, `langchain-anthropic`, `langchain-community`) |
| **PDF loading** | PyPDF via `langchain-community` |
| **Table agent** | LangChain pandas agent (`langchain-experimental`) |
| **API** | FastAPI + Uvicorn |
| **UI** | Streamlit |
| **Evaluation** | LLM-as-judge (Claude Haiku) — faithfulness, answer relevancy, context recall |
| **Tracing** | LangSmith (optional) |
| **Environment** | Conda + Python 3.11 |