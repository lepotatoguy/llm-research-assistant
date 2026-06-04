"""
Evaluation using Claude Haiku as LLM judge.
Scores three metrics: faithfulness, answer relevancy, context recall.
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

from anthropic import Anthropic
from app.chain import answer as get_answer
from app.retriever import retrieve

_client = Anthropic()

FAITHFULNESS_PROMPT = """Given the context and an answer, score whether the answer contains ONLY information present in the context.
Score 1 if fully faithful, 0 if it adds outside information.
Context: {context}
Answer: {answer}
Return JSON only: {{"score": 0 or 1, "reason": "<one sentence>"}}"""

RELEVANCY_PROMPT = """Rate how relevant the answer is to the question. Score 0.0-1.0 in steps of 0.25.
Question: {question}
Answer: {answer}
Return JSON only: {{"score": 0.0-1.0, "reason": "<one sentence>"}}"""

RECALL_PROMPT = """Rate how much of the ground truth information is present in the retrieved context. Score 0.0-1.0 in steps of 0.25.
Question: {question}
Ground truth: {ground_truth}
Context: {context}
Return JSON only: {{"score": 0.0-1.0, "reason": "<one sentence>"}}"""

CACHE_PATH = os.path.join(os.path.dirname(__file__), "judge_cache.json")


def _judge(prompt: str) -> dict:
    resp = _client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Judge returned no JSON: {text!r}")
    return json.loads(match.group())


def collect_data(test_cases: list) -> tuple[list, dict]:
    rows = []
    ragas_data: dict = {
        "question": [], "answer": [], "contexts": [], "ground_truth": []
    }
    for tc in test_cases:
        q = tc["question"]
        result = get_answer(q)
        if result["route"] == "table":
            print(f"  Skip (table route): {q[:60]}")
            continue
        chunks = retrieve(q, k=5)
        context_texts = [c.page_content for c in chunks]
        context_str = "\n\n".join(context_texts)

        faith = _judge(FAITHFULNESS_PROMPT.format(context=context_str, answer=result["answer"]))
        relev = _judge(RELEVANCY_PROMPT.format(question=q, answer=result["answer"]))
        recall = _judge(RECALL_PROMPT.format(question=q, ground_truth=tc["ground_truth"], context=context_str))

        rows.append({
            "question": q,
            "answer": result["answer"],
            "route": result["route"],
            "faithfulness": faith["score"],
            "answer_relevancy": relev["score"],
            "context_recall": recall["score"],
        })
        ragas_data["question"].append(q)
        ragas_data["answer"].append(result["answer"])
        ragas_data["contexts"].append(context_texts)
        ragas_data["ground_truth"].append(tc["ground_truth"])

        print(f"  [{len(rows)}] {q[:55]}")
        print(f"       faith={faith['score']}  relev={relev['score']}  recall={recall['score']}")

    return rows, ragas_data


def load_cache():
    if not os.path.exists(CACHE_PATH):
        return None
    with open(CACHE_PATH) as f:
        cached = json.load(f)
    print(f"  Loaded from cache ({len(cached['rows'])} rows). Delete {CACHE_PATH} to re-run judge.")
    return cached["rows"], cached["ragas_data"]


def save_cache(rows, ragas_data):
    with open(CACHE_PATH, "w") as f:
        json.dump({"rows": rows, "ragas_data": ragas_data}, f)


def run_eval():
    eval_path = os.path.join(os.path.dirname(__file__), "test_questions.json")
    with open(eval_path) as f:
        test_cases = json.load(f)

    cached = load_cache()
    if cached:
        rows, ragas_data = cached
    else:
        print("Running LLM-as-judge evaluation...")
        rows, ragas_data = collect_data(test_cases)
        save_cache(rows, ragas_data)
        print(f"  Cached to {CACHE_PATH}")

    if not rows:
        print("No document-branch results to evaluate.")
        return

    n = len(rows)
    relevant_rows = [r for r in rows if r["answer_relevancy"] > 0]
    nrel = len(relevant_rows)

    print(f"\n{'='*65}")
    print(f"{'Metric':<22} {'All (n=%d)' % n:>20} {'Relevant only (n=%d)' % nrel:>20}")
    print(f"{'-'*65}")
    for key in ["faithfulness", "answer_relevancy", "context_recall"]:
        all_avg = sum(r[key] for r in rows) / n
        rel_avg = sum(r[key] for r in relevant_rows) / nrel if nrel else float("nan")
        print(f"  {key:<20} {all_avg:>20.2f} {rel_avg:>20.2f}")
    print(f"{'='*65}")
    print(f"  'Relevant only' excludes questions with no matching paper in corpus")

    out_path = os.path.join(os.path.dirname(__file__), "eval_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Results saved to {out_path}")


if __name__ == "__main__":
    run_eval()
