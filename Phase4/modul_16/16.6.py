# 16.6 RAG Evaluation Framework
import os
import json
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
    base_url=os.environ.get("OPENAI_API_BASE", "http://localhost:11434/v1"),
)


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """Score how well the answer addresses the question."""
    response = client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_context_recall(context: str, ground_truth: str) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = client.chat.completions.create(
        model="qwen2.5:3b",
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def run_rag_eval(test_cases: list[dict], pipeline) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        context = "\n\n".join(c["doc_id"] for c in output["sources"])  # simplified
        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


if __name__ == "__main__":
    sample_res = [
        RAGEvalResult(
            question="What is RAG?",
            answer="RAG retrieves relevant documents and injects them into the LLM context.",
            context="RAG retrieves documents at inference time and injects them into the prompt.",
            ground_truth="RAG retrieves external documents to ground LLM generation.",
            faithfulness=evaluate_faithfulness(
                "RAG retrieves relevant documents and injects them into the LLM context.",
                "RAG retrieves documents at inference time and injects them into the prompt.",
            ),
            answer_relevance=evaluate_answer_relevance(
                "What is RAG?",
                "RAG retrieves relevant documents and injects them into the LLM context.",
            ),
            context_recall=evaluate_context_recall(
                "RAG retrieves documents at inference time and injects them into the prompt.",
                "RAG retrieves external documents to ground LLM generation.",
            ),
        )
    ]
    print_eval_report(sample_res)
