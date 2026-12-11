# 20.5 Automated Regression Testing
import json
import time
import importlib.util
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Callable

# Load RAGEvalCase and run_eval_suite from 20.4_llm_judge.py
_spec = importlib.util.spec_from_file_location("llm_judge", Path(__file__).parent / "20.4_llm_judge.py")
_judge_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_judge_mod)
RAGEvalCase = _judge_mod.RAGEvalCase
run_eval_suite = _judge_mod.run_eval_suite


@dataclass
class RegressionTestCase:
    id: str
    input: dict          # request payload
    expected: dict       # expected keys/values in response
    eval_fns: list[str]  # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str = "baselines/eval_baseline.json"):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text())
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2))
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric": metric,
                    "baseline": baseline_score,
                    "current": current_score,
                    "drop": round(drop, 4),
                })
        return regressions


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(
            RAGEvalCase(
                question=tc["question"],
                context=context or tc.get("context", ""),
                answer=result.get("answer", ""),
                ground_truth=tc["ground_truth"],
            )
        )

    current_results = run_eval_suite(eval_cases)
    regressions = suite.compare_to_baseline(current_results)

    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} -> {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True


if __name__ == "__main__":
    def sample_pipeline(question: str) -> dict:
        data = {
            "What is RAG?": (
                "RAG combines document retrieval with an LLM to generate grounded answers.",
                "RAG combines external document retrieval with a language model so answers are grounded in retrieved context.",
            ),
            "What is tracing?": (
                "Tracing records spans and latency across each step of an AI pipeline.",
                "Tracing tracks execution spans, durations, and metadata across pipeline steps.",
            ),
        }
        answer, src = data.get(question, ("No answer", ""))
        return {"answer": answer, "sources": [{"text": src}]}

    test_cases = [
        {
            "question": "What is RAG?",
            "context": "RAG combines external document retrieval with a language model so answers are grounded in retrieved context.",
            "ground_truth": "RAG combines document retrieval with an LLM to generate grounded answers.",
        },
        {
            "question": "What is tracing?",
            "context": "Tracing tracks execution spans, durations, and metadata across pipeline steps.",
            "ground_truth": "Tracing records spans and latency across each step of an AI pipeline.",
        },
    ]

    baseline_file = Path(__file__).parent / "baselines" / "eval_baseline.json"
    suite = RegressionSuite(baseline_path=str(baseline_file))

    print("1. Menjalankan regression check:")
    run_regression_check(sample_pipeline, test_cases, suite)

    print("\n2. Simulasi deteksi regresi terhadap baseline:")
    suite._baseline = {"summary": {"faithfulness": 0.95, "relevance": 0.90}}
    simulated_drop = {"summary": {"faithfulness": 0.80, "relevance": 0.88}}
    regressions = suite.compare_to_baseline(simulated_drop, threshold=0.05)
    print("Regressions found:", regressions)