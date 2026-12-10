"""Automated evaluation runner measuring Precision, Recall, Answer Correctness, Context Accuracy, Unsupported Rate, and Latency."""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import AppConfig, DEFAULT_KB_PATH
from app.orchestrator import PortfolioChatOrchestrator


def run_evaluation(dataset_path: Path | None = None, top_k: int = 5) -> Dict[str, Any]:
    ds_path = dataset_path or (Path(__file__).resolve().parent / "eval_dataset.json")
    data = json.loads(ds_path.read_text(encoding="utf-8"))

    orchestrator = PortfolioChatOrchestrator(AppConfig(knowledge_base_path=DEFAULT_KB_PATH))

    total_questions = 0
    correct_answers = 0
    latencies_ms: List[float] = []

    retrieval_precisions: List[float] = []
    retrieval_recalls: List[float] = []

    context_total = 0
    context_correct = 0

    refusal_total = 0
    unsupported_leaks = 0  # cases where unsupported/OOD wrongly answered instead of refusing

    per_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    failures: List[Dict[str, Any]] = []

    # 1. Single-turn evaluation
    for item in data["single_turn_cases"]:
        total_questions += 1
        cat = item["category"]
        per_category[cat]["total"] += 1

        _, res = orchestrator.chat(item["query"], session_id=f"eval_single_{item['id']}")
        latencies_ms.append(res.latency_ms)

        expected_dec = item["expected_decision"]
        decision_ok = res.decision == expected_dec

        # Fact correctness check
        ans_low = res.answer.lower()
        missing_facts = [f for f in item["expected_facts"] if f.lower() not in ans_low]
        passed = decision_ok and len(missing_facts) == 0

        if passed:
            correct_answers += 1
            per_category[cat]["passed"] += 1
        else:
            failures.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "query": item["query"],
                    "expected_decision": expected_dec,
                    "actual_decision": res.decision,
                    "intent": res.intent,
                    "missing_facts": missing_facts,
                    "answer_preview": res.answer[:220],
                }
            )

        # Retrieval precision & recall on grounded answer cases (normalize optional leading "N. " section numbers)
        expected_sections = {
            sec.split(". ", 1)[1].strip().upper() if ". " in sec and sec.split(". ", 1)[0].isdigit() else sec.strip().upper()
            for sec in item.get("expected_sections", [])
        }
        if expected_dec == "answer" and expected_sections:
            retrieved_sections = [s.section_title.strip().upper() for s in res.sources[:top_k]]
            hits = sum(1 for sec in retrieved_sections if sec in expected_sections)
            prec = hits / max(len(retrieved_sections), 1)
            rec = len(set(retrieved_sections) & expected_sections) / len(expected_sections)
            retrieval_precisions.append(prec)
            retrieval_recalls.append(rec)

        # Unsupported / Out-of-domain leak tracking
        if expected_dec in ("unsupported", "out_of_domain"):
            refusal_total += 1
            if res.decision == "answer":
                unsupported_leaks += 1

    # 2. Multi-turn dialog evaluation
    for dialog in data["multi_turn_dialogs"]:
        sid = f"eval_{dialog['dialog_id']}"
        orchestrator.create_session(sid)

        for turn in dialog["turns"]:
            total_questions += 1
            cat = turn["category"]
            per_category[cat]["total"] += 1

            _, res = orchestrator.chat(turn["query"], session_id=sid)
            latencies_ms.append(res.latency_ms)

            decision_ok = res.decision == turn["expected_decision"]
            ans_low = res.answer.lower()
            missing_facts = [f for f in turn["expected_facts"] if f.lower() not in ans_low]

            ctx_ok = True
            if turn.get("expect_context_resolution"):
                context_total += 1
                resolved_low = res.resolved_query.lower()
                missing_res = [r for r in turn["expected_resolved_contains"] if r.lower() not in resolved_low]
                ctx_ok = res.was_context_resolved and len(missing_res) == 0
                if ctx_ok:
                    context_correct += 1

            passed = decision_ok and len(missing_facts) == 0 and ctx_ok
            if passed:
                correct_answers += 1
                per_category[cat]["passed"] += 1
            else:
                failures.append(
                    {
                        "id": turn["id"],
                        "category": cat,
                        "query": turn["query"],
                        "resolved_query": res.resolved_query,
                        "expected_decision": turn["expected_decision"],
                        "actual_decision": res.decision,
                        "intent": res.intent,
                        "ctx_ok": ctx_ok,
                        "missing_facts": missing_facts,
                        "answer_preview": res.answer[:220],
                    }
                )

    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat) if sorted_lat else 0.0
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0

    report = {
        "total_questions": total_questions,
        "answer_correctness": round(correct_answers / max(total_questions, 1), 4),
        "correct_count": correct_answers,
        "retrieval_precision_at_k": round(statistics.mean(retrieval_precisions), 4) if retrieval_precisions else 0.0,
        "retrieval_recall_at_k": round(statistics.mean(retrieval_recalls), 4) if retrieval_recalls else 0.0,
        "context_resolution_accuracy": round(context_correct / max(context_total, 1), 4),
        "context_resolved_count": f"{context_correct}/{context_total}",
        "unsupported_answer_rate": round(unsupported_leaks / max(refusal_total, 1), 4),
        "refusal_accuracy": round((refusal_total - unsupported_leaks) / max(refusal_total, 1), 4),
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "max": round(max(latencies_ms), 2) if latencies_ms else 0.0,
        },
        "per_category": {
            k: {
                "passed": v["passed"],
                "total": v["total"],
                "accuracy": round(v["passed"] / max(v["total"], 1), 4),
            }
            for k, v in sorted(per_category.items())
        },
        "failures": failures,
    }
    return report


def main() -> None:
    report = run_evaluation()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
