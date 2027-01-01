"""
Reusable 50-question retrieval evaluation script for Levels 2+.

Features:
  - Uses eval/questions_50.json (keeps eval/questions.json untouched).
  - Strict multi-section scoring: requires ALL expected_source_ids in top_k
    by default (use "match_mode": "any" on a question when one suffices, e.g. q44).
  - Exact regex marker matching for TXT baseline (mode="txt") and exact _id
    matching for structured JSON namespaces (mode="json").
  - Prints breakdowns by difficulty (easy/medium/hard), category, and OOS.
  - Saves retrieved chunks + expected_answer for upcoming LLM generation checks
    (answer correctness, faithfulness, citation accuracy, refusal rate).

Example:
    python src/eval_50.py --namespace level2_txt_baseline --mode txt --out eval/results_level2_50.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone.models.documents.score_by import EmbedQuery

DEFAULT_EVAL_PATH = Path("eval/questions_50.json")


def match_expected_ids(hit: dict, expected_ids: list[str], mode: str) -> set[str]:
    """Return the subset of expected_ids satisfied by one retrieved chunk."""
    found: set[str] = set()
    if mode == "json":
        doc_id = hit.get("_id", "")
        for eid in expected_ids:
            # Exact ID or child-chunk IDs like "bnss_sec_2_part1", "bnss_sec_2_def_b", "bnss_sec_2_sub2"
            if (
                doc_id == eid
                or doc_id.startswith(f"{eid}_part")
                or doc_id.startswith(f"{eid}_def_")
                or doc_id.startswith(f"{eid}_sub")
            ):
                found.add(eid)
    else:
        text = hit.get("chunk_text", "")
        for eid in expected_ids:
            # Exact header marker regex — prevents bnss_sec_2 matching bnss_sec_267
            if re.search(rf"\[{re.escape(eid)}\s*\|", text):
                found.add(eid)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--namespace", default="level2_txt_baseline")
    parser.add_argument("--mode", choices=["txt", "json"], default="txt")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("eval/results_level2_50.json"))
    args = parser.parse_args()

    load_dotenv(".env")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    questions = json.loads(args.eval_path.read_text(encoding="utf-8"))

    detailed = []
    strict_hits = []
    any_hits = []
    strict_rrs = []
    latencies = []
    ans_top_scores = []
    oos_top_scores = []
    by_diff = defaultdict(list)
    by_cat = defaultdict(list)

    print(
        f"=== EVALUATING '{args.namespace}' (mode={args.mode}, top_k={args.top_k}, "
        f"{len(questions)} questions) ===\n"
    )

    for q in questions:
        t0 = time.perf_counter()
        resp = index.documents.search(
            namespace=args.namespace,
            score_by=[EmbedQuery(field="chunk_text", query=q["question"])],
            top_k=args.top_k,
            include_fields=["chunk_text", "title"],
        )
        latency = time.perf_counter() - t0
        latencies.append(latency)

        matches = resp.to_dict().get("matches", [])
        top_score = round(matches[0]["_score"], 4) if matches else 0.0

        # Out-of-scope questions (q15, q48, q49, q50)
        if q["category"] == "out_of_scope":
            oos_top_scores.append(top_score)
            print(f"  {q['id']} [OOS    ] score={top_score:.4f} | {latency:.2f}s | {q['question'][:52]}")
            detailed.append({
                "id": q["id"],
                "difficulty": q["difficulty"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "top_score": top_score,
                "latency_s": round(latency, 3),
                "retrieved": [
                    {"rank": r, "_id": m["_id"], "score": round(m["_score"], 4), "chunk_text": m.get("chunk_text", "")}
                    for r, m in enumerate(matches, 1)
                ],
                "generation_eval": {
                    "status": "pending_llm",
                    "answer_correct": None,
                    "faithful": None,
                    "citation_correct": None,
                    "refused_correctly": None,
                },
            })
            continue

        expected = q["expected_source_ids"]
        match_mode = q.get("match_mode", "all")  # strict ALL by default!

        seen_found: set[str] = set()
        first_hit_rank: int | None = None
        complete_rank: int | None = None
        id_first_rank: dict[str, int] = {}

        for rank, m in enumerate(matches, start=1):
            newly = match_expected_ids(m, expected, args.mode)
            for eid in newly:
                if eid not in id_first_rank:
                    id_first_rank[eid] = rank
            if newly and first_hit_rank is None:
                first_hit_rank = rank
            seen_found |= newly
            if complete_rank is None:
                if match_mode == "any" and seen_found:
                    complete_rank = rank
                elif match_mode == "all" and seen_found >= set(expected):
                    complete_rank = rank

        is_strict_hit = 1 if complete_rank is not None else 0
        is_any_hit = 1 if first_hit_rank is not None else 0
        rr = (1.0 / complete_rank) if complete_rank is not None else 0.0
        missing_ids = [eid for eid in expected if eid not in seen_found]

        strict_hits.append(is_strict_hit)
        any_hits.append(is_any_hit)
        strict_rrs.append(rr)
        ans_top_scores.append(top_score)
        by_diff[q["difficulty"]].append(is_strict_hit)
        by_cat[q["category"]].append(is_strict_hit)

        if is_strict_hit:
            status = f"HIT@{complete_rank}  "
        elif is_any_hit:
            status = f"PARTIAL"
        else:
            status = "MISS   "

        extra = f" missing={missing_ids}" if missing_ids else ""
        print(f"  {q['id']} [{status}] rr={rr:.2f} score={top_score:.4f} | {q['difficulty']:6s} | {q['category']:17s}{extra}")

        detailed.append({
            "id": q["id"],
            "difficulty": q["difficulty"],
            "category": q["category"],
            "match_mode": match_mode,
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "expected_source_ids": expected,
            "found_ids": sorted(seen_found),
            "missing_ids": missing_ids,
            "id_first_rank": id_first_rank,
            "any_hit_rank": first_hit_rank,
            "complete_rank": complete_rank,
            "strict_recall_at_k": is_strict_hit,
            "any_recall_at_k": is_any_hit,
            "reciprocal_rank": round(rr, 4),
            "top_score": top_score,
            "latency_s": round(latency, 3),
            "retrieved": [
                {"rank": r, "_id": m["_id"], "score": round(m["_score"], 4), "chunk_text": m.get("chunk_text", "")}
                for r, m in enumerate(matches, 1)
            ],
            "generation_eval": {
                "status": "pending_llm",
                "answer_correct": None,
                "faithful": None,
                "citation_correct": None,
                "refused_correctly": None,
            },
        })

    n_ans = len(strict_hits)
    summary = {
        "eval_file": str(args.eval_path).replace("\\", "/"),
        "namespace": args.namespace,
        "mode": args.mode,
        "top_k": args.top_k,
        "total_questions": len(questions),
        "answerable_questions": n_ans,
        "oos_questions": len(oos_top_scores),
        "strict_recall_at_k": round(sum(strict_hits) / n_ans, 4),
        "strict_hits_count": sum(strict_hits),
        "any_recall_at_k": round(sum(any_hits) / n_ans, 4),
        "any_hits_count": sum(any_hits),
        "mrr_strict": round(sum(strict_rrs) / n_ans, 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        "answerable_min_score": min(ans_top_scores) if ans_top_scores else None,
        "oos_top_scores": oos_top_scores,
        "oos_max_score": max(oos_top_scores) if oos_top_scores else None,
        "by_difficulty": {
            d: {"hits": sum(vals), "total": len(vals), "recall": round(sum(vals) / len(vals), 4)}
            for d, vals in by_diff.items()
        },
        "by_category": {
            c: {"hits": sum(vals), "total": len(vals), "recall": round(sum(vals) / len(vals), 4)}
            for c, vals in sorted(by_cat.items())
        },
        "generation_metrics": {
            "status": "pending_llm",
            "note": "Answer correctness, faithfulness, citation accuracy, and refusal rate require an LLM generator step.",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": detailed}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== SUMMARY ({args.namespace}) ===")
    print(f"  Strict Recall@{args.top_k} : {summary['strict_recall_at_k']*100:.1f}% ({sum(strict_hits)}/{n_ans})")
    print(f"  Any-hit Recall@{args.top_k}: {summary['any_recall_at_k']*100:.1f}% ({sum(any_hits)}/{n_ans})")
    print(f"  Strict MRR         : {summary['mrr_strict']:.4f}")
    print(f"  Avg Latency        : {summary['avg_latency_s']:.3f}s")
    print(f"  Ans min score      : {summary['answerable_min_score']}")
    print(f"  OOS scores         : {summary['oos_top_scores']} (max={summary['oos_max_score']})")
    print("\n  By difficulty:")
    for d in ["easy", "medium", "hard"]:
        if d in summary["by_difficulty"]:
            s = summary["by_difficulty"][d]
            print(f"    {d:6s}: {s['hits']}/{s['total']} ({s['recall']*100:.1f}%)")
    print("\n  By category:")
    for c, s in summary["by_category"].items():
        print(f"    {c:18s}: {s['hits']}/{s['total']} ({s['recall']*100:.1f}%)")
    print(f"\n  Saved to: {args.out}")


if __name__ == "__main__":
    main()
