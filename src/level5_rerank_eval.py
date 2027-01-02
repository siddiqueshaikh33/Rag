"""
Level 5 — Reranking Evaluation (bge-reranker-v2-m3 via Pinecone inference).

Supports testing BOTH candidate pools cleanly with one flag:
  - Level 5A (Vector top-20 -> Rerank -> Top-5):
      python src/level5_rerank_eval.py --retriever vector --out eval/results_level5a_vec_rerank_50.json
  - Level 5B (Hybrid w=0.15 top-20 -> Rerank -> Top-5):
      python src/level5_rerank_eval.py --retriever hybrid --bm25-weight 0.15 --out eval/results_level5b_hyb_rerank_50.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone.models.documents import RrfFusion
from pinecone.models.documents.fusion import FusionClause
from pinecone.models.documents.score_by import EmbedQuery, TextQuery

EVAL_PATH = Path("eval/questions_50.json")
NAMESPACE = "level3c_json_defs"
RERANK_MODEL = "bge-reranker-v2-m3"
CANDIDATE_K = 20
TOP_K = 5


def matches_expected(doc_id: str, expected_ids: list[str]) -> set[str]:
    """Match exact ID or child-chunk IDs (_part, _def_, _sub)."""
    found = set()
    for eid in expected_ids:
        if (
            doc_id == eid
            or doc_id.startswith(f"{eid}_part")
            or doc_id.startswith(f"{eid}_def_")
            or doc_id.startswith(f"{eid}_sub")
        ):
            found.add(eid)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=["vector", "hybrid"], required=True)
    parser.add_argument("--bm25-weight", type=float, default=0.15)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    load_dotenv(".env")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    label = "5A" if args.retriever == "vector" else "5B"
    print(
        f"=== LEVEL {label}: {args.retriever.upper()} top-{args.candidate_k} -> "
        f"{RERANK_MODEL} -> top-{args.top_k} ===\n"
    )

    strict_hits, any_hits, strict_rrs, latencies = [], [], [], []
    ans_top_scores, oos_top_scores = [], []
    by_diff = defaultdict(list)
    by_cat = defaultdict(list)
    detailed = []

    for q in questions:
        t0 = time.perf_counter()

        # Round 1: Retrieve top-20 finalists
        if args.retriever == "vector":
            resp = index.documents.search(
                namespace=NAMESPACE,
                score_by=[EmbedQuery(query=q["question"], field="chunk_text")],
                top_k=args.candidate_k,
                include_fields=["chunk_text", "title"],
            )
        else:
            resp = index.documents.search(
                namespace=NAMESPACE,
                score_by=[
                    EmbedQuery(query=q["question"], field="chunk_text", alias="vec"),
                    TextQuery(query=q["question"], fields=["title", "chunk_text"], alias="bm25"),
                ],
                fusion=RrfFusion(
                    window=args.candidate_k,
                    rank_constant=60,
                    clauses={
                        "vec": FusionClause(weight=1.0),
                        "bm25": FusionClause(weight=args.bm25_weight),
                    },
                ),
                top_k=args.candidate_k,
                include_fields=["chunk_text", "title"],
            )

        matches = resp.to_dict().get("matches", [])

        # Round 2: Cross-encoder rerank ONLY those 20 finalists
        docs = [{"id": m["_id"], "text": m.get("chunk_text", "")} for m in matches]
        reranked = pc.inference.rerank(
            model=RERANK_MODEL,
            query=q["question"],
            documents=docs,
            rank_fields=["text"],
            top_n=args.top_k,
            return_documents=False,
        )

        top_items = []
        for item in reranked.data:
            orig = matches[item.index]
            top_items.append({
                "_id": orig["_id"],
                "rerank_score": round(float(item.score), 4),
                "init_rank": item.index + 1,
                "chunk_text": orig.get("chunk_text", ""),
            })

        latency = time.perf_counter() - t0
        latencies.append(latency)
        top_score = top_items[0]["rerank_score"] if top_items else 0.0

        if q["category"] == "out_of_scope":
            oos_top_scores.append(top_score)
            print(f"  {q['id']} [OOS    ] rerank={top_score:.4f} | {latency:.2f}s | {q['question'][:50]}")
            detailed.append({
                "id": q["id"],
                "difficulty": q["difficulty"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "top_score": top_score,
                "latency_s": round(latency, 3),
                "retrieved": [
                    {"rank": r, **it} for r, it in enumerate(top_items, 1)
                ],
            })
            continue

        expected = q["expected_source_ids"]
        mode = q.get("match_mode", "all")
        seen = set()
        first_rank, complete_rank = None, None
        for rank, it in enumerate(top_items, start=1):
            newly = matches_expected(it["_id"], expected)
            if newly and first_rank is None:
                first_rank = rank
            seen |= newly
            if complete_rank is None:
                if (mode == "any" and seen) or (mode == "all" and seen >= set(expected)):
                    complete_rank = rank

        is_strict = 1 if complete_rank is not None else 0
        is_any = 1 if first_rank is not None else 0
        rr = (1.0 / complete_rank) if complete_rank else 0.0
        missing = [e for e in expected if e not in seen]

        strict_hits.append(is_strict)
        any_hits.append(is_any)
        strict_rrs.append(rr)
        ans_top_scores.append(top_score)
        by_diff[q["difficulty"]].append(is_strict)
        by_cat[q["category"]].append(is_strict)

        status = f"HIT@{complete_rank}  " if is_strict else ("PARTIAL" if is_any else "MISS   ")
        extra = f" missing={missing}" if missing else ""
        print(f"  {q['id']} [{status}] rr={rr:.2f} rerank={top_score:.4f} | {q['difficulty']:6s} | {q['category']:17s}{extra}")

        detailed.append({
            "id": q["id"],
            "difficulty": q["difficulty"],
            "category": q["category"],
            "match_mode": mode,
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "expected_source_ids": expected,
            "found_ids": sorted(seen),
            "missing_ids": missing,
            "complete_rank": complete_rank,
            "strict_recall_at_k": is_strict,
            "any_recall_at_k": is_any,
            "reciprocal_rank": round(rr, 4),
            "top_score": top_score,
            "latency_s": round(latency, 3),
            "retrieved": [
                {"rank": r, **it} for r, it in enumerate(top_items, 1)
            ],
        })

    n_ans = len(strict_hits)
    summary = {
        "level": label,
        "method": f"{args.retriever} top-{args.candidate_k} + {RERANK_MODEL}",
        "namespace": NAMESPACE,
        "retriever": args.retriever,
        "bm25_weight": args.bm25_weight if args.retriever == "hybrid" else 0.0,
        "candidate_k": args.candidate_k,
        "top_k": args.top_k,
        "strict_recall_at_5": round(sum(strict_hits) / n_ans, 4),
        "strict_hits_count": sum(strict_hits),
        "any_recall_at_5": round(sum(any_hits) / n_ans, 4),
        "any_hits_count": sum(any_hits),
        "mrr_strict": round(sum(strict_rrs) / n_ans, 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        "answerable_min_score": min(ans_top_scores) if ans_top_scores else None,
        "oos_top_scores": oos_top_scores,
        "oos_max_score": max(oos_top_scores) if oos_top_scores else None,
        "by_difficulty": {
            d: {"hits": sum(v), "total": len(v), "recall": round(sum(v) / len(v), 4)}
            for d, v in by_diff.items()
        },
        "by_category": {
            c: {"hits": sum(v), "total": len(v), "recall": round(sum(v) / len(v), 4)}
            for c, v in sorted(by_cat.items())
        },
    }
    args.out.write_text(json.dumps({"summary": summary, "results": detailed}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== LEVEL {label} SUMMARY ===")
    print(f"  Strict Recall@5 : {summary['strict_recall_at_5']*100:.1f}% ({sum(strict_hits)}/{n_ans})")
    print(f"  Any-hit Recall@5: {summary['any_recall_at_5']*100:.1f}% ({sum(any_hits)}/{n_ans})")
    print(f"  Strict MRR      : {summary['mrr_strict']:.4f}")
    print(f"  Avg Latency     : {summary['avg_latency_s']:.3f}s")
    print(f"  Ans min score   : {summary['answerable_min_score']}")
    print(f"  OOS scores      : {summary['oos_top_scores']} (max={summary['oos_max_score']})")
    print(f"  Saved to        : {args.out}")


if __name__ == "__main__":
    main()
