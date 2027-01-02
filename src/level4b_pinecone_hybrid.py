"""
Level 4B — Pinecone v11 Built-in Hybrid Search (EmbedQuery + TextQuery BM25 + RrfFusion).

Compares Pinecone's server-side BM25 + RRF directly against:
  - Level 3C (pure dense vector: 89.1% Strict R@5, 0.7594 MRR)
  - Level 4A (DIY Python BM25 + RRF: 78.3% @ w=1.0, 84.8% @ w=0.15 — REJECTED)

Run example:
    python src/level4b_pinecone_hybrid.py --bm25-weight 1.0 --out eval/results_level4b_w10_50.json
    python src/level4b_pinecone_hybrid.py --bm25-weight 0.3 --out eval/results_level4b_w03_50.json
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
WINDOW = 20
RANK_CONSTANT = 60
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
    parser.add_argument("--bm25-weight", type=float, default=0.3)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--rank-constant", type=int, default=RANK_CONSTANT)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--out", type=Path, default=Path("eval/results_level4b_pinecone_hybrid_50.json"))
    args = parser.parse_args()

    load_dotenv(".env")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    strict_hits, any_hits, strict_rrs, latencies = [], [], [], []
    by_diff = defaultdict(list)
    by_cat = defaultdict(list)
    oos_scores = []
    detailed = []

    print(
        f"=== LEVEL 4B: PINECONE BUILT-IN HYBRID "
        f"(vec=1.0, bm25={args.bm25_weight}, window={args.window}, k={args.rank_constant}) ===\n"
    )

    for q in questions:
        t0 = time.perf_counter()
        resp = index.documents.search(
            namespace=NAMESPACE,
            score_by=[
                EmbedQuery(query=q["question"], field="chunk_text", alias="vec"),
                TextQuery(query=q["question"], fields=["title", "chunk_text"], alias="bm25"),
            ],
            fusion=RrfFusion(
                window=args.window,
                rank_constant=args.rank_constant,
                clauses={
                    "vec": FusionClause(weight=1.0),
                    "bm25": FusionClause(weight=args.bm25_weight),
                },
            ),
            top_k=args.top_k,
            include_fields=["chunk_text", "title"],
        )
        latency = time.perf_counter() - t0
        latencies.append(latency)

        matches = resp.to_dict().get("matches", [])
        top_score = round(matches[0]["_score"], 5) if matches else 0.0

        if q["category"] == "out_of_scope":
            oos_scores.append(top_score)
            print(f"  {q['id']} [OOS    ] score={top_score:.5f} | {latency:.2f}s | {q['question'][:50]}")
            detailed.append({
                "id": q["id"],
                "difficulty": q["difficulty"],
                "category": q["category"],
                "question": q["question"],
                "top_score": top_score,
                "latency_s": round(latency, 3),
            })
            continue

        expected = q["expected_source_ids"]
        mode = q.get("match_mode", "all")
        seen = set()
        first_rank, complete_rank = None, None
        for rank, m in enumerate(matches, start=1):
            newly = matches_expected(m["_id"], expected)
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
        by_diff[q["difficulty"]].append(is_strict)
        by_cat[q["category"]].append(is_strict)

        status = f"HIT@{complete_rank}  " if is_strict else ("PARTIAL" if is_any else "MISS   ")
        extra = f" missing={missing}" if missing else ""
        print(f"  {q['id']} [{status}] rr={rr:.2f} | {q['difficulty']:6s} | {q['category']:17s}{extra}")

        detailed.append({
            "id": q["id"],
            "difficulty": q["difficulty"],
            "category": q["category"],
            "question": q["question"],
            "expected_source_ids": expected,
            "missing_ids": missing,
            "complete_rank": complete_rank,
            "strict_recall_at_k": is_strict,
            "any_recall_at_k": is_any,
            "reciprocal_rank": round(rr, 4),
            "latency_s": round(latency, 3),
            "retrieved": [
                {"rank": r, "_id": m["_id"], "score": round(m["_score"], 5), "chunk_text": m.get("chunk_text", "")}
                for r, m in enumerate(matches, 1)
            ],
        })

    n_ans = len(strict_hits)
    summary = {
        "level": "4B",
        "method": f"Pinecone built-in Hybrid (vec=1.0, bm25={args.bm25_weight})",
        "namespace": NAMESPACE,
        "window": args.window,
        "rank_constant": args.rank_constant,
        "top_k": args.top_k,
        "strict_recall_at_5": round(sum(strict_hits) / n_ans, 4),
        "strict_hits_count": sum(strict_hits),
        "any_recall_at_5": round(sum(any_hits) / n_ans, 4),
        "any_hits_count": sum(any_hits),
        "mrr_strict": round(sum(strict_rrs) / n_ans, 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        "oos_scores": oos_scores,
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

    print(f"\n=== LEVEL 4B SUMMARY (bm25={args.bm25_weight}) ===")
    print(f"  Strict Recall@5 : {summary['strict_recall_at_5']*100:.1f}% ({sum(strict_hits)}/{n_ans})")
    print(f"  Any-hit Recall@5: {summary['any_recall_at_5']*100:.1f}% ({sum(any_hits)}/{n_ans})")
    print(f"  Strict MRR      : {summary['mrr_strict']:.4f}")
    print(f"  Avg Latency     : {summary['avg_latency_s']:.3f}s")
    print(f"  Saved to        : {args.out}")


if __name__ == "__main__":
    main()
