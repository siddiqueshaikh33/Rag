import json
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone.models.documents.score_by import EmbedQuery

EVAL_PATH = Path("eval/questions.json")
RESULTS_OUT = Path("eval/results_level2.json")
NAMESPACE = "level2_txt_baseline"
TOP_K = 5


def main() -> None:
    load_dotenv()
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    detailed = []
    recalls = []
    rrs = []
    latencies = []
    oos_top_scores = []

    print(f"=== EVALUATING '{NAMESPACE}' (top_k={TOP_K}, {len(questions)} questions) ===\n")

    for q in questions:
        t0 = time.perf_counter()
        resp = index.documents.search(
            namespace=NAMESPACE,
            score_by=[EmbedQuery(field="chunk_text", query=q["question"])],
            top_k=TOP_K,
            include_fields=["chunk_text", "title"],
        )
        latency = time.perf_counter() - t0
        latencies.append(latency)

        data = resp.to_dict()
        hits = data.get("matches", [])

        # Out-of-scope questions (q14, q15) — track top similarity score
        if q["category"] == "out_of_scope":
            top_score = round(hits[0]["_score"], 4) if hits else 0.0
            oos_top_scores.append(top_score)
            print(f"  {q['id']} [OOS]   top_score={top_score:.4f} | {latency:.2f}s | {q['question'][:50]}")
            detailed.append({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "top_score": top_score,
                "latency_s": round(latency, 3),
            })
            continue

        # Answerable questions — check if expected source ID appears in chunk_text
        expected = q["expected_source_ids"]
        hit_rank = None
        for rank, h in enumerate(hits, start=1):
            text = h.get("chunk_text", "")
            if any(re.search(rf"\[{re.escape(eid)}\s*\|", text) for eid in expected):
                hit_rank = rank
                break

        recall = 1 if hit_rank is not None else 0
        rr = (1.0 / hit_rank) if hit_rank is not None else 0.0
        recalls.append(recall)
        rrs.append(rr)

        status = f"HIT@{hit_rank}" if hit_rank else "MISS  "
        top_score = round(hits[0]["_score"], 4) if hits else 0.0
        print(f"  {q['id']} [{status}] rr={rr:.2f} score={top_score:.4f} | {latency:.2f}s | {q['category']}")

        detailed.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "expected_source_ids": expected,
            "hit_rank": hit_rank,
            "recall_at_5": recall,
            "reciprocal_rank": round(rr, 4),
            "top_score": top_score,
            "latency_s": round(latency, 3),
        })

    n_ans = len(recalls)
    summary = {
        "level": 2,
        "namespace": NAMESPACE,
        "top_k": TOP_K,
        "answerable_questions": n_ans,
        "recall_at_5": round(sum(recalls) / n_ans, 4),
        "mrr": round(sum(rrs) / n_ans, 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        "oos_top_scores": oos_top_scores,
        "oos_max_score": max(oos_top_scores) if oos_top_scores else None,
    }

    RESULTS_OUT.write_text(json.dumps({"summary": summary, "results": detailed}, indent=2), encoding="utf-8")

    print("\n=== LEVEL 2 SUMMARY ===")
    print(f"  Recall@5    : {summary['recall_at_5']*100:.1f}% ({sum(recalls)}/{n_ans})")
    print(f"  MRR         : {summary['mrr']:.4f}")
    print(f"  Avg Latency : {summary['avg_latency_s']:.3f}s")
    print(f"  OOS Scores  : {summary['oos_top_scores']} (max={summary['oos_max_score']})")
    print(f"  Saved to    : {RESULTS_OUT}")


if __name__ == "__main__":
    main()
