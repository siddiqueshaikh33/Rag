"""
Level 3 Indexer — Structure-Aware JSON Chunks for Pinecone (rag-system).

Supports running controlled A/B experiments via CLI flags:
  - 3A (unsplit, 1 record = 1 chunk):
      python src/level3_index.py --namespace level3_json_unsplit --max-words 9999
  - 3B (clause-split oversized sections > 550 words, header repeated):
      python src/level3_index.py --namespace level3_json_split550 --max-words 550
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

JSON_PATH = Path("data/processed/bnss_2023.json")
BATCH_SIZE = 50  # safe below Pinecone integrated-embed batch limit


def build_header(rec: dict) -> str:
    """Human-readable contextual header placed at the top of chunk_text for embeddings."""
    rtype = rec["type"]
    pages = f"p. {', '.join(map(str, rec.get('pages', [])))}"
    if rtype == "section":
        return f"BNSS 2023 | {rec['chapter']} | Section {rec['section_number']}. {rec['title']} ({pages})"
    if rtype == "schedule_1_row":
        return f"BNSS 2023 | First Schedule Part I | BNS Section {rec['section_ref']} ({pages})"
    if rtype == "schedule_1_part2_row":
        return f"BNSS 2023 | First Schedule Part II (Other Laws) ({pages})"
    return f"BNSS 2023 | {rec.get('title', rtype)} ({pages})"


def build_title(rec: dict, part: int | None = None, total: int | None = None) -> str:
    """Clean display title stored in Pinecone's 'title' field (not embedded)."""
    suffix = f" (part {part}/{total})" if part and total and total > 1 else ""
    if rec["type"] == "section":
        return f"BNSS Sec {rec['section_number']}: {rec['title']}{suffix}"
    if rec["type"] == "schedule_1_row":
        return f"First Schedule BNS {rec['section_ref']}{suffix}"
    if rec["type"] == "schedule_1_part2_row":
        return f"First Schedule Part II ({rec['id']}){suffix}"
    return f"{rec.get('title', rec['id'])}{suffix}"


def split_oversized_section(rec: dict, max_words: int) -> list[str]:
    """
    Split a long section at natural clause boundaries: (1), (2), (a), (b),
    Explanation.—, Provided. Only falls back to word-slicing if one single
    block (e.g., an embedded table) exceeds max_words on its own.
    """
    lines = rec["text"].splitlines()
    blocks: list[str] = []
    current: list[str] = []

    boundary_re = re.compile(r"^(\(\d+\)|\([a-z]+\)|Explanation\.—|Provided\b)")
    for line in lines:
        if current and boundary_re.match(line.strip()):
            blocks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))

    pieces: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for block in blocks:
        bw = len(block.split())
        if buf and buf_words + bw > max_words:
            pieces.append("\n".join(buf).strip())
            buf = [block]
            buf_words = bw
        elif bw > max_words:
            if buf:
                pieces.append("\n".join(buf).strip())
                buf, buf_words = [], 0
            words = block.split()
            overlap = 50
            step = max(1, max_words - overlap)
            for start in range(0, len(words), step):
                pieces.append(" ".join(words[start : start + max_words]))
                if start + max_words >= len(words):
                    break
        else:
            buf.append(block)
            buf_words += bw

    if buf:
        pieces.append("\n".join(buf).strip())

    return pieces


def split_definitions_section(rec: dict) -> list[dict]:
    """
    Split Section 2 (Definitions) into 1 pure child chunk per definition (a)..(z),
    plus sub-section (2). Avoids semantic dilution across 26 unrelated topics!
    """
    lines = rec["text"].splitlines()
    def_re = re.compile(r'^\(([a-z])\)\s+[“"]([^”"]+)[”"]')
    sub2_re = re.compile(r"^\(2\)\s+")

    header = build_header(rec)
    chunks: list[dict] = []
    cur_label = ""
    cur_term = ""
    cur_lines: list[str] = []

    def flush() -> None:
        if not cur_label or not cur_lines:
            return
        body = "\n".join(cur_lines).strip()
        if cur_label == "sub2":
            doc_id = f"{rec['id']}_sub2"
            title = f"BNSS Sec 2(2): Undefined terms (IT Act & BNS)"
            chunk_text = f"{header} [Sub-section (2)]\n{body}"
        else:
            doc_id = f"{rec['id']}_def_{cur_label}"
            title = f"BNSS Sec 2(1)({cur_label}): Definition of '{cur_term}'"
            chunk_text = f"{header} | Definition of '{cur_term}'\n{body}"
        chunks.append({"_id": doc_id, "chunk_text": chunk_text, "title": title})

    for line in lines:
        stripped = line.strip()
        m_def = def_re.match(stripped)
        if m_def:
            flush()
            cur_label = m_def.group(1)
            cur_term = m_def.group(2).strip()
            cur_lines = [line]
        elif sub2_re.match(stripped):
            flush()
            cur_label = "sub2"
            cur_term = ""
            cur_lines = [line]
        elif cur_label:
            cur_lines.append(line)

    flush()
    return chunks


def build_documents(records: list[dict], max_words: int, split_defs: bool = False) -> list[dict]:
    """Convert structured JSON records into Pinecone document dicts."""
    docs: list[dict] = []
    split_count = 0

    for rec in records:
        if split_defs and rec["id"] == "bnss_sec_2":
            def_docs = split_definitions_section(rec)
            docs.extend(def_docs)
            split_count += 1
            print(f"  Split bnss_sec_2 into {len(def_docs)} definition child chunks")
            continue

        header = build_header(rec)
        word_count = len(rec["text"].split())

        if word_count <= max_words:
            # Avoid duplicating chapter/section info needlessly on tiny records,
            # while still keeping a clean contextual header at top.
            docs.append({
                "_id": rec["id"],
                "chunk_text": f"{header}\n{rec['text']}",
                "title": build_title(rec),
            })
        else:
            split_count += 1
            parts = split_oversized_section(rec, max_words)
            for idx, part_text in enumerate(parts, start=1):
                docs.append({
                    "_id": f"{rec['id']}_part{idx}",
                    "chunk_text": f"{header} [Part {idx}/{len(parts)}]\n{part_text}",
                    "title": build_title(rec, part=idx, total=len(parts)),
                })

    print(f"Built {len(docs)} documents from {len(records)} records ({split_count} split, max_words={max_words})")
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--max-words", type=int, default=550)
    parser.add_argument("--split-defs", action="store_true", help="Split bnss_sec_2 into 1 chunk per definition")
    args = parser.parse_args()

    load_dotenv(".env")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    records = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    docs = build_documents(records, args.max_words, split_defs=args.split_defs)

    t0 = time.time()
    for start in range(0, len(docs), BATCH_SIZE):
        batch = docs[start : start + BATCH_SIZE]
        index.documents.upsert(namespace=args.namespace, documents=batch)
        print(f"  [{args.namespace}] Uploaded {start + len(batch)}/{len(docs)}")
        time.sleep(0.4)

    time.sleep(4)
    print(f"\nDone in {time.time() - t0:.1f}s! Index stats:")
    print(index.describe_index_stats())


if __name__ == "__main__":
    main()
