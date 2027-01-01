import os
import time
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone

TXT_PATH = Path("data/processed/bnss_2023.txt")
NAMESPACE = "level2_txt_baseline"

CHUNK_WORDS = 500     # naive fixed size
OVERLAP_WORDS = 50    # repeat 50 words between neighbors
BATCH_SIZE = 50       # safe below Pinecone's integrated-embed batch limit (96)


def make_fixed_chunks(text: str, chunk_words: int, overlap_words: int) -> list[dict]:
    """Slice raw TXT strictly by word count — ignores sections and table rows."""
    words = text.split()
    step = chunk_words - overlap_words  # 500 - 50 = move forward 450 words each time
    chunks = []

    for i, start in enumerate(range(0, len(words), step)):
        piece = words[start : start + chunk_words]
        if not piece:
            continue
        chunks.append({
            "_id": f"l2_chunk_{i}",
            "chunk_text": " ".join(piece),
            "title": f"BNSS TXT Chunk {i} (words {start}-{start + len(piece)})",
        })
        if start + chunk_words >= len(words):
            break

    return chunks


def main() -> None:
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    if not api_key or not index_name:
        raise ValueError("Missing PINECONE_API_KEY or PINECONE_INDEX_NAME in .env")

    raw_text = TXT_PATH.read_text(encoding="utf-8")
    chunks = make_fixed_chunks(raw_text, CHUNK_WORDS, OVERLAP_WORDS)
    print(f"Created {len(chunks)} naive chunks ({CHUNK_WORDS} words, {OVERLAP_WORDS} overlap)")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    # Upload in batches so Pinecone embeds each chunk with llama-text-embed-v2
    t0 = time.time()
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        index.documents.upsert(namespace=NAMESPACE, documents=batch)
        print(f"  Uploaded {start + len(batch)}/{len(chunks)}")
        time.sleep(0.5)  # gentle pause to avoid rate limits

    # Wait briefly for Pinecone indexing to reflect new records
    time.sleep(3)
    stats = index.describe_index_stats()
    print(f"\nDone in {time.time() - t0:.1f}s! Index stats:")
    print(stats)


if __name__ == "__main__":
    main()
