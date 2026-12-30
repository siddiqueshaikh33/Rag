# BNSS 2023 RAG — Experiment Log

> **Rule:** Change **one major variable per level** and run the exact same `eval/questions.json` every time so we know exactly what caused each improvement (or drop).

## Scoreboard

| Level | Change Made | Recall@5 | MRR | Answer Accuracy | Citation Accuracy | Abstention (OOS) | Avg Latency | Decision |
|---|---|---|---|---|---|---|---|---|
| 2 | Baseline: fixed-size TXT chunks + vector | - | - | - | - | - | - | - |
| 3 | Structured JSON chunks (section / row) | - | - | - | - | - | - | - |
| 4 | Hybrid search (Vector + BM25) | - | - | - | - | - | - | - |
| 5 | Metadata filter + Reranker | - | - | - | - | - | - | - |
| 6 | Grounded prompt + strict citations | - | - | - | - | - | - | - |

## Metric Definitions

- **Recall@5:** % of answerable questions where the expected source ID appeared in the top 5 retrieved chunks.
- **MRR (Mean Reciprocal Rank):** How high the right chunk ranked (`1.0` = #1, `0.5` = #2, `0.33` = #3, `0.0` = not in top 5).
- **Answer Accuracy:** % of answers containing the expected key facts.
- **Citation Accuracy:** % of answers citing the right Section / Schedule row and page number.
- **Abstention (OOS):** % of out-of-scope questions where the system correctly says "not found" instead of hallucinating.
- **Avg Latency:** Average response time per query (seconds).

## Notes per Level

### Level 0 — Setup & Ground Truth
- **Source PDF:** `data/raw/A2023-46.pdf` — *The Bharatiya Nagarik Suraksha Sanhita, 2023* (Act No. 46 of 2023, as on 6th October, 2025; 282 pages, native digital text)
- **Environment:** Python 3.12.3, `.venv`, `pymupdf` + `pdfplumber` (saved in `requirements.txt`)
- **Golden test set (`eval/questions.json`):** 13 verified starter questions (5 exact/multi-detail section, 4 First Schedule table, 1 footnote/metadata, 1 conceptual, 2 out-of-scope)
- **What we're leaving out of RAG:** Cover page (as metadata only), Abbreviations (p. 2), Arrangement of Sections / TOC (p. 3–17), Second Schedule Forms (p. 222–281, skipped for v1), repeated page numbers, and `IndiaCode` footer.

### Level 1 — Clean PDF → TXT & Structured JSON
- **Scripts:** `src/parse_pdf.py`, `src/audit_data.py`
- **Outputs:** `data/processed/bnss_2023.json` (`1.23 MB`), `bnss_2023.txt` (`855 KB`), `bnss_2023_meta.json`
- **Records:** `973` total (`531` sections, `1` Schedule 1 notes, `437` Part I rows, `3` Part II rows, `1` Objects & Reasons)
- **Audit result:** `0` duplicates, `0` missing sections (`1..531`), `0` `IndiaCode`/encoding leaks, `0` missing eval IDs, `1` expected header-only row (`bnss_sched1_264` with 2 sub-entries).
- **Length stats:** min `25` | median `67` | max `1,379` words (`29` > 500 words, `8` > 800 words — note for Level 3 splitting).
- **Full quirk log:** See `docs/DATA_PIPELINE.md`.
