# BNSS 2023 RAG — Experiment Log

> **Rule:** Change **one major variable per level** and run the exact same evaluation set (`eval/questions_50.json` — plus original `eval/questions.json` kept separately) every time so we know exactly what caused each improvement (or drop).

## Scoreboard — 50-Question Strict Benchmark (`eval/questions_50.json`)

> Strict Recall@5 requires **ALL** `expected_source_ids` in top 5 (except `match_mode: "any"` on `q44`).

| Level | Change Made | Strict Recall@5 | Any-hit Recall@5 | Strict MRR | Answer Accuracy | Faithfulness | Citation / Refusal | Avg Latency | Decision |
|---|---|---|---|---|---|---|---|---|---|
| 2 | Baseline: fixed-size TXT (500w, 50w overlap) + Pinecone dense | **71.7%** (33/46) | 73.9% (34/46) | **0.4380** | pending LLM | pending LLM | pending LLM | 0.580s | Baseline |
| 3A | Structured JSON chunks (`unsplit`, 973 docs) | 82.6% (38/46) | 91.3% (42/46) | 0.6815 | pending LLM | pending LLM | pending LLM | 0.421s | Superseded by 3B |
| 3B | Structured JSON + clause split (`550w`, 996 docs) | 82.6% (38/46) | 91.3% (42/46) | 0.6953 | pending LLM | pending LLM | pending LLM | 0.739s | Superseded by 3C |
| 3C | Structured JSON + `550w` split + Sec 2 per-def (`1,021` docs) | **89.1%** (41/46) | **97.8%** (45/46) | **0.7594** | pending LLM | pending LLM | pending LLM | **0.405s** | **KEEP (new best!)** |
| 4A | Hybrid search (DIY BM25 + RRF) | - | - | - | - | - | - | - | - |
| 4B | Hybrid search (Pinecone built-in BM25 + RRF) | - | - | - | - | - | - | - | - |
| 5 | Metadata filter + Reranker | - | - | - | - | - | - | - | - |
| 6 | Grounded prompt + strict citations + refusal | - | - | - | - | - | - | - | - |

## Scoreboard — 13-Question Starter Set (`eval/questions.json`)

| Level | Change Made | Recall@5 | MRR | Avg Latency | OOS Scores (`q14`, `q15`) |
|---|---|---|---|---|---|
| 2 | Baseline: fixed-size TXT (500w, 50w overlap) + Pinecone dense | **72.7%** (8/11) | **0.6091** | 0.642s | `[0.4096, 0.3323]` |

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

### Level 2 — Baseline RAG (Naive 500-word TXT + Pinecone Dense Vector)
- **Vector DB:** Pinecone Starter (`rag-system`, Document Schema, SDK `pinecone 11.1.0`), namespace `level2_txt_baseline` (`288` chunks)
- **Search:** Integrated `llama-text-embed-v2` (1024-dim cosine) via `index.documents.search(..., score_by=[EmbedQuery(...)])` — pure dense vector search (no BM25/reranker/LLM yet).
- **Scripts:** `src/pinecone_setup.py`, `src/level2_index.py`, `src/level2_eval.py` (13q), `src/eval_50.py` (50q strict)
- **Bug caught & fixed during proof check:**
  - Naive substring matching (`"bnss_sec_2" in text`) falsely matched `"bnss_sec_267"` on `q02` (13q set). Switched to exact regex `\[{eid}\s*\|` (corrected 13q Recall@5 from `9/11` → true `8/11`).
  - Pinecone v11 `documents.search()` returns `data["matches"]` with top-level `chunk_text` (not nested under `hits` / `fields`).
  - Fixed `q41` ID in `eval/questions_50.json`: `bnss_sched1_part2` → `bnss_sched1_part2_2`; set `q44` to `["bnss_sched1_notes", "bnss_sched1_103_1"]` with `match_mode: "any"`.
- **50-Question Category Breakdown (where to focus in Levels 3–5):**
  - Weakest: `definition` **0/3 (0%)** (`bnss_sec_2` split across chunks), `comparison` **0/1 (0%)** (`bnss_sec_359` 1,379w), `conceptual` **0/1 (0%)** (`bnss_objects_reasons` split header), `multi_hop` **1/3 (33.3%)** (`q37` partial, `q39` miss), `paraphrase` **4/8 (50%)**, `negation` **1/2 (50%)**, `exact_section` **7/8 (87.5%)**.
  - Strongest (100%): `ambiguous`, `false_premise`, `footnote_metadata`, `multi_detail`, `schedule_1_table`, `schedule_part_2`.
  - Difficulty: easy `10/14 (71.4%)` | medium `15/20 (75.0%)` | hard `8/12 (66.7%)`.
- **Key OOS finding (for Level 6):** Answerable min score = **`0.2206`** (`q02`) vs. OOS max score = **`0.4729`** (`q49`, IPC Section 420). Raw similarity score threshold **cannot** safely block hallucinations — Level 6 needs a strict grounded refusal prompt.
- **Hypothesis for Level 3:** Switching from fixed-size 500-word TXT slices to structured JSON chunks (1 section / 1 row / 1 record per chunk, splitting oversized sections with header repeated) should eliminate orphan headers and jump `definition`, `conceptual`, `comparison`, and `Strict MRR`.

### Level 3 — Structured JSON Chunks (Controlled A/B/C Experiments)
- **Script:** `src/level3_index.py` (CLI flags `--namespace`, `--max-words`, `--split-defs`)
- **Single variable changed vs. Level 2:** Chunking structure only (same `rag-system` index, `llama-text-embed-v2`, pure dense `EmbedQuery`, and exact 50q strict eval).
- **Clean contextual headers** placed inside `chunk_text` (`BNSS 2023 | CHAPTER ... | Section X. Title (p. ...)`) so split chunks are never orphaned; clean display title in `title`.
- **3A (`level3_json_unsplit`, `973` docs):** `71.7% → 82.6%` Strict Recall@5, `0.4380 → 0.6815` MRR. `paraphrase` (`50% → 100%`), `exact_section` (`87.5% → 100%`), `negation` (`50% → 100%`), `comparison` (`0% → 100%`, `HIT@4`).
- **3B (`level3_json_split550`, `996` docs, `20` oversized sections split at `(1)/(a)/Explanation/Provided`):** Same Recall@5 (`82.6%`), **MRR up `0.6815 → 0.6953`** (`q43` Sec 359 jumped `#4 → #2`, `q18` `#2 → #1`, `q44` `#5 → #4`).
- **3C (`level3c_json_defs`, `1,021` docs, `bnss_sec_2` split into `27` pure definition child chunks):**
  - **Strict Recall@5:** `82.6% →` **`89.1%` (`41/46`)** (`+17.4%` vs. Level 2!)
  - **Any-hit Recall@5:** `91.3% →` **`97.8%` (`45/46`)** (`+23.9%` vs. Level 2!)
  - **Strict MRR:** `0.6953 →` **`0.7594`** (`+0.3214` vs. Level 2!)
  - **`definition`:** `0/3 (0%)` → **`3/3 (100%)`** — **`q03`, `q04`, `q05` ALL jumped straight to `HIT@1`!** (`q03` score `0.5759`, `q04` `0.3549`, `q05` `0.4576`)
  - **`easy`:** **`14/14 (100%)`** | **`medium`:** **`19/20 (95%)`** | **`hard`:** `8/12 (66.7%)`
  - **Decision:** **KEEP 3C (`level3c_json_defs`)** as our new champion!
- **Only 5 remaining misses out of 46 (targets for Levels 4–5):**
  - **4 `PARTIAL` multi-section questions:** `q25` (missing `bnss_sec_285`), `q37` (missing `bnss_sched1_229_2`), `q38` (missing `bnss_sec_285`), `q39` (missing `bnss_sec_35`).
  - **1 total `MISS`:** `q36` (`bnss_objects_reasons` — *"Why was the BNSS enacted?"*).
- **OOS note:** Answerable min = `0.2875` (`q11`), OOS max = `0.4603` (`q49`, IPC Sec 420) — still overlaps, confirming Level 6 grounded refusal prompt is mandatory.
- **Note for Level 6 (Parent-Child):** Because `bnss_sec_2` and `20` oversized sections are split into `_def_`/`_part` child chunks, Level 6 will look up the full parent record from `data/processed/bnss_2023.json` when answering.
- **Future data upgrade noted:** `bnss_sec_359` (1,379w) contains two embedded compounding tables — parsing them into structured rows is a great v2 improvement.
