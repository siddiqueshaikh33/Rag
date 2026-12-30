# BNSS 2023 — Data Pipeline (Level 1)

Documents how `data/raw/A2023-46.pdf` (282 pages, native digital text) is converted into:
- `data/processed/bnss_2023.json` — structured RAG dataset (`973` records)
- `data/processed/bnss_2023.txt` — clean readable backup (exact same scope)
- `data/processed/bnss_2023_meta.json` — document metadata, zones, and record counts

**Scripts:** `src/parse_pdf.py` (converter), `src/audit_data.py` (repeatable quality check).

---

## 1. Document Zones (Detected Automatically)

`detect_zones()` scans for landmark headings instead of hardcoding page numbers:

| Zone | Pages | Action in v1 | Why |
|---|---|---|---|
| Cover, Abbreviations & TOC | 1–17 | ❌ Skipped | Metadata only; TOC duplicates every section title and pollutes retrieval. |
| Main Act (Chapters I–XXXIX) | 18–174 | ✅ Kept (`531` records) | Core law — 1 self-contained JSON record per Section (`1..531`). |
| First Schedule | 175–221 | ✅ Kept (`441` records) | Explanatory Notes (`1`) + Part I 6-col table (`437`) + Part II 4-col table (`3`). |
| Second Schedule (Forms 1–58) | 222–281 | ❌ Skipped (v1) | Out of scope for v1 legal Q&A; can be added in a later upgrade. |
| Statement of Objects & Reasons | 282 | ✅ Kept (`1` record) | Useful for conceptual questions (*"Why was BNSS 2023 enacted?"*). |

---

## 2. ID Naming Convention

Matches `eval/questions.json` directly for automatic Recall@5 / MRR grading:

- Main Act Sections: `bnss_sec_<number>` (e.g., `bnss_sec_1`, `bnss_sec_18`)
- First Schedule Notes: `bnss_sched1_notes`
- First Schedule Part I rows: `bnss_sched1_<slug>` (e.g., `bnss_sched1_229_2`, `bnss_sched1_238_a`, `bnss_sched1_77`)
- First Schedule Part II rows: `bnss_sched1_part2_1` .. `bnss_sched1_part2_3`
- Statement of Objects & Reasons: `bnss_objects_reasons`

---

## 3. Real PDF Quirks Found & How We Fixed Them

1. **Bottom page numbers (`y0 = 731.2`)** — Appear first in extraction order but sit at the bottom of the 792 pt page. Filtered with `(y0 < 65 or y0 > 720) and text.isdigit() and int(text) == page_num`.
2. **`IndiaCode` watermark (`30 pt`)** — Removed by dropping spans where `size >= 20` or text is `"IndiaCode"`.
3. **Chapter titles are `9 pt` (same size as footnotes!)** — Across p. 18–174, there is only **one** real footnote (p. 18, `y ≈ 700`: *1st July, 2024* commencement date excluding Section 106(2)), while Chapter titles like `POWER OF COURTS` are also `9 pt` uppercase. Fixed by checking `dom_size <= 9.6 and y0 > 650 and not text.isupper()`, and attaching p. 18's footnote cleanly to `bnss_sec_1`.
4. **Borderless, shifting columns in First Schedule Part I** — `pdfplumber`'s default `extract_tables()` returns `0` tables, and column X positions shift slightly per page. Fixed by reading the 6 thin horizontal header bars dynamically per page via `page.get_drawings()`.
5. **Offset Section `55` on p. 176** — `"55"` sits `12.1 pt` below `"Abetment of an offence,"`, causing line 1 to split off into Section `54`. Fixed with a `< 18 pt` guard above the page's first section ref.
6. **Sub-rows & repeated section numbers** — Blank-col-1 sub-rows (e.g., *"Second or subsequent conviction."* under Section `77`, `(a)`/`(b)` under `264`) and repeated section refs (`61(2)`, `111(2)`, `113(2)`) are grouped into their parent's `sub_entries` so zero duplicate IDs exist and comparisons stay inside one chunk.
   - Only `bnss_sched1_264` has empty top-level punishment/bailable/court fields because in the real PDF it is a header row whose `(a)` and `(b)` sub-entries hold those values.
7. **Stray hyphen spacing (`"Non- cognizable."`)** — Fixed by joining wrapped cell lines with `"\n"` before calling `clean_inline()`.
8. **Part II exact column bars (p. 221)** — Measured exact horizontal divider coordinates (`80.7, 251.9, 332.5, 405.0, 531.6`) so all 3 "Other Laws" rows extract cleanly.
9. **Unicode safety net** — `pymupdf` decoded `\ufffd` and `\u00ad` cleanly (`0` occurrences in this PDF), kept in `normalize_text()` as a safeguard for future Indian statute PDFs.

---

## 4. Final Audit Results (`python src/audit_data.py`)

- **Total records:** `973` (`531` sections, `1` notes, `437` Part I rows, `3` Part II rows, `1` objects & reasons)
- **Duplicate IDs:** `0`
- **Missing sections (`1..531`):** `[]`
- **Empty Schedule 1 top-level columns:** `1` (`bnss_sched1_264` — expected header row with 2 sub-entries)
- **`IndiaCode` / `U+FFFD` / `U+00AD` leaks:** `0`
- **Golden Test Set IDs missing:** `0` (all `13` questions match)
- **Word counts:** min `25` | median `67` | max `1,379` (`29` records `> 500` words, `8` records `> 800` words — to handle in Level 3 splitting)
