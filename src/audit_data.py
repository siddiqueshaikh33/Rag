"""
Level 1 Data Audit Script — verifies data/processed/bnss_2023.json and
bnss_2023.txt before we embed anything in Level 2/3.

Run anytime parse_pdf.py changes:
    python src/audit_data.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

JSON_PATH = Path("data/processed/bnss_2023.json")
TXT_PATH = Path("data/processed/bnss_2023.txt")
EVAL_PATH = Path("eval/questions.json")


def main() -> None:
    if not JSON_PATH.exists() or not TXT_PATH.exists():
        raise FileNotFoundError("Run src/parse_pdf.py first to generate data/processed/ files.")

    records = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    txt = TXT_PATH.read_text(encoding="utf-8")

    # 1. Record counts by type
    by_type: dict[str, list[dict]] = {}
    for r in records:
        by_type.setdefault(r["type"], []).append(r)

    print("=== 1. RECORD COUNTS ===")
    for t, items in by_type.items():
        print(f"  {t:24s}: {len(items)}")
    print(f"  {'TOTAL':24s}: {len(records)}")

    # 2. Duplicate ID check
    ids = [r["id"] for r in records]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    print("\n=== 2. ID INTEGRITY ===")
    print(f"  Duplicate IDs: {len(dups)} -> {dups[:15]}")

    # 3. Main Act sections completeness (1..531)
    sec_nums = sorted({
        int(r["section_number"])
        for r in by_type.get("section", [])
        if r["section_number"].isdigit()
    })
    missing_secs = sorted(set(range(1, 532)) - set(sec_nums))
    print("\n=== 3. SECTIONS (expected 1..531) ===")
    print(f"  Found: {len(sec_nums)} | Range: {min(sec_nums)}..{max(sec_nums)} | Missing: {missing_secs}")

    # 4. First Schedule (Part I) quality check
    s1 = by_type.get("schedule_1_row", [])
    with_subs = sum(1 for r in s1 if r["sub_entries"])
    empty_rows = [
        r for r in s1
        if not (r["offence"] and r["punishment"] and r["cognizable"] and r["bailable"] and r["triable_by"])
    ]
    print("\n=== 4. FIRST SCHEDULE (PART I) ===")
    print(f"  Parent section rows: {len(s1)} | Rows with sub-entries: {with_subs}")
    print(f"  Rows with empty top-level columns: {len(empty_rows)}")
    for r in empty_rows:
        note = " (expected header row with sub-entries)" if r["sub_entries"] else " (UNEXPECTED!)"
        print(f"    - {r['id']} p.{r['pages']} | sub_entries={len(r['sub_entries'])}{note}")

    # 5. Noise & encoding leak check
    ic_json = sum("IndiaCode" in r["text"] for r in records)
    ic_txt = txt.count("IndiaCode")
    fffd_txt = txt.count("\ufffd")
    shy_txt = txt.count("\u00ad")
    print("\n=== 5. NOISE & ENCODING CHECK ===")
    print(f"  'IndiaCode' in JSON / TXT : {ic_json} / {ic_txt}")
    print(f"  U+FFFD / U+00AD in TXT    : {fffd_txt} / {shy_txt}")

    # 6. Word-length distribution (guides Level 3 splitting)
    word_counts = [len(r["text"].split()) for r in records]
    over_500 = sum(w > 500 for w in word_counts)
    over_800 = sum(w > 800 for w in word_counts)
    print("\n=== 6. LENGTH STATS (words per record) ===")
    print(f"  Min: {min(word_counts)} | Median: {int(statistics.median(word_counts))} | Max: {max(word_counts)}")
    print(f"  > 500 words: {over_500} | > 800 words: {over_800}")
    print("  Top 5 longest records:")
    for r in sorted(records, key=lambda x: len(x["text"].split()), reverse=True)[:5]:
        print(f"    - {r['id']:24s}: {len(r['text'].split()):4d} words (p.{r['pages']})")

    # 7. Cross-check Golden Test Set expected IDs
    id_set = set(ids)
    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    missing_eval = [
        (q["id"], eid)
        for q in questions
        for eid in q["expected_source_ids"]
        if eid not in id_set
    ]
    print("\n=== 7. GOLDEN TEST SET ID CHECK ===")
    print(f"  Questions: {len(questions)} | Missing expected IDs: {missing_eval}")


if __name__ == "__main__":
    main()
