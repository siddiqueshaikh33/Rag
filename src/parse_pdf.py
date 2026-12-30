import json
import re
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/raw/A2023-46.pdf")
OUT_DIR = Path("data/processed")
JSON_OUT = OUT_DIR / "bnss_2023.json"
TXT_OUT = OUT_DIR / "bnss_2023.txt"
META_OUT = OUT_DIR / "bnss_2023_meta.json"

ACT_NAME = "The Bharatiya Nagarik Suraksha Sanhita, 2023"
ACT_NO = "Act No. 46 of 2023"


def normalize_text(text: str) -> str:
    """Clean broken/weird characters and extra spaces."""
    text = text.replace("\ufffd", "-").replace("\u00ad", "-")
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple spaces/tabs inside each line, strip edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_inline(text: str) -> str:
    """Flatten wrapped lines into one clean sentence (great for table cells)."""
    text = normalize_text(text)
    text = re.sub(r"-\s*\n\s*", "-", text)  # "non-\ncognizable" -> "non-cognizable"
    text = re.sub(r"\s*\n\s*", " ", text)   # remaining newlines -> single space
    return re.sub(r"\s{2,}", " ", text).strip()


def extract_page_lines(page: pymupdf.Page, page_num: int) -> tuple[list[str], list[str]]:
    """
    Split a PDF page into (body_lines, footnote_lines).
    Removes the 30pt 'IndiaCode' watermark and the top page number.
    """
    body_lines = []
    footnotes = []

    data = page.get_text("dict")
    for block in data["blocks"]:
        if block["type"] != 0:  # 0 = text block (skip images/drawings)
            continue

        for line in block["lines"]:
            y0 = line["bbox"][1]  # distance from top of page (0 = very top, ~792 = bottom)

            # Remove 30pt IndiaCode watermark spans
            spans = [
                s for s in line["spans"]
                if s["size"] < 20 and s["text"].strip() != "IndiaCode"
            ]
            if not spans:
                continue

            text = normalize_text("".join(s["text"] for s in spans))
            if not text:
                continue

            # Remove standalone page number at the top (e.g., "18")
            if (y0 < 65 or y0 > 720) and text.isdigit() and int(text) == page_num:
                continue

            # Find the dominant (most common) font size on this line
            non_empty = [s for s in spans if s["text"].strip()]
            dom_size = max(non_empty, key=lambda s: len(s["text"].strip()))["size"]

            # Real footnote: small font (~9pt), near bottom, NOT uppercase Chapter title
            if dom_size <= 9.6 and y0 > 650 and not text.isupper():
                footnotes.append(text)
            else:
                body_lines.append(text)

    return body_lines, footnotes


def detect_zones(doc: pymupdf.Document) -> dict[str, tuple[int, int]]:
    """Find 1-indexed (start, end) page ranges automatically via headings."""
    first_act_chapter = None
    first_schedule = None
    second_schedule = None
    objects_reasons = None

    for idx, page in enumerate(doc, start=1):
        txt = page.get_text("text")

        if first_act_chapter is None and idx > 10:
            # Skip the TOC (Arrangement of Sections)
            if "ARRANGEMENT OF SECTIONS" not in txt and re.search(r"(?m)^\s*CHAPTER I\s*$", txt):
                first_act_chapter = idx

        if first_schedule is None and idx > 50 and "CLASSIFICATION OF OFFENCES" in txt:
            first_schedule = idx

        if second_schedule is None and idx > 100 and re.search(r"(?m)^\s*THE SECOND SCHEDULE\s*$", txt):
            second_schedule = idx

        if objects_reasons is None and idx > 200 and "STATEMENT OF OBJECTS AND REASONS" in txt:
            objects_reasons = idx

    return {
        "cover_and_toc": (1, first_act_chapter - 1),
        "main_act": (first_act_chapter, first_schedule - 1),
        "first_schedule": (first_schedule, second_schedule - 1),
        "second_schedule_skipped": (second_schedule, objects_reasons - 1),
        "objects_and_reasons": (objects_reasons, len(doc)),
    }


def parse_main_act(doc: pymupdf.Document, start_page: int, end_page: int) -> list[dict]:
    """Parse Chapters I-XXXIX (pages 18-174) into self-contained section dicts."""
    chap_re = re.compile(r"^CHAPTER\s+([IVXLC]+)\s*$")
    subhead_re = re.compile(r"^[A-Z]\.—.+$")
    sec_re = re.compile(r"^(\d+[A-Z]?)\.\s+(.+?)\.—(.*)$")

    # 1. Collect all body lines (with their page number) + page footnotes
    stream = []
    page_footnotes = {}
    for pg in range(start_page, end_page + 1):
        body_lines, fn_lines = extract_page_lines(doc[pg - 1], pg)
        if fn_lines:
            # Merge wrapped footnote lines (e.g., p.18's 2-line footnote -> 1 string)
            merged = []
            for line in fn_lines:
                if re.match(r"^\d+\.\s+", line) or not merged:
                    merged.append(line)
                else:
                    merged[-1] += " " + line
            page_footnotes[pg] = merged
        for line in body_lines:
            stream.append({"page": pg, "text": line})

    # 2. Walk the line stream and build section records
    records = []
    current_chapter_num = ""
    current_chapter_title = ""
    current_subhead = ""
    expect_chapter_title = False
    current_sec = None

    def flush_section():
        nonlocal current_sec
        if current_sec is None:
            return
        body = "\n".join(current_sec["lines"]).strip()
        title = clean_inline(current_sec["title"])
        sec_num = current_sec["section_number"]
        chapter_label = f"CHAPTER {current_sec['chapter_num']} - {current_sec['chapter_title']}"
        header = f"Section {sec_num}. {title}."
        full_text = f"{chapter_label}\n{header}—{body}" if body else f"{chapter_label}\n{header}"

        records.append({
            "id": f"bnss_sec_{sec_num.lower()}",
            "type": "section",
            "act": ACT_NAME,
            "chapter": chapter_label,
            "sub_heading": current_sec["sub_heading"],
            "section_number": sec_num,
            "title": title,
            "pages": sorted(set(current_sec["pages"])),
            "footnotes": [],
            "text": full_text,
        })
        current_sec = None

    i = 0
    while i < len(stream):
        pg = stream[i]["page"]
        txt = stream[i]["text"]

        # Skip the Act banner/preamble on p.18 before CHAPTER I
        if not current_chapter_num:
            m_chap = chap_re.match(txt)
            if m_chap:
                current_chapter_num = m_chap.group(1)
                current_chapter_title = ""
                expect_chapter_title = True
            i += 1
            continue

        # New CHAPTER marker
        m_chap = chap_re.match(txt)
        if m_chap:
            flush_section()
            current_chapter_num = m_chap.group(1)
            current_chapter_title = ""
            current_subhead = ""
            expect_chapter_title = True
            i += 1
            continue

        # Capture chapter title line(s) right after CHAPTER X (e.g., "POWER OF COURTS")
        if expect_chapter_title:
            if sec_re.match(txt) or subhead_re.match(txt):
                expect_chapter_title = False
            elif txt.isupper() or (re.search(r"[A-Z]{2,}", txt) and not re.match(r"^\d+\.", txt)):
                current_chapter_title = f"{current_chapter_title} {txt}".strip()
                i += 1
                continue
            else:
                expect_chapter_title = False

        # Sub-heading inside a chapter (e.g., "A.—Death sentences")
        if subhead_re.match(txt) and not re.match(r"^\d+\.", txt):
            flush_section()
            current_subhead = txt
            i += 1
            continue

        # New section heading (also handle headings wrapped onto the next line before ".—")
        m_sec = sec_re.match(txt)
        if not m_sec and re.match(r"^\d+[A-Z]?\.\s+[A-Z]", txt) and i + 1 < len(stream):
            combined = f"{txt} {stream[i + 1]['text']}"
            m_combined = sec_re.match(combined)
            if m_combined and len(txt) < 120:
                m_sec = m_combined
                i += 1  # consume the wrapped line

        if m_sec:
            sec_num = m_sec.group(1)
            prev_num = int(re.match(r"\d+", current_sec["section_number"]).group()) if current_sec else 0
            cur_num = int(re.match(r"\d+", sec_num).group())
            if cur_num >= prev_num:
                flush_section()
                rest = m_sec.group(3).strip()
                current_sec = {
                    "chapter_num": current_chapter_num,
                    "chapter_title": current_chapter_title,
                    "sub_heading": current_subhead,
                    "section_number": sec_num,
                    "title": m_sec.group(2).strip(),
                    "pages": [pg],
                    "lines": [rest] if rest else [],
                }
                i += 1
                continue

        # Normal continuation line (stays in the active section, even across page breaks)
        if current_sec is not None:
            current_sec["lines"].append(txt)
            current_sec["pages"].append(pg)

        i += 1

    flush_section()  # save the final section (531)!

    # 3. Attach page footnotes (on p.18, first section is bnss_sec_1 — right where date¹ is!)
    for pg, fns in page_footnotes.items():
        first_sec = next((r for r in records if pg in r["pages"]), None)
        if first_sec:
            first_sec["footnotes"].extend(fns)
            first_sec["text"] += "\n\nFootnotes:\n" + "\n".join(f"- {fn}" for fn in fns)

    return records


def make_sched1_id(section_ref: str) -> str:
    """Convert '229(2)' -> 'bnss_sched1_229_2', '238(a)' -> 'bnss_sched1_238_a'."""
    slug = section_ref.strip().lower()
    slug = re.sub(r"[()/\s]+", "_", slug)
    slug = re.sub(r"[^a-z0-9_]", "", slug).strip("_")
    return f"bnss_sched1_{slug}"


def get_six_col_boundaries(page: pymupdf.Page) -> tuple[list[tuple[float, float]], float]:
    """Read exact per-page 6-column [x0, x1] bounds from thin horizontal header bars."""
    hbars = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.height <= 2.5 and r.width >= 25 and r.y0 < 350:
            hbars.append((round(r.x0, 1), round(r.x1, 1), round(r.y0, 1)))

    # Group bars by vertical position (same y = same header border line)
    by_y = {}
    for x0, x1, y0 in hbars:
        matched_y = next((ey for ey in by_y if abs(ey - y0) < 2.0), None)
        if matched_y is None:
            by_y[y0] = [(x0, x1)]
        else:
            by_y[matched_y].append((x0, x1))

    header_rows = sorted(
        [(y, sorted(segs)) for y, segs in by_y.items() if len(segs) >= 5],
        key=lambda x: x[0],
    )
    if header_rows:
        data_top = header_rows[-1][0] + 0.5
        segs = sorted(header_rows[0][1], key=lambda s: s[0])
        if len(segs) == 6:
            bounds = []
            for idx, (x0, x1) in enumerate(segs):
                left = 50.0 if idx == 0 else (segs[idx - 1][1] + x0) / 2
                right = page.rect.width - 40.0 if idx == 5 else (x1 + segs[idx + 1][0]) / 2
                bounds.append((left, right))
            return bounds, data_top

    # Safe fallback if a page has an unusual header
    xs = [72.0, 107.6, 224.9, 324.1, 387.3, 459.8, 565.0]
    return [(xs[i], xs[i + 1]) for i in range(6)], 86.0


def extract_col_lines(
    page: pymupdf.Page, x0: float, x1: float, y_min: float, y_max: float = 735.0
) -> list[tuple[float, str]]:
    """Extract (y0, line_text) pairs inside one vertical column strip."""
    clip = pymupdf.Rect(x0, y_min, x1, y_max)
    data = page.get_text("dict", clip=clip)
    raw = []
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [
                s for s in line.get("spans", [])
                if s["size"] < 20 and s["text"].strip() != "IndiaCode"
            ]
            if not spans:
                continue
            txt = normalize_text("".join(s["text"] for s in spans))
            txt = re.sub(r"N\s+o\s+n\s*-", "Non-", txt)
            txt = re.sub(r"n\s+o\s+n\s*-", "non-", txt)
            if txt:
                raw.append((round(line["bbox"][1], 1), txt))
    return sorted(raw, key=lambda t: t[0])


def parse_first_schedule(doc: pymupdf.Document, start_page: int, end_page: int) -> list[dict]:
    """Parse First Schedule: Explanatory Notes + Part I (6-col) + Part II (4-col)."""
    records = []

    # 1. Explanatory Notes (top of p.175)
    p_first = doc[start_page - 1]
    _, header_bottom_first = get_six_col_boundaries(p_first)
    notes_clip = pymupdf.Rect(50, 60, p_first.rect.width - 40, header_bottom_first - 45)
    notes_txt = re.sub(r"\bIndiaCode\b", "", normalize_text(p_first.get_text("text", clip=notes_clip))).strip()
    if notes_txt:
        records.append({
            "id": "bnss_sched1_notes",
            "type": "schedule_1_notes",
            "act": ACT_NAME,
            "schedule": "THE FIRST SCHEDULE",
            "title": "Explanatory Notes",
            "pages": [start_page],
            "text": clean_inline(notes_txt),
        })

    # 2. Part I — 6-column table (p.175..220)
    sec_ref_re = re.compile(r"^\d+[A-Z]?(?:\([a-z0-9]+\))*$", re.IGNORECASE)
    raw_entries = []
    last_entry = None

    for pg in range(start_page, end_page):  # p.221 is Part II
        page = doc[pg - 1]
        bounds, data_top = get_six_col_boundaries(page)
        cols = [extract_col_lines(page, x0, x1, data_top) for x0, x1 in bounds]

        # Drop stray header numbers (1..6) and bottom page number (y > 720)
        cols = [
            [
                (y, t) for y, t in c
                if not (y < data_top + 10 and t in {"1", "2", "3", "4", "5", "6"})
                and not (y > 720 and t.isdigit() and int(t) == pg)
            ]
            for c in cols
        ]

        # Row starts from column 1 section refs
        row_starts = [(y, t) for y, t in cols[0] if sec_ref_re.match(t)]

        # Detect blank-col-1 sub-rows: col 2, col 3, col 5 aligned near same y,
        # AND col 2 starts a new entry (Capital letter or '(') AND col 5 starts with Capital letter
        # (prevents false splits on wrapped lines like 'offence abetted is' in Section 54!).
        # Also skip lines sitting < 18pt above the page's first section ref (fixes p.176 offset '55').
        known_ys = [y for y, _ in row_starts]
        first_c1_y = min(known_ys) if known_ys else None
        candidate_ys = sorted({y for y, _ in cols[4]} | {y for y, _ in cols[3]})
        for cy in candidate_ys:
            if any(abs(cy - ky) < 6.0 for ky in known_ys):
                continue
            if first_c1_y is not None and 0 < first_c1_y - cy < 18.0:
                continue
            c2_hits = [t for y, t in cols[1] if abs(y - cy) < 4.5]
            c3_hits = [t for y, t in cols[2] if abs(y - cy) < 4.5]
            c5_hits = [t for y, t in cols[4] if abs(y - cy) < 4.5]
            if c2_hits and c3_hits and c5_hits:
                c2_ok = c2_hits[0][0].isupper() or c2_hits[0].startswith("(")
                c5_ok = c5_hits[0][0].isupper()
                if c2_ok and c5_ok:
                    row_starts.append((cy, ""))
                    known_ys.append(cy)

        row_starts.sort(key=lambda t: t[0])
        if not row_starts:
            continue

        # Handle lines above the first row_start (fixes p.176 offset Section 55!)
        first_y = row_starts[0][0]
        has_above = any(y < first_y - 3.0 for col in cols for y, _ in col)
        first_row_y_lo = first_y - 3.0

        if has_above:
            prev_ended_cleanly = (
                last_entry is None
                or (last_entry["triable_by"].endswith(".") and last_entry["bailable"].endswith("."))
            )
            if prev_ended_cleanly:
                first_row_y_lo = data_top
            elif last_entry is not None:
                fields = ["section_ref", "offence", "punishment", "cognizable", "bailable", "triable_by"]
                for ci, field in enumerate(fields):
                    extra = " ".join(t for y, t in cols[ci] if y < first_y - 3.0).strip()
                    if extra and ci > 0:
                        last_entry[field] = clean_inline(f"{last_entry[field]} {extra}")
                if pg not in last_entry["pages"]:
                    last_entry["pages"].append(pg)

        # Slice each row vertically
        for idx, (sy, sref) in enumerate(row_starts):
            y_lo = first_row_y_lo if idx == 0 else sy - 3.0
            y_hi = row_starts[idx + 1][0] - 3.0 if idx + 1 < len(row_starts) else 740.0

            def grab(ci: int) -> str:
                return clean_inline("\n".join(t for y, t in cols[ci] if y_lo <= y < y_hi))

            entry = {
                "section_ref": sref,
                "is_sub_row": sref == "",
                "offence": grab(1),
                "punishment": grab(2),
                "cognizable": grab(3),
                "bailable": grab(4),
                "triable_by": grab(5),
                "pages": [pg],
            }
            raw_entries.append(entry)
            last_entry = entry

    # Group blank sub-rows + repeated section refs (61(2), 111(2), 113(2)) under parent
    grouped = []
    for entry in raw_entries:
        same_as_parent = (
            grouped and entry["section_ref"] != "" and entry["section_ref"] == grouped[-1]["section_ref"]
        )
        if (entry["is_sub_row"] or same_as_parent) and grouped:
            parent = grouped[-1]
            parent["sub_entries"].append({
                "offence": entry["offence"],
                "punishment": entry["punishment"],
                "cognizable": entry["cognizable"],
                "bailable": entry["bailable"],
                "triable_by": entry["triable_by"],
                "pages": entry["pages"],
            })
            for p in entry["pages"]:
                if p not in parent["pages"]:
                    parent["pages"].append(p)
        else:
            grouped.append({**entry, "sub_entries": [], "pages": list(entry["pages"])})

    # Convert to final JSON records with labeled text
    for g in grouped:
        sref = g["section_ref"]
        parts = [f"First Schedule (Part I) — BNS Section {sref}", f"Offence: {g['offence']}"]
        if g["punishment"] or g["cognizable"] or g["bailable"] or g["triable_by"]:
            parts.extend([
                f"Punishment: {g['punishment']}",
                f"Cognizable: {g['cognizable']}",
                f"Bailable: {g['bailable']}",
                f"Triable by: {g['triable_by']}",
            ])
        for sub in g["sub_entries"]:
            parts.append(
                f"Sub-entry ({sub['offence']}): Punishment: {sub['punishment']} | "
                f"Cognizable: {sub['cognizable']} | Bailable: {sub['bailable']} | Triable by: {sub['triable_by']}"
            )
        records.append({
            "id": make_sched1_id(sref),
            "type": "schedule_1_row",
            "act": ACT_NAME,
            "schedule": "THE FIRST SCHEDULE — PART I (BNS, 2023)",
            "section_ref": sref,
            "offence": g["offence"],
            "punishment": g["punishment"],
            "cognizable": g["cognizable"],
            "bailable": g["bailable"],
            "triable_by": g["triable_by"],
            "sub_entries": g["sub_entries"],
            "pages": g["pages"],
            "text": " | ".join(parts),
        })

    # 3. Part II — 4-column table (p.221, exact bars: 80.7, 251.9, 332.5, 405.0, 531.6)
    p2 = doc[end_page - 1]
    p2_bounds = [(60, 251.5), (251.5, 332.2), (332.2, 404.8), (404.8, 565)]
    p2_cols = [extract_col_lines(p2, x0, x1, 140.0, 500.0) for x0, x1 in p2_bounds]
    p2_starts = [y for y, t in p2_cols[0] if t.lower().startswith("if punishable")]
    for idx, sy in enumerate(p2_starts):
        y_lo = sy - 3.0
        y_hi = p2_starts[idx + 1] - 3.0 if idx + 1 < len(p2_starts) else 500.0

        def grab2(ci: int) -> str:
            return clean_inline("\n".join(t for y, t in p2_cols[ci] if y_lo <= y < y_hi))

        offence, cog, bail, court = grab2(0), grab2(1), grab2(2).rstrip("]"), grab2(3).rstrip("]")
        if "Bailable." in cog and not bail:
            cog, bail = cog.replace("Bailable.", "").strip(), "Bailable."

        records.append({
            "id": f"bnss_sched1_part2_{idx + 1}",
            "type": "schedule_1_part2_row",
            "act": ACT_NAME,
            "schedule": "THE FIRST SCHEDULE — PART II (Other Laws)",
            "offence": offence,
            "cognizable": cog,
            "bailable": bail,
            "triable_by": court,
            "pages": [end_page],
            "text": (
                f"First Schedule (Part II — Offences Against Other Laws) | "
                f"Offence: {offence} | Cognizable: {cog} | Bailable: {bail} | Triable by: {court}"
            ),
        })

    return records


def parse_objects_and_reasons(doc: pymupdf.Document, start_page: int, end_page: int) -> list[dict]:
    """Parse Statement of Objects and Reasons (p.282) into 1 record."""
    lines = []
    pages = list(range(start_page, end_page + 1))
    for pg in pages:
        body_lines, _ = extract_page_lines(doc[pg - 1], pg)
        lines.extend(body_lines)
    return [{
        "id": "bnss_objects_reasons",
        "type": "objects_and_reasons",
        "act": ACT_NAME,
        "title": "Statement of Objects and Reasons",
        "pages": pages,
        "text": "\n".join(lines).strip(),
    }]


def write_outputs(records: list[dict], zones: dict, total_pages: int) -> None:
    """Save JSON (RAG dataset), TXT (readable backup), and meta JSON."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Structured JSON
    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    # 2. Clean readable TXT (exact same scope as JSON)
    with TXT_OUT.open("w", encoding="utf-8") as f:
        f.write(f"{ACT_NAME}\n{ACT_NO}\n")
        f.write("=" * 72 + "\n\n")
        for rec in records:
            f.write(f"[{rec['id']} | pages {rec['pages']}]\n")
            f.write(rec["text"] + "\n")
            f.write("\n" + "-" * 72 + "\n\n")

    # 3. Document metadata & counts
    type_counts: dict[str, int] = {}
    for rec in records:
        type_counts[rec["type"]] = type_counts.get(rec["type"], 0) + 1

    meta = {
        "source_pdf": str(PDF_PATH).replace("\\", "/"),
        "act_name": ACT_NAME,
        "act_no": ACT_NO,
        "total_pdf_pages": total_pages,
        "zones": {k: {"start_page": v[0], "end_page": v[1]} for k, v in zones.items()},
        "skipped": [
            "cover/abbreviations/TOC (p.1-17)",
            "second_schedule_forms (p.222-281, skipped for v1)",
        ],
        "total_records": len(records),
        "records_by_type": type_counts,
    }
    with META_OUT.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    doc = pymupdf.open(PDF_PATH)
    zones = detect_zones(doc)
    print("=== DETECTED ZONES ===")
    for name, (start, end) in zones.items():
        print(f"  {name:24s}: pages {start}-{end}")

    sections = parse_main_act(doc, *zones["main_act"])
    sched1 = parse_first_schedule(doc, *zones["first_schedule"])
    objects_reasons = parse_objects_and_reasons(doc, *zones["objects_and_reasons"])

    # Second Schedule Forms (p.222-281) intentionally skipped for v1
    records = sections + sched1 + objects_reasons
    write_outputs(records, zones, len(doc))

    print(f"\n=== SAVED {len(records)} RECORDS TO {OUT_DIR}/ ===")
    print(f"  - Sections:          {len(sections)}")
    print(f"  - First Schedule:    {len(sched1)}")
    print(f"  - Objects & Reasons: {len(objects_reasons)}")
    print(f"  - Files: {JSON_OUT.name}, {TXT_OUT.name}, {META_OUT.name}")
