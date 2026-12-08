#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下載四部生活常用法規（民法、勞動基準法、消費者保護法、刑法），
來源為 g0v 維護的 mojLawSplitJSON（split 分支），原始資料來自全國法規資料庫。

產出：
  data/legal/raw/{pcode}.json   原始 JSON
  data/legal/laws.db            SQLite（laws / articles）
  data/legal/laws.jsonl         每條法條一行 JSON（方便檢查/後續處理）

執行：
  python scripts/fetch_tw_laws.py
"""
from __future__ import annotations

import json
import re
import sqlite3
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "legal" / "raw"
OUT_DB = ROOT / "data" / "legal" / "laws.db"
OUT_JSONL = ROOT / "data" / "legal" / "laws.jsonl"
OUT_TXT = ROOT / "data" / "legal" / "taiwan_civil_labor_laws.txt"

BASE_URL = "https://raw.githubusercontent.com/kong0107/mojLawSplitJSON/split/ch"
TARGET_LAWS = {
    "B0000001": "民法",
    "N0030001": "勞動基準法",
    "J0170001": "消費者保護法",
    "C0000001": "中華民國刑法",
}

UA = "Mozilla/5.0 (compatible; legal-assistant/1.0; +local-nlp-homework)"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def normalize_article_no(raw: str) -> tuple[str, str]:
    """Return (canonical_no, display_no).

    canonical_no: '184', '15-1'
    display_no: '第 184 條', '第 15-1 條'
    """
    s = (raw or "").strip()
    m = re.search(r"第\s*(\d+(?:-\d+)?)\s*條", s)
    if not m:
        return s, s
    no = m.group(1)
    if "-" in no:
        base, sub = no.split("-", 1)
        display = f"第 {base} 條之 {sub}"
    else:
        display = f"第 {no} 條"
    return no, display


def article_url(pcode: str, article_no: str) -> str:
    return f"https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode={pcode}&flno={article_no}"


def clean_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    # collapse excessive blank lines but keep paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def flatten_content(content: str) -> str:
    # for retrieval/display: keep a single-line version
    return re.sub(r"\s+", " ", clean_text(content)).strip()


def build_db(records: list[dict], law_meta: list[dict]) -> None:
    if OUT_DB.exists():
        OUT_DB.unlink()
    conn = sqlite3.connect(OUT_DB)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE laws (
            pcode TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT,
            modified_date TEXT,
            effective_note TEXT,
            abandon_note TEXT,
            url TEXT,
            histories TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pcode TEXT NOT NULL,
            law_name TEXT NOT NULL,
            category TEXT,
            chapter TEXT,
            article_no TEXT NOT NULL,
            article_no_display TEXT NOT NULL,
            content TEXT NOT NULL,
            content_plain TEXT NOT NULL,
            modified_date TEXT,
            url TEXT NOT NULL,
            source_file TEXT,
            UNIQUE(pcode, article_no)
        )
        """
    )
    cur.execute("CREATE INDEX idx_articles_pcode_no ON articles(pcode, article_no)")
    cur.execute("CREATE INDEX idx_articles_law_name ON articles(law_name)")
    cur.executemany(
        """
        INSERT INTO laws (pcode, name, category, modified_date, effective_note, abandon_note, url, histories)
        VALUES (:pcode, :name, :category, :modified_date, :effective_note, :abandon_note, :url, :histories)
        """,
        law_meta,
    )
    cur.executemany(
        """
        INSERT INTO articles (
            pcode, law_name, category, chapter, article_no, article_no_display,
            content, content_plain, modified_date, url, source_file
        ) VALUES (
            :pcode, :law_name, :category, :chapter, :article_no, :article_no_display,
            :content, :content_plain, :modified_date, :url, :source_file
        )
        """,
        records,
    )
    conn.commit()

    # sanity checks
    total = cur.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    by_law = cur.execute(
        "SELECT law_name, COUNT(*) FROM articles GROUP BY law_name ORDER BY pcode"
    ).fetchall()
    conn.close()
    print(f"\nSQLite 寫入完成：{OUT_DB}")
    print(f"總條文數：{total}")
    for name, n in by_law:
        print(f"  - {name}: {n}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DB.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    law_meta: list[dict] = []
    txt_lines: list[str] = []

    for pcode, fallback_name in TARGET_LAWS.items():
        url = f"{BASE_URL}/{pcode}.json"
        print(f"正在下載 {fallback_name} ({pcode}) ...")
        data = fetch_json(url)
        raw_path = RAW_DIR / f"{pcode}.json"
        raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        law_name = data.get("LawName") or fallback_name
        category = data.get("LawCategory", "")
        modified = data.get("LawModifiedDate", "")
        law_url = data.get("LawURL") or f"https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode={pcode}"
        law_meta.append(
            {
                "pcode": pcode,
                "name": law_name,
                "category": category,
                "modified_date": modified,
                "effective_note": data.get("LawEffectiveNote", ""),
                "abandon_note": data.get("LawAbandonNote", ""),
                "url": law_url,
                "histories": data.get("LawHistories", ""),
            }
        )

        chapter = ""
        count = 0
        for art in data.get("LawArticles", []):
            art_type = art.get("ArticleType")
            if art_type == "C":
                chapter = clean_text(art.get("ArticleContent", "")).replace("\n", " ")
                chapter = re.sub(r"\s+", " ", chapter).strip()
                continue
            if art_type != "A":
                continue

            article_no, display_no = normalize_article_no(art.get("ArticleNo", ""))
            content = clean_text(art.get("ArticleContent", ""))
            if not article_no or not content:
                continue

            record = {
                "pcode": pcode,
                "law_name": law_name,
                "category": category,
                "chapter": chapter,
                "article_no": article_no,
                "article_no_display": display_no,
                "content": content,
                "content_plain": flatten_content(content),
                "modified_date": modified,
                "url": article_url(pcode, article_no),
                "source_file": str(raw_path.relative_to(ROOT)),
            }
            all_records.append(record)
            txt_lines.append(f"【{law_name} {display_no}】{record['content_plain']}")
            count += 1

        print(f"  完成：{law_name} {count} 條（修正日 {modified}）")

    # Write JSONL
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nJSONL 寫入完成：{OUT_JSONL}（{len(all_records)} 行）")

    # Write plain text (legacy convenience)
    OUT_TXT.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    print(f"TXT 寫入完成：{OUT_TXT}")

    build_db(all_records, law_meta)


if __name__ == "__main__":
    main()
