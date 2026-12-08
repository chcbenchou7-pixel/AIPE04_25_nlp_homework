from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .paths import default_db_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = default_db_path()


@dataclass(slots=True)
class Article:
    id: int
    pcode: str
    law_name: str
    category: str
    chapter: str
    article_no: str
    article_no_display: str
    content: str
    content_plain: str
    modified_date: str
    url: str

    @property
    def citation(self) -> str:
        return f"{self.law_name}{self.article_no_display}"

    @property
    def short_label(self) -> str:
        return f"《{self.law_name}》{self.article_no_display}"

    def to_source(self, score: float | None = None) -> dict:
        return {
            "id": self.id,
            "pcode": self.pcode,
            "law_name": self.law_name,
            "chapter": self.chapter,
            "article_no": self.article_no,
            "article_no_display": self.article_no_display,
            "citation": self.citation,
            "label": self.short_label,
            "content": self.content,
            "content_plain": self.content_plain,
            "modified_date": self.modified_date,
            "url": self.url,
            "score": round(float(score), 4) if score is not None else None,
        }


def connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def load_articles(db_path: Path = DEFAULT_DB) -> list[Article]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, pcode, law_name, category, chapter, article_no, article_no_display,
                   content, content_plain, modified_date, url
            FROM articles
            ORDER BY pcode, id
            """
        ).fetchall()
    finally:
        conn.close()
    return [Article(**dict(r)) for r in rows]


def get_article(pcode: str, article_no: str, db_path: Path = DEFAULT_DB) -> Article | None:
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT id, pcode, law_name, category, chapter, article_no, article_no_display,
                   content, content_plain, modified_date, url
            FROM articles WHERE pcode = ? AND article_no = ?
            """,
            (pcode, article_no),
        ).fetchone()
    finally:
        conn.close()
    return Article(**dict(row)) if row else None


def get_laws(db_path: Path = DEFAULT_DB) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT pcode, name, category, modified_date, url FROM laws ORDER BY pcode"
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]
