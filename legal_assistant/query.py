from __future__ import annotations

import argparse
import json

from .db import load_articles
from .retrieve import BM25Index, format_sources, retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="法律科普小助手：本地法條檢索測試")
    parser.add_argument("question", nargs="?", default="房東不退押金怎麼辦？")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="輸出 JSON")
    args = parser.parse_args()

    articles = load_articles()
    index = BM25Index(articles)
    by_key = {(a.pcode, a.article_no): a for a in articles}
    result = retrieve(args.question, index, by_key, top_k=args.top_k)

    if args.json:
        print(json.dumps({
            "query": result.query,
            "expanded_query": result.expanded_query,
            "exact_refs": result.exact_refs,
            "results": [
                {
                    "rank": i + 1,
                    "score": round(score, 4),
                    "law": a.law_name,
                    "article": a.article_no_display,
                    "chapter": a.chapter,
                    "url": a.url,
                    "content": a.content_plain,
                }
                for i, (a, score) in enumerate(zip(result.articles, result.scores))
            ],
        }, ensure_ascii=False, indent=2))
        return

    print(f"問題：{result.query}")
    print(f"擴展查詢：{result.expanded_query}")
    print(f"條號偵測：{result.exact_refs}")
    print()
    for i, (a, score) in enumerate(zip(result.articles, result.scores), start=1):
        print(f"[{i}] score={score:.4f} {a.short_label}")
        print(f"    章節：{a.chapter}")
        print(f"    連結：{a.url}")
        print(f"    內容：{a.content_plain[:160]}{'…' if len(a.content_plain) > 160 else ''}")
        print()


if __name__ == "__main__":
    main()
