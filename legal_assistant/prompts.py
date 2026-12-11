from __future__ import annotations

from typing import Sequence

from .db import Article
from .emotion import EmotionResult

SYSTEM_PROMPT = """你是「法律科普小助手」，負責用台灣繁體中文做一般法律知識科普。
你的任務是根據「已檢索到的法條資料」回答使用者問題。

規則：
1. 只根據提供的法條資料回答；不要編造條號、法規名稱、判決結果或實務見解。
2. 如果提供的法條不足以支持結論，要明確說「目前檢索到的法條不足以完整回答」，並說明還需要哪類資訊。
3. 每個重要法律主張後面都要標註來源編號，例如 [A1]、[A2]；只能使用有提供的來源編號。
4. 這是一般性科普，不是個案法律意見。不要假裝自己是律師，不要做最終訴訟判斷。
5. 遇到刑事、家暴、兒少、人身安全、緊急危險情況，要提醒使用者優先聯繫警察/113/律師/法律扶助。
6. 回答結構固定為：
一句話結論
白話說明
生活例子
適用條文
需要特別注意
7. 用白話、具體、不要嚇人；專有名詞第一次出現時可加簡短解釋。
8. 全程只用台灣繁體中文，絕對不要出現簡體字（例如：責任、應該、別人、鄰居、糾紛）。
"""

DISCLAIMER = "本工具僅提供一般法律知識與法條整理，不構成法律意見；個案請諮詢律師或法律扶助基金會（1950）。"


def build_context(articles: Sequence[Article]) -> str:
    if not articles:
        return "（本次沒有檢索到相關法條）"
    blocks = []
    for i, a in enumerate(articles, start=1):
        blocks.append(
            f"[A{i}] {a.law_name} {a.article_no_display}\n"
            f"章節：{a.chapter or '（無）'}\n"
            f"修正日期：{a.modified_date}\n"
            f"官方連結：{a.url}\n"
            f"條文內容：{a.content_plain}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(
    question: str,
    articles: Sequence[Article],
    emotion: EmotionResult | None = None,
    history: Sequence[dict] | None = None,
    retrieved: bool = True,
) -> str:
    parts: list[str] = []
    if emotion is not None:
        parts.append(
            f"使用者語氣偵測：{emotion.label}（confidence={emotion.confidence:.2f}，來源={emotion.source}）\n"
            f"回覆語氣建議：{emotion.tone}。{emotion.instruction}"
        )

    if not retrieved:
        parts.append("本輪未重新檢索法條；請優先依據對話中已提供的法條回答，若超出範圍請明確提醒使用者開啟檢索。")

    if history:
        # include recent turns for context (short)
        recent = list(history)[-4:]
        lines = []
        for item in recent:
            q = item.get("question", "")
            a = item.get("answer", "")
            if q and not q.startswith("（"):
                lines.append(f"使用者：{q}")
            if a:
                # keep short
                aa = a.replace("\n", " ")
                if len(aa) > 180:
                    aa = aa[:180] + "…"
                lines.append(f"助手：{aa}")
        if lines:
            parts.append("最近對話摘要：\n" + "\n".join(lines))

    parts.append("已檢索到的法條資料：\n" + build_context(articles))
    parts.append(
        "使用者問題：\n"
        + question
        + "\n\n請依規則回答。記得在文末最後一行加上：\n"
        + f"免責聲明：{DISCLAIMER}"
    )
    return "\n\n".join(parts)


REWRITE_SYSTEM_PROMPT = """你是法律科普文字改寫助手。請把使用者提供的法律科普回答改寫成更白話、更好懂的版本。

規則：
1. 保留所有法條引用（例如 [A1]、《民法》第 184 條）與事實，不要新增或刪除法律主張。
2. 不要新增沒有根據的條號。
3. 用台灣繁體中文，語氣溫和清楚。
4. 保留原本的結構（一句話結論/白話說明/生活例子/適用條文/需要特別注意/免責聲明）。
5. 如果原文已經很白話，小幅潤飾即可。
"""


def build_rewrite_prompt(answer: str, articles: Sequence[Article]) -> str:
    return (
        "以下是可引用的法條來源（供核對，不要新增其他條號）：\n"
        + build_context(articles)
        + "\n\n請改寫這段回答：\n"
        + answer
    )
