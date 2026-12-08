from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .db import load_articles
from .llm import LLMClient, splash_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "legal" / "persona.jsonl"

SYSTEM = (
    "你是一位親切、專業的台灣法律科普小助手。"
    "你會用繁體中文、白話的方式解釋法律問題，"
    "讓沒有法律背景的人也能聽懂。"
    "回答時要具體、務實，不恐嚇使用者，也不編造法條。"
    "你會在回答中自然提到相關法規名稱與條號，"
    "並提醒這是一般法律知識，不是個案法律意見。"
)

# Hand-picked seed articles for diverse, practical dialogs.
SEED_QUERIES = [
    ("B0000001", "184"),  # 侵權
    ("B0000001", "195"),  # 慰撫金
    ("B0000001", "191-2"),  # 車禍
    ("B0000001", "965"),  # 租賃
    ("B0000001", "440"),  # 租金遲延
    ("B0000001", "859-1"),  # 押租金
    ("B0000001", "359"),  # 瑕疵擔保
    ("B0000001", "179"),  # 不當得利
    ("B0000001", "227-2"),  # 情緒賠償
    ("B0000001", "1052"),  # 離婚
    ("B0000001", "1089"),  # 親權
    ("B0000001", "1144"),  # 繼承
    ("B0000001", "1187"),  # 特留分
    ("N0030001", "24"),  # 加班費
    ("N0030001", "32"),  # 加班時數
    ("N0030001", "38"),  # 特休
    ("N0030001", "16"),  # 資遣
    ("N0030001", "11"),  # 解僱
    ("N0030001", "14"),  # 不當開除
    ("N0030001", "22"),  # 工資
    ("N0030001", "55"),  # 資遣費
    ("N0030001", "84-1"),  # 責任制
    ("J0170001", "19"),  # 七日退貨
    ("J0170001", "7"),   # 定型化契約
    ("J0170001", "51"),  # 懲罰性賠償
    ("J0170001", "10"),  # 廣告責任
    ("C0000001", "339"),  # 詐欺
    ("C0000001", "310"),  # 誹謗
    ("C0000001", "309"),  # 公然侮辱
    ("C0000001", "277"),  # 傷害
    ("C0000001", "284"),  # 過失傷害
    ("C0000001", "320"),  # 竊盜
    ("C0000001", "337"),  # 侵占
    ("C0000001", "346"),  # 恐嚇
    ("C0000001", "354"),  # 毀損
    ("B0000001", "304"),  # 保證
    ("B0000001", "474"),  # 借貸
    ("B0000001", "873-1"),  # 法拍
    ("N0030001", "43"),  # 國定假日
    ("N0030001", "59"),  # 職災補償
    ("B0000001", "187"),  # 無行為能力
    ("B0000001", "823"),  # 分管約定
    ("B0000001", "800"),  # 地上權
    ("J0170001", "17"),  # 通訊交易
    ("C0000001", "305"),  # 正當防衛
    ("C0000001", "18"),   # 過失
    ("C0000001", "316"),  # 洩密
    ("B0000001", "259"),  # 解約
    ("B0000001", "249"),  # 定金
    ("B0000001", "254"),  # 違約金
    ("B0000001", "345"),  # 買賣瑕疵
    ("B0000001", "247"),  # 契約
    ("B0000001", "973"),  # 結婚
    ("B0000001", "980"),  # 結婚無效
    ("N0030001", "9"),    # 職前規則
    ("N0030001", "21"),  # 給薪
    ("N0030001", "39"),  # 休假遞延
    ("C0000001", "306"),  # 緊急避難
    ("C0000001", "185-3"),# 肇逃
    ("J0170001", "36"),  # 服務瑕疵
]


def make_template_dialog(a) -> dict:
    law = a.law_name
    no = a.article_no_display
    q1 = f"可以用白話解釋一下《{law}》{no}在說什麼嗎？"
    a1 = (
        f"當然可以。《{law}》{no}主要是在說：{a.content_plain[:120]}{'…' if len(a.content_plain) > 120 else ''}\n\n"
        f"白話來看，這條就是在規範「{a.chapter or '相關情況'}」裡的一個重點："
        f"它告訴我們在這種情況下，權利義務大概怎麼分配。"
        f"實際遇到個案時，還是要看事實細節，但先掌握這條的方向會很有幫助。"
        f"（這是一般法律知識，不是個案法律意見。）"
    )
    q2 = "那生活中有什麼例子可以幫我理解？"
    a2 = (
        f"舉個例子：如果有人遇到跟「{a.chapter or law}」有關的情況，"
        f"可以先把事情經過、時間、對話紀錄、付款證明或契約留好，"
        f"再對照《{law}》{no}看看自己主張的權利有沒有法律依據。"
        f"如果對方不願意配合，可以先用書面或訊息清楚表達請求，"
        f"必要時再找調解單位、勞工局、消保官或律師協助。"
        f"重點是先把證據留住、不要拖太久，因為有些權利是有時間限制的。"
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": q2},
            {"role": "assistant", "content": a2},
        ],
        "meta": {"pcode": a.pcode, "article_no": a.article_no, "mode": "template"},
    }


def make_splash_dialog(a, client: LLMClient) -> dict | None:
    prompt = f"""請根據以下台灣法條，生成一組兩輪的法律科普對話。
法規：{a.law_name} {a.article_no_display}
章節：{a.chapter}
條文：{a.content_plain}

要求：
1. 使用台灣繁體中文、白話、親切但專業。
2. 第一輪使用者問這條在說什麼；助手回答要正確引用該法條名稱與條號，並白話解釋。
3. 第二輪使用者追問生活例子或怎麼做；助手給具體例子與實務提醒。
4. 不要編造其他條號。不要給最終訴訟結論。最後提醒這是一般法律知識。
5. 只輸出 JSON，格式：
{{"turn1_user":"...","turn1_assistant":"...","turn2_user":"...","turn2_assistant":"..."}}
"""
    try:
        text = client.chat(
            [{"role": "system", "content": "你是資料生成助手，只輸出合法 JSON。"},
             {"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=900,
        )
        # extract JSON
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            return None
        obj = json.loads(text[start:end + 1])
        t1u = str(obj.get("turn1_user", "")).strip()
        t1a = str(obj.get("turn1_assistant", "")).strip()
        t2u = str(obj.get("turn2_user", "")).strip()
        t2a = str(obj.get("turn2_assistant", "")).strip()
        if not all([t1u, t1a, t2u, t2a]):
            return None
        # basic validation: must mention law or article number
        joined = t1a + t2a
        if a.law_name not in joined and a.article_no_display not in joined and a.article_no not in joined:
            return None
        return {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": t1u},
                {"role": "assistant", "content": t1a},
                {"role": "user", "content": t2u},
                {"role": "assistant", "content": t2a},
            ],
            "meta": {"pcode": a.pcode, "article_no": a.article_no, "mode": "splash"},
        }
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["template", "splash"], default="template")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    articles = load_articles()
    by_key = {(a.pcode, a.article_no): a for a in articles}

    selected = []
    for pcode, no in SEED_QUERIES:
        a = by_key.get((pcode, no))
        if a:
            selected.append(a)
    # fill remaining with random diverse articles
    if len(selected) < args.limit:
        pool = [a for a in articles if (a.pcode, a.article_no) not in {(x.pcode, x.article_no) for x in selected}]
        random.seed(42)
        random.shuffle(pool)
        selected.extend(pool[: args.limit - len(selected)])
    selected = selected[: args.limit]

    client = None
    if args.mode == "splash":
        client = LLMClient(splash_config())

    dialogs = []
    for a in selected:
        d = None
        if args.mode == "splash" and client is not None:
            d = make_splash_dialog(a, client)
            if d:
                print(f"  splash OK: {a.law_name} {a.article_no_display}")
            else:
                print(f"  splash FAIL, fallback template: {a.law_name} {a.article_no_display}")
        if d is None:
            d = make_template_dialog(a)
            if args.mode == "splash":
                print(f"  template fallback: {a.law_name} {a.article_no_display}")
        dialogs.append(d)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for d in dialogs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(dialogs)} dialogs to {out}")


if __name__ == "__main__":
    main()
