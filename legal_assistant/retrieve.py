from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .db import Article

# ---- optional jieba ---------------------------------------------------------
try:
    import jieba  # type: ignore

    _jieba_ready = False

    def _ensure_jieba() -> None:
        global _jieba_ready
        if _jieba_ready:
            return
        for w in [
            "勞動基準法", "消費者保護法", "民法", "刑法", "出租人", "承租人",
            "租賃", "押金", "擔保金", "定型化契約", "不當得利", "損害賠償",
            "侵權行為", "資遣費", "資遣", "預告期間", "加班費", "延長工作時間",
            "契約", "解除契約", "終止契約", "要約", "承諾", "瑕疵", "定金",
            "違約金", "懲罰性賠償金", "和解", "調解", "告訴", "告訴乃論",
            "妨害名譽", "恐嚇", "詐欺", "強制", "傷害", "過失", "正當防衛",
            "緊急避難", "緩刑", "假釋", "沒收", "親權", "監護權", "離婚",
            "扶養", "繼承", "遺囑", "特留分", "所有權", "占有", "地上權",
            "抵押權", "留置權", "善意第三人", "無因管理", "給付", "遲延",
            "工資", "特休", "例假", "國定假日", "職業災害", "性騷擾",
            "競業禁止", "調動", "試用期", "懲戒", "通訊交易", "七日", "猶豫期",
        ]:
            jieba.add_word(w)
        _jieba_ready = True

    def tokenize(text: str) -> list[str]:
        _ensure_jieba()
        text = text.lower()
        tokens = [t.strip() for t in jieba.cut(text) if t.strip()]
        return [t for t in tokens if len(t) > 1 or t.isdigit() or "\u4e00" <= t <= "\u9fff"]

except Exception:  # pragma: no cover

    def tokenize(text: str) -> list[str]:
        text = re.sub(r"\s+", " ", (text or "").lower()).strip()
        # unigrams for CJK + latin/number words
        tokens: list[str] = []
        # words/numbers
        for m in re.finditer(r"[a-z0-9]+", text):
            tokens.append(m.group())
        # CJK bigrams and unigrams
        cjk = re.findall(r"[\u4e00-\u9fff]", text)
        tokens.extend(cjk)
        tokens.extend(["".join(cjk[i : i + 2]) for i in range(len(cjk) - 1)])
        return tokens


# ---- synonym / query expansion ---------------------------------------------
SYNONYMS: dict[str, list[str]] = {
    "房東": ["出租人", "租賃"],
    "房客": ["承租人", "租賃"],
    "租客": ["承租人", "租賃"],
    "押金": ["擔保金", "租賃", "返還", "授受"],
    "不退": ["返還", "給付", "不當得利"],
    "退還": ["返還", "給付"],
    "租約": ["租賃契約", "租賃"],
    "房租": ["租金", "租賃"],
    "修繕": ["修繕", "出租人", "租賃"],
    "漏水": ["修繕", "瑕疵", "租賃"],
    "提前解約": ["終止契約", "租賃"],
    "違約金": ["違約金", "損害賠償", "賠償總額"],
    "加班": ["延長工作時間", "工資"],
    "加班費": ["延長工作時間", "工資", "第24條"],
    "補休": ["補休", "延長工作時間"],
    "特休": ["特別休假", "年度終結"],
    "特休假": ["特別休假", "年度終結"],
    "請假": ["請假", "特別休假", "事假", "病假"],
    "資遣": ["資遣", "終止勞動契約", "資遣費", "預告期間"],
    "開除": ["終止勞動契約", "解僱", "資遣"],
    "離職": ["終止勞動契約", "預告期間", "工資"],
    "試用期": ["試用期", "勞動契約"],
    "責任制": ["責任制", "第84-1條"],
    "實習": ["勞動契約", "勞工"],
    "工資": ["工資", "工資清冊"],
    "調職": ["調動", "勞動契約"],
    "職災": ["職業災害", "補償", "災害補償"],
    "工傷": ["職業災害", "補償"],
    "性騷擾": ["性騷擾", "申訴"],
    "職場霸凌": ["勞動契約", "人格權"],
    "懷孕": ["產假", "妊娠", "解僱"],
    "解僱": ["終止勞動契約", "資遣"],
    "網購": ["通訊交易", "解除契約", "七日"],
    "退貨": ["解除契約", "退回商品", "七日"],
    "退款": ["解除契約", "退回價款"],
    "七天": ["七日", "解除契約", "通訊交易"],
    "鑑賞期": ["七日", "通訊交易", "解除契約"],
    "詐騙": ["詐欺", "詐術", "刑法", "以詐術"],
    "被騙": ["詐欺", "詐術", "刑法", "以詐術"],
    "詐欺": ["詐欺", "詐術", "刑法", "以詐術"],
    "匯款": ["詐欺", "交付"],
    "什麼罪": ["刑法", "罪", "處"],
    "可以告": ["告訴", "刑法"],
    "人頭帳戶": ["幫助詐欺", "洗錢", "詐欺"],
    "個資": ["個人資料", "隱私"],
    "毀謗": ["妨害名譽", "誹謗", "侮辱"],
    "公然侮辱": ["公然侮辱", "妨害名譽"],
    "恐嚇": ["恐嚇", "危害安全"],
    "車禍": ["侵權行為", "損害賠償", "過失", "汽車"],
    "撞傷": ["侵權行為", "損害賠償", "過失傷害"],
    "醫藥費": ["損害賠償", "侵權行為"],
    "慰撫金": ["非財產上損害", "慰撫金", "侵權行為"],
    "精神賠償": ["非財產上損害", "慰撫金"],
    "和解": ["和解", "契約"],
    "借錢": ["借貸", "消費借貸", "返還"],
    "欠錢": ["清償", "給付", "損害賠償"],
    "不還錢": ["給付", "遲延", "清償"],
    "本票": ["票據"],
    "保證": ["保證", "保證人"],
    "離婚": ["離婚", "兩願離婚", "裁判離婚"],
    "監護權": ["親權", "監護", "未成年子女"],
    "扶養費": ["扶養", "扶養費"],
    "遺產": ["繼承", "遺產", "應繼分"],
    "繼承": ["繼承", "遺產", "特留分"],
    "遺囑": ["遺囑", "繼承"],
    "寵物": ["動物", "占有", "損害賠償"],
    "鄰居": ["相鄰關係", "土地"],
    "噪音": ["相鄰關係", "侵權行為"],
    "所有權": ["所有權", "物權"],
}

LAW_ALIASES: dict[str, str] = {
    "民法": "B0000001",
    "勞基法": "N0030001",
    "勞動基準法": "N0030001",
    "消保法": "J0170001",
    "消費者保護法": "J0170001",
    "刑法": "C0000001",
    "中華民國刑法": "C0000001",
}

CHINESE_NUM = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "百": 100,
}


def chinese_to_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    current = 0
    for ch in s:
        if ch not in CHINESE_NUM:
            return None
        val = CHINESE_NUM[ch]
        if val == 100:
            current = (current or 1) * 100
        elif val == 10:
            current = (current or 1) * 10
        else:
            current += val
    total += current
    return total if total > 0 else None


def extract_article_refs(text: str) -> list[tuple[str | None, str]]:
    """Return list of (pcode_or_None, article_no). article_no like '184' or '15-1'."""
    refs: list[tuple[str | None, str]] = []
    # law + 第xxx條(之y)
    law_names = "|".join(sorted(map(re.escape, LAW_ALIASES.keys()), key=len, reverse=True))
    pat = re.compile(
        rf"(?:(?P<law>{law_names})\s*)?第\s*(?P<num>[\d一二三四五六七八九十百〇零兩]+(?:-[\d一二三四五六七八九十百〇零兩]+)?)\s*條(?:之\s*(?P<sub>[\d一二三四五六七八九十百〇零兩]+))?",
    )
    for m in pat.finditer(text):
        law = m.group("law")
        raw_num = m.group("num")
        sub = chinese_to_int(m.group("sub")) if m.group("sub") else None
        # handle "15-1" inside num
        if "-" in raw_num:
            base_s, sub_s = raw_num.split("-", 1)
            base = chinese_to_int(base_s)
            sub2 = chinese_to_int(sub_s)
            if base is None:
                continue
            article_no = f"{base}-{sub2}" if sub2 is not None else str(base)
        else:
            num = chinese_to_int(raw_num)
            if num is None:
                continue
            article_no = f"{num}-{sub}" if sub is not None else str(num)
        pcode = LAW_ALIASES.get(law) if law else None
        refs.append((pcode, article_no))

    # patterns like 民法184 / 勞基法 24
    pat2 = re.compile(rf"(?P<law>{law_names})\s*(?P<num>\d+(?:-\d+)?)")
    for m in pat2.finditer(text):
        pcode = LAW_ALIASES.get(m.group("law"))
        refs.append((pcode, m.group("num")))

    # dedupe preserve order
    seen = set()
    out = []
    for r in refs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def expand_query(text: str) -> str:
    extra: list[str] = []
    for key, vals in SYNONYMS.items():
        if key in text:
            extra.extend(vals)
    # keep it short
    seen = set()
    uniq = []
    for t in extra:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    if not uniq:
        return text
    return text + " " + " ".join(uniq[:12])


# ---- BM25 ------------------------------------------------------------------
class BM25Index:
    def __init__(self, articles: Sequence[Article]):
        self.articles = list(articles)
        self.doc_tokens: list[list[str]] = []
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0
        self._build()

    def _doc_text(self, a: Article) -> str:
        # boost title/law name/chapter by repeating
        return " ".join([a.law_name, a.article_no_display, a.chapter, a.chapter, a.content_plain])

    def _build(self) -> None:
        df: dict[str, int] = {}
        total_len = 0
        for a in self.articles:
            toks = tokenize(self._doc_text(a))
            self.doc_tokens.append(toks)
            total_len += len(toks)
            freqs: dict[str, int] = {}
            for t in toks:
                freqs[t] = freqs.get(t, 0) + 1
            self.doc_freqs.append(freqs)
            for t in freqs:
                df[t] = df.get(t, 0) + 1
        n = len(self.articles) or 1
        self.avgdl = total_len / n
        self.idf = {t: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for t, freq in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[Article, float]]:
        q_tokens = tokenize(expand_query(query))
        if not q_tokens:
            return []
        k1 = 1.5
        b = 0.75
        scores: list[float] = [0.0] * len(self.articles)
        for i, (freqs, doc_len) in enumerate(zip(self.doc_freqs, [len(t) for t in self.doc_tokens])):
            score = 0.0
            for t in q_tokens:
                if t not in freqs:
                    continue
                tf = freqs[t]
                idf = self.idf.get(t, 0.0)
                denom = tf + k1 * (1 - b + b * doc_len / (self.avgdl or 1.0))
                score += idf * (tf * (k1 + 1)) / (denom or 1.0)
            scores[i] = score

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        out: list[tuple[Article, float]] = []
        for idx, score in ranked:
            if score <= 0:
                continue
            out.append((self.articles[idx], score))
            if len(out) >= top_k:
                break
        return out


@dataclass
class RetrievalResult:
    articles: list[Article]
    scores: list[float]
    query: str
    expanded_query: str
    exact_refs: list[tuple[str | None, str]]


def retrieve(
    query: str,
    index: BM25Index,
    articles_by_key: dict[tuple[str, str], Article],
    top_k: int = 5,
) -> RetrievalResult:
    expanded = expand_query(query)
    refs = extract_article_refs(query)

    picked: list[Article] = []
    scores: list[float] = []
    seen: set[int] = set()

    # 1) exact article refs
    for pcode, article_no in refs:
        candidates = []
        if pcode:
            a = articles_by_key.get((pcode, article_no))
            if a:
                candidates = [a]
        else:
            candidates = [a for (pc, no), a in articles_by_key.items() if no == article_no]
            # prefer common laws order
            order = {"B0000001": 0, "N0030001": 1, "J0170001": 2, "C0000001": 3}
            candidates.sort(key=lambda x: order.get(x.pcode, 99))
        for a in candidates:
            if a.id in seen:
                continue
            seen.add(a.id)
            picked.append(a)
            scores.append(999.0)
            if len(picked) >= top_k:
                break
        if len(picked) >= top_k:
            break

    # 2) BM25
    if len(picked) < top_k:
        for a, s in index.search(query, top_k=top_k * 2):
            if a.id in seen:
                continue
            seen.add(a.id)
            picked.append(a)
            scores.append(s)
            if len(picked) >= top_k:
                break

    return RetrievalResult(
        articles=picked,
        scores=scores,
        query=query,
        expanded_query=expanded,
        exact_refs=refs,
    )


def format_sources(articles: Sequence[Article]) -> str:
    if not articles:
        return "（沒有檢索到相關法條）"
    lines = []
    for i, a in enumerate(articles, start=1):
        lines.append(
            f"{i}. {a.short_label}\n"
            f"   章節：{a.chapter or '（無）'}\n"
            f"   連結：{a.url}\n"
            f"   修正日期：{a.modified_date}"
        )
    return "\n".join(lines)
