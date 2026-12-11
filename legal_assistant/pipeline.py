from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .db import Article, load_articles
from .emotion import EmotionClassifier, EmotionResult
from .llm import LLMClient, LLMConfig
from .prompts import (
    DISCLAIMER,
    REWRITE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_rewrite_prompt,
    build_user_prompt,
)
from .retrieve import BM25Index, format_sources, retrieve
from .paths import default_db_path
from .textnorm import to_traditional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = default_db_path()


@dataclass
class PipelineResult:
    answer: str
    full_answer: str
    sources: list[dict]
    emotion: dict | None
    retrieved: bool
    expanded_query: str
    exact_refs: list[tuple[str | None, str]]
    warnings: list[str] = field(default_factory=list)
    mode: str = "splash"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "full_answer": self.full_answer,
            "sources": self.sources,
            "emotion": self.emotion,
            "retrieved": self.retrieved,
            "expanded_query": self.expanded_query,
            "exact_refs": [{"pcode": p, "article_no": n} for p, n in self.exact_refs],
            "warnings": self.warnings,
            "mode": self.mode,
        }


class LegalAssistant:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB,
        splash: LLMClient | None = None,
        lora: LLMClient | None = None,
        emotion: EmotionClassifier | None = None,
    ):
        self.db_path = Path(db_path)
        self.articles = load_articles(self.db_path)
        self.index = BM25Index(self.articles)
        self.articles_by_key = {(a.pcode, a.article_no): a for a in self.articles}
        self.splash = splash
        self.lora = lora
        self.emotion = emotion or EmotionClassifier()

    def _validate_citations(self, answer: str, sources: list[Article]) -> list[str]:
        warnings: list[str] = []
        max_a = len(sources)
        for m in re.finditer(r"\[A(\d+)\]", answer):
            n = int(m.group(1))
            if n < 1 or n > max_a:
                warnings.append(f"回答引用了不存在的來源標記 [A{n}]（本次只有 A1-A{max_a}）。")
        # detect law+article mentions not in sources
        source_keys = {(a.law_name, a.article_no) for a in sources}
        source_nos = {a.article_no for a in sources}
        law_names = ["民法", "勞動基準法", "消費者保護法", "中華民國刑法", "勞基法", "消保法"]
        pat = re.compile(
            r"(?P<law>" + "|".join(map(re.escape, law_names)) + r")\s*第\s*(?P<num>\d+(?:-\d+)?)\s*條"
        )
        unknown = []
        for m in pat.finditer(answer):
            law = m.group("law")
            no = m.group("num")
            # normalize law aliases
            alias = {"勞基法": "勞動基準法", "消保法": "消費者保護法"}.get(law, law)
            if (alias, no) not in source_keys and no not in source_nos:
                unknown.append(f"{alias}第{no}條")
        if unknown:
            uniq = sorted(set(unknown))
            warnings.append("回答提到未在本次檢索結果中的條文：" + "、".join(uniq[:6]) + "。請以參考法條為準。")
        return warnings

    def ask(
        self,
        question: str,
        *,
        history: list[dict] | None = None,
        use_retrieval: bool = True,
        force_retrieval: bool = False,
    ) -> PipelineResult:
        history = history or []
        emotion = self.emotion.predict(question)
        do_retrieve = use_retrieval or force_retrieval or not history

        if do_retrieve:
            # For follow-up turns, keep retrieval focused on the current question.
            # (Previous questions are kept in chat history for the LLM, not for BM25.)
            retrieval_query = question
            rr = retrieve(retrieval_query, self.index, self.articles_by_key, top_k=5)
            sources_articles = rr.articles
            expanded = rr.expanded_query
            exact_refs = rr.exact_refs
        else:
            # no new retrieval: reuse previous sources for grounding
            prev_ids = []
            for h in reversed(history):
                for s in h.get("sources", []):
                    sid = s.get("id")
                    if sid and sid not in prev_ids:
                        prev_ids.append(sid)
                if len(prev_ids) >= 5:
                    break
            by_id = {a.id: a for a in self.articles}
            sources_articles = [by_id[i] for i in prev_ids if i in by_id][:5]
            expanded = question
            exact_refs = []

        user_prompt = build_user_prompt(
            question=question,
            articles=sources_articles,
            emotion=emotion,
            history=history,
            retrieved=do_retrieve,
        )

        warnings: list[str] = []
        answer = ""
        if self.splash is None:
            answer = self._fallback_answer(question, sources_articles, emotion)
            warnings.append("目前未連線到 Splash 模型，以下為檢索結果整理（非模型生成）。")
        else:
            try:
                answer = to_traditional(
                    self.splash.chat(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.3,
                        max_tokens=1400,
                    )
                )
            except Exception as e:
                answer = self._fallback_answer(question, sources_articles, emotion)
                warnings.append(f"Splash 呼叫失敗：{e}")

        if not sources_articles:
            warnings.append("本次未檢索到直接相關法條，回答可能不完整。")

        warnings.extend(self._validate_citations(answer, sources_articles))
        sources = [a.to_source(s) for a, s in zip(sources_articles, self._scores_for(sources_articles, question, do_retrieve))]
        source_block = format_sources(sources_articles)
        full_answer = f"{answer}\n\n━━ 參考法條 ━━\n{source_block}"

        return PipelineResult(
            answer=answer,
            full_answer=full_answer,
            sources=sources,
            emotion=emotion.to_dict(),
            retrieved=do_retrieve,
            expanded_query=expanded,
            exact_refs=exact_refs,
            warnings=warnings,
            mode="splash",
        )

    def _scores_for(self, articles: list[Article], question: str, retrieved: bool) -> list[float]:
        # scores are not tracked per-article in the simple path; return placeholders
        return [0.0] * len(articles)

    def _fallback_answer(self, question: str, articles: list[Article], emotion: EmotionResult) -> str:
        if not articles:
            return (
                "一句話結論\n"
                "目前在已收錄的四部法規中，找不到與這個問題直接對應的法條。\n\n"
                "白話說明\n"
                "這個問題可能需要其他法規（例如民事訴訟法、個資法、道路交通相關法規）或更完整的個案事實。\n\n"
                "生活例子\n"
                "例如同樣是「被騙」，若涉及匯款流程與帳戶，除了刑法詐欺，也可能牽涉洗錢防制等規定。\n\n"
                "適用條文\n"
                "無（本次檢索未命中）。\n\n"
                "需要特別注意\n"
                "這不是法律意見；若情況緊急或涉及金額、人身安全，請盡快諮詢律師或相關主管機關。\n\n"
                f"免責聲明：{DISCLAIMER}"
            )
        top = articles[0]
        lines = [
            "一句話結論",
            f"就你提到的情況，先從「{top.law_name}{top.article_no_display}」的規定來看，可能有相關的權利義務或責任依據。[A1]",
            "",
            "白話說明",
            f"1. 你的問題是：「{question}」",
            f"2. 目前最相關的法條是 {top.short_label}，它規定：{top.content_plain[:180]}{'…' if len(top.content_plain) > 180 else ''} [A1]",
            "3. 但法律適用要看完整事實（例如契約內容、時間順序、證據、雙方身分），不能只看一句話就下結論。",
            "",
            "生活例子",
            "如果把你的情況對照到這條規定，通常會先確認：事件怎麼發生、誰做了什麼、有哪些證據、損失多少，再判斷是否符合條文要件。",
            "",
            "適用條文",
        ]
        for i, a in enumerate(articles[:3], start=1):
            lines.append(f"- [A{i}] {a.law_name} {a.article_no_display}：{a.content_plain[:90]}{'…' if len(a.content_plain) > 90 else ''}")
        lines.extend([
            "",
            "需要特別注意",
            "- 這是一般科普整理，不是個案法律意見。",
            "- 若涉及時間限制（例如請求權時效）、刑事告訴或緊急處置，建議盡快蒐證並諮詢律師或法律扶助基金會（1950）。",
            "",
            f"免責聲明：{DISCLAIMER}",
        ])
        return "\n".join(lines)

    def rewrite_plain(self, answer: str, articles: list[Article]) -> str:
        if self.lora is None:
            raise RuntimeError("LoRA 白話改寫模型未啟用")
        return self.lora.chat(
            [
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": build_rewrite_prompt(answer, articles)},
            ],
            temperature=0.4,
            max_tokens=1400,
        )

    def rewrite_plain_with_splash(self, answer: str, articles: list[Article]) -> str:
        if self.splash is None:
            raise RuntimeError("目前沒有可用的模型進行改寫")
        return self.splash.chat(
            [
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": build_rewrite_prompt(answer, articles)},
            ],
            temperature=0.4,
            max_tokens=1400,
        )

    def summarize(self, history: list[dict]) -> PipelineResult:
        if not history:
            return PipelineResult(
                answer="請先詢問一些問題後再按重點整理。",
                full_answer="請先詢問一些問題後再按重點整理。",
                sources=[],
                emotion=None,
                retrieved=False,
                expanded_query="",
                exact_refs=[],
                warnings=[],
                mode="summary",
            )
        # collect user questions and per-question sources
        items = [h for h in history if h.get("question") and not h["question"].startswith("（")]
        questions = [h["question"] for h in items]
        source_map: dict[int, dict] = {}
        source_articles: list[Article] = []
        by_id = {a.id: a for a in self.articles}
        for h in history:
            for s in h.get("sources", []):
                sid = s.get("id")
                if sid and sid not in source_map:
                    source_map[sid] = s
                    if sid in by_id:
                        source_articles.append(by_id[sid])

        qa_blocks = []
        for i, h in enumerate(items, 1):
            qs = h.get("question", "")
            srcs = h.get("sources", [])
            src_lines = []
            for s in srcs[:4]:
                label = s.get("label", "")
                plain = s.get("content_plain", "")
                if len(plain) > 120:
                    plain = plain[:120] + "…"
                src_lines.append(f"   - {label}：{plain}")
            src_text = "\n".join(src_lines) if src_lines else "   - （無）"
            qa_blocks.append(f"{i}. 問題：{qs}\n   檢索到的法條：\n{src_text}")
        qa_text = "\n\n".join(qa_blocks)

        prompt = (
            "請把以下使用者問過的法律問題整理成重點。\n"
            "規則：\n"
            "1. 用繁體中文（台灣用語，不要簡體字）、條列式、不要 markdown。\n"
            "2. 每個問題整理成：問題核心、可參考法條重點、下一步建議。\n"
            "3. 只能根據每題提供的法條資料，不要新增條號。若某題法條不足，要明說不足。\n"
            "4. 最後加上免責聲明。\n\n"
            f"問題與對應法條：\n{qa_text}\n\n"
            f"免責聲明固定為：{DISCLAIMER}"
        )

        warnings = []
        if self.splash is None:
            answer = "問題重點整理：\n" + qa_text + f"\n\n免責聲明：{DISCLAIMER}"
            warnings.append("未連線到 Splash，僅做簡易整理。")
        else:
            try:
                answer = to_traditional(
                    self.splash.chat(
                        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                        temperature=0.2,
                        max_tokens=1200,
                    )
                )
            except Exception as e:
                answer = "問題重點整理：\n" + qa_text + f"\n\n免責聲明：{DISCLAIMER}"
                warnings.append(f"Splash 呼叫失敗：{e}")

        sources = [a.to_source(None) for a in source_articles[:8]]
        full_answer = f"{answer}\n\n━━ 重點整理依據的參考法條 ━━\n{format_sources(source_articles[:8])}"
        return PipelineResult(
            answer=answer,
            full_answer=full_answer,
            sources=sources,
            emotion=None,
            retrieved=False,
            expanded_query="",
            exact_refs=[],
            warnings=warnings,
            mode="summary",
        )
