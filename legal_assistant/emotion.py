from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import default_bert_model_dir

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = default_bert_model_dir()

LABEL_TONE: dict[str, dict[str, str]] = {
    "關切語調": {
        "tone": "同理安撫",
        "instruction": "使用者可能有擔心或不安。先用一句話同理其處境，再給清楚可執行的步驟。語氣溫和、不要責備。",
    },
    "悲傷語調": {
        "tone": "溫柔支持",
        "instruction": "使用者情緒偏低落。先同理，再用簡單步驟說明可以怎麼做；避免冷硬法條堆疊。",
    },
    "憤怒語調": {
        "tone": "冷靜降溫",
        "instruction": "使用者可能在氣頭上。先肯定其感受、降低對立語氣，再把重點轉到可蒐證、可主張、可求助的選項。",
    },
    "厭惡語調": {
        "tone": "冷靜降溫",
        "instruction": "使用者對事件有強烈反感。避免煽動情緒，客觀說明權利義務與可行的下一步。",
    },
    "疑問語調": {
        "tone": "條理解惑",
        "instruction": "使用者主要在尋求理解。用條列、步驟化方式解釋，先講結論再補細節。",
    },
    "驚奇語調": {
        "tone": "條理解惑",
        "instruction": "使用者對情況感到意外。先講重點結論，再解釋為什麼法律是這樣規定。",
    },
    "平淡語氣": {
        "tone": "清楚說明",
        "instruction": "以清楚、客觀、白話的方式說明即可。",
    },
    "開心語調": {
        "tone": "清楚說明",
        "instruction": "語氣友善清楚，維持專業但不生硬。",
    },
}


@dataclass
class EmotionResult:
    label: str
    confidence: float
    tone: str
    instruction: str
    source: str  # "bert" | "rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "tone": self.tone,
            "instruction": self.instruction,
            "source": self.source,
        }


class EmotionClassifier:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self._pipe = None
        self._load_error: str | None = None
        self._loaded = False

    @property
    def model_files_ok(self) -> bool:
        return self.model_dir.exists() and (self.model_dir / "config.json").exists()

    @property
    def available(self) -> bool:
        # Backward-compat name: true when BERT backend is actually loaded.
        return self._pipe is not None

    def status(self) -> dict[str, Any]:
        backend = "bert" if self._pipe is not None else ("rule" if self._loaded else "not_loaded")
        return {
            "ok": self._pipe is not None,
            "loaded": self._loaded,
            "model_files_ok": self.model_files_ok,
            "backend": backend,
            "model_dir": str(self.model_dir),
            "error": self._load_error,
        }

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        if not self.model_files_ok:
            self._load_error = f"model not found: {self.model_dir}"
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            device = 0 if torch.backends.mps.is_available() else -1
            tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            self._pipe = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=device,
                top_k=1,
            )
        except Exception as e:
            self._load_error = str(e)
            self._pipe = None

    def predict(self, text: str) -> EmotionResult:
        self._load()
        if self._pipe is not None:
            try:
                out = self._pipe(text, truncation=True, max_length=256)
                # top_k=1 => [[{label, score}]]
                item = out[0][0] if isinstance(out[0], list) else out[0]
                label = str(item["label"])
                score = float(item["score"])
                meta = LABEL_TONE.get(label, LABEL_TONE["平淡語氣"])
                return EmotionResult(
                    label=label,
                    confidence=score,
                    tone=meta["tone"],
                    instruction=meta["instruction"],
                    source="bert",
                )
            except Exception:
                pass
        return self._rule_predict(text)

    def _rule_predict(self, text: str) -> EmotionResult:
        t = text
        rules = [
            ("憤怒語調", ["氣死", "太誇張", "離譜", "憑什麼", "王八", "垃圾", "火大", "不爽", "怒"]),
            ("悲傷語調", ["好難過", "崩潰", "痛苦", "沒辦法", "怎麼辦", "好累", "絕望"]),
            ("關切語調", ["擔心", "害怕", "不安", "會不會", "怎麼保護", "怕", "焦慮"]),
            ("疑問語調", ["嗎", "？", "?", "怎麼", "如何", "可不可以", "能不能", "是不是"]),
            ("驚奇語調", ["竟然", "居然", "真的假的", "什麼"]),
            ("厭惡語調", ["噁心", "很扯", "惡劣", "受不了"]),
            ("開心語調", ["太好了", "開心", "感謝", "謝謝"]),
        ]
        for label, kws in rules:
            if any(k in t for k in kws):
                meta = LABEL_TONE[label]
                return EmotionResult(label=label, confidence=0.55, tone=meta["tone"], instruction=meta["instruction"], source="rule")
        meta = LABEL_TONE["平淡語氣"]
        return EmotionResult(label="平淡語氣", confidence=0.5, tone=meta["tone"], instruction=meta["instruction"], source="rule")
