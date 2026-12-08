from __future__ import annotations

import os
import uuid
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*args, **kwargs):
        return False

from flask import Flask, jsonify, render_template, request

from .emotion import EmotionClassifier
from .llm import LLMClient, lora_config, splash_config
from .paths import (
    APP_DISPLAY_NAME,
    APP_VERSION,
    config_path,
    default_db_path,
    default_env_candidates,
    ensure_user_config,
)
from .pipeline import LegalAssistant

ROOT = Path(__file__).resolve().parents[1]

# Load env files: dev .env then user config (user config wins).
for _p in default_env_candidates():
    load_dotenv(_p, override=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.json.ensure_ascii = False

assistant: LegalAssistant | None = None
chat_histories: dict[str, list[dict]] = {}


def get_assistant() -> LegalAssistant:
    global assistant
    if assistant is None:
        splash = LLMClient(splash_config())
        lora = None
        # Only enable LoRA client if explicitly configured or port responds; keep lazy.
        lora_env = os.getenv("LORA_BASE_URL")
        if lora_env:
            lora = LLMClient(lora_config())
        assistant = LegalAssistant(
            db_path=default_db_path(),
            splash=splash,
            lora=lora,
            emotion=EmotionClassifier(),
        )
    return assistant


def get_history(session_id: str) -> list[dict]:
    if session_id not in chat_histories:
        chat_histories[session_id] = []
    return chat_histories[session_id]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    a = get_assistant()
    status = {
        "ok": True,
        "app": {"name": APP_DISPLAY_NAME, "version": APP_VERSION},
        "config_path": str(config_path()),
        "splash": a.splash.health() if a.splash else {"ok": False, "error": "not configured"},
        "lora": a.lora.health() if a.lora else {"ok": False, "error": "not configured"},
        "bert": a.emotion.status(),
        "laws_db": str(a.db_path),
        "articles": len(a.articles),
    }
    return jsonify(status)


@app.get("/api/config")
def api_config():
    # Expose non-secret config info for the UI.
    return jsonify({
        "config_path": str(config_path()),
        "config_exists": config_path().exists(),
        "splash_base_url": os.getenv("SPLASH_BASE_URL", ""),
        "splash_model": os.getenv("SPLASH_MODEL", ""),
    })


@app.post("/api/open-config-dir")
def open_config_dir():
    # Desktop app can call this; in plain browser mode it's a no-op hint.
    import subprocess, sys
    p = ensure_user_config()
    opened = False
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["open", str(p.parent)])
            opened = True
        except Exception:
            opened = False
    return jsonify({"ok": True, "config_path": str(p), "dir": str(p.parent), "opened": opened})


@app.post("/api/warm")
def warm():
    a = get_assistant()
    # Trigger BERT lazy load.
    emo = a.emotion.predict("測試")
    return jsonify({"ok": True, "bert": a.emotion.status(), "emotion": emo.to_dict(), "articles": len(a.articles)})


@app.post("/ask")
def ask():
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    session_id = (request.headers.get("X-Session-Id") or data.get("session_id") or "").strip()
    use_retrieval = bool(data.get("retrieve", True))

    if not question:
        return jsonify({"error": "請輸入問題。"}), 400
    if not session_id:
        session_id = uuid.uuid4().hex

    a = get_assistant()
    history = get_history(session_id)
    result = a.ask(question, history=history, use_retrieval=use_retrieval)

    history.append(
        {
            "question": question,
            "answer": result.answer,
            "full_answer": result.full_answer,
            "sources": result.sources,
            "emotion": result.emotion,
            "retrieved": result.retrieved,
        }
    )
    # cap history
    if len(history) > 30:
        del history[:-30]

    payload = result.to_dict()
    payload["session_id"] = session_id
    return jsonify(payload)


@app.post("/summarize")
def summarize():
    data = request.get_json(force=True)
    session_id = (request.headers.get("X-Session-Id") or data.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"error": "缺少 session_id。"}), 400
    a = get_assistant()
    history = get_history(session_id)
    result = a.summarize(history)
    history.append(
        {
            "question": "（重點整理）",
            "answer": result.answer,
            "full_answer": result.full_answer,
            "sources": result.sources,
            "emotion": None,
            "retrieved": False,
        }
    )
    payload = result.to_dict()
    payload["session_id"] = session_id
    return jsonify(payload)


@app.post("/rewrite")
def rewrite():
    data = request.get_json(force=True)
    session_id = (request.headers.get("X-Session-Id") or data.get("session_id") or "").strip()
    text = (data.get("text") or "").strip()
    if not session_id:
        return jsonify({"error": "缺少 session_id。"}), 400
    a = get_assistant()
    if a.lora is None:
        # try lazy init from default config (in case server started after app)
        try:
            candidate = LLMClient(lora_config())
            h = candidate.health()
            if h.get("ok"):
                a.lora = candidate
        except Exception:
            pass
    history = get_history(session_id)
    # use last non-summary answer
    last = None
    for item in reversed(history):
        if item.get("question") and item.get("question") != "（重點整理）":
            last = item
            break
    if not last and not text:
        return jsonify({"error": "目前沒有可改寫的回答。"}), 400

    answer = text or last.get("answer", "")
    source_dicts = (last or {}).get("sources", [])
    # map back to Article objects for prompt context
    by_id = {art.id: art for art in a.articles}
    source_articles = [by_id[s["id"]] for s in source_dicts if s.get("id") in by_id]

    try:
        if a.lora is not None:
            rewritten = a.rewrite_plain(answer, source_articles)
            mode = "lora-rewrite"
        else:
            # fallback: use Splash for plain-language rewrite (works now)
            rewritten = a.rewrite_plain_with_splash(answer, source_articles)
            mode = "splash-rewrite"
    except Exception as e:
        return jsonify({"error": f"白話改寫失敗：{e}"}), 500

    from .retrieve import format_sources
    full_answer = f"{rewritten}\n\n━━ 參考法條 ━━\n{format_sources(source_articles)}"
    return jsonify({
        "session_id": session_id,
        "answer": rewritten,
        "full_answer": full_answer,
        "sources": source_dicts,
        "mode": mode,
    })


@app.get("/api/laws")
def laws():
    from .db import get_laws
    a = get_assistant()
    return jsonify({"laws": get_laws(a.db_path), "articles": len(a.articles)})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8765"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
