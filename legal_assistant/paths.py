from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "LegalAssistant"
APP_DISPLAY_NAME = "法律科普小助手"
APP_VERSION = "1.0.1"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def package_root() -> Path:
    """Where bundled read-only resources live."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    # source checkout: repo root (parent of legal_assistant package)
    return Path(__file__).resolve().parents[1]


def app_support_dir() -> Path:
    base = Path(os.environ.get("LEGAL_ASSISTANT_HOME", "")).expanduser() if os.environ.get("LEGAL_ASSISTANT_HOME") else None
    if not base:
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def config_path() -> Path:
    # Allow explicit override
    env = os.environ.get("LEGAL_ASSISTANT_CONFIG")
    if env:
        return Path(env).expanduser()
    return app_support_dir() / "config.env"


def logs_dir() -> Path:
    d = app_support_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_db_path() -> Path:
    return package_root() / "data" / "legal" / "laws.db"


def default_bert_model_dir() -> Path:
    return package_root() / "cases" / "bert_finetune" / "output" / "bert_emotion_clf"


def default_env_candidates() -> list[Path]:
    """Config/env files to load, in order (later overrides earlier)."""
    cands = []
    # bundled example/defaults (optional)
    bundled = package_root() / ".env"
    if bundled.exists():
        cands.append(bundled)
    # dev repo .env
    if not is_frozen():
        dev = Path(__file__).resolve().parents[1] / ".env"
        if dev.exists() and dev not in cands:
            cands.append(dev)
    # user config (highest priority)
    cfg = config_path()
    if cfg.exists():
        cands.append(cfg)
    return cands


def ensure_user_config() -> Path:
    """Create a starter config in app support if missing. Returns path."""
    cfg = config_path()
    if cfg.exists():
        return cfg
    cfg.parent.mkdir(parents=True, exist_ok=True)
    template = package_root() / "packaging" / "config.env.example"
    if template.exists():
        cfg.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        cfg.write_text(
            "# 法律科普小助手設定檔\n"
            "# Splash（本地 LLM）API 位址；未啟動 Splash 時會使用檢索整理模式。\n"
            "SPLASH_BASE_URL=http://127.0.0.1:8000/v1\n"
            "SPLASH_API_KEY=splash-local\n"
            "# 留空 = 自動偵測 Splash 目前提供的模型（換模型不必改設定）\n"
            "SPLASH_MODEL=\n"
            "\n"
            "# 可選：LoRA 白話改寫（mlx_lm.server）\n"
            "# LORA_BASE_URL=http://127.0.0.1:8080/v1\n"
            "# LORA_API_KEY=mlx-local\n",
            encoding="utf-8",
        )
    return cfg
