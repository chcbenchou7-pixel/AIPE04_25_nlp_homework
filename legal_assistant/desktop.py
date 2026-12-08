from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

from .paths import (
    APP_DISPLAY_NAME,
    APP_VERSION,
    config_path,
    ensure_user_config,
    logs_dir,
)


def _setup_logging() -> Path:
    logs_dir().mkdir(parents=True, exist_ok=True)
    log_path = logs_dir() / "app.log"
    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    # also stderr when running from terminal
    if sys.stderr:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )
    return log_path


def _find_free_port(preferred: int) -> int:
    # Try preferred first, then nearby, then OS-assigned.
    candidates = [preferred] + [preferred + i for i in range(1, 20)]
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LegalAssistantLauncher"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def _run_flask(port: int) -> None:
    # Import here so logging/env is configured first.
    from .app import app

    # Werkzeug server (single-process, local only)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


def _warmup(port: int, log: logging.Logger) -> None:
    # Trigger lazy model/index load so first user interaction is faster.
    url = f"http://127.0.0.1:{port}/api/warm"
    try:
        data = b"{}"
        req = urllib.request.Request(url, data=data, headers={"User-Agent": "LegalAssistantWarmup", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8", errors="ignore")[:500]
            log.info("warmup status=%s body=%s", resp.status, body)
    except Exception as e:
        log.warning("warmup failed: %s", e)


def _open_native_window(url: str, log: logging.Logger) -> bool:
    try:
        import webview  # type: ignore

        window = webview.create_window(
            APP_DISPLAY_NAME,
            url,
            width=1280,
            height=860,
            min_size=(980, 700),
            text_select=True,
        )

        def _on_start():
            # nothing needed; server already running
            log.info("webview started")

        webview.start(_on_start, debug=False)
        return True
    except Exception as e:
        log.error("webview failed: %s\n%s", e, traceback.format_exc())
        return False


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    log_path = _setup_logging()
    log = logging.getLogger("legal_assistant.desktop")
    log.info("=== %s v%s starting ===", APP_DISPLAY_NAME, APP_VERSION)
    log.info("log_path=%s", log_path)
    log.info("frozen=%s executable=%s", getattr(sys, "frozen", False), sys.executable)

    ensure_user_config()
    log.info("config_path=%s", config_path())

    preferred = int(os.getenv("PORT", "8765"))
    port = _find_free_port(preferred)
    os.environ["PORT"] = str(port)
    url = f"http://127.0.0.1:{port}"
    log.info("using url=%s", url)

    t = threading.Thread(target=_run_flask, args=(port,), daemon=True, name="flask-server")
    t.start()

    if not _wait_http(url + "/health", timeout=60.0):
        log.error("server did not become ready")
        # Last resort: open browser so user can at least see error/log location
        try:
            webbrowser.open(url)
        except Exception:
            pass
        print(f"伺服器啟動失敗，請查看 log：{log_path}", file=sys.stderr)
        return 1

    # Warm up in background (BERT/model load) after server is ready.
    threading.Thread(target=_warmup, args=(port, log), daemon=True, name="warmup").start()

    no_window = "--no-window" in argv or os.getenv("LEGAL_ASSISTANT_NO_WINDOW") == "1"
    if no_window:
        log.info("running in no-window mode; open %s", url)
        print(f"{APP_DISPLAY_NAME} 已啟動：{url}")
        print(f"設定檔：{config_path()}")
        print("按 Ctrl+C 結束。")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0

    ok = _open_native_window(url, log)
    if not ok:
        log.info("falling back to browser")
        webbrowser.open(url)
        # Keep process alive so the server stays up.
        print(f"{APP_DISPLAY_NAME} 已在瀏覽器開啟：{url}")
        print(f"設定檔：{config_path()}")
        print("關閉此視窗或按 Ctrl+C 結束。")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0

    log.info("window closed; exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
