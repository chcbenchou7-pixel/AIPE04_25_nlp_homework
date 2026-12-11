#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP_NAME="法律科普小助手"
BUNDLE_ID="tw.legalassistant.desktop"
VERSION="${VERSION:-1.0.1}"
VERSION="${VERSION#v}"
export LEGAL_ASSISTANT_VERSION="$VERSION"
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.12}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3.12 || command -v python3)"
fi
VENV="$ROOT/.venv-build"
DIST="$ROOT/dist"
BUILD="$ROOT/build"
DMG_NAME="LegalAssistant-v${VERSION}-macOS-arm64.dmg"

echo "==> Root: $ROOT"
echo "==> Python: $PYTHON_BIN"

if [ ! -x "$VENV/bin/python" ]; then
  echo "==> Creating build venv"
  "$PYTHON_BIN" -m venv "$VENV"
fi

echo "==> Installing build dependencies"
"$VENV/bin/python" -m pip install --upgrade pip setuptools wheel
"$VENV/bin/python" -m pip install -r packaging/requirements-app.txt

echo "==> Smoke test: BERT model loads and predicts"
"$VENV/bin/python" - <<'PY'
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
model_dir = 'cases/bert_finetune/output/bert_emotion_clf'
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
pipe = pipeline('text-classification', model=model, tokenizer=tok, device=-1, top_k=1)
out = pipe('房東不退押金，我真的很焦慮', truncation=True, max_length=256)
print('BERT OK:', out)
PY

echo "==> Smoke test: app imports"
"$VENV/bin/python" - <<'PY'
from legal_assistant.app import app
from legal_assistant.desktop import _find_free_port
from legal_assistant.textnorm import to_traditional
assert to_traditional('你应该知道，责任在邻居') == '你應該知道，責任在鄰居', to_traditional('你应该知道，责任在邻居')
print('IMPORT OK, port sample:', _find_free_port(8765), '/ OpenCC OK')
PY

echo "==> Cleaning previous build"
rm -rf "$BUILD/pyinstaller" "$DIST/LegalAssistant" "$DIST/LegalAssistant.app" "$DIST/${APP_NAME}.app" "$DIST/dmg"

echo "==> Building app with PyInstaller"
"$VENV/bin/python" -m PyInstaller \
  --noconfirm \
  --clean \
  --distpath "$DIST" \
  --workpath "$BUILD/pyinstaller" \
  packaging/legal_assistant.spec

if [ ! -d "$DIST/LegalAssistant.app" ]; then
  echo "Build failed: $DIST/LegalAssistant.app not found" >&2
  exit 1
fi

# Rename to Chinese display name for Finder.
mv "$DIST/LegalAssistant.app" "$DIST/${APP_NAME}.app"
APP_PATH="$DIST/${APP_NAME}.app"

echo "==> Ad-hoc code signing"
codesign --force --deep --sign - "$APP_PATH"
codesign --verify --deep --strict --verbose=2 "$APP_PATH" || true

echo "==> Build size"
du -sh "$APP_PATH"
find "$APP_PATH" -maxdepth 2 -type f -name '*.dylib' | head -5 || true

echo "==> Creating DMG"
mkdir -p "$DIST/dmg"
cp -R "$APP_PATH" "$DIST/dmg/"
ln -s /Applications "$DIST/dmg/Applications"
cat > "$DIST/dmg/安裝說明.txt" <<'TXT'
法律科普小助手（macOS）

安裝：
1. 將「法律科普小助手.app」拖曳到「Applications」。
2. 第一次開啟若出現「無法驗證開發者」提示，請到 Applications 對 App 按右鍵 > 打開 > 再按一次「打開」。
   或在終端機執行：
   xattr -dr com.apple.quarantine /Applications/法律科普小助手.app

使用：
- App 內建法條檢索（民法/勞基法/消保法/刑法）與 BERT 語氣辨識。
- 若要完整 AI 白話回答，請先啟動 Splash（模型 ID 以 `curl http://127.0.0.1:8000/v1/models` 為準）：
  splash serve --model <你的模型 ID> --port 8000 --no-webui --reasoning-effort none
- 設定檔位置：~/Library/Application Support/LegalAssistant/config.env
  （SPLASH_MODEL 留空會自動偵測，換模型後不必改設定）

免責聲明：
本工具僅提供一般法律知識與法條整理，不構成法律意見；個案請諮詢律師或法律扶助基金會（1950）。
TXT

rm -f "$DIST/$DMG_NAME"
hdiutil create -volname "$APP_NAME" -srcfolder "$DIST/dmg" -ov -format UDZO "$DIST/$DMG_NAME"
shasum -a 256 "$DIST/$DMG_NAME" > "$DIST/$DMG_NAME.sha256"

echo "==> Done"
ls -lh "$DIST/$DMG_NAME" "$DIST/$DMG_NAME.sha256"
cat "$DIST/$DMG_NAME.sha256"
