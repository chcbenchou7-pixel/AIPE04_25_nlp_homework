# 法律科普小助手（Legal Literacy Assistant）

把三個 NLP 作業整合成一個台灣生活法律科普小幫手：用 **BERT** 辨識語氣、用 **RAG** 檢索法條、用本地 **LLM（Splash）** 生成白話說明，並可用 **LoRA** 做白話改寫。

> 僅提供一般法律知識與法條整理，不構成法律意見。個案請諮詢律師或法律扶助基金會（1950）。

## 這個作品做什麼

- 輸入生活法律問題（租屋、加班、網購、車禍、詐騙…）
- 先用 BERT 判斷使用者語氣，調整回答方式
- 用 BM25 + 條號精準查詢，從四部法規找出相關法條
- 用 Splash 本地模型根據法條生成白話回答
- 附上法條來源、章節、修正日期、全國法規資料庫連結
- 支援多輪對話與重點整理

## 專案結構

```text
legal_assistant/          # 法律科普小助手（新）
  app.py                  # Flask 網頁
  retrieve.py             # BM25 + 條號 + 同義詞檢索
  emotion.py              # BERT 情緒/語氣
  llm.py                  # Splash / LoRA client
  pipeline.py             # RAG + 生成 + 引用驗證
  templates/index.html
  static/
scripts/fetch_tw_laws.py  # 下載法規資料
data/legal/               # 法規資料（raw/jsonl/db）
cases/                    # 原三個 NLP 作業（技術基礎）
```

## macOS App（v1.0.1）

已打包成 macOS 桌面 App（Apple Silicon，完整版含 BERT），可到 [GitHub Releases](https://github.com/chcbenchou7-pixel/AIPE04_25_nlp_homework/releases/tag/v1.0.1) 下載：

- `LegalAssistant-v1.0.1-macOS-arm64.dmg`
- `LegalAssistant-v1.0.1-macOS-arm64.dmg.sha256`

安裝：把「法律科普小助手.app」拖到 Applications。首次開啟若顯示未驗證開發者（ad-hoc 簽章、未公證），請右鍵「打開」，或執行：

```bash
xattr -dr com.apple.quarantine /Applications/法律科普小助手.app
```

App 內建法條檢索 + BERT 情緒辨識。要完整 AI 白話回答，請先啟動 Splash：

```bash
splash serve --model mlx-community/Qwen3.8-27B-4bit --port 8000 --no-webui --reasoning-effort none
```

> 模型可換成任何 Splash 支援的模型；`SPLASH_MODEL` 請填 `curl -s http://127.0.0.1:8000/v1/models` 回傳的 `id`
> （不是 Hugging Face 快取目錄名稱），或留空讓程式自動偵測。

設定檔：`~/Library/Application Support/LegalAssistant/config.env`

## 快速開始（從原始碼）

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1) 準備法規資料
python3.12 scripts/fetch_tw_laws.py

# 2) 啟動 Splash（本地 LLM）
splash serve --model mlx-community/Qwen3.8-27B-4bit \
  --port 8000 --no-webui --reasoning-effort none

# 3) 啟動網頁
.venv/bin/python -m legal_assistant
# http://127.0.0.1:8765
```

不啟動 Splash 也可先測檢索：

```bash
python3.12 -m legal_assistant.query "房東不退押金怎麼辦？"
python3.12 -m legal_assistant.query "民法第184條是什麼意思？"
```

## 法規資料（實際下載結果）

來源：全國法規資料庫（法務部）開放資料，經 g0v mojLawSplitJSON 鏡像。

| 法規 | 條文數 | 修正日期 |
| --- | ---: | --- |
| 民法 | 1439 | 2026-08-17 |
| 勞動基準法 | 98 | 2024-07-31 |
| 消費者保護法 | 78 | 2015-06-17 |
| 中華民國刑法 | 422 | 2026-11-20 |
| 合計 | 2037 |  |

## 檢索實測

```text
問題：被騙錢匯款給對方，可以告什麼罪？
[1] 71.6941 《中華民國刑法》第 339 條（詐欺背信及重利罪）
[2] 57.2538 《中華民國刑法》第 229 條
[3] 54.7120 《中華民國刑法》第 137 條
```

```text
問題：老闆叫我每天加班，但都沒給加班費怎麼辦？
[1] 107.4531 《勞動基準法》第 24 條（延長工作時間工資）
[2]  71.9819 《勞動基準法》第 32 條（延長工時）
[3]  70.3221 《勞動基準法》第 32-1 條（補休）
```

```text
問題：網購的東西不滿意，可以七天內退貨嗎？
[1] 108.2002 《消費者保護法》第 19 條（七日解除權）
[2]  82.1414 《消費者保護法》第 19-2 條（退回商品/退款）
[3]  74.2197 《消費者保護法》第 18 條（通訊交易資訊）
```

```text
問題：民法第184條是什麼意思？
[1] 999.0000 《民法》第 184 條（侵權行為）  ← 條號精準命中
```

完整 Splash + RAG 問答實際輸出見 [legal_assistant/README.md](legal_assistant/README.md#實際問答splash--rag實際執行)。

## 三個 NLP 作業（技術基礎）

| # | 作業 | 目錄 | 在小助手中的角色 |
| - | ---- | ---- | ---- |
| 一 | BERT 中文 8 類情緒分類 | [cases/bert_finetune](cases/bert_finetune/README.md) | 偵測使用者語氣，調整回覆語氣 |
| 二 | MLX LoRA 多輪對話微調 | [cases/llm_finetune_mlx](cases/llm_finetune_mlx/README.md) | 延伸為法律科普 persona / 白話改寫 |
| 三 | RAG 健康諮詢小幫手 | [cases/RAG](cases/RAG/README.md) | 延伸為法條檢索 + Splash 生成 |

原始作業說明與實測結果仍保留在各自目錄的 README。

## 環境

- macOS（Apple Silicon, M5）/ Python 3.12
- BERT：PyTorch MPS
- LoRA：MLX / mlx-lm
- RAG/小助手：Splash（OpenAI 相容 API）+ BM25 + Flask

## 免責聲明

本專案為課程作品與技術展示。回答內容僅供一般法律知識參考，不構成法律意見。法條以[全國法規資料庫](https://law.moj.gov.tw/)公告為準。