> [!NOTE]
> 這是目前的最新版本（Latest）。macOS App 由 GitHub Actions 自動建置；若你之前使用 v1.0.0，請升級到這個版本。

---

# 法律科普小助手 v1.0.1（macOS App）

修正 Splash 換模型後「接不上」的問題，並確保模型輸出為台灣繁體中文。

## 這個版本修正

- **換模型不再斷線**：`SPLASH_MODEL` 可留空自動偵測；若填錯，`/health` 會直接顯示 `ok: false` 並建議可用模型，而不是假裝正常。
- **自動回復**：呼叫時遇到 `model not found`，會重新偵測目前模型並重試一次。
- **繁體中文輸出**：模型若吐出簡體字（例如「责任」「应该」），會用 OpenCC 自動轉成台灣繁體（「責任」「應該」）。
- **安裝說明與預設設定**：更新 Splash 啟動範例，說明模型 ID 要以 `/v1/models` 為準。

## 這個版本包含

- **BERT 情緒辨識（本地）**：辨識使用者語氣並調整回答方式（完整版內含模型）。
- **法條檢索（RAG）**：BM25 + 條號精準查詢 + 同義詞擴展，收錄民法 / 勞動基準法 / 消費者保護法 / 刑法共 2037 條。
- **Splash 本地 LLM 回答**：連線本機 Splash（OpenAI 相容 API）後，根據檢索法條產生白話法律科普回答。
- **來源透明**：顯示參考法條、章節、修正日期與全國法規資料庫連結。
- **多輪對話 / 重點整理 / 白話改寫**：可延續對話、整理重點；未設定 LoRA 時白話改寫會 fallback 到 Splash。

## 下載與安裝

1. 下載 `LegalAssistant-v1.0.1-macOS-arm64.dmg`。
2. 將「法律科普小助手.app」拖到「應用程式 / Applications」。
3. 第一次開啟若看到「無法驗證開發者」（未公證、僅 ad-hoc 簽章），請在 Applications 對 App **右鍵 > 打開 > 打開**。  
   或在終端機執行：

   ```bash
   xattr -dr com.apple.quarantine /Applications/法律科普小助手.app
   ```

## 啟用完整 AI 回答（Splash）

App 內建法條檢索與 BERT，但 **不內含 LLM 模型**。若未啟動 Splash，App 仍可使用「檢索整理模式」。

啟動 Splash（模型 ID 可換成你安裝的任何模型）：

```bash
curl -s http://127.0.0.1:8000/v1/models   # 查目前可用的 model id
splash serve --model <你的模型 ID> --port 8000 --no-webui --reasoning-effort none
```

設定檔：

```text
~/Library/Application Support/LegalAssistant/config.env
```

`SPLASH_MODEL` 留空 = 自動偵測；填錯時 `/health` 會回報 `ok: false` 並列出可用模型。

## 系統需求

- macOS 13+（Apple Silicon / arm64）
- 完整 AI 回答需另行安裝並執行 Splash + 對應模型

## 已知限制

- 未經 Apple notarization，首次開啟需手動允許。
- App 不包含 Splash / LLM 模型。
- LoRA「講得更白話」需自行啟動 `mlx_lm.server`（見 repo README）。
- 本工具僅提供一般法律知識與法條整理，**不構成法律意見**。個案請諮詢律師或法律扶助基金會（1950）。
