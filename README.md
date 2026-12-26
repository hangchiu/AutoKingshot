# AutoKingshot

針對 **Windows 11 + 電腦版 Google Play Games（608x1080）** 設計的模組化 Python 自動化框架，支援**圖像範本比對 + 繁體中文 OCR + 狀態機流程 + 外掛化活動擴充**。

## 架構特色

* **Win11 DPI 感知與視窗控制 (`core/controller.py`)**：透過 `mss` 擷取遊戲客戶區（支援 GPU 加速畫面，避免 `PrintWindow` 黑屏）與 Win32 `SendInput` 虛擬桌面絕對座標點擊（支援多螢幕與高 DPI 縮放）。底層抽象為 `BaseController`，未來可無痛擴充 ADB 控制。
* **多層視覺辨識 (`core/vision.py`)**：結合 OpenCV 範本比對（支援解析度自動縮放與色差檢查）、RapidOCR 繁體中文辨識（含小字體放大），以及 HSV 飽和度 + 倒數計時文字的冷卻狀態判斷。
* **雙層活動擴充機制 (`core/engine.py`)**：
  1. **免寫程式擴充（YAML 狀態機）**：在 `tasks/configs/` 新增 YAML 流程檔即可支援多數例行簽到與領獎活動（參考 `tasks/configs/example_daily_claim.yaml`）。
  2. **複雜邏輯擴充（Python 外掛）**：在 `tasks/plugins/` 新增繼承 `BaseTask` 並加上 `@register_task("...")` 的模組即可自動載入。
* **安全防護**：點擊位置隨機微偏移、隨機延遲、支援 `--dry-run` 試跑，並內建 **`F12` 全域緊急停止熱鍵**。

---

## 快速開始（Windows 11）

### 1. 安裝依賴
建議使用 **Python 3.12 ～ 3.14**（可完整啟用 RapidOCR 文字辨識；若使用 Python 3.15 因 `onnxruntime` 尚未釋出 `cp315` wheel，系統會自動跳過 OCR 並僅使用 OpenCV 範本比對）：
```powershell
# 若系統預設為 Python 3.15，可用 py launcher 指定 Python 3.12 或 3.13 建立虛擬環境：
# winget install Python.Python.3.12
# py -3.12 -m venv .venv
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 確認遊戲視窗偵測（608x1080）
開啟電腦版 Google Play Games 並進入 Kingshot 主城畫面後執行：
```powershell
python main.py check-window
```
確認輸出視窗大小接近 `608x1080`，並檢查 `debug_captures/window_check.png` 畫面正常（非黑屏）。

### 3. 擷取「自動點擊法令」所需範本圖
至少擷取主城上的「天秤圖示」（法令名稱與「發佈」鈕未截圖時會自動以 OCR 辨識，若想更快更準也可一併截圖）：
```powershell
python tools/template_helper.py --save auto_decree/scales_icon.png
```
若想檢查遊戲內法令頁面的 OCR 辨識結果與冷卻圖示的 HSV 飽和度，切換到天秤選擇視窗後執行：
```powershell
python tools/template_helper.py --inspect
```
依實際飽和度結果可微調 `tasks/configs/auto_decree.yaml` 中的 `card_saturation_threshold` 或 `publish_min_saturation`。

### 4. 試跑與正式執行「自動點擊法令」
```powershell
# 先用 --dry-run + --debug-save 測試辨識結果（不會真的點擊滑鼠）
python main.py run --task auto_decree --dry-run --debug-save

# 正式執行一次（隨時按 F12 立即中止）
python main.py run --task auto_decree

# 每 10 分鐘自動巡檢一次法令
python main.py run --task auto_decree --loop 600
```

---

## 「自動點擊法令 (`auto_decree`)」執行流程

1. 尋找並點擊主城上的 **天秤圖示**，等待確認進入 **天秤選擇視窗**（若原本就在視窗內則直接開始檢查）。
2. 依序檢查 `tasks/configs/auto_decree.yaml` 中設定的三個法令：**立即生產** → **加速建造** → **效率工作**。
3. 透過「冷卻倒數 OCR ＋ 灰階飽和度 ＋（可選）冷卻圖示範本」判斷該法令是否冷卻中：
   * **冷卻中**：記錄原因並跳過。
   * **未冷卻**：點擊該法令 → 驗證「**發佈**」按鈕為可點擊亮色狀態 → 點擊「**發佈**」。
4. 全部檢查／發佈完成後，若已無閒置法令，會於終端機並搭配提示音通知：**`無閒置法令`**。

---

## 未來遊戲更新如何擴充新活動？

1. **新增法令或調整點擊順序**：直接編輯 `tasks/configs/auto_decree.yaml` 的 `decrees` 清單。
2. **新增例行領獎／簽到活動（免寫 Python）**：複製 `tasks/configs/example_daily_claim.yaml`，改名並搭配 `tools/template_helper.py` 擷取按鈕圖，再將任務名加入 `config.yaml` 的 `enabled_tasks`。
3. **新增複雜機制活動**：在 `tasks/plugins/` 新增 `.py` 檔，使用 `@register_task("my_event")` 繼承 `BaseTask` 即可自動註冊（可用 `python main.py list` 確認）。
