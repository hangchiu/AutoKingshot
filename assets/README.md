# 範本圖片資源目錄 (`assets/`)

請使用內建工具在 **608x1080** 的 Google Play Games 視窗下擷取按鈕圖片：

```bash
python tools/template_helper.py --save auto_decree/scales_icon.png
```

## `auto_decree`（自動點擊法令）建議截圖清單

| 檔名 | 說明 | 必要性 |
| :--- | :--- | :--- |
| `auto_decree/scales_icon.png` | 主城畫面上的「天秤」圖示 | **必填**（OCR 不易辨識純圖示） |
| `auto_decree/btn_publish.png` | 法令詳情中的「發佈」按鈕（**亮起可點狀態**） | 建議（未截圖時會自動用 OCR 找「發佈」） |
| `auto_decree/decree_urgent_production.png` | 「立即生產」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「立即生產」） |
| `auto_decree/decree_accelerate_construction.png` | 「加速建造」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「加速建造」） |
| `auto_decree/decree_efficient_work.png` | 「效率工作」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「效率工作」） |
| `auto_decree/decree_window_title.png` | 天秤視窗頂部標題 | 選填（未截圖時會用 OCR 判斷） |
| `auto_decree/btn_close.png` | 關閉視窗的 `X` 按鈕 | 選填（啟用 `close_after_done` 時使用） |

## `online_reward`（線上獎勵）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（已去紅點與背景） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（已去紅點） | **已內建** |
| `online_reward/system_arrow.png` | 點擊線上獎勵後出現的「系統圖示箭頭」 | **必填**（請用 `template_helper.py --save online_reward/system_arrow.png` 擷取） |
| `online_reward/btn_online_reward.png` | 「日常」清單中的「線上獎勵」項目圖示 | 選填（未截圖時會自動用 OCR 辨識「線上獎勵」） |

## `alliance_help`（聯盟互助）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `alliance_help/btn_help.png` | 主城「聯盟互助」握手圖示（已去右上人數徽章與背景） | **已內建** |
