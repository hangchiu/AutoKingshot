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
