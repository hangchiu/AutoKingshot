# 範本圖片資源目錄 (`assets/`)

請使用內建工具在 **608x1080** 的 Google Play Games 視窗下擷取按鈕圖片：

```bash
python tools/template_helper.py --save auto_decree/scales_icon.png
```

## `auto_decree`（自動點擊法令）建議截圖清單

| 檔名 | 說明 | 必要性 |
| :--- | :--- | :--- |
| `auto_decree/scales_icon.png` | 主城右下角「天秤」圖示（已去右上紅點與外圍背景） | **已內建** |
| `auto_decree/btn_publish.png` | 法令詳情中的「頒布／發佈」按鈕（已去下方消耗數字） | **已內建**（亦支援 OCR 找「頒布／發佈」） |
| `auto_decree/decree_urgent_production.png` | 「立即生產」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「立即生產」） |
| `auto_decree/decree_accelerate_construction.png` | 「加速建造」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「加速建造」） |
| `auto_decree/decree_efficient_work.png` | 「效率工作」法令項目圖示/標題 | 選填（未截圖時會自動用 OCR 找「效率工作」） |
| `auto_decree/decree_window_title.png` | 天秤視窗頂部標題 | 選填（未截圖時會用 OCR 判斷） |
| `auto_decree/cooldown_card.png` | 法令列表卡片上的「冷卻中」文字範本 | **已內建** |
| `auto_decree/cooldown_detail.png` | 法令詳情頁中的「冷卻中」文字範本 | **已內建** |
| `auto_decree/btn_detail_back.png` | 法令詳情頁左上角左方向鍵（退回法令列表） | **已內建** |
| `auto_decree/btn_back.png` | 法令頁面左上「上一頁箭頭」（返回城鎮主畫面） | **已內建** |

## `online_reward`（線上獎勵）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（已去紅點與背景） | **已內建** |
| `online_reward/left_arrow_close.png` | 展開後側邊欄收合左箭頭 `<`（無可領取線上獎勵或倒數中時點擊收合左側選單） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（已去紅點） | **已內建** |
| `online_reward/system_arrow.png` | 點擊線上獎勵後出現的「系統圖示箭頭」 | **必填**（請用 `template_helper.py --save online_reward/system_arrow.png` 擷取） |
| `online_reward/btn_online_reward.png` | 「日常」清單中的「線上獎勵」項目圖示 | 選填（未截圖時會自動用 OCR 辨識「線上獎勵」） |

## `alliance_help`（聯盟互助）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `alliance_help/btn_help.png` | 主城「聯盟互助」握手圖示（已去右上人數徽章與背景） | **已內建** |

## `pet_treasure`（寵物尋寶）範本清單

> 左側箭頭、日常分頁、左上返回箭頭與關閉鈕皆複用既有範本；聯盟寶藏、剩餘次數標籤與快速尋寶鈕已內建：

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（複用） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（複用） | **已內建** |
| `auto_decree/btn_back.png` | 左上方左箭頭返回主城（複用） | **已內建** |
| `pet_treasure/alliance_treasure_icon.png` | 寵物尋寶內的「聯盟寶藏」去背寶箱圖示（已去右上紅點與地圖背景，亦支援 OCR 備援） | **已內建** |
| `pet_treasure/label_remaining_count.png` | 「今日剩餘尋寶次數：」去背文字範本（精準錨定後以 OCR 辨識後方剩餘次數） | **已內建** |
| `pet_treasure/btn_quick_hunt.png` | 寵物尋寶內的「快速尋寶」青色按鈕（純底裁切＋OCR 備援） | **已內建** |
| `pet_treasure/btn_pet_treasure.png` | 日常清單中的「寵物尋寶」項目 | 選填（預設 OCR 辨識） |
| `pet_treasure/btn_claim_all.png` | 聯盟寶藏內的「全部領取」按鈕 | 選填（預設 OCR 辨識） |

## `daily_quests`（領取每日任務）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `daily_quests/scroll_icon.png` | 主城左下「卷軸」圖示（已去右上紅點數字與背景） | **已內建** |
| `daily_quests/btn_close_x.png` | 每日任務／成長任務標題右手邊 `X` 關閉鈕 | **已內建** |
| `daily_quests/title_daily_quests.png` | 「每日任務」標題欄文字（用來確認視窗並定位右側 `X`） | **已內建** |
| `daily_quests/title_growth_quests.png` | 「成長任務」標題欄文字（用來確認視窗並定位右側 `X`） | **已內建** |
| `daily_quests/btn_claim_all.png` | 「全部領取」按鈕 | 選填（預設 OCR 辨識） |
| `daily_quests/btn_claim.png` | 單項「領取」按鈕 | 選填（預設 OCR 精確辨識，避免誤點「已領取」） |

## `mail_claim`（信件領取）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `mail_claim/mail_icon.png` | 主城「信件」圖示（已去右上未讀數字徽章） | **已內建** |
| `mail_claim/btn_read_claim_all.png` | 「一併已讀與領取」按鈕 | **已內建** |
| `daily_quests/btn_close_x.png` | 右上角 `X` 關閉鈕（複用；若信箱 X 樣式不同可另存 `mail_claim/btn_close_x.png`） | **已內建** |

## `pet_skill`（寵物技能）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `pet_skill/paw_icon.png` | 主城「熊掌」圖示（已去右上紅點） | **已內建** |
| `pet_skill/hammer_badge.png` | 寵物卡片左上角「綠色槌子盾牌」標記（通用辨識所有槌子動物） | **已內建** |
| `pet_skill/btn_use.png` | 亮綠色「使用」按鈕 | **已內建** |
| `pet_skill/btn_close_x.png` | 寵物技能視窗右上角 `X` 關閉鈕 | **已內建** |

## `gourmet_feast`（美食大餐）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（複用） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（複用） | **已內建** |
| `gourmet_feast/btn_gourmet_feast.png` | 日常清單中的「美食大餐」標題範本（亦支援 OCR 備援） | **已內建** |
| `gourmet_feast/left_arrow_close.png` | 側邊欄收合左箭頭 `<`（找不到美食大餐時點擊關閉選單） | **已內建** |

## `fountain_of_life`（生命之泉）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（複用） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（複用） | **已內建** |
| `fountain_of_life/left_arrow_close.png` | 側邊欄展開後的收合用左箭頭（無生命之泉時點擊關閉） | **已內建** |
| `fountain_of_life/fountain_icon.png` | 「日常」清單中生命之泉左側青綠色水滴圓形圖示（去背景） | **已內建** |
| `fountain_of_life/fountain_title.png` | 「日常」清單中的「生命之泉」標題文字（亦支援 OCR 備援） | **已內建** |
| `fountain_of_life/water_drop.png` | 生命之泉水滴核心範本（純水滴，支援多尺度 BGR 比對） | **已內建** |
| `fountain_of_life/water_drop_zoomed.png` | 生命之泉拉近鏡頭／含波紋引導狀態的水滴核心範本 | **已內建** |
| `fountain_of_life/btn_back.png` | 生命之泉左上角去背透明遮罩左箭頭（不受背後 3D 場景影響，返回主城） | **已內建** |

## `rebel_idle_reward`（討伐叛軍掛機收益）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側展開箭頭（複用） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（複用） | **已內建** |
| `rebel_idle_reward/left_arrow_close.png` | 展開後側邊欄收合箭頭 `<`（水平鏡像） | **已內建** |
| `rebel_idle_reward/btn_claim_first.png` | 第一個「領取」按鈕（已去外緣背景；無指引手指時自動切換 OCR 備援） | **已內建** |
| `rebel_idle_reward/btn_claim_second.png` | 掛機收益彈窗第二個亮綠色「領取」按鈕（純綠底裁切＋OCR 備援） | **已內建** |
| `pet_skill/btn_close_x.png` | 掛機收益視窗右上角 `X` 關閉鈕（複用） | **已內建** |
| `auto_decree/btn_back.png` | 左上角左箭頭返回主城鎮畫面（複用） | **已內建** |
| `rebel_idle_reward/btn_rebel_idle.png` | 日常清單中的「討伐叛軍掛機收益」項目 | 選填（預設 OCR 辨識） |

## `rebel_raid`（叛軍突襲）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `rebel_raid/rebel_icon.png` | 畫面左上角「叛軍突襲」圖示（已裁切去除外框與下方會變動的紅色倒數計時） | **已內建** |
| `rebel_raid/btn_quick_challenge.png` | 「快速挑戰」青綠色按鈕（純底裁切＋OCR 備援） | **已內建** |
| `rebel_raid/btn_claim_reward.png` | 「收下獎勵」亮青色按鈕（純底裁切＋OCR 備援） | **已內建** |

## `wilderness_adventure`（荒野冒險）範本清單

| 檔名 | 說明 | 狀態 / 必要性 |
| :--- | :--- | :--- |
| `online_reward/left_arrow.png` | 主城左側的右方展開按鍵（複用） | **已內建** |
| `online_reward/tab_daily.png` | 側邊欄「日常」分頁（複用） | **已內建** |
| `rebel_idle_reward/left_arrow_close.png` | 展開後側邊欄收合箭頭 `<`（複用） | **已內建** |
| `wilderness_adventure/btn_wilderness_adventure.png` | 日常清單中的「荒野冒險」項目 | 選填（預設 OCR 辨識） |
| `wilderness_adventure/backpack_icon.png` | 荒野冒險畫面右上方的「背包圖示」 | **建議擷取**（執行 `template_helper.py --save wilderness_adventure/backpack_icon.png`；未截圖時會先嘗試 OCR 備援） |
| `wilderness_adventure/btn_claim.png` | 背包視窗內的「領取」按鈕 | 選填（已優先複用 `rebel_idle_reward/btn_claim_second.png` 並支援精確 OCR 備援） |
| `wilderness_adventure/btn_return_town.png` | 荒野冒險左上方返回主城按鈕（若與既有青色左箭頭不同可另行擷取） | 選填（已複用 `fountain_of_life/btn_back.png` 與 `auto_decree/btn_back.png`） |
