"""Interactive screenshot cropper, ROI calculator, and OCR/saturation inspector.

Usage examples (Windows 11 + Google Play Games 608x1080):
  1. 擷取天秤圖示並輸出 YAML ROI:
     python tools/template_helper.py --save auto_decree/scales_icon.png

  2. 只框選區塊查看 ROI 與飽和度（不存檔，用來校準冷卻門檻）:
     python tools/template_helper.py --measure

  3. 對目前遊戲畫面執行 OCR 掃描並標註文字框:
     python tools/template_helper.py --inspect

  4. 離線對已存截圖進行框選或 OCR 檢測:
     python tools/template_helper.py --image debug_captures/window_check.png --inspect
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python tools/template_helper.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from core.controller import Win32Controller
from core.models import AppConfig
from core.vision import VisionEngine


def _load_frame(
    app_config: AppConfig, image_path: str | None, hwnd: int | None = None
) -> np.ndarray:
    if image_path:
        raw = np.fromfile(image_path, dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"無法讀取圖片: {image_path}")
        return frame

    controller = Win32Controller(app_config.window, hwnd_override=hwnd)
    if app_config.window.bring_to_front:
        controller.bring_to_front()
    rect = controller.get_window_rect()
    info = controller.matched_window_info
    if info:
        print(f"已鎖定視窗: '{info.title}' ({info.process_name}, hwnd={info.hwnd})")
    print(f"已擷取遊戲視窗: {rect.width}x{rect.height} (螢幕位置 left={rect.left}, top={rect.top})")
    return controller.grab_frame()


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"編碼 PNG 失敗: {path}")
    path.write_bytes(encoded.tobytes())


def run_select_roi(frame: np.ndarray, save_path: Path | None) -> None:
    h, w = frame.shape[:2]
    win_title = "AutoKingshot Template Helper (拖曳框選後按 Enter/Space，按 C 取消)"
    x, y, bw, bh = cv2.selectROI(win_title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    if bw <= 0 or bh <= 0:
        print("已取消框選。")
        return

    crop = frame[y : y + bh, x : x + bw]
    sat = VisionEngine.compute_region_saturation(frame, (x, y, x + bw, y + bh))

    nx1 = round(x / w, 4)
    ny1 = round(y / h, 4)
    nx2 = round((x + bw) / w, 4)
    ny2 = round((y + bh) / h, 4)

    # Slightly padded ROI recommendation for searching this template reliably
    pad_x = 0.04
    pad_y = 0.03
    sx1 = round(max(0.0, nx1 - pad_x), 4)
    sy1 = round(max(0.0, ny1 - pad_y), 4)
    sx2 = round(min(1.0, nx2 + pad_x), 4)
    sy2 = round(min(1.0, ny2 + pad_y), 4)

    print("\n=== 框選結果 ===")
    print(f"畫面尺寸: {w}x{h}")
    print(f"像素範圍: x={x}, y={y}, width={bw}, height={bh}")
    print(f"平均 HSV 飽和度: {sat:.1f}  (冷卻灰階通常 < 40，亮色按鈕通常 > 60)")
    print(f"精確 ROI:   [{nx1}, {ny1}, {nx2}, {ny2}]")
    print(f"建議搜尋 ROI: [{sx1}, {sy1}, {sx2}, {sy2}]")

    if save_path is not None:
        _save_png(save_path, crop)
        print(f"已儲存範本圖片至: {save_path}")


def run_inspect_ocr(app_config: AppConfig, frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    vision = VisionEngine(
        assets_dir=PROJECT_ROOT / app_config.assets_dir,
        config=app_config.vision,
        reference_size=(app_config.window.reference_width, app_config.window.reference_height),
    )
    matches = vision.scan_texts(frame)
    print(f"\n=== OCR 掃描結果（共辨識到 {len(matches)} 個文字框，畫面 {w}x{h}）===")
    for idx, m in enumerate(matches, start=1):
        sat = vision.compute_region_saturation(frame, m.box)
        is_cd = vision.is_cooldown_text(m.label)
        roi = [
            round(m.x / w, 4),
            round(m.y / h, 4),
            round((m.x + m.width) / w, 4),
            round((m.y + m.height) / h, 4),
        ]
        cd_tag = " [冷卻字樣]" if is_cd else ""
        print(
            f"{idx:02d}. '{m.label}'{cd_tag} | conf={m.confidence:.2f} | sat={sat:.1f} | roi={roi}"
        )

    out_path = vision.save_debug_frame(frame, "inspect_ocr", matches)
    print(f"\n已輸出標註圖片至: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AutoKingshot 截圖範本與 ROI/OCR 輔助校準工具"
    )
    parser.add_argument("--config", default="config.yaml", help="主設定檔路徑")
    parser.add_argument("--hwnd", type=int, default=None, help="手動指定視窗 HWND（可用 main.py list-windows 查詢）")
    parser.add_argument("--image", default=None, help="指定現有截圖檔（不指定則即時擷取遊戲視窗）")
    parser.add_argument(
        "--save",
        default=None,
        help="相對於 assets/ 的儲存路徑，例如 auto_decree/scales_icon.png",
    )
    parser.add_argument(
        "--measure",
        action="store_true",
        help="只框選並顯示 ROI 與 HSV 飽和度，不儲存圖片",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="執行 OCR 辨識並列印所有文字框、ROI 與冷卻判斷",
    )
    args = parser.parse_args()

    app_config = AppConfig.load(PROJECT_ROOT / args.config)
    frame = _load_frame(app_config, args.image, hwnd=args.hwnd)

    if args.inspect:
        run_inspect_ocr(app_config, frame)
        return

    if args.save:
        save_path = PROJECT_ROOT / app_config.assets_dir / args.save
        run_select_roi(frame, save_path)
    else:
        run_select_roi(frame, None)


if __name__ == "__main__":
    main()
