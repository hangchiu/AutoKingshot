"""AutoKingshot CLI entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from core.controller import Win32Controller
from core.engine import REGISTRY, TaskOrchestrator
from core.exceptions import AutoKingshotError, StopRequested
from core.hotkey import EmergencyStopMonitor
from core.humanize import Humanizer
from core.models import AppConfig
from core.notifier import Notifier
from core.vision import VisionEngine

PROJECT_ROOT = Path(__file__).resolve().parent


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def bootstrap_registry(app_config: AppConfig) -> None:
    REGISTRY.load_plugins_from_package("tasks.plugins")
    REGISTRY.load_yaml_configs(PROJECT_ROOT / app_config.task_configs_dir)


def cmd_list(app_config: AppConfig) -> int:
    bootstrap_registry(app_config)
    rows = REGISTRY.list_tasks()
    print("\n可用任務清單:")
    print("-" * 72)
    for name, kind, desc in rows:
        enabled = "啟用" if name in app_config.enabled_tasks else "未啟用"
        print(f"  {name:<24} [{kind:<13}] ({enabled})  {desc}")
    print("-" * 72)
    return 0


def cmd_list_windows(app_config: AppConfig) -> int:
    controller = Win32Controller(app_config.window)
    windows = controller.list_visible_windows()
    print(f"\n目前偵測到的可見視窗（共 {len(windows)} 個）:")
    print("-" * 100)
    print(f"{'HWND':<12} {'程序 (Process)':<24} {'解析度':<13} {'位置':<16} 視窗標題")
    print("-" * 100)
    for w in windows:
        size = f"{w.rect.width}x{w.rect.height}"
        pos = f"({w.rect.left},{w.rect.top})"
        print(f"{w.hwnd:<12} {w.process_name:<24} {size:<13} {pos:<16} {w.title}")
    print("-" * 100)
    return 0


def cmd_check_window(args: argparse.Namespace, app_config: AppConfig) -> int:
    controller = Win32Controller(app_config.window, hwnd_override=args.hwnd)
    if app_config.window.bring_to_front:
        controller.bring_to_front()
    rect = controller.get_window_rect()
    info = controller.matched_window_info
    frame = controller.grab_frame()
    vision = VisionEngine(
        assets_dir=PROJECT_ROOT / app_config.assets_dir,
        config=app_config.vision,
        reference_size=(
            app_config.window.reference_width,
            app_config.window.reference_height,
        ),
    )
    saved = vision.save_debug_frame(frame, "window_check")
    if info:
        print(f"鎖定視窗標題: '{info.title}'")
        print(f"鎖定程序名稱: {info.process_name} (hwnd={info.hwnd})")
    print(f"視窗定位成功: {rect.width}x{rect.height} (left={rect.left}, top={rect.top})")
    print(
        f"基準解析度設定: {app_config.window.reference_width}x{app_config.window.reference_height}"
    )
    if (rect.width, rect.height) != (
        app_config.window.reference_width,
        app_config.window.reference_height,
    ):
        print("提示：實際視窗大小與基準解析度略有差異，引擎會自動按比例縮放範本與 ROI。")
    print(f"測試截圖已儲存至: {saved}")
    return 0


def cmd_run(args: argparse.Namespace, app_config: AppConfig) -> int:
    bootstrap_registry(app_config)

    stop_monitor = EmergencyStopMonitor(app_config.emergency_stop_key)
    stop_monitor.start()

    controller = Win32Controller(
        app_config.window, dry_run=args.dry_run, hwnd_override=args.hwnd
    )
    vision = VisionEngine(
        assets_dir=PROJECT_ROOT / app_config.assets_dir,
        config=app_config.vision,
        reference_size=(
            app_config.window.reference_width,
            app_config.window.reference_height,
        ),
    )
    humanizer = Humanizer(
        config=app_config.humanize,
        should_stop=lambda: stop_monitor.is_triggered,
    )
    notifier = Notifier(beep_on_notify=app_config.beep_on_notify)

    orchestrator = TaskOrchestrator(
        app_config=app_config,
        controller=controller,
        vision=vision,
        humanizer=humanizer,
        notifier=notifier,
        registry=REGISTRY,
        debug_save=args.debug_save,
    )

    target_tasks = args.task if args.task else app_config.enabled_tasks
    round_num = 0
    try:
        while True:
            round_num += 1
            if args.loop:
                logging.info("=== 第 %d 輪排程開始（每 %d 秒執行一次）===", round_num, args.loop)

            reports = orchestrator.run_tasks(target_tasks)
            for r in reports:
                status = "OK" if r.success else "FAIL"
                print(f"[{status}] {r.task_name}: {r.summary}")

            if not args.loop or args.loop <= 0:
                break

            logging.info("等待 %d 秒後進行下一輪（按 %s 或 Ctrl+C 停止）...", args.loop, app_config.emergency_stop_key)
            humanizer.sleep(float(args.loop))
    except (StopRequested, KeyboardInterrupt):
        logging.warning("已收到停止指令，安全結束程式。")
        return 130
    finally:
        stop_monitor.stop()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="AutoKingshot",
        description="Kingshot 自動化輔助框架（支援 Win11 電腦版 Google Play Games）",
    )
    parser.add_argument("--config", default="config.yaml", help="主設定檔路徑")
    parser.add_argument("-v", "--verbose", action="store_true", help="顯示詳細除錯日誌")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出所有已註冊的活動任務（Python 外掛 + YAML 流程）")
    sub.add_parser("list-windows", help="列出目前桌面上所有可見視窗（HWND、程序、尺寸與標題）")

    chk_p = sub.add_parser("check-window", help="檢查 Win11 Google Play Games 視窗定位並儲存測試截圖")
    chk_p.add_argument("--hwnd", type=int, default=None, help="手動指定視窗 HWND（可用 list-windows 查詢）")

    run_p = sub.add_parser("run", help="執行自動化任務")
    run_p.add_argument("--hwnd", type=int, default=None, help="手動指定視窗 HWND（可用 list-windows 查詢）")
    run_p.add_argument(
        "--task",
        action="append",
        help="指定要執行的任務名稱（可重複指定多次；未指定則依 config.yaml 的 enabled_tasks）",
    )
    run_p.add_argument("--dry-run", action="store_true", help="僅辨識與記錄動作，不實際點擊滑鼠")
    run_p.add_argument("--debug-save", action="store_true", help="儲存各步驟辨識標註截圖至 debug_captures/")
    run_p.add_argument(
        "--loop",
        type=int,
        default=0,
        help="每隔 N 秒重複執行一次（例如 --loop 600 表示每 10 分鐘檢查一次法令）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(verbose=args.verbose)

    try:
        app_config = AppConfig.load(PROJECT_ROOT / args.config)
        if args.command == "list":
            return cmd_list(app_config)
        if args.command == "list-windows":
            return cmd_list_windows(app_config)
        if args.command == "check-window":
            return cmd_check_window(args, app_config)
        if args.command == "run":
            return cmd_run(args, app_config)
    except AutoKingshotError as exc:
        logging.error("執行錯誤: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
