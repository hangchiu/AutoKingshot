"""Fountain of Life (生命之泉) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar expand arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '生命之泉' is present in the daily list; if so, click to enter.
4. If '生命之泉' is NOT present, click the left arrow again to close the sidebar and finish.
5. Inside Fountain of Life, detect and click ALL water drop icons (水滴 icon) until none remain.
6. Click the top-left back arrow (左上角的左箭頭) to return to the main town screen.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)


@register_task("fountain_of_life")
class FountainOfLifeTask(BaseTask):
    """自動收集生命之泉：左側箭頭 -> 日常 -> 生命之泉（無則點左側箭頭關閉）-> 點擊全部水滴 -> 左上左箭頭回主城。"""

    description = (
        "點擊左側箭頭 -> 日常 -> 判斷生命之泉（有則點擊，無則點左側箭頭關閉）"
        "-> 點擊全部水滴 icon -> 左上左箭頭回主城"
    )

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # Fast path: if already inside the Fountain of Life scene (back arrow + water drop visible)
        initial_frame = ctx.grab()
        already_in_fountain = self._is_already_in_fountain(ctx, initial_frame, cfg)

        if not already_in_fountain:
            # 1. Open left sidebar via '左側箭頭' (skip if '日常' tab is already visible)
            daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
            if daily_match is None:
                msg = (
                    "找不到左側箭頭或無法展開側邊欄顯示「日常」分頁。"
                    "請確認目前在主城鎮畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
                )
                logger.error("[fountain_of_life] %s", msg)
                return TaskReport(
                    task_name=self.name,
                    success=False,
                    summary=msg,
                    details={"step": "open_sidebar"},
                )

            # 2. Click '日常' tab
            logger.info(
                "[fountain_of_life] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
                daily_match.method,
                daily_match.confidence,
                daily_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "fountain_of_life_tab_daily", [daily_match]
                )
            ctx.click_match(daily_match)
            ctx.humanizer.random_delay(0.55, 0.9)

            # 3. Check whether '生命之泉' exists in the daily list
            item_spec = cfg.get(
                "fountain_item",
                {
                    "type": "any",
                    "targets": [
                        {
                            "type": "template",
                            "template": "fountain_of_life/fountain_icon.png",
                            "roi": [0.0, 0.18, 0.75, 0.88],
                            "threshold": 0.80,
                            "check_color": True,
                            "max_color_diff": 35.0,
                        },
                        {
                            "type": "template",
                            "template": "fountain_of_life/fountain_title.png",
                            "roi": [0.0, 0.18, 0.75, 0.88],
                            "threshold": 0.78,
                        },
                        {
                            "type": "ocr",
                            "ocr_text": ["生命之泉"],
                            "roi": [0.0, 0.18, 0.75, 0.88],
                        },
                    ],
                },
            )
            find_timeout = float(cfg.get("item_find_timeout_sec", 2.5))
            item_match, frame = ctx.wait_for_target(
                item_spec, timeout_sec=find_timeout, poll_sec=0.3
            )

            # 4. If NOT present, click the left arrow again to close the sidebar
            if item_match is None:
                closed_via = self._close_sidebar_via_left_arrow(ctx, cfg)
                notice = "目前日常清單中無「生命之泉」，已關閉左側選單"
                ctx.notifier.notify("生命之泉", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "entered_fountain": False,
                        "sidebar_closed_via": closed_via,
                        "drops_clicked": 0,
                        "returned_to_town": False,
                    },
                    notifications=[notice],
                )

            logger.info(
                "[fountain_of_life] 找到「生命之泉」 (method=%s, conf=%.2f, pos=%s)，點擊前往...",
                item_match.method,
                item_match.confidence,
                item_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "fountain_of_life_item", [item_match]
                )
            ctx.click_match(item_match)
            ctx.humanizer.random_delay(
                float(cfg.get("after_enter_min_sec", 0.9)),
                float(cfg.get("after_enter_max_sec", 1.4)),
            )
            self._wait_for_fountain_scene(ctx, cfg)

        # 5. Click ALL water drop icons
        drops_clicked = self._collect_all_water_drops(ctx, cfg)

        # 6. Click top-left back arrow to return to the main town screen
        returned_to_town = True
        if cfg.get("return_to_town", True):
            returned_to_town = self._return_to_town(ctx, cfg)

        if drops_clicked > 0:
            notice = f"生命之泉完成：已點擊收集 {drops_clicked} 個水滴圖示，並返回主城"
        else:
            notice = "生命之泉畫面中未偵測到可點擊的水滴圖示，已返回主城"

        ctx.notifier.notify("生命之泉", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "entered_fountain": True,
                "drops_clicked": drops_clicked,
                "returned_to_town": returned_to_town,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _is_already_in_fountain(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        """Detect if we are already inside the Fountain of Life screen."""
        daily_spec = self._daily_tab_spec(cfg)
        if ctx.find_target(frame, daily_spec) is not None:
            return False
        if self._find_back_button(ctx, frame, cfg) is None:
            return False
        if self._find_water_drops(ctx, frame, cfg):
            logger.info("[fountain_of_life] 偵測到目前已在生命之泉畫面中，直接開始收集水滴。")
            return True
        return False

    @staticmethod
    def _daily_tab_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "daily_tab",
            {
                "type": "auto",
                "template": "online_reward/tab_daily.png",
                "ocr_text": ["日常"],
                "roi": [0.0, 0.15, 0.70, 0.70],
                "threshold": 0.78,
            },
        )

    def _open_sidebar_and_find_daily(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[MatchResult | None, np.ndarray]:
        daily_spec = self._daily_tab_spec(cfg)
        frame = ctx.grab()
        existing_daily = ctx.find_target(frame, daily_spec)
        if existing_daily is not None:
            logger.info("[fountain_of_life] 左側選單已展開，直接點擊「日常」。")
            return existing_daily, frame

        left_arrow_spec = cfg.get(
            "left_arrow",
            {
                "type": "template",
                "template": "online_reward/left_arrow.png",
                "roi": [0.0, 0.15, 0.15, 0.85],
                "threshold": 0.78,
            },
        )
        retries = int(cfg.get("left_arrow_retries", 2))
        open_timeout = float(cfg.get("sidebar_open_timeout_sec", 3.5))

        for attempt in range(1, retries + 1):
            arrow_match, frame = ctx.wait_for_target(
                left_arrow_spec, timeout_sec=2.5, poll_sec=0.3
            )
            if arrow_match is None:
                logger.warning(
                    "[fountain_of_life] 第 %d/%d 次搜尋左側箭頭未找到。",
                    attempt,
                    retries,
                )
                continue

            logger.info(
                "[fountain_of_life] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "fountain_of_life_left_arrow", [arrow_match]
                )
            ctx.click_match(arrow_match)
            ctx.humanizer.random_delay(0.45, 0.75)

            daily_match, frame = ctx.wait_for_target(
                daily_spec, timeout_sec=open_timeout, poll_sec=0.3
            )
            if daily_match is not None:
                return daily_match, frame

        return None, frame

    def _close_sidebar_via_left_arrow(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> str:
        """Close the expanded sidebar by clicking the left arrow handle again (with safe fallback)."""
        close_specs = cfg.get(
            "sidebar_close_arrows",
            [
                {
                    "type": "template",
                    "template": "fountain_of_life/left_arrow_close.png",
                    "roi": [0.0, 0.15, 0.92, 0.85],
                    "threshold": 0.76,
                },
                {
                    "type": "template",
                    "template": "online_reward/left_arrow.png",
                    "roi": [0.0, 0.15, 0.92, 0.85],
                    "threshold": 0.76,
                },
            ],
        )

        frame = ctx.grab()
        for spec in close_specs:
            match = ctx.find_target(frame, spec)
            if match is not None:
                logger.info(
                    "[fountain_of_life] 未找到生命之泉，點擊左側箭頭關閉選單 (tpl=%s, conf=%.2f, pos=%s)...",
                    spec.get("template"),
                    match.confidence,
                    match.center,
                )
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, "fountain_of_life_close_sidebar_arrow", [match]
                    )
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.35, 0.6)
                return "left_arrow"

        if bool(cfg.get("fallback_collapse_click", True)):
            pt = cfg.get("sidebar_collapse_point", [0.85, 0.50])
            logger.info(
                "[fountain_of_life] 未偵測到展開後的左側箭頭，改點右側空白處 (%s) 關閉選單。",
                pt,
            )
            ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=10)
            ctx.humanizer.random_delay(0.35, 0.6)
            return "fallback_blank"

        return "none"

    def _wait_for_fountain_scene(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        """Wait until the Fountain of Life screen finishes transitioning in."""
        timeout = float(cfg.get("scene_load_timeout_sec", 4.0))
        poll = 0.25
        deadline = time.monotonic() + timeout
        while True:
            frame = ctx.grab()
            if (
                self._find_water_drops(ctx, frame, cfg)
                or self._find_back_button(ctx, frame, cfg) is not None
            ):
                return
            if time.monotonic() >= deadline:
                return
            ctx.humanizer.sleep(poll)

    def _find_water_drops(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> list[MatchResult]:
        spec = cfg.get(
            "water_drop",
            {
                "template": "fountain_of_life/water_drop.png",
                "roi": [0.02, 0.08, 0.98, 0.92],
                "threshold": 0.75,
                "check_color": True,
                "max_color_diff": 40.0,
                "min_distance": 32,
            },
        )
        return ctx.vision.find_all_templates(
            frame=frame,
            template_path=spec.get("template", "fountain_of_life/water_drop.png"),
            roi=spec.get("roi", [0.02, 0.08, 0.98, 0.92]),
            threshold=float(spec.get("threshold", 0.75)),
            check_color=bool(spec.get("check_color", True)),
            max_color_diff=spec.get("max_color_diff", 40.0),
            min_distance=int(spec.get("min_distance", 32)),
        )

    def _collect_all_water_drops(self, ctx: TaskContext, cfg: dict[str, Any]) -> int:
        """Detect and click all water drop icons until none remain (with repeat-spot guard)."""
        max_clicks = int(cfg.get("max_drop_clicks", 30))
        initial_timeout = float(cfg.get("water_drop_initial_timeout_sec", 2.0))
        rescan_delay = float(cfg.get("rescan_after_empty_sec", 0.6))
        max_same_spot = int(cfg.get("max_same_spot_clicks", 2))
        same_spot_radius = int(cfg.get("same_spot_radius_px", 24))
        after_min = float(cfg.get("after_drop_click_min_sec", 0.35))
        after_max = float(cfg.get("after_drop_click_max_sec", 0.60))

        # Wait briefly on entry in case water drop icons animate in slightly after scene load
        frame = ctx.grab()
        drops = self._find_water_drops(ctx, frame, cfg)
        if not drops and initial_timeout > 0:
            deadline = time.monotonic() + initial_timeout
            while time.monotonic() < deadline:
                ctx.humanizer.sleep(0.25)
                frame = ctx.grab()
                drops = self._find_water_drops(ctx, frame, cfg)
                if drops:
                    break

        clicked_total = 0
        # Track (cx, cy, click_count) so a stubborn/uncollectible drop cannot cause an infinite loop
        spot_history: list[list[int]] = []
        rescanned_empty = False

        for _ in range(max_clicks):
            ctx.humanizer.check_stop()
            frame = ctx.grab()
            frame_h, frame_w = frame.shape[:2]
            scale = frame_w / float(ctx.app_config.window.reference_width)
            spot_tol = max(12, int(round(same_spot_radius * scale)))

            drops = self._find_water_drops(ctx, frame, cfg)
            clickable = [
                d
                for d in drops
                if self._spot_click_count(d.center, spot_history, spot_tol) < max_same_spot
            ]

            if not clickable:
                # Optional popup dismissal if an overlay briefly covered the drops
                if self._dismiss_popup_if_present(ctx, frame, cfg):
                    rescanned_empty = False
                    continue

                if not rescanned_empty and rescan_delay > 0:
                    rescanned_empty = True
                    ctx.humanizer.sleep(rescan_delay)
                    continue
                break

            rescanned_empty = False
            target = clickable[0]
            clicked_total += 1
            logger.info(
                "[fountain_of_life] 偵測到 %d 個水滴 icon，點擊第 %d 個 (conf=%.2f, pos=%s)...",
                len(clickable),
                clicked_total,
                target.confidence,
                target.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"fountain_of_life_drop_{clicked_total}", clickable
                )

            self._record_spot_click(target.center, spot_history, spot_tol)
            ctx.click_match(target)
            ctx.humanizer.random_delay(after_min, after_max)

        logger.info("[fountain_of_life] 水滴收集完畢，共點擊 %d 次。", clicked_total)
        return clicked_total

    @staticmethod
    def _spot_click_count(
        center: tuple[int, int], history: list[list[int]], tol: int
    ) -> int:
        cx, cy = center
        for entry in history:
            if abs(cx - entry[0]) <= tol and abs(cy - entry[1]) <= tol:
                return entry[2]
        return 0

    @staticmethod
    def _record_spot_click(
        center: tuple[int, int], history: list[list[int]], tol: int
    ) -> None:
        cx, cy = center
        for entry in history:
            if abs(cx - entry[0]) <= tol and abs(cy - entry[1]) <= tol:
                entry[0] = cx
                entry[1] = cy
                entry[2] += 1
                return
        history.append([cx, cy, 1])

    def _dismiss_popup_if_present(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        dismiss_spec = cfg.get("dismiss_reward_target")
        if not dismiss_spec:
            return False
        match = ctx.find_target(frame, dismiss_spec)
        if match is not None:
            logger.info("[fountain_of_life] 偵測到彈窗提示，點擊關閉...")
            ctx.click_match(match)
            ctx.humanizer.random_delay(0.35, 0.6)
            return True
        return False

    def _back_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("back_buttons"):
            return list(cfg["back_buttons"])
        return [
            {
                "type": "template",
                "template": "auto_decree/btn_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.76,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "auto_decree/btn_detail_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.76,
                "check_color": True,
            },
        ]

    def _find_back_button(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> MatchResult | None:
        for spec in self._back_button_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                return match
        return None

    def _return_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        max_clicks = int(cfg.get("back_max_clicks", 2))
        wait_timeout = float(cfg.get("back_wait_timeout_sec", 1.5))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            frame = ctx.grab()
            deadline = time.monotonic() + timeout
            match: MatchResult | None = None
            while True:
                match = self._find_back_button(ctx, frame, cfg)
                if match is not None or time.monotonic() >= deadline:
                    break
                ctx.humanizer.sleep(0.25)
                frame = ctx.grab()

            if match is None:
                break

            logger.info(
                "[fountain_of_life] 點擊左上角左箭頭返回主城鎮畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"fountain_of_life_back_to_town_{step}", [match]
                )
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning(
                "[fountain_of_life] 未偵測到左上角左箭頭（可能已返回主城鎮畫面）。"
            )
        return clicked_any
