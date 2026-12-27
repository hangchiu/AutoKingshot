"""Gourmet Feast (美食大餐) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar expand arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '美食大餐' is present (and not on countdown); if so, click it.
4. If not present (or still counting down), click the sidebar close left arrow (左側箭頭關閉)
   to collapse the sidebar; if present and clicked, click anywhere neutral to exit the
   reward screen (點擊任意位置退出領取畫面).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)


@register_task("gourmet_feast")
class GourmetFeastTask(BaseTask):
    """自動執行美食大餐：左側箭頭 -> 日常 -> 判斷美食大餐（有則點擊並退出領取畫面，無則點左側箭頭關閉）。"""

    description = "展開左側選單 -> 日常 -> 判斷並點擊「美食大餐」並退出領取畫面（若無則點擊左側箭頭關閉選單）"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open left sidebar via '左側箭頭' (skip if '日常' tab is already visible)
        daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
        if daily_match is None:
            msg = (
                "找不到左側箭頭或無法展開側邊欄顯示「日常」分頁。"
                "請確認目前在主城畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
            )
            logger.error("[gourmet_feast] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "open_sidebar"},
            )

        # 2. Click '日常' tab
        logger.info(
            "[gourmet_feast] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
            daily_match.method,
            daily_match.confidence,
            daily_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "gourmet_feast_tab_daily", [daily_match])
        ctx.click_match(daily_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_daily_click_min_sec", 0.55)),
            float(cfg.get("after_daily_click_max_sec", 0.9)),
        )

        # 3. Check whether '美食大餐' exists in the '日常' list
        feast_spec = cfg.get(
            "gourmet_feast_item",
            {
                "type": "auto",
                "template": "gourmet_feast/btn_gourmet_feast.png",
                "ocr_text": ["美食大餐"],
                "roi": [0.0, 0.18, 0.75, 0.88],
                "threshold": 0.78,
            },
        )
        find_timeout = float(cfg.get("item_find_timeout_sec", 2.5))
        feast_match, frame = ctx.wait_for_target(
            feast_spec, timeout_sec=find_timeout, poll_sec=0.3
        )

        # 4a. If not found, click the close left arrow (<) to collapse the sidebar
        if feast_match is None:
            closed, close_method = self._close_sidebar(ctx, cfg)
            notice = (
                "目前日常清單中無「美食大餐」，已關閉左側選單"
                if closed
                else "目前日常清單中無「美食大餐」（未偵測到關閉箭頭）"
            )
            ctx.notifier.notify("美食大餐", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "clicked": False,
                    "popup_dismissed": False,
                    "reason": "not_found",
                    "sidebar_closed": closed,
                    "close_method": close_method,
                },
                notifications=[notice],
            )

        # Optional safeguard: skip if a live countdown timer is shown on the row
        if bool(cfg.get("check_countdown_before_click", True)):
            is_cd, reason = self._is_item_counting_down(ctx, frame, feast_match, cfg)
            if is_cd:
                logger.info("[gourmet_feast] 「美食大餐」倒數中，跳過（%s）", reason)
                closed, close_method = self._close_sidebar(ctx, cfg)
                notice = f"美食大餐仍在倒數中（{reason}），已關閉左側選單"
                ctx.notifier.notify("美食大餐", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "clicked": False,
                        "popup_dismissed": False,
                        "reason": reason,
                        "sidebar_closed": closed,
                        "close_method": close_method,
                    },
                    notifications=[notice],
                )

        logger.info(
            "[gourmet_feast] 找到「美食大餐」 (method=%s, conf=%.2f, pos=%s)，點擊領取...",
            feast_match.method,
            feast_match.confidence,
            feast_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "gourmet_feast_item", [feast_match])

        self._click_with_optional_offset(ctx, frame, feast_match, cfg.get("item_click_offset"))
        ctx.humanizer.random_delay(
            float(cfg.get("before_dismiss_min_sec", cfg.get("after_item_click_min_sec", 0.85))),
            float(cfg.get("before_dismiss_max_sec", cfg.get("after_item_click_max_sec", 1.2))),
        )

        # 4b. Click anywhere neutral to exit the reward screen (點擊任意位置退出領取畫面)
        self._dismiss_reward_popup(ctx, cfg)

        closed_after = False
        if bool(cfg.get("close_sidebar_after_click", False)):
            closed_after, _ = self._close_sidebar(ctx, cfg)

        notice = "已領取「美食大餐」並退出領取畫面"
        ctx.notifier.notify("美食大餐", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "clicked": True,
                "popup_dismissed": True,
                "sidebar_closed": closed_after,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _open_sidebar_and_find_daily(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[MatchResult | None, np.ndarray]:
        daily_spec = cfg.get(
            "daily_tab",
            {
                "type": "auto",
                "template": "online_reward/tab_daily.png",
                "ocr_text": ["日常"],
                "roi": [0.0, 0.15, 0.70, 0.70],
                "threshold": 0.78,
            },
        )

        # If sidebar is already expanded and '日常' is visible, use it directly
        frame = ctx.grab()
        existing_daily = ctx.find_target(frame, daily_spec)
        if existing_daily is not None:
            logger.info("[gourmet_feast] 左側選單已展開，直接點擊「日常」。")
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
                    "[gourmet_feast] 第 %d/%d 次搜尋左側箭頭未找到。", attempt, retries
                )
                continue

            logger.info(
                "[gourmet_feast] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "gourmet_feast_left_arrow", [arrow_match])
            ctx.click_match(arrow_match)
            ctx.humanizer.random_delay(0.45, 0.75)

            daily_match, frame = ctx.wait_for_target(
                daily_spec, timeout_sec=open_timeout, poll_sec=0.3
            )
            if daily_match is not None:
                return daily_match, frame

        return None, frame

    def _is_item_counting_down(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        match: MatchResult,
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        frame_h, frame_w = frame.shape[:2]
        expand = cfg.get("countdown_box_expand", [0.08, 0.01, 0.25, 0.04])
        box = (
            max(0, match.x - int(round(float(expand[0]) * frame_w))),
            max(0, match.y - int(round(float(expand[1]) * frame_h))),
            min(frame_w, match.x + match.width + int(round(float(expand[2]) * frame_w))),
            min(frame_h, match.y + match.height + int(round(float(expand[3]) * frame_h))),
        )
        return ctx.vision.detect_cooldown_in_box(
            frame=frame,
            box=box,
            use_saturation=False,
            use_ocr_timer=True,
        )

    def _click_with_optional_offset(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        match: MatchResult,
        offset: list[int] | tuple[int, int] | None,
    ) -> None:
        if not offset or (offset[0] == 0 and offset[1] == 0):
            ctx.click_match(match)
            return

        frame_h, frame_w = frame.shape[:2]
        scale_x = frame_w / float(ctx.app_config.window.reference_width)
        scale_y = frame_h / float(ctx.app_config.window.reference_height)
        cx, cy = match.center
        tx = max(0, min(frame_w - 1, int(round(cx + float(offset[0]) * scale_x))))
        ty = max(0, min(frame_h - 1, int(round(cy + float(offset[1]) * scale_y))))
        px, py = ctx.humanizer.jitter_point(tx, ty, radius=4)
        hold = ctx.humanizer.random_hold_duration()
        ctx.controller.click(px, py, hold_sec=hold)

    def _dismiss_reward_popup(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        """Click neutral hint text or blank screen area to dismiss the reward screen."""
        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            timeout = float(cfg.get("dismiss_target_timeout_sec", 1.2))
            match, frame = ctx.wait_for_target(
                dismiss_spec, timeout_sec=timeout, poll_sec=0.25
            )
            if match is not None:
                logger.info("[gourmet_feast] 偵測到領取畫面退出提示，點擊退出領取畫面...")
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, "gourmet_feast_dismiss", [match])
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.45, 0.75)
                return

        pt = cfg.get("dismiss_point", [0.50, 0.88])
        logger.info("[gourmet_feast] 點擊空白處 (%s) 退出領取畫面...", pt)
        ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
        ctx.humanizer.random_delay(0.45, 0.75)

    def _close_sidebar(self, ctx: TaskContext, cfg: dict[str, Any]) -> tuple[bool, str]:
        """Collapse the left sidebar by clicking its close left arrow (<), with optional fallback."""
        close_arrow_spec = cfg.get(
            "close_left_arrow",
            {
                "type": "template",
                "template": "gourmet_feast/left_arrow_close.png",
                "roi": [0.25, 0.15, 0.90, 0.85],
                "threshold": 0.78,
            },
        )
        timeout = float(cfg.get("close_arrow_timeout_sec", 2.0))
        close_match, frame = ctx.wait_for_target(
            close_arrow_spec, timeout_sec=timeout, poll_sec=0.25
        )
        if close_match is not None:
            logger.info(
                "[gourmet_feast] 找到側邊欄關閉左箭頭 (conf=%.2f, pos=%s)，點擊關閉選單...",
                close_match.confidence,
                close_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "gourmet_feast_left_arrow_close", [close_match]
                )
            ctx.click_match(close_match)
            ctx.humanizer.random_delay(0.35, 0.6)
            return True, "left_arrow_close"

        fallback_pt = cfg.get("fallback_collapse_point")
        if fallback_pt and len(fallback_pt) == 2:
            logger.warning(
                "[gourmet_feast] 未偵測到關閉左箭頭，改點右側空白處 (%s) 收合左側選單。",
                fallback_pt,
            )
            ctx.click_normalized(float(fallback_pt[0]), float(fallback_pt[1]), jitter_px=10)
            ctx.humanizer.random_delay(0.3, 0.5)
            return True, "fallback_point"

        logger.warning("[gourmet_feast] 未偵測到側邊欄關閉左箭頭。")
        return False, "none"
