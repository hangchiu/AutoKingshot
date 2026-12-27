"""Online Reward (線上獎勵) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar expand arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '線上獎勵' icon/item is available to click (and not on countdown).
   - If not available, click the left collapse arrow (<) to collapse sidebar and notify user.
   - If available, click '線上獎勵'.
4. Wait for and click the system guiding arrow (系統圖示箭頭), with optional click_offset.
5. Click once to dismiss the reward-claimed screen (結束領取畫面).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, ROI, TaskReport

logger = logging.getLogger(__name__)


@register_task("online_reward")
class OnlineRewardTask(BaseTask):
    """自動領取線上獎勵：左側箭頭 -> 日常 -> 線上獎勵 -> 系統圖示箭頭 -> 點擊結束領取畫面。"""

    description = "展開左側選單 -> 日常 -> 判斷並領取「線上獎勵」-> 點擊系統箭頭 -> 關閉領取畫面"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open left sidebar via '左側箭頭' (skip if '日常' tab is already visible)
        daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
        if daily_match is None:
            msg = (
                "找不到左側箭頭或無法展開側邊欄顯示「日常」分頁。"
                "請確認目前在主城畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
            )
            logger.error("[online_reward] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "open_sidebar"},
            )

        # 2. Click '日常' tab
        logger.info(
            "[online_reward] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
            daily_match.method,
            daily_match.confidence,
            daily_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "online_reward_tab_daily", [daily_match])
        ctx.click_match(daily_match)
        ctx.humanizer.random_delay(0.55, 0.9)

        # 3. Check if '線上獎勵' icon/item is available to click
        reward_spec = cfg.get(
            "online_reward_item",
            {
                "type": "auto",
                "template": "online_reward/btn_online_reward.png",
                "ocr_text": ["線上獎勵", "在線獎勵", "在线奖励"],
                "roi": [0.0, 0.18, 0.72, 0.88],
                "threshold": 0.78,
            },
        )
        find_timeout = float(cfg.get("online_reward_find_timeout_sec", 2.5))
        reward_match, frame = ctx.wait_for_target(
            reward_spec, timeout_sec=find_timeout, poll_sec=0.3
        )

        if reward_match is None:
            collapsed = self._dismiss_sidebar_if_configured(ctx, cfg)
            notice = "目前無可領取的線上獎勵"
            ctx.notifier.notify("線上獎勵", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "claimed": False,
                    "reason": "not_found",
                    "sidebar_collapsed": collapsed,
                },
                notifications=[notice],
            )

        # Optional safeguard: if '線上獎勵' row shows a countdown timer, treat as not ready
        if bool(cfg.get("check_countdown_before_click", True)):
            is_cd, reason = self._is_reward_counting_down(ctx, frame, reward_match, cfg)
            if is_cd:
                logger.info("[online_reward] 線上獎勵尚未就緒，跳過（%s）", reason)
                collapsed = self._dismiss_sidebar_if_configured(ctx, cfg)
                notice = f"線上獎勵仍在倒數中（{reason}），目前無可領取項目"
                ctx.notifier.notify("線上獎勵", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "claimed": False,
                        "reason": reason,
                        "sidebar_collapsed": collapsed,
                    },
                    notifications=[notice],
                )

        logger.info(
            "[online_reward] 找到可點擊的「線上獎勵」 (method=%s, conf=%.2f, pos=%s)，點擊前往...",
            reward_match.method,
            reward_match.confidence,
            reward_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "online_reward_item", [reward_match])
        ctx.click_match(reward_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_item_click_min_sec", 0.8)),
            float(cfg.get("after_item_click_max_sec", 1.2)),
        )

        # 4. Wait for and click the system guiding arrow (系統圖示箭頭)
        arrow_spec = cfg.get(
            "system_arrow",
            {
                "type": "template",
                "template": "online_reward/system_arrow.png",
                "roi": [0.0, 0.08, 1.0, 0.92],
                "threshold": 0.76,
            },
        )
        arrow_tpl = arrow_spec.get("template")
        if arrow_spec.get("type") == "template" and arrow_tpl and not ctx.vision.has_template(arrow_tpl):
            msg = (
                f"缺少系統圖示箭頭範本檔 assets/{arrow_tpl}。"
                f"請先在遊戲出現系統箭頭時執行: python tools/template_helper.py --save {arrow_tpl}"
            )
            logger.error("[online_reward] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "system_arrow", "missing_template": arrow_tpl},
            )

        arrow_timeout = float(cfg.get("system_arrow_timeout_sec", 4.5))
        arrow_match, frame = ctx.wait_for_target(
            arrow_spec, timeout_sec=arrow_timeout, poll_sec=0.25
        )
        if arrow_match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "online_reward_system_arrow_missing")
            msg = (
                "點擊「線上獎勵」後未偵測到系統圖示箭頭。"
                "請檢查 assets/online_reward/system_arrow.png 與 threshold 設定。"
            )
            logger.warning("[online_reward] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "system_arrow", "claimed": False},
            )

        logger.info(
            "[online_reward] 找到系統圖示箭頭 (method=%s, conf=%.2f, pos=%s)，點擊領取...",
            arrow_match.method,
            arrow_match.confidence,
            arrow_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "online_reward_system_arrow", [arrow_match])

        self._click_with_optional_offset(ctx, frame, arrow_match, cfg.get("system_arrow_click_offset"))
        ctx.humanizer.random_delay(
            float(cfg.get("before_dismiss_min_sec", 0.9)),
            float(cfg.get("before_dismiss_max_sec", 1.3)),
        )

        # 5. Click once to finish/dismiss the reward-claimed screen (結束領取畫面)
        self._dismiss_reward_screen(ctx, cfg)

        notice = "已成功領取線上獎勵並關閉領取畫面"
        ctx.notifier.notify("線上獎勵", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={"claimed": True},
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
            logger.info("[online_reward] 左側選單已展開，直接點擊「日常」。")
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
                    "[online_reward] 第 %d/%d 次搜尋左側箭頭未找到。", attempt, retries
                )
                continue

            logger.info(
                "[online_reward] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "online_reward_left_arrow", [arrow_match])
            ctx.click_match(arrow_match)
            ctx.humanizer.random_delay(0.45, 0.75)

            daily_match, frame = ctx.wait_for_target(
                daily_spec, timeout_sec=open_timeout, poll_sec=0.3
            )
            if daily_match is not None:
                return daily_match, frame

        return None, frame

    def _is_reward_counting_down(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        match: MatchResult,
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        frame_h, frame_w = frame.shape[:2]
        expand = cfg.get("countdown_box_expand", [0.02, 0.02, 0.35, 0.03])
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

    def _dismiss_reward_screen(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match, frame = ctx.wait_for_target(dismiss_spec, timeout_sec=1.5, poll_sec=0.25)
            if match is not None:
                logger.info("[online_reward] 偵測到領取畫面關閉提示，點擊結束領取畫面...")
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, "online_reward_dismiss", [match])
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.4, 0.7)
                return

        pt = cfg.get("dismiss_point", [0.50, 0.86])
        logger.info("[online_reward] 點擊空白處 (%s) 結束領取畫面...", pt)
        ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
        ctx.humanizer.random_delay(0.4, 0.7)

    def _dismiss_sidebar_if_configured(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        if not cfg.get("collapse_sidebar_if_none", True):
            return False

        close_arrow_spec = cfg.get(
            "close_left_arrow",
            {
                "type": "template",
                "template": "online_reward/left_arrow_close.png",
                "roi": [0.0, 0.15, 0.92, 0.85],
                "threshold": 0.78,
                "scales": [0.92, 0.96, 1.0, 1.04, 1.08],
            },
        )
        timeout = float(cfg.get("close_arrow_timeout_sec", 2.0))
        close_match, frame = ctx.wait_for_target(
            close_arrow_spec, timeout_sec=timeout, poll_sec=0.25
        )
        if close_match is not None:
            logger.info(
                "[online_reward] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊左側箭頭處收合左側選單。",
                close_match.confidence,
                close_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "online_reward_left_arrow_close", [close_match]
                )
            ctx.click_match(close_match)
            ctx.humanizer.random_delay(0.35, 0.6)
            return True

        logger.warning(
            "[online_reward] 未偵測到左側收合箭頭，無法收合左側選單。"
            "請檢查 assets/online_reward/left_arrow_close.png 與 threshold 設定。"
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "online_reward_left_arrow_close_missing")
        return False
