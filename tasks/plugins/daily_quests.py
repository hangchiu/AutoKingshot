"""Daily Quests (領取每日任務) task plugin for Kingshot.

Flow:
1. Click the quest scroll icon (卷軸圖示) on the town screen to open Daily Quests.
2. Check for '全部領取' or exact '領取' button (skipping '已領取' and grayed-out buttons) and click.
3. Click anywhere neutral to dismiss the reward popup (點擊任意位置退出), looping if more remain.
4. Click the top-right 'X' button (右上方 X) to return to the main town screen.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)


@register_task("daily_quests")
class DailyQuestsTask(BaseTask):
    """自動領取每日任務：卷軸圖示 -> 全部領取 / 領取 -> 點擊退出獎勵 -> 點右上方 X 回主城。"""

    description = "點選卷軸圖示 -> 判斷並點選「全部領取」或「領取」-> 退出領取畫面 -> 點右上方 X 回主城"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open Daily Quests dialog by clicking the scroll icon (skip if already open)
        opened, frame = self._ensure_dialog_open(ctx, cfg)
        if not opened:
            msg = (
                "找不到卷軸圖示或無法開啟每日任務視窗。"
                "請確認目前在主城鎮畫面，並檢查 assets/daily_quests/scroll_icon.png 與 btn_close_x.png。"
            )
            logger.error("[daily_quests] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"opened": False},
            )

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "daily_quests_opened")

        # 2 & 3. Claim all / claim available rewards and dismiss reward popup(s)
        claimed_actions: list[str] = []
        max_rounds = int(cfg.get("max_claim_rounds", 6))

        for round_idx in range(1, max_rounds + 1):
            ctx.humanizer.check_stop()
            action_label, match, frame = self._find_claimable_button(ctx, cfg)
            if match is None:
                if round_idx == 1:
                    logger.info("[daily_quests] 畫面上目前無「全部領取」或「領取」按鈕。")
                break

            logger.info(
                "[daily_quests] 第 %d 次偵測到「%s」 (method=%s, conf=%.2f, pos=%s)，點擊領取...",
                round_idx,
                action_label,
                match.method,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"daily_quests_claim_{round_idx}", [match])

            ctx.click_match(match)
            claimed_actions.append(action_label)
            ctx.humanizer.random_delay(
                float(cfg.get("before_dismiss_min_sec", 0.75)),
                float(cfg.get("before_dismiss_max_sec", 1.1)),
            )

            # Step 3: Dismiss reward popup if shown (or when configured to always dismiss)
            self._dismiss_reward_popup_if_present(ctx, cfg)

        # 4. Click top-right 'X' to return to the main town screen
        closed = self._close_to_town(ctx, cfg)

        if claimed_actions:
            notice = f"已完成每日任務領取（共 {len(claimed_actions)} 次：{'、'.join(claimed_actions)}），並返回主城"
        else:
            notice = "目前無可領取的每日任務獎勵，已返回主城"

        ctx.notifier.notify("領取每日任務", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "claimed_actions": claimed_actions,
                "returned_to_town": closed,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _close_button_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "close_button",
            {
                "type": "template",
                "template": "daily_quests/btn_close_x.png",
                "roi": [0.65, 0.0, 1.0, 0.35],
                "threshold": 0.78,
                "check_color": True,
            },
        )

    def _is_dialog_open(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        close_spec = self._close_button_spec(cfg)
        if ctx.find_target(frame, close_spec) is not None:
            return True
        marker_spec = cfg.get("dialog_marker")
        if marker_spec and ctx.find_target(frame, marker_spec) is not None:
            return True
        return False

    def _ensure_dialog_open(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[bool, np.ndarray]:
        frame = ctx.grab()
        if self._is_dialog_open(ctx, frame, cfg):
            logger.info("[daily_quests] 每日任務視窗已開啟。")
            return True, frame

        scroll_spec = cfg.get(
            "scroll_icon",
            {
                "type": "template",
                "template": "daily_quests/scroll_icon.png",
                "roi": [0.0, 0.45, 0.55, 0.98],
                "threshold": 0.76,
                "check_color": True,
            },
        )
        retries = int(cfg.get("scroll_click_retries", 2))
        open_timeout = float(cfg.get("dialog_open_timeout_sec", 4.0))

        for attempt in range(1, retries + 1):
            match, frame = ctx.wait_for_target(scroll_spec, timeout_sec=2.5, poll_sec=0.3)
            if match is None:
                logger.warning(
                    "[daily_quests] 第 %d/%d 次搜尋卷軸圖示未找到。", attempt, retries
                )
                continue

            logger.info(
                "[daily_quests] 找到卷軸圖示 (conf=%.2f, pos=%s)，點擊開啟每日任務...",
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "daily_quests_scroll_icon", [match])

            ctx.click_match(match)
            ctx.humanizer.random_delay(0.5, 0.8)

            # Wait until the dialog close 'X' (or marker) becomes visible
            waited = 0.0
            poll = 0.3
            while waited <= open_timeout:
                frame = ctx.grab()
                if self._is_dialog_open(ctx, frame, cfg):
                    logger.info("[daily_quests] 已開啟每日任務視窗。")
                    return True, frame
                ctx.humanizer.sleep(poll)
                waited += poll

        return False, frame

    def _is_button_active(
        self, ctx: TaskContext, frame: np.ndarray, match: MatchResult, cfg: dict[str, Any]
    ) -> bool:
        if not bool(cfg.get("check_button_saturation", True)):
            return True
        min_sat = float(cfg.get("button_min_saturation", 42.0))
        sat = ctx.vision.compute_region_saturation(frame, match.box)
        if sat < min_sat:
            logger.debug(
                "[daily_quests] 按鈕 '%s' 飽和度過低 (%.1f < %.1f)，視為灰階不可點擊。",
                match.label,
                sat,
                min_sat,
            )
            return False
        return True

    def _find_claimable_button(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, MatchResult | None, np.ndarray]:
        """Prefer '全部領取' first, then exact '領取' (never matching '已領取')."""
        frame = ctx.grab()

        claim_all_spec = cfg.get(
            "claim_all_button",
            {
                "type": "auto",
                "template": "daily_quests/btn_claim_all.png",
                "ocr_text": ["全部領取", "全部领取", "一鍵領取", "一键领取"],
                "roi": [0.05, 0.15, 0.95, 0.95],
                "threshold": 0.78,
            },
        )
        m_all = ctx.find_target(frame, claim_all_spec)
        if m_all is not None and self._is_button_active(ctx, frame, m_all, cfg):
            return "全部領取", m_all, frame

        claim_single_spec = cfg.get(
            "claim_single_button",
            {
                "type": "auto",
                "template": "daily_quests/btn_claim.png",
                "ocr_text": ["領取", "领取"],
                "exact": True,
                "roi": [0.45, 0.15, 0.95, 0.92],
                "threshold": 0.78,
            },
        )
        m_single = ctx.find_target(frame, claim_single_spec)
        if m_single is not None and self._is_button_active(ctx, frame, m_single, cfg):
            return "領取", m_single, frame

        return "", None, frame

    def _dismiss_reward_popup_if_present(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> None:
        frame = ctx.grab()

        # 1. Explicit reward popup prompt detected via OCR (e.g. '點擊空白處繼續' / '獲得獎勵')
        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match = ctx.find_target(frame, dismiss_spec)
            if match is not None:
                logger.info("[daily_quests] 偵測到領取獎勵畫面，點擊任意位置退出...")
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, "daily_quests_dismiss", [match])
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.45, 0.75)
                return

        # 2. If top-right 'X' is covered/dimmed by the reward overlay (or always_dismiss is True),
        #    click neutral blank area to exit the reward screen
        close_spec = self._close_button_spec(cfg)
        close_visible = ctx.find_target(frame, close_spec) is not None
        always_dismiss = bool(cfg.get("always_dismiss_after_claim", False))

        if not close_visible or always_dismiss:
            pt = cfg.get("dismiss_point", [0.50, 0.88])
            logger.info("[daily_quests] 點擊空白處 (%s) 退出領取獎勵畫面...", pt)
            ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
            ctx.humanizer.random_delay(0.45, 0.75)

    def _close_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        close_spec = self._close_button_spec(cfg)
        max_clicks = int(cfg.get("close_max_clicks", 2))
        wait_timeout = float(cfg.get("close_wait_timeout_sec", 1.5))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            match, frame = ctx.wait_for_target(close_spec, timeout_sec=timeout, poll_sec=0.25)
            if match is None:
                break

            logger.info(
                "[daily_quests] 點擊右上方 X 返回城鎮主畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"daily_quests_close_x_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[daily_quests] 未偵測到右上方 X（可能已返回城鎮主畫面）。")
        return clicked_any
