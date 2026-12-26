"""Rebel Idle Reward (討伐叛軍掛機收益) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar expand arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '討伐叛軍掛機收益' is present:
   - If NOT present, click the left sidebar arrow again to close the sidebar and finish.
   - If present, click '討伐叛軍掛機收益'.
4. Click the first '領取' button (rebel conquest screen, with or without guiding hand),
   then click the second '領取' button (idle reward modal popup).
5. Click the top-right 'X' button (右上角打X) to close the modal popup.
6. Click the top-left back arrow (左上角左箭頭) to return to the main town screen.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)


@register_task("rebel_idle_reward")
class RebelIdleRewardTask(BaseTask):
    """自動領取討伐叛軍掛機收益：左側箭頭 -> 日常 -> 討伐叛軍掛機收益 -> 第一個領取 -> 第二個領取 -> 右上 X -> 左上左箭頭回主城。"""

    description = (
        "展開左側選單 -> 日常 -> 判斷討伐叛軍掛機收益 -> 兩段式點擊領取 -> 右上 X -> 左上左箭頭回主城"
    )

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open left sidebar via '左側箭頭' (skip if '日常' tab is already visible)
        daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
        if daily_match is None:
            msg = (
                "找不到左側箭頭或無法展開側邊欄顯示「日常」分頁。"
                "請確認目前在主城畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
            )
            logger.error("[rebel_idle_reward] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "open_sidebar"},
            )

        # 2. Click '日常' tab
        logger.info(
            "[rebel_idle_reward] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
            daily_match.method,
            daily_match.confidence,
            daily_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "rebel_idle_tab_daily", [daily_match])
        ctx.click_match(daily_match)
        ctx.humanizer.random_delay(0.55, 0.9)

        # 3. Check if '討伐叛軍掛機收益' exists in '日常'
        item_spec = cfg.get(
            "rebel_idle_item",
            {
                "type": "auto",
                "template": "rebel_idle_reward/btn_rebel_idle.png",
                "ocr_text": [
                    "討伐叛軍掛機收益",
                    "叛軍掛機收益",
                    "討伐叛軍掛機",
                    "掛機收益",
                    "讨伐叛军挂机收益",
                    "挂机收益",
                ],
                "roi": [0.0, 0.18, 0.75, 0.88],
                "threshold": 0.78,
            },
        )
        find_timeout = float(cfg.get("item_find_timeout_sec", 2.5))
        item_match, frame = ctx.wait_for_target(
            item_spec, timeout_sec=find_timeout, poll_sec=0.3
        )

        if item_match is None:
            closed_method = self._close_sidebar(ctx, cfg)
            notice = "目前日常清單中無「討伐叛軍掛機收益」，已關閉左側選單"
            ctx.notifier.notify("討伐叛軍掛機收益", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "claimed": False,
                    "reason": "not_found",
                    "sidebar_close_method": closed_method,
                },
                notifications=[notice],
            )

        # Optional countdown safeguard (disabled by default because idle rewards may show elapsed time)
        if bool(cfg.get("check_countdown_before_click", False)):
            is_cd, reason = self._is_item_counting_down(ctx, frame, item_match, cfg)
            if is_cd:
                logger.info(
                    "[rebel_idle_reward] 「討伐叛軍掛機收益」倒數中，跳過（%s）", reason
                )
                closed_method = self._close_sidebar(ctx, cfg)
                notice = f"討伐叛軍掛機收益尚未就緒（{reason}），已關閉左側選單"
                ctx.notifier.notify("討伐叛軍掛機收益", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "claimed": False,
                        "reason": reason,
                        "sidebar_close_method": closed_method,
                    },
                    notifications=[notice],
                )

        logger.info(
            "[rebel_idle_reward] 找到「討伐叛軍掛機收益」 (method=%s, conf=%.2f, pos=%s)，點擊前往...",
            item_match.method,
            item_match.confidence,
            item_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "rebel_idle_item", [item_match])
        ctx.click_match(item_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_item_click_min_sec", 0.8)),
            float(cfg.get("after_item_click_max_sec", 1.2)),
        )

        # 4a. Click the first '領取' button
        first_status, first_reason = self._click_first_claim(ctx, cfg)
        if first_status != "clicked":
            logger.warning(
                "[rebel_idle_reward] 未能點擊第一個「領取」按鈕（%s），嘗試返回主城...",
                first_reason,
            )
            closed_x = self._close_reward_modal(ctx, cfg)
            returned = self._return_to_town(ctx, cfg)
            if first_status == "disabled":
                notice = f"討伐叛軍掛機收益目前無可領取項目（{first_reason}），已返回主城"
                ctx.notifier.notify("討伐叛軍掛機收益", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "claimed": False,
                        "first_claim": first_status,
                        "closed_modal": closed_x,
                        "returned_to_town": returned,
                    },
                    notifications=[notice],
                )
            msg = f"點擊「討伐叛軍掛機收益」後未偵測到第一個「領取」按鈕（{first_reason}）。"
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={
                    "step": "claim_first",
                    "claimed": False,
                    "closed_modal": closed_x,
                    "returned_to_town": returned,
                },
            )

        # 4b. Click the second '領取' button inside the idle-reward popup
        second_status, second_reason = self._click_second_claim(ctx, cfg)
        if second_status == "not_found" and int(cfg.get("first_claim_retries", 1)) > 0:
            # If the popup hasn't opened yet and the first '領取' is still visible, retry clicking it once
            cur_frame = ctx.grab()
            if self._find_close_button(ctx, cur_frame, cfg) is None:
                retry_status, _ = self._click_first_claim(ctx, cfg, timeout_override=1.2)
                if retry_status == "clicked":
                    second_status, second_reason = self._click_second_claim(ctx, cfg)

        if second_status == "clicked":
            # Dismiss reward-claimed overlay only if one appears on top of X and back arrow
            self._dismiss_reward_overlay_if_present(ctx, cfg)

        # 5. Click top-right 'X' to close the idle-reward modal popup
        closed_modal = self._close_reward_modal(ctx, cfg)

        # 6. Click top-left back arrow to return to the main town screen
        returned_to_town = False
        if cfg.get("return_to_town", True):
            returned_to_town = self._return_to_town(ctx, cfg)

        if second_status == "clicked":
            notice = "已成功領取討伐叛軍掛機收益並返回主城"
            ctx.notifier.notify("討伐叛軍掛機收益", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "claimed": True,
                    "first_claim": first_status,
                    "second_claim": second_status,
                    "closed_modal": closed_modal,
                    "returned_to_town": returned_to_town,
                },
                notifications=[notice],
            )

        if second_status == "disabled":
            notice = f"討伐叛軍掛機收益第二個「領取」按鈕不可點擊（{second_reason}），已返回主城"
            ctx.notifier.notify("討伐叛軍掛機收益", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "claimed": False,
                    "first_claim": first_status,
                    "second_claim": second_status,
                    "closed_modal": closed_modal,
                    "returned_to_town": returned_to_town,
                },
                notifications=[notice],
            )

        msg = f"點擊第一個「領取」後未偵測到第二個「領取」按鈕（{second_reason}）。"
        logger.warning("[rebel_idle_reward] %s", msg)
        return TaskReport(
            task_name=self.name,
            success=False,
            summary=msg,
            details={
                "step": "claim_second",
                "claimed": False,
                "first_claim": first_status,
                "second_claim": second_status,
                "closed_modal": closed_modal,
                "returned_to_town": returned_to_town,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _daily_tab_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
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
            logger.info("[rebel_idle_reward] 左側選單已展開，直接點擊「日常」。")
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
                    "[rebel_idle_reward] 第 %d/%d 次搜尋左側箭頭未找到。",
                    attempt,
                    retries,
                )
                continue

            logger.info(
                "[rebel_idle_reward] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "rebel_idle_left_arrow", [arrow_match]
                )
            ctx.click_match(arrow_match)
            ctx.humanizer.random_delay(0.45, 0.75)

            daily_match, frame = ctx.wait_for_target(
                daily_spec, timeout_sec=open_timeout, poll_sec=0.3
            )
            if daily_match is not None:
                return daily_match, frame

        return None, frame

    def _sidebar_close_arrow_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("sidebar_close_arrows"):
            return list(cfg["sidebar_close_arrows"])
        return [
            {
                "type": "template",
                "template": "rebel_idle_reward/left_arrow_close.png",
                "roi": [0.25, 0.15, 0.92, 0.85],
                "threshold": 0.76,
            },
            {
                "type": "template",
                "template": "online_reward/left_arrow.png",
                "roi": [0.0, 0.15, 0.92, 0.85],
                "threshold": 0.76,
            },
        ]

    def _close_sidebar(self, ctx: TaskContext, cfg: dict[str, Any]) -> str:
        """Close the expanded left sidebar by clicking the left arrow again (with neutral-area fallback)."""
        if not cfg.get("collapse_sidebar_if_none", True):
            return "disabled"

        frame = ctx.grab()
        for spec in self._sidebar_close_arrow_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                logger.info(
                    "[rebel_idle_reward] 再次點擊左側箭頭關閉選單 (tpl=%s, conf=%.2f, pos=%s)...",
                    match.label,
                    match.confidence,
                    match.center,
                )
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, "rebel_idle_close_sidebar_arrow", [match]
                    )
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.35, 0.6)

                # Verify sidebar actually collapsed; if '日常' tab is still visible, fall through
                after_frame = ctx.grab()
                if ctx.find_target(after_frame, self._daily_tab_spec(cfg)) is None:
                    return "left_arrow"
                logger.info(
                    "[rebel_idle_reward] 點擊收合箭頭後側邊欄仍可見，改點右側空白處收合。"
                )
                break

        pt = cfg.get("sidebar_collapse_point", [0.85, 0.50])
        logger.info("[rebel_idle_reward] 點擊右側空白處 (%s) 收合左側選單。", pt)
        ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=10)
        ctx.humanizer.random_delay(0.3, 0.5)
        return "collapse_point"

    def _is_item_counting_down(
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
            min(
                frame_w,
                match.x + match.width + int(round(float(expand[2]) * frame_w)),
            ),
            min(
                frame_h,
                match.y + match.height + int(round(float(expand[3]) * frame_h)),
            ),
        )
        return ctx.vision.detect_cooldown_in_box(
            frame=frame,
            box=box,
            use_saturation=False,
            use_ocr_timer=True,
        )

    def _click_first_claim(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        timeout_override: float | None = None,
    ) -> tuple[str, str]:
        spec = cfg.get(
            "claim_first_button",
            {
                "type": "auto",
                "template": "rebel_idle_reward/btn_claim_first.png",
                "ocr_text": ["領取", "领取"],
                "exact": True,
                "roi": [0.0, 0.25, 1.0, 0.98],
                "threshold": 0.72,
            },
        )
        timeout = (
            float(cfg.get("claim_first_timeout_sec", 4.5))
            if timeout_override is None
            else timeout_override
        )
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.2)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "rebel_idle_claim_first_missing")
            return "not_found", "未找到第一個「領取」按鈕"

        if bool(cfg.get("check_first_claim_saturation", True)):
            min_sat = float(cfg.get("first_claim_min_saturation", 50.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                return (
                    "disabled",
                    f"第一個「領取」按鈕呈灰階不可點擊狀態 (sat={sat:.1f} < {min_sat:.1f})",
                )

        logger.info(
            "[rebel_idle_reward] 點擊第一個「領取」 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "rebel_idle_claim_first", [match])
        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_first_claim_min_sec", 0.65)),
            float(cfg.get("after_first_claim_max_sec", 1.0)),
        )
        return "clicked", "已點擊第一個領取"

    def _click_second_claim(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, str]:
        spec = cfg.get(
            "claim_second_button",
            {
                "type": "auto",
                "template": "rebel_idle_reward/btn_claim_second.png",
                "ocr_text": ["領取", "领取"],
                "exact": True,
                "roi": [0.10, 0.40, 0.90, 0.98],
                "threshold": 0.78,
                "check_color": True,
            },
        )
        timeout = float(cfg.get("claim_second_timeout_sec", 3.5))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "rebel_idle_claim_second_missing")
            return "not_found", "未找到第二個「領取」按鈕"

        if bool(cfg.get("check_second_claim_saturation", True)):
            min_sat = float(cfg.get("second_claim_min_saturation", 60.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                return (
                    "disabled",
                    f"第二個「領取」按鈕呈灰階不可點擊狀態 (sat={sat:.1f} < {min_sat:.1f})",
                )

        logger.info(
            "[rebel_idle_reward] 點擊第二個「領取」 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "rebel_idle_claim_second", [match])
        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_second_claim_min_sec", 0.75)),
            float(cfg.get("after_second_claim_max_sec", 1.1)),
        )
        return "clicked", "已點擊第二個領取"

    def _dismiss_reward_overlay_if_present(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> None:
        """Dismiss an optional '獲得獎勵 / 點擊空白處' overlay if it covers the X button."""
        frame = ctx.grab()

        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match = ctx.find_target(frame, dismiss_spec)
            if match is not None:
                logger.info(
                    "[rebel_idle_reward] 偵測到獎勵提示遮罩，點擊關閉後再點右上 X..."
                )
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, "rebel_idle_dismiss_overlay", [match]
                    )
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.45, 0.75)
                return

        if (
            self._find_close_button(ctx, frame, cfg) is None
            and self._find_back_button(ctx, frame, cfg) is None
        ):
            pt = cfg.get("dismiss_point", [0.50, 0.88])
            logger.info(
                "[rebel_idle_reward] 偵測到獎勵遮罩蓋住關閉鈕，點擊空白處 (%s)...",
                pt,
            )
            ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
            ctx.humanizer.random_delay(0.45, 0.75)

    def _close_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("close_buttons"):
            return list(cfg["close_buttons"])
        return [
            {
                "type": "template",
                "template": "pet_skill/btn_close_x.png",
                "roi": [0.60, 0.0, 1.0, 0.50],
                "threshold": 0.78,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "daily_quests/btn_close_x.png",
                "roi": [0.60, 0.0, 1.0, 0.50],
                "threshold": 0.78,
                "check_color": True,
            },
        ]

    def _find_close_button(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> MatchResult | None:
        for spec in self._close_button_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                return match
        return None

    def _close_reward_modal(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        max_clicks = int(cfg.get("close_max_clicks", 2))
        wait_timeout = float(cfg.get("close_wait_timeout_sec", 2.0))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            frame = ctx.grab()
            waited = 0.0
            poll = 0.25
            match: MatchResult | None = None
            while True:
                match = self._find_close_button(ctx, frame, cfg)
                if match is not None or waited >= timeout:
                    break
                ctx.humanizer.sleep(poll)
                waited += poll
                frame = ctx.grab()

            if match is None:
                break

            logger.info(
                "[rebel_idle_reward] 點選右上角 X 關閉掛機收益視窗 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"rebel_idle_close_x_{step}", [match]
                )
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.info("[rebel_idle_reward] 未偵測到右上角 X（彈窗可能已關閉）。")
        return clicked_any

    def _back_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("back_buttons"):
            return list(cfg["back_buttons"])
        if cfg.get("back_button"):
            return [cfg["back_button"]]
        return [
            {
                "type": "template",
                "template": "auto_decree/btn_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.78,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "auto_decree/btn_detail_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.78,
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
        wait_timeout = float(cfg.get("back_wait_timeout_sec", 2.0))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            frame = ctx.grab()
            waited = 0.0
            poll = 0.25
            match: MatchResult | None = None
            while True:
                match = self._find_back_button(ctx, frame, cfg)
                if match is not None or waited >= timeout:
                    break
                ctx.humanizer.sleep(poll)
                waited += poll
                frame = ctx.grab()

            if match is None:
                break

            logger.info(
                "[rebel_idle_reward] 點選左上角左箭頭返回主城鎮畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"rebel_idle_back_to_town_{step}", [match]
                )
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning(
                "[rebel_idle_reward] 未偵測到左上角左箭頭（可能已在主城鎮畫面）。"
            )
        return clicked_any
