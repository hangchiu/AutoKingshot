"""Wilderness Adventure (荒野冒險) task plugin for Kingshot.

Flow:
1. Click the left-edge right-pointing expand button (左側的右方按鍵) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Find and click '荒野冒險' in the daily list:
   - If NOT present, close the sidebar and finish cleanly.
   - If present, click to enter Wilderness Adventure.
4. Click the backpack icon in the top-right corner (右上方的背包圖示).
5. Click '領取' (skipping grayed-out / disabled state).
6. Click any blank area to dismiss the popup/overlay, then click the top-left return button
   (左上方的返回/右邊按鈕) to return to the main town screen.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)

_DEFAULT_EXIT_ANYWHERE_TEXTS: list[str] = [
    "點擊任意處退出",
    "點擊任意處",
    "任意處退出",
    "點擊空白處退出",
    "點擊空白處繼續",
    "點擊空白處",
    "點擊螢幕",
    "獲得獎勵",
    "点击任意处退出",
    "点击任意处",
    "任意处退出",
    "点击空白处退出",
    "点击空白处继续",
    "点击空白处",
    "点击屏幕",
    "获得奖励",
]


@register_task("wilderness_adventure")
class WildernessAdventureTask(BaseTask):
    """自動執行荒野冒險：左側右方按鍵 -> 日常 -> 荒野冒險 -> 右上方背包圖示 -> 領取 -> 點擊空白處離開 -> 左上方按鈕回主城。"""

    description = (
        "點擊左側右方按鍵 -> 日常 -> 荒野冒險 -> 右上方背包圖示 -> 領取 -> "
        "點擊空白處離開 -> 左上方按鈕回主城"
    )

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open left sidebar via left-edge right-pointing button (skip if '日常' tab is already visible)
        daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
        if daily_match is None:
            msg = (
                "找不到左側的右方按鍵或無法展開側邊欄顯示「日常」分頁。"
                "請確認目前在主城鎮畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
            )
            logger.error("[wilderness_adventure] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"step": "open_sidebar"},
            )

        # 2. Click '日常' tab
        logger.info(
            "[wilderness_adventure] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
            daily_match.method,
            daily_match.confidence,
            daily_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(
                frame, "wilderness_adventure_tab_daily", [daily_match]
            )
        ctx.click_match(daily_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_daily_click_min_sec", 0.55)),
            float(cfg.get("after_daily_click_max_sec", 0.9)),
        )

        # 3. Find and click '荒野冒險' in the daily list
        item_spec = self._adventure_item_spec(cfg)
        find_timeout = float(cfg.get("item_find_timeout_sec", 2.5))
        item_match, frame = ctx.wait_for_target(
            item_spec, timeout_sec=find_timeout, poll_sec=0.3
        )

        if item_match is None:
            closed_method = self._close_sidebar(ctx, cfg)
            notice = "目前日常清單中無「荒野冒險」，已關閉左側選單"
            ctx.notifier.notify("荒野冒險", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "entered_adventure": False,
                    "claimed": False,
                    "reason": "not_found",
                    "sidebar_close_method": closed_method,
                },
                notifications=[notice],
            )

        if bool(cfg.get("check_countdown_before_click", False)):
            is_cd, reason = self._is_item_counting_down(ctx, frame, item_match, cfg)
            if is_cd:
                logger.info(
                    "[wilderness_adventure] 「荒野冒險」倒數中，跳過（%s）", reason
                )
                closed_method = self._close_sidebar(ctx, cfg)
                notice = f"荒野冒險尚未就緒（{reason}），已關閉左側選單"
                ctx.notifier.notify("荒野冒險", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={
                        "entered_adventure": False,
                        "claimed": False,
                        "reason": reason,
                        "sidebar_close_method": closed_method,
                    },
                    notifications=[notice],
                )

        logger.info(
            "[wilderness_adventure] 找到「荒野冒險」 (method=%s, conf=%.2f, pos=%s)，點擊前往...",
            item_match.method,
            item_match.confidence,
            item_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(
                frame, "wilderness_adventure_item", [item_match]
            )
        ctx.click_match(item_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_item_click_min_sec", 0.85)),
            float(cfg.get("after_item_click_max_sec", 1.3)),
        )

        # 4. Find and click the top-right backpack icon (右上方的背包圖示)
        backpack_status, backpack_reason, backpack_match = self._click_backpack_icon(
            ctx, cfg
        )
        if backpack_status != "clicked":
            returned = (
                self._return_to_town(ctx, cfg)
                if cfg.get("return_to_town", True)
                else False
            )
            logger.error("[wilderness_adventure] %s", backpack_reason)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=backpack_reason,
                details={
                    "step": "backpack_icon",
                    "entered_adventure": True,
                    "backpack_clicked": False,
                    "claimed": False,
                    "returned_to_town": returned,
                    "reason": backpack_status,
                },
            )

        # 5. Click '領取' button inside the backpack popup
        claim_status, claim_reason = self._click_claim_button(ctx, cfg)
        if (
            claim_status == "not_found"
            and int(cfg.get("backpack_click_retries", 1)) > 0
            and backpack_match is not None
        ):
            # Retry clicking backpack icon once if it is still visible on screen
            cur_frame = ctx.grab()
            retry_bp = ctx.find_target(cur_frame, self._backpack_icon_spec(cfg))
            if retry_bp is not None:
                logger.info(
                    "[wilderness_adventure] 未偵測到「領取」且背包圖示仍在畫面上，重試點擊背包圖示..."
                )
                ctx.click_match(retry_bp)
                ctx.humanizer.random_delay(
                    float(cfg.get("after_backpack_click_min_sec", 0.65)),
                    float(cfg.get("after_backpack_click_max_sec", 1.0)),
                )
                claim_status, claim_reason = self._click_claim_button(ctx, cfg)

        # 6a. Click any blank area to dismiss the reward overlay / backpack modal
        dismissed_clicks = self._dismiss_by_clicking_blank(
            ctx, cfg, force_initial_click=(claim_status in ("clicked", "disabled"))
        )

        # 6b. Click top-left return button to return to the main town screen
        returned_to_town = False
        if cfg.get("return_to_town", True):
            returned_to_town = self._return_to_town(ctx, cfg)

        if claim_status == "clicked":
            notice = "已成功完成「荒野冒險」背包領取並返回城鎮主畫面"
            ctx.notifier.notify("荒野冒險", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "entered_adventure": True,
                    "backpack_clicked": True,
                    "claimed": True,
                    "dismissed_clicks": dismissed_clicks,
                    "returned_to_town": returned_to_town,
                },
                notifications=[notice],
            )

        if claim_status == "disabled":
            notice = f"荒野冒險目前無可領取獎勵（{claim_reason}），已返回城鎮主畫面"
            ctx.notifier.notify("荒野冒險", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "entered_adventure": True,
                    "backpack_clicked": True,
                    "claimed": False,
                    "reason": "disabled",
                    "dismissed_clicks": dismissed_clicks,
                    "returned_to_town": returned_to_town,
                },
                notifications=[notice],
            )

        msg = f"點擊背包圖示後未偵測到「領取」按鈕（{claim_reason}）。"
        logger.warning("[wilderness_adventure] %s", msg)
        return TaskReport(
            task_name=self.name,
            success=False,
            summary=msg,
            details={
                "step": "claim",
                "entered_adventure": True,
                "backpack_clicked": True,
                "claimed": False,
                "dismissed_clicks": dismissed_clicks,
                "returned_to_town": returned_to_town,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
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

    @staticmethod
    def _adventure_item_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "wilderness_adventure_item",
            {
                "type": "auto",
                "template": "wilderness_adventure/btn_wilderness_adventure.png",
                "ocr_text": ["荒野冒險", "荒野冒险"],
                "roi": [0.0, 0.18, 0.75, 0.88],
                "threshold": 0.78,
            },
        )

    @staticmethod
    def _backpack_icon_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "backpack_icon",
            {
                "type": "auto",
                "template": "wilderness_adventure/backpack_icon.png",
                "ocr_text": ["背包", "行囊", "冒險背包", "探險背包", "冒险背包", "探险背包"],
                "roi": [0.50, 0.0, 1.0, 0.45],
                "threshold": 0.78,
                "check_color": True,
            },
        )

    @staticmethod
    def _claim_button_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        if cfg.get("claim_button"):
            return cfg["claim_button"]
        return {
            "type": "any",
            "targets": [
                {
                    "type": "template",
                    "template": "wilderness_adventure/btn_claim.png",
                    "roi": [0.10, 0.35, 0.90, 0.98],
                    "threshold": 0.78,
                    "check_color": True,
                },
                {
                    "type": "template",
                    "template": "rebel_idle_reward/btn_claim_second.png",
                    "roi": [0.10, 0.35, 0.90, 0.98],
                    "threshold": 0.80,
                    "check_color": True,
                },
                {
                    "type": "ocr",
                    "ocr_text": ["領取", "领取"],
                    "exact": True,
                    "roi": [0.10, 0.35, 0.90, 0.98],
                },
                {
                    "type": "ocr",
                    "ocr_text": ["全部領取", "全部领取", "一鍵領取", "一键领取"],
                    "roi": [0.10, 0.35, 0.90, 0.98],
                },
            ],
        }

    def _open_sidebar_and_find_daily(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[MatchResult | None, np.ndarray]:
        daily_spec = self._daily_tab_spec(cfg)

        frame = ctx.grab()
        existing_daily = ctx.find_target(frame, daily_spec)
        if existing_daily is not None:
            logger.info("[wilderness_adventure] 左側選單已展開，直接點擊「日常」。")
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
                    "[wilderness_adventure] 第 %d/%d 次搜尋左側右方按鍵未找到。",
                    attempt,
                    retries,
                )
                continue

            logger.info(
                "[wilderness_adventure] 找到左側右方按鍵 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "wilderness_adventure_left_arrow", [arrow_match]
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
        """Close the expanded left sidebar via the sidebar arrow, with neutral-area fallback."""
        if not cfg.get("collapse_sidebar_if_none", True):
            return "disabled"

        frame = ctx.grab()
        for spec in self._sidebar_close_arrow_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                logger.info(
                    "[wilderness_adventure] 再次點擊左側箭頭關閉選單 (tpl=%s, conf=%.2f, pos=%s)...",
                    match.label,
                    match.confidence,
                    match.center,
                )
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, "wilderness_adventure_close_sidebar", [match]
                    )
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.35, 0.6)

                after_frame = ctx.grab()
                if ctx.find_target(after_frame, self._daily_tab_spec(cfg)) is None:
                    return "left_arrow"
                logger.info(
                    "[wilderness_adventure] 點擊收合箭頭後側邊欄仍可見，改點右側空白處收合。"
                )
                break

        pt = cfg.get("sidebar_collapse_point", [0.85, 0.50])
        logger.info("[wilderness_adventure] 點擊右側空白處 (%s) 收合左側選單。", pt)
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

    def _click_backpack_icon(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, str, MatchResult | None]:
        spec = self._backpack_icon_spec(cfg)
        tpl_path = spec.get("template")
        if (
            spec.get("type") == "template"
            and tpl_path
            and not ctx.vision.has_template(tpl_path)
        ):
            msg = (
                f"缺少右上方背包圖示範本檔 assets/{tpl_path}。"
                f"請先進入荒野冒險後執行: python tools/template_helper.py --save {tpl_path}"
            )
            return "missing_template", msg, None

        timeout = float(cfg.get("backpack_icon_timeout_sec", 4.5))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, "wilderness_adventure_backpack_missing"
                )
            if tpl_path and not ctx.vision.has_template(tpl_path):
                msg = (
                    f"未偵測到右上方背包圖示，且尚未建立範本檔 assets/{tpl_path}。"
                    f"請擷取背包圖示範本: python tools/template_helper.py --save {tpl_path}"
                )
                return "missing_template", msg, None
            return (
                "not_found",
                "進入「荒野冒險」後未偵測到右上方的背包圖示。",
                None,
            )

        logger.info(
            "[wilderness_adventure] 找到右上方背包圖示 (method=%s, conf=%.2f, pos=%s)，點擊開啟...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(
                frame, "wilderness_adventure_backpack", [match]
            )
        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_backpack_click_min_sec", 0.65)),
            float(cfg.get("after_backpack_click_max_sec", 1.0)),
        )
        return "clicked", "已點擊背包圖示", match

    def _click_claim_button(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, str]:
        spec = self._claim_button_spec(cfg)
        timeout = float(cfg.get("claim_timeout_sec", 3.5))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "wilderness_adventure_claim_missing")
            return "not_found", "未找到「領取」按鈕"

        if bool(cfg.get("check_claim_saturation", True)):
            min_sat = float(cfg.get("claim_min_saturation", 50.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                return (
                    "disabled",
                    f"「領取」按鈕呈灰階不可點擊狀態 (sat={sat:.1f} < {min_sat:.1f})",
                )

        logger.info(
            "[wilderness_adventure] 點擊「領取」按鈕 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "wilderness_adventure_claim", [match])
        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("before_dismiss_min_sec", 0.75)),
            float(cfg.get("before_dismiss_max_sec", 1.1)),
        )
        return "clicked", "已點擊領取"

    def _dismiss_target_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "dismiss_reward_target",
            {
                "type": "ocr",
                "ocr_text": list(_DEFAULT_EXIT_ANYWHERE_TEXTS),
                "roi": [0.05, 0.10, 0.95, 1.0],
            },
        )

    def _click_blank_area(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[int, int]:
        """Click a randomized safe blank spot to leave the popup/reward overlay."""
        area = cfg.get("dismiss_random_area", [0.15, 0.78, 0.85, 0.94])
        rng = getattr(ctx.humanizer, "_rng", random)
        if isinstance(area, (list, tuple)) and len(area) == 4:
            x1, y1, x2, y2 = (float(v) for v in area)
            lo_x, hi_x = max(0.03, min(x1, x2)), min(0.97, max(x1, x2))
            lo_y, hi_y = max(0.03, min(y1, y2)), min(0.97, max(y1, y2))
            nx = rng.uniform(lo_x, hi_x)
            ny = rng.uniform(lo_y, hi_y)
            pos = ctx.click_normalized(nx, ny, jitter_px=8)
        else:
            pt = cfg.get("dismiss_point", [0.50, 0.88])
            pos = ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)

        ctx.humanizer.random_delay(
            float(cfg.get("after_dismiss_min_sec", 0.45)),
            float(cfg.get("after_dismiss_max_sec", 0.75)),
        )
        return pos

    def _dismiss_by_clicking_blank(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        *,
        force_initial_click: bool = True,
    ) -> int:
        """Click blank area to leave reward overlay and backpack modal until return button is visible."""
        max_clicks = max(1, int(cfg.get("max_dismiss_clicks", 3)))
        dismiss_spec = self._dismiss_target_spec(cfg)
        clicks = 0

        for attempt in range(1, max_clicks + 1):
            frame = ctx.grab()
            prompt_match = (
                ctx.find_target(frame, dismiss_spec) if dismiss_spec else None
            )
            return_visible = self._find_return_button(ctx, frame, cfg) is not None

            if attempt == 1 and force_initial_click:
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame,
                        f"wilderness_adventure_dismiss_{attempt}",
                        [prompt_match] if prompt_match else None,
                    )
                pos = self._click_blank_area(ctx, cfg)
                clicks += 1
                logger.info(
                    "[wilderness_adventure] 點擊空白處離開畫面 (第 %d 次, pos=%s)",
                    clicks,
                    pos,
                )
                continue

            if prompt_match is not None:
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, f"wilderness_adventure_dismiss_{attempt}", [prompt_match]
                    )
                pos = self._click_blank_area(ctx, cfg)
                clicks += 1
                logger.info(
                    "[wilderness_adventure] 偵測到「%s」，再次點擊空白處離開 (第 %d 次, pos=%s)",
                    prompt_match.label,
                    clicks,
                    pos,
                )
                continue

            if return_visible:
                break

            # Still covered by the backpack popup without top-left return button visible: tap blank again
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"wilderness_adventure_dismiss_{attempt}"
                )
            pos = self._click_blank_area(ctx, cfg)
            clicks += 1
            logger.info(
                "[wilderness_adventure] 尚未顯示左上方返回按鈕，點擊空白處離開彈窗 (第 %d 次, pos=%s)",
                clicks,
                pos,
            )

        return clicks

    def _return_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("return_buttons"):
            return list(cfg["return_buttons"])
        if cfg.get("return_button"):
            return [cfg["return_button"]]
        return [
            {
                "type": "template",
                "template": "wilderness_adventure/btn_return_town.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.78,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "fountain_of_life/btn_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.78,
                "check_color": True,
            },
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

    def _find_return_button(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> MatchResult | None:
        for spec in self._return_button_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                return match
        return None

    def _return_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        max_clicks = int(cfg.get("return_max_clicks", 2))
        wait_timeout = float(cfg.get("return_wait_timeout_sec", 2.0))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            frame = ctx.grab()
            deadline = time.monotonic() + timeout
            match: MatchResult | None = None
            while True:
                match = self._find_return_button(ctx, frame, cfg)
                if match is not None or time.monotonic() >= deadline:
                    break
                ctx.humanizer.sleep(0.25)
                frame = ctx.grab()

            if match is None:
                break

            logger.info(
                "[wilderness_adventure] 點選左上方按鈕返回城鎮主畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    frame, f"wilderness_adventure_return_town_{step}", [match]
                )
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning(
                "[wilderness_adventure] 未偵測到左上方返回按鈕（可能已在城鎮主畫面）。"
            )
        return clicked_any
