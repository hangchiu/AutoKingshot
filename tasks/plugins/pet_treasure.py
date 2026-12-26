"""Pet Treasure Hunt (寵物尋寶) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '寵物尋寶' is present and NOT counting down; if ready, click to enter.
4. If '全部領取' is available (and not grayed out), click '全部領取'.
5. Click anywhere neutral to dismiss the reward popup (點擊任意位置退出).
6. Check whether '今日剩餘尋寶次數' > 0; if so, click '快速尋寶'.
7. When done / nothing left to do, click the top-left back arrow (左上方左箭頭) to return to town.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, ROI, TaskReport

logger = logging.getLogger(__name__)

_DEFAULT_COUNT_LABELS: list[str] = [
    "今日剩餘尋寶次數",
    "剩餘尋寶次數",
    "今日剩餘次數",
    "今日剩余寻宝次数",
    "剩余寻宝次数",
    "剩餘尋寶",
]
_FIRST_INT_RE = re.compile(r"(\d+)")


@register_task("pet_treasure")
class PetTreasureTask(BaseTask):
    """自動執行寵物尋寶：左側箭頭 -> 日常 -> 寵物尋寶 -> 全部領取 -> 退出 -> 判斷次數>0快速尋寶 -> 回主城。"""

    description = "展開左側選單 -> 日常 -> 寵物尋寶 -> 全部領取 -> 判斷剩餘次數快速尋寶 -> 返回主城"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # Fast path: if already inside the Pet Treasure page, skip sidebar navigation
        already_in_page = self._is_in_pet_treasure_page(ctx, ctx.grab(), cfg)

        if not already_in_page:
            # 1. Open left sidebar via '左側箭頭' (skip if '日常' tab is already visible)
            daily_match, frame = self._open_sidebar_and_find_daily(ctx, cfg)
            if daily_match is None:
                msg = (
                    "找不到左側箭頭或無法展開側邊欄顯示「日常」分頁。"
                    "請確認目前在主城畫面，並檢查 assets/online_reward/left_arrow.png 與 tab_daily.png。"
                )
                logger.error("[pet_treasure] %s", msg)
                return TaskReport(
                    task_name=self.name,
                    success=False,
                    summary=msg,
                    details={"step": "open_sidebar"},
                )

            # 2. Click '日常' tab
            logger.info(
                "[pet_treasure] 找到「日常」分頁 (method=%s, conf=%.2f, pos=%s)，點擊切換...",
                daily_match.method,
                daily_match.confidence,
                daily_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "pet_treasure_tab_daily", [daily_match])
            ctx.click_match(daily_match)
            ctx.humanizer.random_delay(0.55, 0.9)

            # 3. Check if '寵物尋寶' exists and is NOT counting down
            item_spec = cfg.get(
                "pet_treasure_item",
                {
                    "type": "auto",
                    "template": "pet_treasure/btn_pet_treasure.png",
                    "ocr_text": ["寵物尋寶", "宠物寻宝"],
                    "roi": [0.0, 0.18, 0.75, 0.88],
                    "threshold": 0.78,
                },
            )
            find_timeout = float(cfg.get("item_find_timeout_sec", 2.5))
            item_match, frame = ctx.wait_for_target(
                item_spec, timeout_sec=find_timeout, poll_sec=0.3
            )

            if item_match is None:
                self._dismiss_sidebar_if_configured(ctx, cfg)
                notice = "目前日常清單中無可點擊的「寵物尋寶」項目"
                ctx.notifier.notify("寵物尋寶", notice)
                return TaskReport(
                    task_name=self.name,
                    success=True,
                    summary=notice,
                    details={"entered_page": False, "reason": "not_found"},
                    notifications=[notice],
                )

            if bool(cfg.get("check_countdown_before_click", True)):
                is_cd, reason = self._is_item_counting_down(ctx, frame, item_match, cfg)
                if is_cd:
                    logger.info("[pet_treasure] 「寵物尋寶」倒數中，跳過（%s）", reason)
                    self._dismiss_sidebar_if_configured(ctx, cfg)
                    notice = f"寵物尋寶仍在倒數中（{reason}），暫無可操作項目"
                    ctx.notifier.notify("寵物尋寶", notice)
                    return TaskReport(
                        task_name=self.name,
                        success=True,
                        summary=notice,
                        details={"entered_page": False, "reason": reason},
                        notifications=[notice],
                    )

            logger.info(
                "[pet_treasure] 找到「寵物尋寶」 (method=%s, conf=%.2f, pos=%s)，點擊進入...",
                item_match.method,
                item_match.confidence,
                item_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "pet_treasure_item", [item_match])
            ctx.click_match(item_match)
            ctx.humanizer.random_delay(
                float(cfg.get("after_enter_min_sec", 0.8)),
                float(cfg.get("after_enter_max_sec", 1.2)),
            )

        # 4 & 5. Click '全部領取' (if active) -> click anywhere neutral to dismiss reward screen
        claimed_all = self._try_claim_all(ctx, cfg)

        # 6. Check '今日剩餘尋寶次數' > 0 -> click '快速尋寶'
        remaining_count, count_raw = self._read_remaining_attempts(ctx, cfg)
        quick_hunt_clicks = 0
        if remaining_count is not None:
            logger.info(
                "[pet_treasure] 偵測到今日剩餘尋寶次數 = %d（原始文字: '%s'）",
                remaining_count,
                count_raw,
            )
            if remaining_count > 0:
                quick_hunt_clicks = self._try_quick_hunt(ctx, cfg)
            else:
                logger.info("[pet_treasure] 今日剩餘尋寶次數為 0，略過「快速尋寶」。")
        else:
            logger.warning(
                "[pet_treasure] 未能透過 OCR 辨識「今日剩餘尋寶次數」，略過「快速尋寶」以避免誤點。"
            )

        # 7. Return to main town screen via top-left back arrow
        returned_to_town = False
        if cfg.get("return_to_town", True):
            returned_to_town = self._return_to_town(ctx, cfg)

        # Build concise summary notification
        actions: list[str] = []
        if claimed_all:
            actions.append("已點擊全部領取")
        if quick_hunt_clicks > 0:
            actions.append(f"已執行快速尋寶({quick_hunt_clicks}次)")

        if actions:
            notice = f"寵物尋寶完成：{'、'.join(actions)}"
        elif remaining_count == 0:
            notice = "寵物尋寶無可領取獎勵且今日剩餘尋寶次數為 0，已返回主城"
        else:
            notice = "寵物尋寶目前無可執行項目，已返回主城"

        ctx.notifier.notify("寵物尋寶", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "claimed_all": claimed_all,
                "remaining_attempts": remaining_count,
                "quick_hunt_clicks": quick_hunt_clicks,
                "returned_to_town": returned_to_town,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _is_in_pet_treasure_page(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        marker_spec = cfg.get("page_marker")
        if marker_spec and ctx.find_target(frame, marker_spec) is not None:
            logger.info("[pet_treasure] 目前已在寵物尋寶頁面內。")
            return True
        return False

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
        frame = ctx.grab()
        existing_daily = ctx.find_target(frame, daily_spec)
        if existing_daily is not None:
            logger.info("[pet_treasure] 左側選單已展開，直接點擊「日常」。")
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
                    "[pet_treasure] 第 %d/%d 次搜尋左側箭頭未找到。", attempt, retries
                )
                continue

            logger.info(
                "[pet_treasure] 找到左側箭頭 (conf=%.2f, pos=%s)，點擊展開...",
                arrow_match.confidence,
                arrow_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "pet_treasure_left_arrow", [arrow_match])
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

    def _try_claim_all(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        claim_spec = cfg.get(
            "claim_all_button",
            {
                "type": "auto",
                "template": "pet_treasure/btn_claim_all.png",
                "ocr_text": ["全部領取", "全部领取", "一鍵領取", "一键领取"],
                "roi": [0.05, 0.60, 0.95, 0.98],
                "threshold": 0.78,
            },
        )
        timeout = float(cfg.get("claim_all_timeout_sec", 2.0))
        match, frame = ctx.wait_for_target(claim_spec, timeout_sec=timeout, poll_sec=0.3)
        if match is None:
            logger.info("[pet_treasure] 未偵測到「全部領取」按鈕，直接檢查剩餘尋寶次數。")
            return False

        # Guard against clicking a grayed-out/disabled '全部領取' button
        if bool(cfg.get("check_claim_all_saturation", True)):
            min_sat = float(cfg.get("claim_all_min_saturation", 42.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                logger.info(
                    "[pet_treasure] 「全部領取」按鈕呈灰階不可點擊狀態 (sat=%.1f < %.1f)，略過。",
                    sat,
                    min_sat,
                )
                return False

        logger.info(
            "[pet_treasure] 點擊「全部領取」 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "pet_treasure_claim_all", [match])
        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("before_dismiss_min_sec", 0.85)),
            float(cfg.get("before_dismiss_max_sec", 1.2)),
        )

        # Step 5: Click anywhere neutral to exit the reward popup
        self._dismiss_reward_popup(ctx, cfg)
        return True

    def _dismiss_reward_popup(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match, frame = ctx.wait_for_target(dismiss_spec, timeout_sec=1.2, poll_sec=0.25)
            if match is not None:
                logger.info("[pet_treasure] 偵測到獎勵退出提示，點擊退出領取畫面...")
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, "pet_treasure_dismiss", [match])
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.45, 0.75)
                return

        pt = cfg.get("dismiss_point", [0.50, 0.88])
        logger.info("[pet_treasure] 點擊空白處 (%s) 退出領取畫面...", pt)
        ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
        ctx.humanizer.random_delay(0.45, 0.75)

    def _read_remaining_attempts(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[int | None, str]:
        """Parse '今日剩餘尋寶次數' via OCR (handles both single-box and split-box layouts)."""
        frame = ctx.grab()
        roi = ROI.from_list(cfg.get("remaining_count_roi", [0.02, 0.15, 0.98, 0.96]))
        labels = [
            re.sub(r"\s+", "", str(k)).lower()
            for k in cfg.get("remaining_count_labels", _DEFAULT_COUNT_LABELS)
        ]

        texts = ctx.vision.scan_texts(frame, roi=roi)
        if not texts:
            return None, ""

        # 1. Find the OCR box matching '今日剩餘尋寶次數' (or alias)
        label_box: MatchResult | None = None
        matched_kw = ""
        for item in texts:
            norm = re.sub(r"\s+", "", item.label).lower()
            for kw in labels:
                if kw in norm:
                    label_box = item
                    matched_kw = kw
                    break
            if label_box is not None:
                break

        if label_box is None:
            return None, ""

        # 2. Check if the number is inside the same OCR box after the keyword
        norm_text = re.sub(r"\s+", "", label_box.label).lower()
        idx = norm_text.find(matched_kw)
        tail = norm_text[idx + len(matched_kw) :] if idx >= 0 else norm_text
        m = _FIRST_INT_RE.search(tail)
        if m:
            return int(m.group(1)), label_box.label

        # 3. Otherwise look for the closest numeric OCR box to the right on the same line
        label_cy = label_box.y + label_box.height / 2.0
        max_dy = max(24.0, label_box.height * 1.6)
        candidates: list[tuple[float, int, str]] = []
        for item in texts:
            if item is label_box:
                continue
            item_cy = item.y + item.height / 2.0
            if abs(item_cy - label_cy) > max_dy:
                continue
            if item.x + item.width < label_box.x:
                continue
            num_m = _FIRST_INT_RE.search(item.label)
            if num_m:
                dx = max(0.0, float(item.x - (label_box.x + label_box.width)))
                candidates.append((dx, int(num_m.group(1)), f"{label_box.label} {item.label}"))

        if candidates:
            candidates.sort(key=lambda c: c[0])
            _, count_val, combined = candidates[0]
            return count_val, combined

        return None, label_box.label

    def _try_quick_hunt(self, ctx: TaskContext, cfg: dict[str, Any]) -> int:
        quick_spec = cfg.get(
            "quick_hunt_button",
            {
                "type": "auto",
                "template": "pet_treasure/btn_quick_hunt.png",
                "ocr_text": ["快速尋寶", "快速寻宝"],
                "roi": [0.05, 0.60, 0.95, 0.98],
                "threshold": 0.78,
            },
        )
        max_clicks = int(cfg.get("quick_hunt_max_clicks", 1))
        timeout = float(cfg.get("quick_hunt_timeout_sec", 2.5))
        clicks = 0

        for step in range(1, max_clicks + 1):
            match, frame = ctx.wait_for_target(quick_spec, timeout_sec=timeout, poll_sec=0.3)
            if match is None:
                if step == 1:
                    logger.warning("[pet_treasure] 剩餘次數 > 0，但未偵測到「快速尋寶」按鈕。")
                break

            if bool(cfg.get("check_quick_hunt_saturation", True)):
                min_sat = float(cfg.get("quick_hunt_min_saturation", 42.0))
                sat = ctx.vision.compute_region_saturation(frame, match.box)
                if sat < min_sat:
                    logger.info(
                        "[pet_treasure] 「快速尋寶」按鈕呈灰階不可點擊狀態 (sat=%.1f < %.1f)，略過。",
                        sat,
                        min_sat,
                    )
                    break

            logger.info(
                "[pet_treasure] 點擊「快速尋寶」 (第 %d 次, method=%s, conf=%.2f, pos=%s)...",
                step,
                match.method,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"pet_treasure_quick_hunt_{step}", [match])
            ctx.click_match(match)
            clicks += 1
            ctx.humanizer.random_delay(0.65, 1.0)

            # Optional secondary confirmation popup (if enabled in YAML)
            confirm_spec = cfg.get("quick_hunt_confirm_button")
            if confirm_spec:
                confirm_match, _ = ctx.wait_for_target(
                    confirm_spec, timeout_sec=1.2, poll_sec=0.25
                )
                if confirm_match is not None:
                    logger.info("[pet_treasure] 偵測到快速尋寶確認鈕，點擊確認...")
                    ctx.click_match(confirm_match)
                    ctx.humanizer.random_delay(0.5, 0.8)

            # If configured for multiple clicks, re-check remaining count before next click
            if step < max_clicks:
                rem, _ = self._read_remaining_attempts(ctx, cfg)
                if rem is None or rem <= 0:
                    break

        return clicks

    def _return_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        back_spec = cfg.get(
            "back_button",
            {
                "type": "template",
                "template": "auto_decree/btn_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
                "threshold": 0.78,
                "check_color": True,
            },
        )
        max_clicks = int(cfg.get("back_max_clicks", 2))
        wait_timeout = float(cfg.get("back_wait_timeout_sec", 1.5))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            match, frame = ctx.wait_for_target(back_spec, timeout_sec=timeout, poll_sec=0.25)
            if match is None:
                break

            logger.info(
                "[pet_treasure] 點擊左上方左箭頭返回城鎮主畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"pet_treasure_back_to_town_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[pet_treasure] 未偵測到左上方左箭頭（可能已在主城鎮畫面）。")
        return clicked_any

    def _dismiss_sidebar_if_configured(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        if not cfg.get("collapse_sidebar_if_none", True):
            return
        pt = cfg.get("sidebar_collapse_point", [0.85, 0.50])
        logger.info("[pet_treasure] 點擊右側空白處收合左側選單。")
        ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=10)
        ctx.humanizer.random_delay(0.3, 0.5)
