"""Pet Treasure Hunt (寵物尋寶) task plugin for Kingshot.

Flow:
1. Click the left-edge sidebar arrow (左側箭頭) unless the sidebar is already open.
2. Click the '日常' tab (日常).
3. Check whether '寵物尋寶' is present and NOT counting down; if ready, click to enter.
4. Check whether the '聯盟寶藏' icon has a red notification dot (紅點):
   - If YES: click '聯盟寶藏' -> click '全部領取' -> dismiss reward popup -> return to Pet Treasure page.
   - If NO: skip Alliance Treasure and proceed directly to remaining attempts check.
5. Check whether '今日剩餘尋寶次數' > 0 (using template-anchored precision OCR + full-ROI OCR fallback):
   - If > 0 (e.g., 5): click '快速尋寶'.
   - If 0 or unreadable: skip '快速尋寶' to avoid accidental clicks.
6. When done / nothing left to do, click the top-left back arrow (左上方左箭頭) to return to town.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import cv2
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
    "尋寶次數",
    "寻宝次数",
    "剩餘尋寶",
]
_FIRST_INT_RE = re.compile(r"(\d+)")
# Handles single-character OCR confusions in Traditional/Simplified Chinese
_FUZZY_COUNT_RE = re.compile(
    r"(?:今日)?[剩利][余涂除]?[寻导][宝实][次欢]?[数教]?\s*[:：]?\s*(\d+)"
)
_T2S_TABLE = str.maketrans(
    {
        "餘": "余",
        "尋": "寻",
        "寶": "宝",
        "數": "数",
        "領": "领",
        "聯": "联",
        "點": "点",
        "擊": "击",
    }
)


def _normalize_cn(text: str) -> str:
    """Normalize whitespace, case, and common Traditional/Simplified variants."""
    return re.sub(r"\s+", "", text).lower().translate(_T2S_TABLE)


@register_task("pet_treasure")
class PetTreasureTask(BaseTask):
    """自動執行寵物尋寶：左側箭頭 -> 日常 -> 寵物尋寶 -> 聯盟寶藏紅點領取 -> 判斷剩餘次數>0快速尋寶 -> 回主城。"""

    description = (
        "展開左側選單 -> 日常 -> 寵物尋寶 -> 判斷聯盟寶藏紅點並全部領取 -> 判斷剩餘次數快速尋寶 -> 返回主城"
    )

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

        # 4. Check '聯盟寶藏' icon red dot -> if present, open Alliance Treasure -> click '全部領取'
        alliance_info = self._try_alliance_treasure_claim(ctx, cfg)
        claimed_all = bool(alliance_info["claimed_all"])

        # 5. Check '今日剩餘尋寶次數' > 0 -> click '快速尋寶'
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

        # 6. Return to main town screen via top-left back arrow
        returned_to_town = False
        if cfg.get("return_to_town", True):
            returned_to_town = self._return_to_town(ctx, cfg)

        # Build concise summary notification
        actions: list[str] = []
        if claimed_all:
            actions.append("已領取聯盟寶藏(全部領取)")
        if quick_hunt_clicks > 0:
            actions.append(f"已執行快速尋寶({quick_hunt_clicks}次)")

        if actions:
            notice = f"寵物尋寶完成：{'、'.join(actions)}"
        elif remaining_count == 0:
            notice = "寵物尋寶無可領取聯盟寶藏且今日剩餘尋寶次數為 0，已返回主城"
        else:
            notice = "寵物尋寶目前無可執行項目，已返回主城"

        ctx.notifier.notify("寵物尋寶", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "alliance_treasure_found": alliance_info["found_icon"],
                "alliance_treasure_red_dot": alliance_info["has_red_dot"],
                "alliance_treasure_red_pixels": alliance_info["red_pixels"],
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

    def _compute_alliance_treasure_badge_box(
        self,
        frame: np.ndarray,
        match: MatchResult,
        cfg: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        """Compute the top-right red-dot region for the '聯盟寶藏' icon."""
        frame_h, frame_w = frame.shape[:2]
        if match.method == "ocr":
            # OCR matches the '聯盟寶藏' text directly below the circular chest icon.
            # Top-right red dot sits above the right half of the text box.
            expand = cfg.get(
                "alliance_treasure_badge_ratios_ocr",
                [0.50, -3.4, 1.20, -1.2],
            )
            x1 = match.x + int(round(float(expand[0]) * match.width))
            y1 = match.y + int(round(float(expand[1]) * match.height))
            x2 = match.x + int(round(float(expand[2]) * match.width))
            y2 = match.y + int(round(float(expand[3]) * match.height))
        else:
            # Template matches the blue/silver chest inside the circle; red dot sits at top-right rim.
            expand = cfg.get(
                "alliance_treasure_badge_ratios_template",
                [0.55, -0.35, 1.30, 0.35],
            )
            x1 = match.x + int(round(float(expand[0]) * match.width))
            y1 = match.y + int(round(float(expand[1]) * match.height))
            x2 = match.x + int(round(float(expand[2]) * match.width))
            y2 = match.y + int(round(float(expand[3]) * match.height))

        x1 = max(0, min(frame_w - 1, x1))
        y1 = max(0, min(frame_h - 1, y1))
        x2 = max(x1 + 1, min(frame_w, x2))
        y2 = max(y1 + 1, min(frame_h, y2))
        return (x1, y1, x2, y2)

    def _try_alliance_treasure_claim(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> dict[str, Any]:
        """Step 4: Check '聯盟寶藏' red dot; if present, click it and click '全部領取'."""
        icon_spec = cfg.get(
            "alliance_treasure_icon",
            {
                "type": "auto",
                "template": "pet_treasure/alliance_treasure_icon.png",
                "ocr_text": ["聯盟寶藏", "联盟宝藏"],
                "roi": [0.0, 0.05, 1.0, 0.95],
                "threshold": 0.78,
                "check_color": True,
                "scales": [0.94, 0.97, 1.0, 1.03, 1.06],
            },
        )
        timeout = float(cfg.get("alliance_treasure_timeout_sec", 2.0))
        icon_match, frame = ctx.wait_for_target(icon_spec, timeout_sec=timeout, poll_sec=0.3)

        if icon_match is None:
            logger.info("[pet_treasure] 未偵測到「聯盟寶藏」圖示，直接檢查剩餘尋寶次數。")
            return {
                "found_icon": False,
                "has_red_dot": False,
                "red_pixels": 0,
                "entered_alliance_treasure": False,
                "claimed_all": False,
            }

        badge_cfg = cfg.get("alliance_treasure_red_dot", {})
        min_px = int(badge_cfg.get("min_pixels", 20))
        min_sat = int(badge_cfg.get("min_saturation", 120))
        min_val = int(badge_cfg.get("min_value", 120))
        badge_box = self._compute_alliance_treasure_badge_box(frame, icon_match, cfg)
        has_red, red_count = ctx.vision.has_red_badge(
            frame,
            badge_box,
            min_pixels=min_px,
            min_saturation=min_sat,
            min_value=min_val,
        )

        if not has_red:
            logger.info(
                "[pet_treasure] 「聯盟寶藏」無紅點 (紅點像素=%d < %d)，略過領取，直接檢查剩餘尋寶次數。",
                red_count,
                min_px,
            )
            return {
                "found_icon": True,
                "has_red_dot": False,
                "red_pixels": red_count,
                "entered_alliance_treasure": False,
                "claimed_all": False,
            }

        logger.info(
            "[pet_treasure] 偵測到「聯盟寶藏」紅點 (method=%s, conf=%.2f, pos=%s, 紅點像素=%d >= %d)，點擊進入聯盟寶藏...",
            icon_match.method,
            icon_match.confidence,
            icon_match.center,
            red_count,
            min_px,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "pet_treasure_alliance_treasure", [icon_match])

        ctx.click_match(icon_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_alliance_click_min_sec", 0.75)),
            float(cfg.get("after_alliance_click_max_sec", 1.15)),
        )

        claimed_all = self._try_claim_all(ctx, cfg)
        self._return_from_alliance_treasure(ctx, cfg)

        return {
            "found_icon": True,
            "has_red_dot": True,
            "red_pixels": red_count,
            "entered_alliance_treasure": True,
            "claimed_all": claimed_all,
        }

    def _return_from_alliance_treasure(self, ctx: TaskContext, cfg: dict[str, Any]) -> None:
        """Close the Alliance Treasure overlay/sub-page to return to the Pet Treasure screen."""
        close_x_specs = cfg.get(
            "alliance_treasure_close_buttons",
            [
                {
                    "type": "template",
                    "template": "daily_quests/btn_close_x.png",
                    "roi": [0.65, 0.0, 1.0, 0.35],
                    "threshold": 0.78,
                    "check_color": True,
                },
                {
                    "type": "template",
                    "template": "pet_skill/btn_close_x.png",
                    "roi": [0.65, 0.0, 1.0, 0.35],
                    "threshold": 0.78,
                    "check_color": True,
                },
            ],
        )
        max_close_clicks = int(cfg.get("alliance_treasure_close_max_clicks", 2))
        for step in range(1, max_close_clicks + 1):
            frame = ctx.grab()
            closed_this_round = False
            for spec in close_x_specs:
                match = ctx.find_target(frame, spec)
                if match is not None:
                    logger.info(
                        "[pet_treasure] 點擊右上方 X 關閉聯盟寶藏視窗 (第 %d 次, conf=%.2f, pos=%s)",
                        step,
                        match.confidence,
                        match.center,
                    )
                    if ctx.debug_save:
                        ctx.vision.save_debug_frame(
                            frame, f"pet_treasure_alliance_close_{step}", [match]
                        )
                    ctx.click_match(match)
                    ctx.humanizer.random_delay(0.45, 0.75)
                    closed_this_round = True
                    break
            if not closed_this_round:
                break

        # If Alliance Treasure opened as a full sub-page (with a back arrow instead of X)
        # and we are NOT yet back on the Pet Treasure page, click back once.
        frame = ctx.grab()
        if self._is_in_pet_treasure_page(ctx, frame, cfg):
            return

        back_spec = cfg.get(
            "alliance_treasure_back_button",
            cfg.get(
                "back_button",
                {
                    "type": "template",
                    "template": "auto_decree/btn_back.png",
                    "roi": [0.0, 0.0, 0.50, 0.25],
                    "threshold": 0.78,
                    "check_color": True,
                },
            ),
        )
        back_match = ctx.find_target(frame, back_spec)
        if back_match is not None:
            logger.info(
                "[pet_treasure] 點擊左上方返回箭頭離開聯盟寶藏頁面 (conf=%.2f, pos=%s)",
                back_match.confidence,
                back_match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "pet_treasure_alliance_back", [back_match])
            ctx.click_match(back_match)
            ctx.humanizer.random_delay(0.45, 0.75)

    def _try_claim_all(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        claim_spec = cfg.get(
            "claim_all_button",
            {
                "type": "auto",
                "template": "pet_treasure/btn_claim_all.png",
                "ocr_text": ["全部領取", "全部领取", "一鍵領取", "一键领取"],
                "roi": [0.05, 0.20, 0.95, 0.98],
                "threshold": 0.78,
            },
        )
        timeout = float(cfg.get("claim_all_timeout_sec", 2.5))
        match, frame = ctx.wait_for_target(claim_spec, timeout_sec=timeout, poll_sec=0.3)
        if match is None:
            logger.info("[pet_treasure] 聯盟寶藏內未偵測到「全部領取」按鈕。")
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

        # Click anywhere neutral to exit the reward popup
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

    @staticmethod
    def _parse_remaining_from_texts(
        texts: list[MatchResult], norm_labels: list[str]
    ) -> tuple[int | None, str]:
        """Extract remaining attempts count from a list of OCR MatchResults."""
        if not texts:
            return None, ""

        # 1. Exact/substring match against normalized Traditional/Simplified labels
        label_box: MatchResult | None = None
        matched_kw = ""
        for item in texts:
            norm = _normalize_cn(item.label)
            for kw in norm_labels:
                if kw in norm:
                    label_box = item
                    matched_kw = kw
                    break
            if label_box is not None:
                break

        if label_box is not None:
            # 1a. Check if the number is inside the same OCR box after the keyword
            norm_text = _normalize_cn(label_box.label)
            idx = norm_text.find(matched_kw)
            tail = norm_text[idx + len(matched_kw) :] if idx >= 0 else norm_text
            m = _FIRST_INT_RE.search(tail)
            if m:
                return int(m.group(1)), label_box.label

            # 1b. Otherwise look for the closest numeric OCR box to the right on the same line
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
                    candidates.append(
                        (dx, int(num_m.group(1)), f"{label_box.label} {item.label}")
                    )

            if candidates:
                candidates.sort(key=lambda c: c[0])
                _, count_val, combined = candidates[0]
                return count_val, combined

        # 2. Fuzzy regex fallback for single-character Traditional/Simplified OCR typos
        for item in texts:
            norm = _normalize_cn(item.label)
            fm = _FUZZY_COUNT_RE.search(norm)
            if fm:
                return int(fm.group(1)), item.label

        return None, (label_box.label if label_box is not None else "")

    def _read_remaining_via_label_template(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        roi: ROI,
        norm_labels: list[str],
        cfg: dict[str, Any],
    ) -> tuple[int | None, str]:
        """Locate '今日剩餘尋寶次數：' via alpha-masked template and OCR the padded value strip."""
        label_spec = cfg.get(
            "remaining_count_label_template",
            {
                "template": "pet_treasure/label_remaining_count.png",
                "threshold": 0.75,
                "scales": [0.94, 0.97, 1.0, 1.03, 1.06],
            },
        )
        tpl_path = label_spec.get("template") if isinstance(label_spec, dict) else None
        if not tpl_path or not ctx.vision.has_template(tpl_path):
            return None, ""

        label_match = ctx.vision.find_template(
            frame=frame,
            template_path=tpl_path,
            roi=roi,
            threshold=label_spec.get("threshold", 0.75),
            check_color=False,
            scales=label_spec.get("scales"),
        )
        if label_match is None:
            return None, ""

        frame_h, frame_w = frame.shape[:2]
        pad = 24
        right_extra = max(56, int(round(label_match.width * 0.45)))
        x1 = max(0, label_match.x - 8)
        y1 = max(0, label_match.y - 8)
        x2 = min(frame_w, label_match.x + label_match.width + right_extra)
        y2 = min(frame_h, label_match.y + label_match.height + 8)
        strip = frame[y1:y2, x1:x2]
        if strip.size == 0:
            return None, ""

        # Padding prevents RapidOCR's text detector from dropping tight single-line crops
        padded = cv2.copyMakeBorder(strip, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        strip_texts = ctx.vision.scan_texts(padded)
        count_val, raw = self._parse_remaining_from_texts(strip_texts, norm_labels)
        if count_val is not None:
            return count_val, raw

        # Check any digit appearing in the right-hand portion of the padded strip
        right_threshold_x = pad + max(0, (label_match.x - x1) + int(label_match.width * 0.75))
        for item in strip_texts:
            if item.x + item.width >= right_threshold_x:
                m = _FIRST_INT_RE.search(item.label)
                if m:
                    return int(m.group(1)), item.label

        # Focused fallback: crop only the colon + number area immediately right of the label
        dx1 = max(0, label_match.x + label_match.width - 14)
        digit_crop = frame[y1:y2, dx1:x2]
        if digit_crop.size > 0:
            digit_padded = cv2.copyMakeBorder(
                digit_crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE
            )
            for item in ctx.vision.scan_texts(digit_padded):
                m = _FIRST_INT_RE.search(item.label)
                if m:
                    return int(m.group(1)), f"今日剩餘尋寶次數：{item.label}"

        return None, ""

    def _read_remaining_attempts(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[int | None, str]:
        """Parse '今日剩餘尋寶次數' via template-anchored OCR with full-ROI OCR fallback."""
        roi = ROI.from_list(cfg.get("remaining_count_roi", [0.0, 0.05, 1.0, 0.99]))
        norm_labels = [
            _normalize_cn(str(k))
            for k in cfg.get("remaining_count_labels", _DEFAULT_COUNT_LABELS)
        ]
        retries = max(1, int(cfg.get("remaining_count_retries", 2)))
        poll_sec = float(cfg.get("remaining_count_poll_sec", 0.3))
        last_raw = ""
        last_texts: list[str] = []

        for attempt in range(1, retries + 1):
            frame = ctx.grab()

            # Strategy 1: Template-anchored precision crop + padded OCR
            count_val, raw = self._read_remaining_via_label_template(
                ctx, frame, roi, norm_labels, cfg
            )
            if count_val is not None:
                return count_val, raw

            # Strategy 2: Full-ROI OCR with Traditional/Simplified normalization & split-box pairing
            texts = ctx.vision.scan_texts(frame, roi=roi)
            last_texts = [t.label for t in texts]
            count_val, raw = self._parse_remaining_from_texts(texts, norm_labels)
            if count_val is not None:
                return count_val, raw
            if raw:
                last_raw = raw

            if attempt < retries:
                ctx.humanizer.sleep(poll_sec)

        if last_texts:
            logger.debug(
                "[pet_treasure] OCR 掃描結果（未匹配剩餘次數）: %s",
                last_texts[:15],
            )
        return None, last_raw

    def _try_quick_hunt(self, ctx: TaskContext, cfg: dict[str, Any]) -> int:
        quick_spec = cfg.get(
            "quick_hunt_button",
            {
                "type": "auto",
                "template": "pet_treasure/btn_quick_hunt.png",
                "ocr_text": ["快速尋寶", "快速寻宝"],
                "roi": [0.02, 0.45, 0.98, 0.99],
                "threshold": 0.78,
                "check_color": True,
                "scales": [0.94, 0.97, 1.0, 1.03, 1.06],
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

