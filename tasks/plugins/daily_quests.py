"""Daily Quests (領取每日任務) task plugin for Kingshot.

Flow:
1. Click the quest scroll icon (卷軸圖示) on the town screen to open Daily Quests.
2. Check for '全部領取' or exact '領取' button (skipping '已領取' and grayed-out buttons) and click.
3. Click anywhere randomly to dismiss the reward popup / '點擊任意處退出' overlay, looping if more remain.
4. Click the top-right 'X' button (右上方 X) to return to the main town screen.
   Throughout all steps, if '點擊任意處退出' (or equivalent exit prompt) is detected,
   click a randomized safe point anywhere on screen to dismiss it.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import cv2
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
    "点击任意处退出",
    "点击任意处",
    "任意处退出",
    "点击空白处退出",
    "点击空白处继续",
    "点击空白处",
    "点击屏幕",
]

_DEFAULT_DISMISS_REWARD_TEXTS: list[str] = [
    *_DEFAULT_EXIT_ANYWHERE_TEXTS,
    "獲得獎勵",
    "获得奖励",
]


@register_task("daily_quests")
class DailyQuestsTask(BaseTask):
    """自動領取每日任務：卷軸圖示 -> 全部領取 / 領取 -> 偵測「點擊任意處退出」隨意點擊退出 -> 點右上方 X 回主城。"""

    description = "點選卷軸圖示 -> 判斷並點選「全部領取」或「領取」-> 偵測「點擊任意處退出」即隨意點擊退出 -> 點右上方 X 回主城"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open Daily Quests dialog by clicking the scroll icon (skip if already open)
        opened, frame, dismissed_count = self._ensure_dialog_open(ctx, cfg)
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
                details={"opened": False, "dismissed_popups": dismissed_count},
            )

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "daily_quests_opened")

        # 2 & 3. Claim all / claim available rewards and dismiss reward popup(s)
        claimed_actions: list[str] = []
        max_rounds = int(cfg.get("max_claim_rounds", 6))

        for round_idx in range(1, max_rounds + 1):
            ctx.humanizer.check_stop()
            # If '點擊任意處退出' is currently on screen, click anywhere randomly to exit first
            extra_dismissed, frame = self._dismiss_exit_prompts(ctx, cfg)
            dismissed_count += extra_dismissed

            action_label, match, frame = self._find_claimable_button(
                ctx, cfg, frame=frame
            )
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

            # Step 3: Dismiss reward popup / '點擊任意處退出' if shown (looping for chained popups)
            dismissed_count += self._dismiss_reward_popup_if_present(ctx, cfg)

        # 4. Click top-right 'X' to return to the main town screen
        closed, close_dismissed = self._close_to_town(ctx, cfg)
        dismissed_count += close_dismissed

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
                "dismissed_popups": dismissed_count,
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
                "roi": [0.60, 0.0, 1.0, 0.60],
                "threshold": 0.76,
                "check_color": True,
                "scales": [1.0, 0.96, 1.04, 0.92, 1.08],
            },
        )

    def _dialog_title_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        custom = cfg.get("dialog_titles")
        if custom:
            return list(custom)
        return [
            {
                "type": "template",
                "template": "daily_quests/title_daily_quests.png",
                "roi": [0.15, 0.0, 0.85, 0.60],
                "threshold": 0.78,
                "check_color": True,
                "scales": [1.0, 0.96, 1.04, 0.92, 1.08],
            },
            {
                "type": "template",
                "template": "daily_quests/title_growth_quests.png",
                "roi": [0.15, 0.0, 0.85, 0.60],
                "threshold": 0.78,
                "check_color": True,
                "scales": [1.0, 0.96, 1.04, 0.92, 1.08],
            },
        ]

    def _find_dialog_title(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
        *,
        allow_ocr: bool = False,
    ) -> MatchResult | None:
        """Locate the '每日任務' or '成長任務' header title."""
        for spec in self._dialog_title_specs(cfg):
            match = ctx.find_target(frame, spec)
            if match is not None:
                return match

        if allow_ocr:
            ocr_spec = {
                "type": "ocr",
                "ocr_text": ["每日任務", "成長任務", "每日任务", "成长任务"],
                "roi": [0.15, 0.0, 0.85, 0.60],
            }
            return ctx.find_target(frame, ocr_spec)

        return None

    @staticmethod
    def _patch_mean_value(
        frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> float:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 2]))

    def _find_close_button_for_title(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        title_match: MatchResult,
        cfg: dict[str, Any],
        *,
        allow_geometry_fallback: bool = True,
    ) -> MatchResult | None:
        """Find the close 'X' on the right side of the matched '每日任務'/'成長任務' title."""
        frame_h, frame_w = frame.shape[:2]
        rx1 = min(0.95, max(0.0, (title_match.x + title_match.width) / float(frame_w)))
        half_h = max(44.0 * (frame_h / 1080.0), title_match.height * 1.6)
        ry1 = max(0.0, (title_match.center[1] - half_h) / float(frame_h))
        ry2 = min(1.0, (title_match.center[1] + half_h) / float(frame_h))
        right_roi = [rx1, ry1, 1.0, ry2]

        base_spec = dict(self._close_button_spec(cfg))
        base_spec["roi"] = right_roi
        match = ctx.find_target(frame, base_spec)
        if match is not None:
            return match

        if not allow_geometry_fallback:
            return None

        # Relax color check slightly on the exact right-side header band if the patch isn't dimmed
        relaxed_spec = dict(base_spec)
        relaxed_spec["check_color"] = False
        relaxed_spec["threshold"] = max(0.80, float(base_spec.get("threshold", 0.76)))
        relaxed = ctx.find_target(frame, relaxed_spec)
        if relaxed is not None and self._patch_mean_value(frame, relaxed.box) >= 80.0:
            return relaxed

        # Geometry-anchored fallback relative to '每日任務' / '成長任務' header center
        offset = cfg.get("close_title_offset", [0.4243, 0.0019])
        dx = float(offset[0]) * frame_w
        dy = float(offset[1]) * frame_h
        box_w = max(24, int(round(33 * frame_w / 608.0)))
        box_h = max(24, int(round(34 * frame_h / 1080.0)))
        min_cx = min(
            frame_w - box_w // 2 - 2,
            title_match.x + title_match.width + box_w // 2 + 8,
        )
        cx = int(round(title_match.center[0] + dx))
        cy = int(round(title_match.center[1] + dy))
        cx = max(min_cx, min(frame_w - box_w // 2 - 2, cx))
        cy = max(box_h // 2 + 2, min(frame_h - box_h // 2 - 2, cy))
        x1 = max(0, cx - box_w // 2)
        y1 = max(0, cy - box_h // 2)

        if self._patch_mean_value(frame, (x1, y1, x1 + box_w, y1 + box_h)) >= 90.0:
            return MatchResult(
                x=x1,
                y=y1,
                width=box_w,
                height=box_h,
                confidence=min(title_match.confidence, 0.85),
                label=f"{title_match.label}->close_x",
                method="title_anchor",
            )
        return None

    def _find_close_button(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
        *,
        allow_ocr_fallback: bool = True,
    ) -> MatchResult | None:
        """Locate the close 'X' button, preferring the X to the right of '每日任務'/'成長任務'."""
        # 1. Anchor to '每日任務' / '成長任務' title template so we pick the exact header X
        title_match = self._find_dialog_title(ctx, frame, cfg, allow_ocr=False)
        if title_match is not None:
            anchored = self._find_close_button_for_title(
                ctx,
                frame,
                title_match,
                cfg,
                allow_geometry_fallback=allow_ocr_fallback,
            )
            if anchored is not None:
                return anchored

        # 2. Direct close 'X' template search across the expanded upper/mid-right ROI
        direct = ctx.find_target(frame, self._close_button_spec(cfg))
        if direct is not None:
            return direct

        # 3. OCR fallback for '每日任務' / '成長任務' title + right-side X anchor
        if allow_ocr_fallback:
            ocr_title = self._find_dialog_title(ctx, frame, cfg, allow_ocr=True)
            if ocr_title is not None:
                return self._find_close_button_for_title(
                    ctx, frame, ocr_title, cfg, allow_geometry_fallback=True
                )

        return None

    def _wait_for_close_button(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        timeout_sec: float,
        poll_sec: float = 0.25,
    ) -> tuple[MatchResult | None, np.ndarray]:
        deadline = time.monotonic() + timeout_sec
        frame = ctx.grab()
        while True:
            match = self._find_close_button(ctx, frame, cfg, allow_ocr_fallback=True)
            if match is not None:
                return match, frame
            if time.monotonic() >= deadline:
                return None, frame
            ctx.humanizer.sleep(poll_sec)
            frame = ctx.grab()

    def _exit_anywhere_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "exit_anywhere_target",
            {
                "type": "ocr",
                "ocr_text": list(_DEFAULT_EXIT_ANYWHERE_TEXTS),
                "roi": [0.05, 0.10, 0.95, 1.0],
            },
        )

    def _dismiss_reward_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "dismiss_reward_target",
            {
                "type": "ocr",
                "ocr_text": list(_DEFAULT_DISMISS_REWARD_TEXTS),
                "roi": [0.05, 0.10, 0.95, 1.0],
            },
        )

    def _find_exit_prompt(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
        *,
        include_reward_keywords: bool = False,
    ) -> MatchResult | None:
        if not include_reward_keywords:
            spec = self._exit_anywhere_spec(cfg)
            return ctx.find_target(frame, spec) if spec else None

        reward_spec = self._dismiss_reward_spec(cfg)
        exit_spec = self._exit_anywhere_spec(cfg)

        # Merge extra exit keywords into a single OCR spec when both share OCR type & ROI
        if (
            reward_spec
            and exit_spec
            and reward_spec.get("type", "ocr") == "ocr"
            and exit_spec.get("type", "ocr") == "ocr"
            and reward_spec.get("roi") == exit_spec.get("roi")
        ):
            r_texts = reward_spec.get("ocr_text") or []
            e_texts = exit_spec.get("ocr_text") or []
            r_list = [r_texts] if isinstance(r_texts, str) else list(r_texts)
            e_list = [e_texts] if isinstance(e_texts, str) else list(e_texts)
            merged_texts = list(dict.fromkeys([*e_list, *r_list]))
            merged_spec = dict(reward_spec)
            merged_spec["ocr_text"] = merged_texts
            return ctx.find_target(frame, merged_spec)

        if reward_spec:
            match = ctx.find_target(frame, reward_spec)
            if match is not None:
                return match
        if exit_spec and exit_spec != reward_spec:
            return ctx.find_target(frame, exit_spec)
        return None

    def _click_anywhere_to_exit(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[int, int]:
        """Click a randomized safe spot on screen to exit a tap-anywhere overlay."""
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

    def _dismiss_exit_prompts(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        frame: np.ndarray | None = None,
        *,
        include_reward_keywords: bool = False,
        debug_prefix: str = "daily_quests_exit_anywhere",
    ) -> tuple[int, np.ndarray]:
        """Whenever '點擊任意處退出' is detected, click anywhere randomly until gone."""
        max_clicks = max(1, int(cfg.get("max_dismiss_clicks", 5)))
        cur_frame = ctx.grab() if frame is None else frame
        dismissed = 0

        for attempt in range(1, max_clicks + 1):
            match = self._find_exit_prompt(
                ctx,
                cur_frame,
                cfg,
                include_reward_keywords=include_reward_keywords,
            )
            if match is None:
                break

            if ctx.debug_save:
                ctx.vision.save_debug_frame(
                    cur_frame, f"{debug_prefix}_{attempt}", [match]
                )
            pos = self._click_anywhere_to_exit(ctx, cfg)
            dismissed += 1
            logger.info(
                "[daily_quests] 偵測到「%s」(conf=%.2f)，隨意點擊 %s 退出（第 %d 次）...",
                match.label,
                match.confidence,
                pos,
                dismissed,
            )
            cur_frame = ctx.grab()

        return dismissed, cur_frame

    def _is_dialog_open(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        if self._find_dialog_title(ctx, frame, cfg, allow_ocr=False) is not None:
            return True
        if self._find_close_button(ctx, frame, cfg, allow_ocr_fallback=False) is not None:
            return True
        marker_spec = cfg.get("dialog_marker")
        if marker_spec and ctx.find_target(frame, marker_spec) is not None:
            return True
        return False

    def _ensure_dialog_open(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[bool, np.ndarray, int]:
        dismissed_total = 0
        frame = ctx.grab()
        if self._is_dialog_open(ctx, frame, cfg):
            logger.info("[daily_quests] 每日任務視窗已開啟。")
            return True, frame, dismissed_total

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
        # If neither the dialog nor scroll icon is visible, check whether a
        # '點擊任意處退出' overlay is blocking the screen and dismiss it first.
        if ctx.find_target(frame, scroll_spec) is None:
            count, frame = self._dismiss_exit_prompts(ctx, cfg, frame=frame)
            dismissed_total += count
            if count > 0 and self._is_dialog_open(ctx, frame, cfg):
                logger.info("[daily_quests] 退出提示畫面後，每日任務視窗已開啟。")
                return True, frame, dismissed_total

        retries = int(cfg.get("scroll_click_retries", 2))
        open_timeout = float(cfg.get("dialog_open_timeout_sec", 4.0))

        for attempt in range(1, retries + 1):
            match, frame = ctx.wait_for_target(scroll_spec, timeout_sec=2.5, poll_sec=0.3)
            if match is None:
                count, frame = self._dismiss_exit_prompts(ctx, cfg, frame=frame)
                dismissed_total += count
                if count > 0:
                    if self._is_dialog_open(ctx, frame, cfg):
                        return True, frame, dismissed_total
                    match = ctx.find_target(frame, scroll_spec)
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
                    return True, frame, dismissed_total
                count, frame = self._dismiss_exit_prompts(ctx, cfg, frame=frame)
                dismissed_total += count
                if count > 0 and self._is_dialog_open(ctx, frame, cfg):
                    logger.info("[daily_quests] 退出提示畫面後，已開啟每日任務視窗。")
                    return True, frame, dismissed_total
                ctx.humanizer.sleep(poll)
                waited += poll

        return False, frame, dismissed_total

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
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        frame: np.ndarray | None = None,
    ) -> tuple[str, MatchResult | None, np.ndarray]:
        """Prefer '全部領取' first, then exact '領取' (never matching '已領取')."""
        cur_frame = ctx.grab() if frame is None else frame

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
        m_all = ctx.find_target(cur_frame, claim_all_spec)
        if m_all is not None and self._is_button_active(ctx, cur_frame, m_all, cfg):
            return "全部領取", m_all, cur_frame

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
        m_single = ctx.find_target(cur_frame, claim_single_spec)
        if m_single is not None and self._is_button_active(ctx, cur_frame, m_single, cfg):
            return "領取", m_single, cur_frame

        return "", None, cur_frame

    def _dismiss_reward_popup_if_present(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> int:
        max_clicks = max(1, int(cfg.get("max_dismiss_clicks", 5)))
        always_dismiss = bool(cfg.get("always_dismiss_after_claim", False))
        dismissed = 0

        for attempt in range(1, max_clicks + 1):
            frame = ctx.grab()

            # 1. Explicit '點擊任意處退出' or reward popup prompt detected via OCR
            match = self._find_exit_prompt(
                ctx, frame, cfg, include_reward_keywords=True
            )
            if match is not None:
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, f"daily_quests_dismiss_{attempt}", [match]
                    )
                pos = self._click_anywhere_to_exit(ctx, cfg)
                dismissed += 1
                logger.info(
                    "[daily_quests] 偵測到「%s」，隨意點擊 %s 退出領取獎勵畫面（第 %d 次）...",
                    match.label,
                    pos,
                    dismissed,
                )
                continue

            # 2. If top-right 'X' is covered/dimmed by the reward overlay (or always_dismiss on first pass),
            #    click anywhere randomly in the safe area to exit the reward screen
            close_visible = (
                self._find_close_button(ctx, frame, cfg, allow_ocr_fallback=False)
                is not None
            )
            if not close_visible or (attempt == 1 and always_dismiss):
                pos = self._click_anywhere_to_exit(ctx, cfg)
                dismissed += 1
                logger.info(
                    "[daily_quests] 偵測到獎勵遮罩蓋住右上方 X，隨意點擊 %s 退出（第 %d 次）...",
                    pos,
                    dismissed,
                )
                continue

            break

        return dismissed

    def _close_to_town(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[bool, int]:
        max_clicks = int(cfg.get("close_max_clicks", 2))
        wait_timeout = float(cfg.get("close_wait_timeout_sec", 1.5))
        clicked_any = False
        dismissed_total = 0

        # Dismiss any lingering '點擊任意處退出' overlay before looking for 'X'
        count, _ = self._dismiss_exit_prompts(ctx, cfg)
        dismissed_total += count

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            match, frame = self._wait_for_close_button(
                ctx, cfg, timeout_sec=timeout, poll_sec=0.25
            )
            if match is None:
                count, frame = self._dismiss_exit_prompts(ctx, cfg, frame=frame)
                dismissed_total += count
                if count > 0:
                    match, frame = self._wait_for_close_button(
                        ctx, cfg, timeout_sec=wait_timeout, poll_sec=0.25
                    )
                if match is None:
                    break

            logger.info(
                "[daily_quests] 點擊標題右側 X 返回城鎮主畫面 (第 %d 次, method=%s, conf=%.2f, pos=%s)",
                step,
                match.method,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"daily_quests_close_x_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[daily_quests] 未偵測到每日任務／成長任務右側 X（可能已返回城鎮主畫面）。")
        return clicked_any, dismissed_total
