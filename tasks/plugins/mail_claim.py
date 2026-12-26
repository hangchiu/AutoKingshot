"""Mail Claim (信件領取) task plugin for Kingshot.

Flow:
1. Click the Mail icon (信件) on the main town screen to open the Mailbox.
2. Check each of the 5 mail category tabs in order: 戰爭, 聯盟, 系統, 報告, 最愛.
   - For each tab, check whether an unread badge / unread count is present
     (via HSV red badge detection and/or OCR unread digit detection).
   - If unread is present: click the tab ONCE -> click '一併已讀與領取' ONCE ->
     dismiss reward popup if shown -> immediately move on to the next tab
     (never looping endlessly even if some unclaimable/unread mails remain).
3. After checking all 5 tabs, click top-right 'X' to return to the main town screen.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, ROI, TaskReport

logger = logging.getLogger(__name__)

_POSITIVE_INT_RE = re.compile(r"([1-9]\d*)")

DEFAULT_MAIL_TABS: list[dict[str, Any]] = [
    {"id": "war", "name": "戰爭", "ocr_text": ["戰爭", "战争"]},
    {"id": "alliance", "name": "聯盟", "ocr_text": ["聯盟", "联盟"]},
    {"id": "system", "name": "系統", "ocr_text": ["系統", "系统"]},
    {"id": "report", "name": "報告", "ocr_text": ["報告", "报告"]},
    {"id": "favorite", "name": "最愛", "ocr_text": ["最愛", "最爱", "收藏"]},
]


@register_task("mail_claim")
class MailClaimTask(BaseTask):
    """自動信件領取：點擊信件 -> 依序檢查戰爭/聯盟/系統/報告/最愛未讀並一併已讀與領取 -> 點右上 X 回主城。"""

    description = "點擊信件 -> 檢查戰爭/聯盟/系統/報告/最愛未讀並按「一併已讀與領取」-> 點右上 X 回主城"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}
        tabs: list[dict[str, Any]] = cfg.get("mail_tabs", DEFAULT_MAIL_TABS)

        # 1. Open Mailbox (skip clicking mail icon if already inside Mailbox)
        opened, frame = self._ensure_mailbox_open(ctx, cfg)
        if not opened:
            msg = (
                "找不到信件圖示或無法開啟信箱畫面。"
                "請確認目前在主城鎮畫面，並檢查 assets/mail_claim/mail_icon.png。"
            )
            logger.error("[mail_claim] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"opened": False},
            )

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "mail_claim_opened")

        claimed_tabs: list[str] = []
        skipped_tabs: list[str] = []
        not_found_tabs: list[str] = []

        # 2. Single pass across all 5 mail tabs (each tab processed at most once)
        for tab in tabs:
            ctx.humanizer.check_stop()
            tab_id = str(tab.get("id", tab.get("name", "tab")))
            tab_name = str(tab.get("name", tab_id))
            frame = ctx.grab()

            tab_match = self._locate_tab(ctx, frame, tab, cfg)
            if tab_match is None:
                logger.warning("[mail_claim] 畫面上找不到信件分頁: %s", tab_name)
                not_found_tabs.append(tab_name)
                continue

            has_unread, reason = self._check_tab_unread(ctx, frame, tab_match, tab, cfg)
            if not has_unread:
                logger.info("[mail_claim] [%s] 無未讀數字，跳過（%s）。", tab_name, reason)
                skipped_tabs.append(tab_name)
                continue

            logger.info(
                "[mail_claim] [%s] 偵測到未讀（%s），點擊分頁並執行「一併已讀與領取」...",
                tab_name,
                reason,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"mail_claim_tab_{tab_id}", [tab_match])

            ctx.click_match(tab_match)
            ctx.humanizer.random_delay(
                float(cfg.get("after_tab_click_min_sec", 0.45)),
                float(cfg.get("after_tab_click_max_sec", 0.75)),
            )

            clicked_btn = self._click_read_and_claim_all(ctx, cfg, tab_id)
            if clicked_btn:
                claimed_tabs.append(tab_name)
                # Dismiss reward popup if shown so all 5 tabs are clearly visible for next check
                self._dismiss_reward_popup_if_present(ctx, cfg)
            else:
                logger.warning(
                    "[mail_claim] [%s] 切換分頁後未偵測到「一併已讀與領取」按鈕，繼續下一個分頁。",
                    tab_name,
                )
                skipped_tabs.append(f"{tab_name}(無領取鈕)")

        # 3. After checking all 5 tabs once, click top-right 'X' to return to main town
        returned_to_town = self._close_to_town(ctx, cfg)

        if claimed_tabs:
            notice = f"信件領取完成：已處理【{'、'.join(claimed_tabs)}】，並返回主城"
        else:
            notice = "信箱五個分頁皆無未讀數字，已返回主城"

        ctx.notifier.notify("信件領取", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "claimed_tabs": claimed_tabs,
                "skipped_tabs": skipped_tabs,
                "not_found_tabs": not_found_tabs,
                "returned_to_town": returned_to_town,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _read_claim_all_spec(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "read_claim_all_button",
            {
                "type": "auto",
                "template": "mail_claim/btn_read_claim_all.png",
                "ocr_text": ["一併已讀與領取", "一併已讀", "一並已讀與領取", "一键已读"],
                "roi": [0.0, 0.75, 1.0, 1.0],
                "threshold": 0.78,
            },
        )

    def _close_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        custom = cfg.get("close_buttons")
        if custom:
            return list(custom)
        if cfg.get("close_button"):
            return [cfg["close_button"]]
        return [
            {
                "type": "template",
                "template": "daily_quests/btn_close_x.png",
                "roi": [0.65, 0.0, 1.0, 0.35],
                "threshold": 0.78,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "auto_decree/btn_back.png",
                "roi": [0.0, 0.0, 0.50, 0.25],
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

    def _is_mailbox_open(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        if ctx.find_target(frame, self._read_claim_all_spec(cfg)) is not None:
            return True
        marker = cfg.get("mailbox_marker")
        if marker and ctx.find_target(frame, marker) is not None:
            return True
        return False

    def _ensure_mailbox_open(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[bool, np.ndarray]:
        frame = ctx.grab()
        if self._is_mailbox_open(ctx, frame, cfg):
            logger.info("[mail_claim] 信箱畫面已開啟。")
            return True, frame

        mail_icon_spec = cfg.get(
            "mail_icon",
            {
                "type": "template",
                "template": "mail_claim/mail_icon.png",
                "roi": [0.55, 0.65, 1.0, 1.0],
                "threshold": 0.76,
                "check_color": True,
            },
        )
        retries = int(cfg.get("mail_click_retries", 2))
        open_timeout = float(cfg.get("mailbox_open_timeout_sec", 4.0))

        for attempt in range(1, retries + 1):
            match, frame = ctx.wait_for_target(mail_icon_spec, timeout_sec=2.5, poll_sec=0.3)
            if match is None:
                logger.warning(
                    "[mail_claim] 第 %d/%d 次搜尋信件圖示未找到。", attempt, retries
                )
                continue

            logger.info(
                "[mail_claim] 找到信件圖示 (conf=%.2f, pos=%s)，點擊開啟信箱...",
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "mail_claim_icon", [match])

            ctx.click_match(match)
            ctx.humanizer.random_delay(0.5, 0.8)

            waited = 0.0
            poll = 0.3
            while waited <= open_timeout:
                frame = ctx.grab()
                if self._is_mailbox_open(ctx, frame, cfg):
                    logger.info("[mail_claim] 已進入信箱畫面。")
                    return True, frame
                ctx.humanizer.sleep(poll)
                waited += poll

        return False, frame

    def _locate_tab(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        tab: dict[str, Any],
        cfg: dict[str, Any],
    ) -> MatchResult | None:
        tab_roi = tab.get("roi") or cfg.get("tabs_bar_roi", [0.0, 0.04, 1.0, 0.28])
        spec: dict[str, Any] = {
            "type": tab.get("type", "auto"),
            "template": tab.get("template"),
            "ocr_text": tab.get("ocr_text", [tab.get("name", "")]),
            "roi": tab_roi,
            "threshold": float(tab.get("threshold", 0.78)),
        }
        return ctx.find_target(frame, spec)

    def _compute_badge_box(
        self,
        frame: np.ndarray,
        tab_match: MatchResult,
        tab: dict[str, Any],
        cfg: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        frame_h, frame_w = frame.shape[:2]
        if tab.get("badge_roi"):
            return ROI.from_list(tab["badge_roi"]).to_pixels(frame_w, frame_h)

        # Default expansion stays strictly inside this tab's horizontal column (small left pad,
        # generous top + right pad to cover the icon & its top-right red unread number pill).
        expand = tab.get(
            "badge_box_expand",
            cfg.get("badge_box_expand", [0.005, 0.08, 0.058, 0.01]),
        )
        return (
            max(0, tab_match.x - int(round(float(expand[0]) * frame_w))),
            max(0, tab_match.y - int(round(float(expand[1]) * frame_h))),
            min(frame_w, tab_match.x + tab_match.width + int(round(float(expand[2]) * frame_w))),
            min(frame_h, tab_match.y + tab_match.height + int(round(float(expand[3]) * frame_h))),
        )

    def _check_tab_unread(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        tab_match: MatchResult,
        tab: dict[str, Any],
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        unread_cfg = cfg.get("unread_detection", {})
        badge_box = self._compute_badge_box(frame, tab_match, tab, cfg)

        # Signal 1: Vivid red notification badge pixel detection (fast & works on tiny digits)
        if bool(unread_cfg.get("use_red_badge", True)):
            min_px = int(unread_cfg.get("red_badge_min_pixels", 20))
            min_sat = int(unread_cfg.get("red_badge_min_saturation", 120))
            min_val = int(unread_cfg.get("red_badge_min_value", 120))
            has_red, red_count = ctx.vision.has_red_badge(
                frame,
                badge_box,
                min_pixels=min_px,
                min_saturation=min_sat,
                min_value=min_val,
            )
            if has_red:
                return True, f"紅點/未讀徽章像素={red_count} >= {min_px}"

        # Signal 2: OCR positive number inside badge region
        if bool(unread_cfg.get("use_ocr_number", True)):
            frame_h, frame_w = frame.shape[:2]
            badge_roi = ROI(
                x1=badge_box[0] / frame_w,
                y1=badge_box[1] / frame_h,
                x2=badge_box[2] / frame_w,
                y2=badge_box[3] / frame_h,
            )
            for item in ctx.vision.scan_texts(frame, roi=badge_roi):
                m = _POSITIVE_INT_RE.search(item.label)
                if m:
                    return True, f"OCR 偵測到未讀數字 '{item.label}'"

        return False, "未偵測到紅點或未讀數字"

    def _click_read_and_claim_all(
        self, ctx: TaskContext, cfg: dict[str, Any], tab_id: str
    ) -> bool:
        spec = self._read_claim_all_spec(cfg)
        timeout = float(cfg.get("read_claim_timeout_sec", 2.0))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            return False

        logger.info(
            "[mail_claim] 點擊「一併已讀與領取」 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, f"mail_claim_btn_{tab_id}", [match])

        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_claim_min_sec", 0.75)),
            float(cfg.get("after_claim_max_sec", 1.1)),
        )
        return True

    def _dismiss_reward_popup_if_present(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> None:
        frame = ctx.grab()

        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match = ctx.find_target(frame, dismiss_spec)
            if match is not None:
                logger.info("[mail_claim] 偵測到領取獎勵畫面，點擊空白處關閉...")
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, "mail_claim_dismiss", [match])
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.45, 0.75)
                return

        # If the mailbox close button AND read-claim button are hidden by a dark reward overlay,
        # click a safe blank spot to return to the mailbox tab view.
        if (
            self._find_close_button(ctx, frame, cfg) is None
            and ctx.find_target(frame, self._read_claim_all_spec(cfg)) is None
        ):
            pt = cfg.get("dismiss_point", [0.50, 0.86])
            logger.info("[mail_claim] 偵測到獎勵遮罩，點擊空白處 (%s) 繼續...", pt)
            ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
            ctx.humanizer.random_delay(0.45, 0.75)

    def _close_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        max_clicks = int(cfg.get("close_max_clicks", 2))
        wait_timeout = float(cfg.get("close_wait_timeout_sec", 1.5))
        clicked_any = False

        for step in range(1, max_clicks + 1):
            timeout = wait_timeout if step == 1 else 0.5
            match = None
            frame = ctx.grab()
            waited = 0.0
            poll = 0.25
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
                "[mail_claim] 點擊右上角 X 返回主城鎮 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"mail_claim_close_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[mail_claim] 未偵測到右上角 X（可能已返回主城鎮畫面）。")
        return clicked_any
