"""Pet Skill (寵物技能) task plugin for Kingshot.

Flow:
1. Click the Bear Paw icon (熊掌 icon) on the main town screen to open the Pet Skills modal.
2. Locate every animal icon carrying the green Hammer badge (槌子圖示的動物 icon).
   - For each hammer-pet card, check whether it is currently on cooldown
     (OCR countdown timer like '20:38:54' AND/OR dark translucent countdown banner across the middle).
3. If NOT on cooldown: click that pet card -> verify active green '使用' button -> click '使用'
   (and dismiss any reward overlay if popped up).
4. After checking all hammer-pet cards, click the top-right 'X' icon to return to the main town screen.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, ROI, TaskReport

logger = logging.getLogger(__name__)


@register_task("pet_skill")
class PetSkillTask(BaseTask):
    """自動施放寵物技能：點擊熊掌 -> 檢查所有槌子圖示動物是否冷卻 -> 未冷卻則點擊並按「使用」-> 點右上 X 回主城。"""

    description = "點擊熊掌 -> 檢查所有槌子動物是否冷卻中 -> 未冷卻則點擊並按「使用」-> 點右上 X 回主城"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Open Pet Skill modal via Bear Paw icon (skip if already open)
        opened, frame = self._ensure_dialog_open(ctx, cfg)
        if not opened:
            msg = (
                "找不到熊掌圖示或無法開啟寵物技能視窗。"
                "請確認目前在主城鎮畫面，並檢查 assets/pet_skill/paw_icon.png。"
            )
            logger.error("[pet_skill] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"opened": False},
            )

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "pet_skill_opened")

        # 2 & 3. Scan all hammer-badge pet cards and trigger any that are NOT on cooldown
        used_count = 0
        cooldown_count = 0
        visited_centers: list[tuple[int, int]] = []
        max_pets = int(cfg.get("max_pets_to_check", 12))

        frame = ctx.grab()
        initial_badges = self._find_hammer_badges(ctx, frame, cfg)
        logger.info("[pet_skill] 共偵測到 %d 個槌子圖示動物。", len(initial_badges))
        if ctx.debug_save and initial_badges:
            ctx.vision.save_debug_frame(frame, "pet_skill_hammer_badges", initial_badges)

        for idx in range(min(len(initial_badges), max_pets)):
            ctx.humanizer.check_stop()
            # Re-grab frame before each pet so any UI updates / cooldown shifts are reflected
            frame = ctx.grab()
            badges = self._find_hammer_badges(ctx, frame, cfg)
            target_badge = self._pick_next_unvisited_badge(badges, visited_centers, frame)
            if target_badge is None:
                break

            card_box = self._compute_card_box(ctx, frame, target_badge, cfg)
            card_cx = (card_box[0] + card_box[2]) // 2
            card_cy = (card_box[1] + card_box[3]) // 2
            visited_centers.append((card_cx, card_cy))

            is_cd, reason = self._is_pet_card_on_cooldown(ctx, frame, target_badge, cfg)
            if is_cd:
                logger.info(
                    "[pet_skill] 槌子動物 #%d (%d, %d) 冷卻中，跳過（%s）。",
                    idx + 1,
                    card_cx,
                    card_cy,
                    reason,
                )
                cooldown_count += 1
                continue

            logger.info(
                "[pet_skill] 槌子動物 #%d (%d, %d) 未冷卻（%s），點擊並按「使用」...",
                idx + 1,
                card_cx,
                card_cy,
                reason,
            )
            card_match = MatchResult(
                x=card_box[0],
                y=card_box[1],
                width=max(1, card_box[2] - card_box[0]),
                height=max(1, card_box[3] - card_box[1]),
                confidence=target_badge.confidence,
                label=f"hammer_pet_{idx + 1}",
                method="template",
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"pet_skill_select_{idx + 1}", [card_match])

            ctx.click_match(card_match)
            ctx.humanizer.random_delay(
                float(cfg.get("after_pet_select_min_sec", 0.4)),
                float(cfg.get("after_pet_select_max_sec", 0.7)),
            )

            use_status, use_reason = self._click_use_button(ctx, cfg, idx + 1)
            if use_status == "used":
                used_count += 1
                logger.info("[pet_skill] 槌子動物 #%d 技能使用成功！", idx + 1)
                self._dismiss_reward_popup_if_present(ctx, cfg)
            elif use_status == "cooldown":
                cooldown_count += 1
                logger.info(
                    "[pet_skill] 槌子動物 #%d 選取後顯示冷卻中（%s），跳過。",
                    idx + 1,
                    use_reason,
                )
            else:
                logger.warning(
                    "[pet_skill] 槌子動物 #%d 未偵測到可用的「使用」按鈕（%s）。",
                    idx + 1,
                    use_reason,
                )

        # 4. Click top-right 'X' to return to main town screen
        returned_to_town = self._close_to_town(ctx, cfg)

        if used_count > 0:
            notice = f"寵物技能完成：已使用 {used_count} 個槌子動物技能（{cooldown_count} 個冷卻中），並返回主城"
        elif cooldown_count > 0:
            notice = f"全部 {cooldown_count} 個槌子動物技能皆在冷卻中，已返回主城"
        else:
            notice = "未偵測到可使用的槌子動物技能，已返回主城"

        ctx.notifier.notify("寵物技能", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "detected_hammer_pets": len(initial_badges),
                "used_count": used_count,
                "cooldown_count": cooldown_count,
                "returned_to_town": returned_to_town,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _close_button_specs(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if cfg.get("close_buttons"):
            return list(cfg["close_buttons"])
        return [
            {
                "type": "template",
                "template": "pet_skill/btn_close_x.png",
                "roi": [0.65, 0.0, 1.0, 0.40],
                "threshold": 0.78,
                "check_color": True,
            },
            {
                "type": "template",
                "template": "daily_quests/btn_close_x.png",
                "roi": [0.65, 0.0, 1.0, 0.40],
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

    def _find_hammer_badges(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> list[MatchResult]:
        spec = cfg.get(
            "hammer_badge",
            {
                "template": "pet_skill/hammer_badge.png",
                "roi": [0.0, 0.15, 1.0, 0.80],
                "threshold": 0.78,
                "check_color": False,
                "min_distance": 45,
            },
        )
        return ctx.vision.find_all_templates(
            frame=frame,
            template_path=spec.get("template", "pet_skill/hammer_badge.png"),
            roi=spec.get("roi", [0.0, 0.15, 1.0, 0.80]),
            threshold=float(spec.get("threshold", 0.78)),
            check_color=bool(spec.get("check_color", False)),
            min_distance=int(spec.get("min_distance", 45)),
        )

    def _is_dialog_open(
        self, ctx: TaskContext, frame: np.ndarray, cfg: dict[str, Any]
    ) -> bool:
        if self._find_hammer_badges(ctx, frame, cfg):
            return True
        if self._find_close_button(ctx, frame, cfg) is not None:
            marker = cfg.get("dialog_marker")
            if not marker or ctx.find_target(frame, marker) is not None:
                return True
        return False

    def _ensure_dialog_open(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[bool, np.ndarray]:
        frame = ctx.grab()
        if self._is_dialog_open(ctx, frame, cfg):
            logger.info("[pet_skill] 寵物技能視窗已開啟。")
            return True, frame

        paw_spec = cfg.get(
            "paw_icon",
            {
                "type": "template",
                "template": "pet_skill/paw_icon.png",
                "roi": [0.0, 0.30, 1.0, 1.0],
                "threshold": 0.78,
                "check_color": True,
            },
        )
        retries = int(cfg.get("paw_click_retries", 2))
        open_timeout = float(cfg.get("dialog_open_timeout_sec", 4.0))

        for attempt in range(1, retries + 1):
            match, frame = ctx.wait_for_target(paw_spec, timeout_sec=2.5, poll_sec=0.3)
            if match is None:
                logger.warning(
                    "[pet_skill] 第 %d/%d 次搜尋熊掌圖示未找到。", attempt, retries
                )
                continue

            logger.info(
                "[pet_skill] 找到熊掌圖示 (conf=%.2f, pos=%s)，點擊開啟寵物技能...",
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "pet_skill_paw_icon", [match])

            ctx.click_match(match)
            ctx.humanizer.random_delay(0.5, 0.8)

            waited = 0.0
            poll = 0.3
            while waited <= open_timeout:
                frame = ctx.grab()
                if self._is_dialog_open(ctx, frame, cfg):
                    logger.info("[pet_skill] 已進入寵物技能視窗。")
                    return True, frame
                ctx.humanizer.sleep(poll)
                waited += poll

        return False, frame

    def _scale_factors(
        self, ctx: TaskContext, frame: np.ndarray
    ) -> tuple[float, float]:
        h, w = frame.shape[:2]
        return (
            w / float(ctx.app_config.window.reference_width),
            h / float(ctx.app_config.window.reference_height),
        )

    def _compute_card_box(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        badge: MatchResult,
        cfg: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        frame_h, frame_w = frame.shape[:2]
        sx, sy = self._scale_factors(ctx, frame)
        card_w = int(round(float(cfg.get("pet_card_width_px", 96)) * sx))
        card_h = int(round(float(cfg.get("pet_card_height_px", 96)) * sy))
        x1 = max(0, badge.x)
        y1 = max(0, badge.y)
        x2 = min(frame_w, x1 + card_w)
        y2 = min(frame_h, y1 + card_h)
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))

    def _pick_next_unvisited_badge(
        self,
        badges: list[MatchResult],
        visited_centers: list[tuple[int, int]],
        frame: np.ndarray,
    ) -> MatchResult | None:
        tol = max(28, int(round(frame.shape[1] * 0.06)))
        for badge in badges:
            cx = badge.x + int(badge.width * 1.5)
            cy = badge.y + int(badge.height * 1.5)
            if all(abs(cx - vx) > tol or abs(cy - vy) > tol for vx, vy in visited_centers):
                return badge
        return None

    def _is_pet_card_on_cooldown(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        badge: MatchResult,
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        """Detect countdown timer on a hammer-pet card via OCR + dark countdown banner ratio."""
        cd_cfg = cfg.get("cooldown_detection", {})
        frame_h, frame_w = frame.shape[:2]
        sx, sy = self._scale_factors(ctx, frame)

        # Countdown banner sits across the middle band of the ~96x96 pet card (y+34..y+72)
        band_x1 = max(0, badge.x + int(round(4 * sx)))
        band_y1 = max(0, badge.y + int(round(32 * sy)))
        band_x2 = min(frame_w, badge.x + int(round(94 * sx)))
        band_y2 = min(frame_h, badge.y + int(round(74 * sy)))
        band_box = (band_x1, band_y1, max(band_x1 + 1, band_x2), max(band_y1 + 1, band_y2))

        # Signal 1: OCR countdown timer (e.g. '20:38:54')
        if bool(cd_cfg.get("use_ocr_timer", True)):
            is_ocr_cd, reason = ctx.vision.detect_cooldown_in_box(
                frame=frame,
                box=band_box,
                use_saturation=False,
                use_ocr_timer=True,
            )
            if is_ocr_cd:
                return True, reason

        # Signal 2: Dark translucent countdown banner across the middle band
        # Calibrated from real 608x1080 captures: ready pets = 0.08..0.28, cooldown pet = 0.78
        if bool(cd_cfg.get("use_dark_banner", True)):
            patch = frame[band_box[1] : band_box[3], band_box[0] : band_box[2]]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            v_thresh = int(cd_cfg.get("dark_pixel_v_threshold", 75))
            ratio_thresh = float(cd_cfg.get("dark_banner_ratio_threshold", 0.50))
            dark_ratio = float(np.mean(hsv[:, :, 2] < v_thresh))
            if dark_ratio >= ratio_thresh:
                return (
                    True,
                    f"卡片中段偵測到深色倒數遮罩 (dark_ratio={dark_ratio:.2f} >= {ratio_thresh:.2f})",
                )

        return False, "無倒數計時（研判為可使用）"

    def _click_use_button(
        self, ctx: TaskContext, cfg: dict[str, Any], pet_index: int
    ) -> tuple[str, str]:
        use_spec = cfg.get(
            "use_button",
            {
                "type": "auto",
                "template": "pet_skill/btn_use.png",
                "ocr_text": ["使用"],
                "exact": True,
                "roi": [0.15, 0.50, 0.85, 0.96],
                "threshold": 0.78,
            },
        )
        timeout = float(cfg.get("use_button_timeout_sec", 2.0))
        match, frame = ctx.wait_for_target(use_spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            # Check if the action area shows a cooldown timer instead of '使用'
            use_roi = ROI.from_list(use_spec.get("roi", [0.15, 0.50, 0.85, 0.96]))
            frame_h, frame_w = frame.shape[:2]
            is_cd, reason = ctx.vision.detect_cooldown_in_box(
                frame=frame,
                box=use_roi.to_pixels(frame_w, frame_h),
                use_saturation=False,
                use_ocr_timer=True,
            )
            if is_cd:
                return "cooldown", reason
            return "not_found", "未偵測到「使用」按鈕"

        if bool(cfg.get("check_use_button_saturation", True)):
            min_sat = float(cfg.get("use_button_min_saturation", 60.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                return (
                    "cooldown",
                    f"「使用」按鈕呈灰階不可點擊狀態 (sat={sat:.1f} < {min_sat:.1f})",
                )

        logger.info(
            "[pet_skill] 點擊「使用」按鈕 (method=%s, conf=%.2f, pos=%s)...",
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, f"pet_skill_use_{pet_index}", [match])

        ctx.click_match(match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_use_min_sec", 0.65)),
            float(cfg.get("after_use_max_sec", 1.0)),
        )
        return "used", "已點擊使用"

    def _dismiss_reward_popup_if_present(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> None:
        frame = ctx.grab()
        dismiss_spec = cfg.get("dismiss_reward_target")
        if dismiss_spec:
            match = ctx.find_target(frame, dismiss_spec)
            if match is not None:
                logger.info("[pet_skill] 偵測到技能獎勵彈窗，點擊空白處關閉...")
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.4, 0.7)
                return

        # If both close 'X' and hammer badges are temporarily covered by a reward overlay, dismiss it
        if self._find_close_button(ctx, frame, cfg) is None and not self._find_hammer_badges(
            ctx, frame, cfg
        ):
            pt = cfg.get("dismiss_point", [0.50, 0.88])
            logger.info("[pet_skill] 偵測到獎勵遮罩，點擊空白處 (%s) 繼續...", pt)
            ctx.click_normalized(float(pt[0]), float(pt[1]), jitter_px=12)
            ctx.humanizer.random_delay(0.4, 0.7)

    def _close_to_town(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        max_clicks = int(cfg.get("close_max_clicks", 2))
        wait_timeout = float(cfg.get("close_wait_timeout_sec", 1.5))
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
                "[pet_skill] 點擊右上角 X 返回主城鎮畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"pet_skill_close_x_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[pet_skill] 未偵測到右上角 X（可能已返回主城鎮畫面）。")
        return clicked_any
