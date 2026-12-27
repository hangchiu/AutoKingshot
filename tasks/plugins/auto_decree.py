"""Auto Decree (自動點擊法令) task plugin for Kingshot.

Flow:
1. Click the Scales icon (天秤圖示) to open the Decree selection window.
2. Inspect target decrees in order: 立即生產 / 加速建造 / 效率工作.
3. For each decree, determine whether it is currently on cooldown:
   - Check cooldown template / OCR countdown timer / HSV saturation (grayed out).
   - If NOT on cooldown: click the decree -> verify active '發佈' button -> click '發佈'.
   - Also safeguards against clicking a disabled/cooldown '發佈' button inside the detail view.
4. After processing all target decrees (when all are published or already on cooldown),
   notify the user: '無閒置法令'.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, ROI, TaskReport

logger = logging.getLogger(__name__)

# Default decree definitions when no YAML override is provided
DEFAULT_DECREES: list[dict[str, Any]] = [
    {
        "id": "urgent_production",
        "name": "立即生產",
        "detect": {
            "type": "auto",
            "template": "auto_decree/decree_urgent_production.png",
            "ocr_text": ["立即生產", "立即生产"],
            "threshold": 0.80,
        },
    },
    {
        "id": "accelerate_construction",
        "name": "加速建造",
        "detect": {
            "type": "auto",
            "template": "auto_decree/decree_accelerate_construction.png",
            "ocr_text": ["加速建造"],
            "threshold": 0.80,
        },
    },
    {
        "id": "efficient_work",
        "name": "效率工作",
        "detect": {
            "type": "auto",
            "template": "auto_decree/decree_efficient_work.png",
            "ocr_text": ["效率工作"],
            "threshold": 0.80,
        },
    },
]


@register_task("auto_decree")
class AutoDecreeTask(BaseTask):
    """自動點擊法令：天秤 -> 檢查立即生產/加速建造/效率工作 -> 發佈 -> 提示無閒置法令。"""

    description = "自動開啟天秤法令視窗，發佈未冷卻的「立即生產 / 加速建造 / 效率工作」法令"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}
        decrees: list[dict[str, Any]] = cfg.get("decrees", DEFAULT_DECREES)

        # 1. Enter the Decree selection window (天秤選擇視窗)
        entered, frame = self._ensure_decree_window_open(ctx, cfg, decrees)
        if not entered:
            msg = (
                "找不到天秤圖示或無法進入天秤選擇視窗。"
                "請確認目前在主城畫面，並已使用 template_helper.py 擷取 assets/auto_decree/scales_icon.png。"
            )
            logger.error("[auto_decree] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={"entered_window": False},
            )

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "auto_decree_window_opened")

        # Track explicit evaluation/execution status for every target decree:
        # "pending" -> not yet verified; "published" -> executed; "cooldown" -> confirmed on cooldown
        decree_states: dict[str, dict[str, str]] = {}
        decree_order: list[str] = []
        for idx, decree in enumerate(decrees):
            key = str(decree.get("id") or decree.get("name") or f"decree_{idx}")
            name = str(decree.get("name", decree.get("id", key)))
            decree_order.append(key)
            decree_states[key] = {"name": name, "status": "pending", "reason": ""}

        max_passes = max(1, int(cfg.get("decree_list_max_passes", 2)))
        locate_timeout = float(cfg.get("decree_locate_timeout_sec", 1.5))

        # 2. Check each configured decree in priority order until all are evaluated/executed
        for pass_idx in range(1, max_passes + 1):
            pending_items = [
                (key, decree)
                for key, decree in zip(decree_order, decrees)
                if decree_states[key]["status"] == "pending"
            ]
            if not pending_items:
                break

            if pass_idx > 1:
                pending_names = "、".join(decree_states[k]["name"] for k, _ in pending_items)
                logger.info(
                    "[auto_decree] 尚有目標法令未完成判斷或執行（%s），第 %d/%d 輪重新確認法令列表...",
                    pending_names,
                    pass_idx,
                    max_passes,
                )
                ctx.humanizer.sleep(0.5)

            for key, decree in pending_items:
                ctx.humanizer.check_stop()
                name = decree_states[key]["name"]

                match, frame = self._wait_for_decree(
                    ctx, decree, timeout_sec=locate_timeout
                )
                if match is None:
                    logger.warning(
                        "[auto_decree] 畫面上找不到法令項目: %s (第 %d/%d 輪)",
                        name,
                        pass_idx,
                        max_passes,
                    )
                    decree_states[key]["reason"] = "未辨識"
                    continue

                if ctx.debug_save:
                    ctx.vision.save_debug_frame(
                        frame, f"auto_decree_found_{decree.get('id', name)}", [match]
                    )

                # 2a. Check cooldown on the selection card before clicking
                is_cd, reason = self._check_card_cooldown(ctx, frame, match, decree, cfg)
                if is_cd:
                    logger.info("[auto_decree] [%s] 冷卻中，跳過（%s）", name, reason)
                    decree_states[key]["status"] = "cooldown"
                    decree_states[key]["reason"] = reason
                    continue

                logger.info("[auto_decree] [%s] 未冷卻（%s），準備點擊並發佈...", name, reason)
                ctx.click_match(match)
                ctx.humanizer.random_delay(0.5, 0.85)

                # 2b. Locate & verify the '發佈' button, then publish
                pub_status, pub_reason = self._try_publish_decree(ctx, cfg, name)
                if pub_status == "published":
                    logger.info("[auto_decree] [%s] 發佈成功！", name)
                    decree_states[key]["status"] = "published"
                    decree_states[key]["reason"] = pub_reason
                    ctx.humanizer.random_delay(0.7, 1.1)
                    # If the game stayed on the detail page after publishing, return to list
                    self._ensure_back_on_decree_list(ctx, cfg, decrees)
                elif pub_status == "cooldown":
                    logger.info("[auto_decree] [%s] 詳情頁顯示冷卻中，跳過（%s）", name, pub_reason)
                    decree_states[key]["status"] = "cooldown"
                    decree_states[key]["reason"] = pub_reason
                    self._dismiss_detail_if_needed(ctx, cfg, decrees)
                else:
                    logger.warning(
                        "[auto_decree] [%s] 未能點擊發佈按鈕（%s）", name, pub_reason
                    )
                    decree_states[key]["reason"] = f"{name}(未見發佈鈕)"
                    self._dismiss_detail_if_needed(ctx, cfg, decrees)

        published: list[str] = []
        cooldown_list: list[dict[str, str]] = []
        not_found: list[str] = []
        status_summary_parts: list[str] = []

        for key in decree_order:
            info = decree_states[key]
            name = info["name"]
            status = info["status"]
            if status == "published":
                published.append(name)
                status_summary_parts.append(f"{name}=已發佈")
            elif status == "cooldown":
                cooldown_list.append({"name": name, "reason": info["reason"]})
                status_summary_parts.append(f"{name}=冷卻中")
            else:
                not_found.append(info["reason"] if "(未見發佈鈕)" in info["reason"] else name)
                status_summary_parts.append(f"{name}=未完成")

        all_processed_or_cd = len(not_found) == 0
        logger.info(
            "[auto_decree] 法令列表檢查結果：%s（全部完成=%s）",
            "、".join(status_summary_parts),
            all_processed_or_cd,
        )

        # 3. Notify user about decree completion status
        notifications: list[str] = []
        if published:
            pub_names = "、".join(published)
            if all_processed_or_cd:
                notice = f"已完成發佈【{pub_names}】，目前無閒置法令"
            else:
                notice = f"已發佈【{pub_names}】（尚有未完成判斷/執行項目: {'、'.join(not_found)}）"
            ctx.notifier.notify("自動點擊法令", notice)
            notifications.append(notice)
        elif cooldown_list and all_processed_or_cd:
            notice = "所有目標法令皆在冷卻中，無閒置法令"
            ctx.notifier.notify("自動點擊法令", notice)
            notifications.append(notice)
        elif not_found and not cooldown_list:
            notice = f"未能辨識任何目標法令（{', '.join(not_found)}），請檢查截圖與設定"
            ctx.notifier.notify("自動點擊法令", notice)
            notifications.append(notice)
        elif not_found:
            notice = f"尚有目標法令未完成判斷或執行（{'、'.join(not_found)}），不返回主城鎮畫面"
            ctx.notifier.notify("自動點擊法令", notice)
            notifications.append(notice)
        else:
            notice = "無閒置法令"
            ctx.notifier.notify("自動點擊法令", notice)
            notifications.append(notice)

        # 4. Return to main town screen via top-left back arrow ONLY when ALL target decrees
        #    (立即生產 / 加速建造 / 效率工作) have been evaluated or executed.
        require_all_checked = bool(cfg.get("require_all_decrees_before_close", True))
        returned_to_town = False
        if not all_processed_or_cd and require_all_checked:
            logger.warning(
                "[auto_decree] 尚有目標法令未完成判斷或執行（%s），保留在法令列表不點擊左上角左箭頭返回主城鎮畫面。",
                "、".join(not_found),
            )
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=notifications[0],
                details={
                    "published": published,
                    "cooldown": cooldown_list,
                    "not_found": not_found,
                    "all_decrees_completed": False,
                    "returned_to_town": False,
                },
                notifications=notifications,
            )

        if cfg.get("close_after_done", True):
            returned_to_town = self._close_decree_window(ctx, cfg)

        return TaskReport(
            task_name=self.name,
            success=all_processed_or_cd,
            summary=notifications[0],
            details={
                "published": published,
                "cooldown": cooldown_list,
                "not_found": not_found,
                "all_decrees_completed": all_processed_or_cd,
                "returned_to_town": returned_to_town,
            },
            notifications=notifications,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _is_in_decree_window(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]],
    ) -> bool:
        marker_spec = cfg.get("decree_window_marker")
        if marker_spec and ctx.find_target(frame, marker_spec) is not None:
            return True

        # Fallback: if any target decree is already visible, we are inside the window
        for decree in decrees:
            detect_spec = decree.get("detect")
            if detect_spec and ctx.find_target(frame, detect_spec) is not None:
                return True
        return False

    def _ensure_decree_window_open(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]],
    ) -> tuple[bool, np.ndarray]:
        frame = ctx.grab()
        if self._is_in_decree_window(ctx, frame, cfg, decrees):
            logger.info("[auto_decree] 目前已在天秤選擇視窗內。")
            return True, frame

        scales_spec = cfg.get(
            "scales_icon",
            {
                "type": "template",
                "template": "auto_decree/scales_icon.png",
                "roi": [0.50, 0.50, 1.0, 1.0],
                "threshold": 0.76,
                "check_color": True,
                "max_color_diff": 35.0,
                "scales": [1.0, 0.96, 1.04, 0.92, 1.08],
            },
        )
        open_timeout = float(cfg.get("window_open_timeout_sec", 5.0))
        retry_count = int(cfg.get("scales_click_retries", 2))

        for attempt in range(1, retry_count + 1):
            match, frame = ctx.wait_for_target(scales_spec, timeout_sec=3.0)
            if match is None:
                miss = getattr(ctx.vision, "last_template_miss", None)
                if miss and "best_score" in miss:
                    extra = (
                        f", color_diff={miss['color_diff']:.1f}/{miss['color_limit']:.1f}"
                        if "color_diff" in miss
                        else ""
                    )
                    logger.warning(
                        "[auto_decree] 第 %d/%d 次搜尋天秤圖示未找到（reason=%s, best_score=%.3f, threshold=%.2f, scale=%.2f, pos=%s%s）。",
                        attempt,
                        retry_count,
                        miss.get("reason"),
                        miss["best_score"],
                        miss["threshold"],
                        miss["scale"],
                        miss["pos"],
                        extra,
                    )
                else:
                    logger.warning(
                        "[auto_decree] 第 %d/%d 次搜尋天秤圖示未找到（%s）。",
                        attempt,
                        retry_count,
                        miss.get("reason", "unknown") if miss else "unknown",
                    )
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, f"auto_decree_scales_miss_{attempt}")
                continue

            logger.info(
                "[auto_decree] 找到天秤圖示 (method=%s, conf=%.2f, pos=%s)，點擊開啟視窗...",
                match.method,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "auto_decree_scales_icon", [match])

            ctx.click_match(match)
            ctx.humanizer.random_delay(0.5, 0.8)

            # Wait until the decree selection window becomes visible
            waited = 0.0
            poll = 0.35
            while waited <= open_timeout:
                frame = ctx.grab()
                if self._is_in_decree_window(ctx, frame, cfg, decrees):
                    logger.info("[auto_decree] 已成功進入天秤選擇視窗。")
                    return True, frame
                ctx.humanizer.sleep(poll)
                waited += poll

        return False, frame

    def _locate_decree(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        decree: dict[str, Any],
    ) -> MatchResult | None:
        detect_spec = decree.get("detect", {})
        match = ctx.find_target(frame, detect_spec)
        if match is not None:
            return match

        # Optional: allow a dedicated active-state template or fallback OCR text
        fallback_ocr = decree.get("fallback_ocr")
        if fallback_ocr:
            return ctx.vision.find_text(
                frame,
                target_texts=fallback_ocr,
                roi=ROI.from_list(detect_spec.get("roi")),
            )
        return None

    def _compute_cooldown_box(
        self,
        frame: np.ndarray,
        match: MatchResult,
        decree: dict[str, Any],
        cfg: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        frame_h, frame_w = frame.shape[:2]

        # If user explicitly pinned a normalized ROI for this decree's cooldown area, use it directly
        if decree.get("cooldown_roi"):
            return ROI.from_list(decree["cooldown_roi"]).to_pixels(frame_w, frame_h)

        # Otherwise expand around the matched decree label/icon box
        expand = decree.get(
            "cooldown_box_expand",
            cfg.get("cooldown_box_expand", [0.04, 0.07, 0.04, 0.05]),
        )
        pad_left = int(round(float(expand[0]) * frame_w))
        pad_top = int(round(float(expand[1]) * frame_h))
        pad_right = int(round(float(expand[2]) * frame_w))
        pad_bottom = int(round(float(expand[3]) * frame_h))

        return (
            max(0, match.x - pad_left),
            max(0, match.y - pad_top),
            min(frame_w, match.x + match.width + pad_right),
            min(frame_h, match.y + match.height + pad_bottom),
        )

    def _check_card_cooldown(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        match: MatchResult,
        decree: dict[str, Any],
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        cd_cfg = cfg.get("cooldown_detection", {})
        box = self._compute_cooldown_box(frame, match, decree, cfg)
        frame_h, frame_w = frame.shape[:2]
        box_roi = ROI(
            x1=box[0] / frame_w,
            y1=box[1] / frame_h,
            x2=box[2] / frame_w,
            y2=box[3] / frame_h,
        )

        # 1. Cooldown text/badge template(s) (e.g. '冷卻中' on card)
        cd_templates: list[str] = []
        if decree.get("cooldown_template"):
            cd_templates.append(str(decree["cooldown_template"]))
        for t in cd_cfg.get("cooldown_templates", []):
            if t and str(t) not in cd_templates:
                cd_templates.append(str(t))
        if cd_cfg.get("cooldown_template") and str(cd_cfg["cooldown_template"]) not in cd_templates:
            cd_templates.append(str(cd_cfg["cooldown_template"]))

        tpl_threshold = float(cd_cfg.get("cooldown_template_threshold", 0.74))
        for cd_tpl in cd_templates:
            if not ctx.vision.has_template(cd_tpl):
                continue
            cd_match = ctx.vision.find_template(
                frame,
                cd_tpl,
                roi=box_roi,
                threshold=tpl_threshold,
            )
            if cd_match is not None:
                return True, f"比對到冷卻中範本 {cd_tpl} ({cd_match.confidence:.2f})"

        # 2. OCR countdown timer / '冷卻中' inside the expanded cooldown box
        if bool(cd_cfg.get("use_ocr_timer", True)):
            is_ocr_cd, ocr_reason = ctx.vision.detect_cooldown_in_box(
                frame=frame,
                box=box,
                use_saturation=False,
                use_ocr_timer=True,
            )
            if is_ocr_cd:
                return True, ocr_reason

        # 3. Optional grayscale check ONLY on the matched decree box itself (never diluted by padding)
        if bool(cd_cfg.get("use_card_saturation", True)):
            return ctx.vision.detect_cooldown_in_box(
                frame=frame,
                box=match.box,
                saturation_threshold=float(cd_cfg.get("card_saturation_threshold", 42.0)),
                use_saturation=True,
                use_ocr_timer=False,
            )

        return False, "未偵測到冷卻特徵（研判為可使用）"

    def _check_detail_cooldown(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        """Detect '冷卻中' in the bottom action area of the decree detail screen."""
        cd_cfg = cfg.get("cooldown_detection", {})
        detail_roi = ROI.from_list(
            cd_cfg.get("detail_cooldown_roi", [0.10, 0.68, 0.90, 0.96])
        )
        detail_templates: list[str] = list(
            cd_cfg.get(
                "detail_cooldown_templates",
                ["auto_decree/cooldown_detail.png", "auto_decree/cooldown_card.png"],
            )
        )
        tpl_threshold = float(cd_cfg.get("detail_cooldown_template_threshold", 0.74))

        for cd_tpl in detail_templates:
            if not cd_tpl or not ctx.vision.has_template(cd_tpl):
                continue
            cd_match = ctx.vision.find_template(
                frame,
                cd_tpl,
                roi=detail_roi,
                threshold=tpl_threshold,
            )
            if cd_match is not None:
                return True, f"詳情頁比對到冷卻中範本 {cd_tpl} ({cd_match.confidence:.2f})"

        if bool(cd_cfg.get("use_ocr_timer", True)):
            frame_h, frame_w = frame.shape[:2]
            detail_box = detail_roi.to_pixels(frame_w, frame_h)
            is_cd, reason = ctx.vision.detect_cooldown_in_box(
                frame=frame,
                box=detail_box,
                use_saturation=False,
                use_ocr_timer=True,
            )
            if is_cd:
                return True, f"詳情頁{reason}"

        return False, ""

    def _try_publish_decree(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        decree_name: str,
    ) -> tuple[str, str]:
        """Locate the '頒布/發佈' button, verify not in cooldown, and click it.

        Returns:
            (status, reason) where status in {"published", "cooldown", "not_found"}
        """
        pub_spec = cfg.get(
            "publish_button",
            {
                "type": "auto",
                "template": "auto_decree/btn_publish.png",
                "ocr_text": ["頒布", "頒佈", "颁布", "發佈", "發布", "发布"],
                "roi": [0.15, 0.55, 0.85, 0.95],
                "threshold": 0.78,
            },
        )
        cd_cfg = cfg.get("cooldown_detection", {})
        check_pub_sat = bool(cd_cfg.get("check_publish_button_saturation", True))
        min_pub_sat = float(cd_cfg.get("publish_min_saturation", 45.0))

        timeout = float(cfg.get("publish_wait_timeout_sec", 3.0))
        poll = 0.25
        waited = 0.0
        pub_match: MatchResult | None = None
        frame = ctx.grab()

        while True:
            # 1. Check for an active '頒布/發佈' button FIRST (if visible & bright, decree is ready)
            candidate_pub = ctx.find_target(frame, pub_spec)
            if candidate_pub is not None:
                if check_pub_sat:
                    pub_sat = ctx.vision.compute_region_saturation(frame, candidate_pub.box)
                    if pub_sat < min_pub_sat:
                        return (
                            "cooldown",
                            f"頒布/發佈按鈕呈灰階不可點擊狀態 (saturation={pub_sat:.1f} < {min_pub_sat:.1f})",
                        )
                pub_match = candidate_pub
                break

            # 2. Otherwise check if the bottom action area shows '冷卻中'
            is_detail_cd, detail_reason = self._check_detail_cooldown(ctx, frame, cfg)
            if is_detail_cd:
                if ctx.debug_save:
                    ctx.vision.save_debug_frame(frame, f"auto_decree_detail_cd_{decree_name}")
                return "cooldown", detail_reason

            if waited >= timeout:
                break
            ctx.humanizer.sleep(poll)
            waited += poll
            frame = ctx.grab()

        if pub_match is None:
            return "not_found", "未偵測到頒布/發佈按鈕"

        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, f"auto_decree_publish_{decree_name}", [pub_match])

        ctx.click_match(pub_match)
        ctx.humanizer.random_delay(0.45, 0.75)

        # Optional secondary confirmation button (if game pops up a confirm dialog)
        confirm_spec = cfg.get("confirm_button")
        if confirm_spec:
            confirm_match, _ = ctx.wait_for_target(confirm_spec, timeout_sec=1.2, poll_sec=0.25)
            if confirm_match is not None:
                logger.info("[auto_decree] 偵測到二次確認按鈕，點擊確認...")
                ctx.click_match(confirm_match)
                ctx.humanizer.random_delay(0.4, 0.7)

        return "published", "已點擊頒布/發佈"

    def _find_any_target(
        self, ctx: TaskContext, frame: np.ndarray, specs: list[dict[str, Any]]
    ) -> MatchResult | None:
        for spec in specs:
            match = ctx.find_target(frame, spec)
            if match is not None:
                return match
        return None

    @staticmethod
    def _publish_button_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "publish_button",
            {
                "type": "auto",
                "template": "auto_decree/btn_publish.png",
                "ocr_text": ["頒布", "頒佈", "颁布", "發佈", "發布", "发布"],
                "roi": [0.15, 0.55, 0.85, 0.95],
                "threshold": 0.78,
            },
        )

    def _wait_for_decree(
        self,
        ctx: TaskContext,
        decree: dict[str, Any],
        timeout_sec: float = 1.5,
        poll_sec: float = 0.25,
    ) -> tuple[MatchResult | None, np.ndarray]:
        """Poll briefly for a decree card on the decree list before declaring it missing."""
        waited = 0.0
        frame = ctx.grab()
        while True:
            match = self._locate_decree(ctx, frame, decree)
            if match is not None or waited >= timeout_sec:
                return match, frame
            ctx.humanizer.sleep(poll_sec)
            waited += poll_sec
            frame = ctx.grab()

    def _is_on_decree_list(
        self,
        ctx: TaskContext,
        frame: np.ndarray,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]],
    ) -> bool:
        """Return True when the frame clearly shows the decree list rather than a detail view."""
        detail_close_spec = cfg.get("detail_close_button")
        if detail_close_spec and ctx.find_target(frame, detail_close_spec) is not None:
            return False

        if ctx.find_target(frame, self._publish_button_spec(cfg)) is not None:
            return False

        if not decrees:
            return True

        min_needed = min(2, len(decrees))
        visible = 0
        for decree in decrees:
            if self._locate_decree(ctx, frame, decree) is not None:
                visible += 1
                if visible >= min_needed:
                    if len(decrees) == 1:
                        is_detail_cd, _ = self._check_detail_cooldown(ctx, frame, cfg)
                        return not is_detail_cd
                    return True
        return False

    def _wait_for_decree_list(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]],
        timeout_sec: float,
        poll_sec: float = 0.25,
    ) -> bool:
        waited = 0.0
        while True:
            frame = ctx.grab()
            if self._is_on_decree_list(ctx, frame, cfg, decrees):
                return True
            if waited >= timeout_sec:
                return False
            ctx.humanizer.sleep(poll_sec)
            waited += poll_sec

    def _ensure_back_on_decree_list(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]],
    ) -> bool:
        """After publishing a decree, ensure we have returned from the detail page to the decree list."""
        wait_sec = float(cfg.get("return_to_list_timeout_sec", 1.2))
        if self._wait_for_decree_list(ctx, cfg, decrees, timeout_sec=wait_sec):
            return True

        logger.info("[auto_decree] 發佈後仍在法令詳情頁，點擊返回鍵回到法令列表以繼續檢查其餘法令...")
        return self._dismiss_detail_if_needed(ctx, cfg, decrees)

    def _dismiss_detail_if_needed(
        self,
        ctx: TaskContext,
        cfg: dict[str, Any],
        decrees: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Click the top-left back arrow once to return from a detail screen back to the decree list.

        Guarded so it NEVER clicks the top-left back arrow if already on the decree list
        (which would prematurely exit back to the main town screen).
        """
        frame = ctx.grab()
        if decrees is not None and self._is_on_decree_list(ctx, frame, cfg, decrees):
            logger.info("[auto_decree] 目前已在法令列表畫面，略過詳情返回點擊以避免誤退主城。")
            return True

        specs: list[dict[str, Any]] = list(cfg.get("detail_back_buttons", []))
        if cfg.get("detail_close_button"):
            specs.append(cfg["detail_close_button"])
        if not specs:
            specs = [
                {
                    "type": "template",
                    "template": "auto_decree/btn_detail_back.png",
                    "roi": [0.0, 0.0, 0.50, 0.25],
                    "threshold": 0.76,
                    "check_color": True,
                },
                {
                    "type": "template",
                    "template": "auto_decree/btn_back.png",
                    "roi": [0.0, 0.0, 0.50, 0.25],
                    "threshold": 0.76,
                    "check_color": True,
                },
            ]

        match = self._find_any_target(ctx, frame, specs)
        if match is not None:
            logger.info(
                "[auto_decree] 離開法令詳情頁，點擊左上角左方向鍵回到法令列表 (conf=%.2f, pos=%s)",
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "auto_decree_detail_back_to_list", [match])
            ctx.click_match(match)
            ctx.humanizer.random_delay(0.5, 0.8)
            if decrees is not None:
                wait_sec = float(cfg.get("return_to_list_timeout_sec", 1.2))
                return self._wait_for_decree_list(ctx, cfg, decrees, timeout_sec=wait_sec)
            return True
        return False

    def _close_decree_window(self, ctx: TaskContext, cfg: dict[str, Any]) -> bool:
        specs: list[dict[str, Any]] = list(cfg.get("close_buttons", []))
        if cfg.get("close_button"):
            specs.append(cfg["close_button"])
        if not specs:
            return False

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
                match = self._find_any_target(ctx, frame, specs)
                if match is not None or waited >= timeout:
                    break
                ctx.humanizer.sleep(poll)
                waited += poll
                frame = ctx.grab()

            if match is None:
                break

            logger.info(
                "[auto_decree] 點擊上一頁箭頭返回城鎮主畫面 (第 %d 次, conf=%.2f, pos=%s)",
                step,
                match.confidence,
                match.center,
            )
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, f"auto_decree_back_to_town_{step}", [match])
            ctx.click_match(match)
            clicked_any = True
            ctx.humanizer.random_delay(0.45, 0.75)

        if not clicked_any:
            logger.warning("[auto_decree] 未偵測到上一頁箭頭（可能已在城鎮主畫面）。")
        return clicked_any
