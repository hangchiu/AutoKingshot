"""Rebel Raid (叛軍突襲) task plugin for Kingshot.

Flow:
1. Search the top-left area of the screen for the Rebel Raid icon (叛軍圖示):
   - If NOT present, finish the task cleanly.
   - If present, click it.
2. Click '快速挑戰' (Quick Challenge).
3. Click '收下獎勵' (Claim Reward) and finish the task.
"""

from __future__ import annotations

import logging
from typing import Any

from core.engine import BaseTask, TaskContext, register_task
from core.models import MatchResult, TaskReport

logger = logging.getLogger(__name__)


@register_task("rebel_raid")
class RebelRaidTask(BaseTask):
    """自動執行叛軍突襲：找尋畫面左上角叛軍圖示 -> 點擊快速挑戰 -> 點擊收下獎勵完成。"""

    description = "尋找左上角叛軍圖示（無則結束）-> 點擊快速挑戰 -> 點擊收下獎勵"

    def run(self, ctx: TaskContext) -> TaskReport:
        cfg = ctx.task_config or {}

        # 1. Search top-left area for the rebel icon
        icon_spec = self._rebel_icon_spec(cfg)
        icon_timeout = float(cfg.get("rebel_icon_timeout_sec", 2.0))
        icon_match, frame = ctx.wait_for_target(
            icon_spec, timeout_sec=icon_timeout, poll_sec=0.3
        )

        if icon_match is None:
            notice = "目前畫面左上角無叛軍突襲圖示，結束本次任務"
            logger.info("[rebel_raid] %s", notice)
            ctx.notifier.notify("叛軍突襲", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "found_icon": False,
                    "quick_challenged": False,
                    "reward_claimed": False,
                    "reason": "icon_not_found",
                },
                notifications=[notice],
            )

        logger.info(
            "[rebel_raid] 找到左上角叛軍圖示 (method=%s, conf=%.2f, pos=%s)，點擊進入...",
            icon_match.method,
            icon_match.confidence,
            icon_match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, "rebel_raid_icon", [icon_match])
        ctx.click_match(icon_match)
        ctx.humanizer.random_delay(
            float(cfg.get("after_icon_click_min_sec", 0.75)),
            float(cfg.get("after_icon_click_max_sec", 1.15)),
        )

        # 2. Find and click '快速挑戰'
        qc_status, qc_reason = self._click_quick_challenge(ctx, cfg)
        if qc_status == "not_found" and int(cfg.get("icon_click_retries", 1)) > 0:
            # Retry clicking the rebel icon once if it is still visible on screen
            cur_frame = ctx.grab()
            retry_icon = ctx.find_target(cur_frame, icon_spec)
            if retry_icon is not None:
                logger.info(
                    "[rebel_raid] 未偵測到「快速挑戰」且叛軍圖示仍在畫面上，重試點擊叛軍圖示..."
                )
                ctx.click_match(retry_icon)
                ctx.humanizer.random_delay(
                    float(cfg.get("after_icon_click_min_sec", 0.75)),
                    float(cfg.get("after_icon_click_max_sec", 1.15)),
                )
                qc_status, qc_reason = self._click_quick_challenge(ctx, cfg)

        if qc_status == "disabled":
            notice = f"叛軍突襲「快速挑戰」按鈕目前不可點擊（{qc_reason}），結束本次任務"
            logger.info("[rebel_raid] %s", notice)
            ctx.notifier.notify("叛軍突襲", notice)
            return TaskReport(
                task_name=self.name,
                success=True,
                summary=notice,
                details={
                    "found_icon": True,
                    "quick_challenged": False,
                    "reward_claimed": False,
                    "reason": "quick_challenge_disabled",
                },
                notifications=[notice],
            )

        if qc_status != "clicked":
            msg = f"點擊叛軍圖示後未偵測到「快速挑戰」按鈕（{qc_reason}）。"
            logger.warning("[rebel_raid] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={
                    "step": "quick_challenge",
                    "found_icon": True,
                    "quick_challenged": False,
                    "reward_claimed": False,
                },
            )

        # 3. Find and click '收下獎勵'
        claim_status, claim_reason = self._click_claim_reward(ctx, cfg)
        if (
            claim_status == "not_found"
            and int(cfg.get("quick_challenge_retries", 1)) > 0
        ):
            # Retry clicking '快速挑戰' once if it is still on screen
            cur_frame = ctx.grab()
            retry_qc = ctx.find_target(cur_frame, self._quick_challenge_spec(cfg))
            if retry_qc is not None:
                logger.info(
                    "[rebel_raid] 未偵測到「收下獎勵」且「快速挑戰」按鈕仍在畫面上，重試點擊..."
                )
                ctx.click_match(retry_qc)
                ctx.humanizer.random_delay(
                    float(cfg.get("after_quick_challenge_min_sec", 0.85)),
                    float(cfg.get("after_quick_challenge_max_sec", 1.3)),
                )
                claim_status, claim_reason = self._click_claim_reward(ctx, cfg)

        if claim_status != "clicked":
            msg = f"點擊「快速挑戰」後未偵測到「收下獎勵」按鈕（{claim_reason}）。"
            logger.warning("[rebel_raid] %s", msg)
            return TaskReport(
                task_name=self.name,
                success=False,
                summary=msg,
                details={
                    "step": "claim_reward",
                    "found_icon": True,
                    "quick_challenged": True,
                    "reward_claimed": False,
                },
            )

        notice = "已完成叛軍突襲（快速挑戰並收下獎勵）"
        ctx.notifier.notify("叛軍突襲", notice)
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=notice,
            details={
                "found_icon": True,
                "quick_challenged": True,
                "reward_claimed": True,
            },
            notifications=[notice],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _rebel_icon_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "rebel_icon",
            {
                "type": "template",
                "template": "rebel_raid/rebel_icon.png",
                "roi": [0.0, 0.0, 0.50, 0.45],
                "threshold": 0.78,
                "check_color": True,
                "max_color_diff": 40.0,
            },
        )

    @staticmethod
    def _quick_challenge_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "quick_challenge_button",
            {
                "type": "auto",
                "template": "rebel_raid/btn_quick_challenge.png",
                "ocr_text": ["快速挑戰", "快速挑战"],
                "roi": [0.05, 0.25, 0.95, 0.95],
                "threshold": 0.78,
                "check_color": True,
            },
        )

    @staticmethod
    def _claim_reward_spec(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg.get(
            "claim_reward_button",
            {
                "type": "auto",
                "template": "rebel_raid/btn_claim_reward.png",
                "ocr_text": ["收下獎勵", "收下奖励"],
                "roi": [0.05, 0.35, 0.95, 0.98],
                "threshold": 0.78,
                "check_color": True,
            },
        )

    def _click_quick_challenge(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, str]:
        spec = self._quick_challenge_spec(cfg)
        timeout = float(cfg.get("quick_challenge_timeout_sec", 4.5))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "rebel_raid_quick_challenge_missing")
            return "not_found", "未找到「快速挑戰」按鈕"

        if bool(cfg.get("check_quick_challenge_saturation", True)):
            min_sat = float(cfg.get("quick_challenge_min_saturation", 35.0))
            sat = ctx.vision.compute_region_saturation(frame, match.box)
            if sat < min_sat:
                return (
                    "disabled",
                    f"「快速挑戰」按鈕呈灰階不可點擊狀態 (sat={sat:.1f} < {min_sat:.1f})",
                )

        self._perform_click(
            ctx,
            frame,
            match,
            debug_name="rebel_raid_quick_challenge",
            label="快速挑戰",
            min_delay=float(cfg.get("after_quick_challenge_min_sec", 0.85)),
            max_delay=float(cfg.get("after_quick_challenge_max_sec", 1.3)),
        )
        return "clicked", "已點擊快速挑戰"

    def _click_claim_reward(
        self, ctx: TaskContext, cfg: dict[str, Any]
    ) -> tuple[str, str]:
        spec = self._claim_reward_spec(cfg)
        timeout = float(cfg.get("claim_reward_timeout_sec", 8.0))
        match, frame = ctx.wait_for_target(spec, timeout_sec=timeout, poll_sec=0.25)
        if match is None:
            if ctx.debug_save:
                ctx.vision.save_debug_frame(frame, "rebel_raid_claim_reward_missing")
            return "not_found", "未找到「收下獎勵」按鈕"

        self._perform_click(
            ctx,
            frame,
            match,
            debug_name="rebel_raid_claim_reward",
            label="收下獎勵",
            min_delay=float(cfg.get("after_claim_reward_min_sec", 0.6)),
            max_delay=float(cfg.get("after_claim_reward_max_sec", 1.0)),
        )
        return "clicked", "已點擊收下獎勵"

    @staticmethod
    def _perform_click(
        ctx: TaskContext,
        frame: Any,
        match: MatchResult,
        *,
        debug_name: str,
        label: str,
        min_delay: float,
        max_delay: float,
    ) -> None:
        logger.info(
            "[rebel_raid] 點擊「%s」 (method=%s, conf=%.2f, pos=%s)...",
            label,
            match.method,
            match.confidence,
            match.center,
        )
        if ctx.debug_save:
            ctx.vision.save_debug_frame(frame, debug_name, [match])
        ctx.click_match(match)
        ctx.humanizer.random_delay(min_delay, max_delay)
