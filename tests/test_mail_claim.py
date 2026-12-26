"""End-to-end simulation tests for MailClaimTask (信件領取) on 608x1080 frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine
from tasks.plugins.mail_claim import MailClaimTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [
        [float(x), float(y)],
        [float(x + w), float(y)],
        [float(x + w), float(y + h)],
        [float(x), float(y + h)],
    ]


class SimulatedMailboxGame:
    """Simulates Kingshot's 608x1080 Mailbox UI using real mail_icon, btn_read_claim_all, and btn_close_x."""

    def __init__(
        self,
        unread_tabs: set[str],
        persistent_unread_tabs: set[str] | None = None,
        reward_popup_tabs: set[str] | None = None,
    ) -> None:
        self.screen = "city"  # city -> mailbox -> reward_popup -> city
        self.active_tab = "戰爭"
        self.unread_tabs = set(unread_tabs)
        self.persistent_unread_tabs = set(persistent_unread_tabs or set())
        self.reward_popup_tabs = set(reward_popup_tabs or set())

        self.tab_clicks: list[str] = []
        self.read_claim_clicks: list[str] = []
        self.popups_dismissed = 0

        self.tpl_mail = cv2.imread(str(PROJECT_ROOT / "assets/mail_claim/mail_icon.png"))
        self.tpl_read_claim = cv2.imread(
            str(PROJECT_ROOT / "assets/mail_claim/btn_read_claim_all.png")
        )
        self.tpl_close_x = cv2.imread(str(PROJECT_ROOT / "assets/daily_quests/btn_close_x.png"))
        assert self.tpl_mail is not None
        assert self.tpl_read_claim is not None
        assert self.tpl_close_x is not None

        self.mail_pos = (520, 860)
        self.read_claim_pos = (40, 960)
        self.close_x_pos = (540, 80)

        # 5 horizontal tabs evenly spaced across 608px width (each column ~112px wide)
        self.tab_boxes: dict[str, tuple[int, int, int, int]] = {
            "戰爭": (50, 175, 40, 22),
            "聯盟": (162, 175, 40, 22),
            "系統": (274, 175, 40, 22),
            "報告": (386, 175, 40, 22),
            "最愛": (498, 175, 40, 22),
        }

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), (60, 95, 130), dtype=np.uint8)
        if self.screen == "city":
            mx, my = self.mail_pos
            mh, mw = self.tpl_mail.shape[:2]
            frame[my : my + mh, mx : mx + mw] = self.tpl_mail
        elif self.screen == "mailbox":
            rx, ry = self.read_claim_pos
            rh, rw = self.tpl_read_claim.shape[:2]
            frame[ry : ry + rh, rx : rx + rw] = self.tpl_read_claim

            cx, cy = self.close_x_pos
            ch, cw = self.tpl_close_x.shape[:2]
            frame[cy : cy + ch, cx : cx + cw] = self.tpl_close_x

            # Draw vivid red unread pill at top-right of each unread tab's icon zone
            for name, (tx, ty, tw, _th) in self.tab_boxes.items():
                if name in self.unread_tabs:
                    # Vivid red badge above-right of the tab text (strictly within this tab's column)
                    badge_cx = tx + tw + 14
                    badge_cy = ty - 34
                    cv2.circle(frame, (badge_cx, badge_cy), 10, (15, 20, 235), -1)
        elif self.screen == "reward_popup":
            frame[:, :] = 18
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        h, w = crop.shape[:2]
        if self.screen == "mailbox":
            # Full tab bar scan: tabs_bar_roi [0.0, 0.04, 1.0, 0.28] -> width=608, origin=(0, 43)
            if w > 500 and h < 350:
                oy = 43
                return [
                    [_box_xywh(tx, ty - oy, tw, th), name, 0.96]
                    for name, (tx, ty, tw, th) in self.tab_boxes.items()
                ]
            return []

        if self.screen == "reward_popup":
            return [[_box_xywh(160, 720, 200, 30), "點擊空白處繼續", 0.95]]
        return []

    @staticmethod
    def _hit(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
        bx, by, bw, bh = box
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            mx, my = self.mail_pos
            mh, mw = self.tpl_mail.shape[:2]
            if self._hit(x, y, (mx, my, mw, mh)):
                self.screen = "mailbox"
            return

        if self.screen == "reward_popup":
            self.popups_dismissed += 1
            self.screen = "mailbox"
            return

        if self.screen == "mailbox":
            for name, box in self.tab_boxes.items():
                if self._hit(x, y, box):
                    self.active_tab = name
                    self.tab_clicks.append(name)
                    return

            rx, ry = self.read_claim_pos
            rh, rw = self.tpl_read_claim.shape[:2]
            if self._hit(x, y, (rx, ry, rw, rh)):
                self.read_claim_clicks.append(self.active_tab)
                if self.active_tab not in self.persistent_unread_tabs:
                    self.unread_tabs.discard(self.active_tab)
                if self.active_tab in self.reward_popup_tabs:
                    self.screen = "reward_popup"
                return

            cx, cy = self.close_x_pos
            ch, cw = self.tpl_close_x.shape[:2]
            if self._hit(x, y, (cx, cy, cw, ch)):
                self.screen = "city"


def _make_ctx(game: SimulatedMailboxGame) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("mail_claim")
    cfg = dict(cfg)
    cfg.update(
        {
            "mailbox_open_timeout_sec": 0.4,
            "read_claim_timeout_sec": 0.4,
            "close_wait_timeout_sec": 0.4,
            "after_tab_click_min_sec": 0.0,
            "after_tab_click_max_sec": 0.0,
            "after_claim_min_sec": 0.0,
            "after_claim_max_sec": 0.0,
        }
    )

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=game.render, on_click=game.handle_click),
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=True, ocr_upscale_factor=1.0),
            reference_size=(608, 1080),
            ocr_backend=game.fake_ocr,
        ),
        humanizer=Humanizer(
            HumanizeConfig(
                click_jitter_ratio=0.05,
                click_hold_min_sec=0.0,
                click_hold_max_sec=0.0,
                action_delay_min_sec=0.0,
                action_delay_max_sec=0.0,
            )
        ),
        notifier=notifier,
        task_config=cfg,
    )
    return ctx, notifier


def test_mail_claim_single_pass_across_five_tabs_with_persistent_unread() -> None:
    """Unread tabs are clicked once each; persistent unread on '系統' does NOT cause looping."""
    game = SimulatedMailboxGame(
        unread_tabs={"戰爭", "系統", "最愛"},
        persistent_unread_tabs={"系統"},
        reward_popup_tabs={"戰爭"},
    )
    ctx, notifier = _make_ctx(game)

    report = MailClaimTask().run(ctx)

    assert report.success is True
    assert game.tab_clicks == ["戰爭", "系統", "最愛"]
    assert game.read_claim_clicks == ["戰爭", "系統", "最愛"]
    assert game.popups_dismissed == 1
    # Persistent unread remains on '系統', yet task finished cleanly and returned to town
    assert "系統" in game.unread_tabs
    assert report.details["claimed_tabs"] == ["戰爭", "系統", "最愛"]
    assert report.details["skipped_tabs"] == ["聯盟", "報告"]
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"
    assert any("戰爭" in m and "最愛" in m for m in notifier.history)


def test_mail_claim_no_unread_skips_all_and_closes_to_town() -> None:
    game = SimulatedMailboxGame(unread_tabs=set())
    ctx, notifier = _make_ctx(game)

    report = MailClaimTask().run(ctx)

    assert report.success is True
    assert game.tab_clicks == []
    assert game.read_claim_clicks == []
    assert report.details["skipped_tabs"] == ["戰爭", "聯盟", "系統", "報告", "最愛"]
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"
    assert any("無未讀" in m for m in notifier.history)


def test_registry_discovers_mail_claim() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("mail_claim") == "python-plugin"
