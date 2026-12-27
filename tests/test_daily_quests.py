"""End-to-end simulation tests for DailyQuestsTask (領取每日任務) on 608x1080 frames."""

from __future__ import annotations

import random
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
from tasks.plugins.daily_quests import DailyQuestsTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [[float(x), float(y)], [float(x + w), float(y)], [float(x + w), float(y + h)], [float(x), float(y + h)]]


class SimulatedDailyQuestsGame:
    """Simulates Kingshot's 4-step Daily Quests UI using real scroll_icon & btn_close_x."""

    def __init__(
        self,
        has_claim_all: bool = True,
        single_claims: int = 0,
        has_already_claimed_text: bool = True,
        single_claim_opens_popup: bool = True,
        popup_prompt_text: str = "點擊空白處繼續",
        claim_popup_chain: int = 1,
        initial_screen: str = "city",
        initial_exit_overlays: int = 0,
        popup_on_dialog_open: int = 0,
        header_title_template: str | None = None,
        header_y: int | None = None,
        decoy_close_x_pos: tuple[int, int] | None = None,
        hide_close_x_template: bool = False,
    ) -> None:
        self.screen = initial_screen  # city -> dialog -> reward_popup -> city
        self.return_screen = initial_screen
        self.popup_layers_left = 0
        if initial_exit_overlays > 0:
            self.return_screen = initial_screen
            self.screen = "reward_popup"
            self.popup_layers_left = initial_exit_overlays

        self.has_claim_all = has_claim_all
        self.single_claims_left = single_claims
        self.has_already_claimed_text = has_already_claimed_text
        self.single_claim_opens_popup = single_claim_opens_popup
        self.popup_prompt_text = popup_prompt_text
        self.claim_popup_chain = claim_popup_chain
        self.popup_on_dialog_open = popup_on_dialog_open
        self.decoy_close_x_pos = decoy_close_x_pos
        self.hide_close_x_template = hide_close_x_template
        self.decoy_close_clicked = 0

        self.claim_all_clicked = 0
        self.single_claim_clicked = 0
        self.popup_dismissed = 0
        self.dismiss_clicks: list[tuple[int, int]] = []

        self.tpl_scroll = cv2.imread(str(PROJECT_ROOT / "assets/daily_quests/scroll_icon.png"))
        self.tpl_close_x = cv2.imread(str(PROJECT_ROOT / "assets/daily_quests/btn_close_x.png"))
        assert self.tpl_scroll is not None
        assert self.tpl_close_x is not None

        self.tpl_header_title: np.ndarray | None = None
        if header_title_template:
            self.tpl_header_title = cv2.imread(str(PROJECT_ROOT / "assets" / header_title_template))
            assert self.tpl_header_title is not None

        self.scroll_pos = (18, 820)
        if header_y is not None:
            # Match exact real-game horizontal layout: title centered at x=304, X at +258px, dy=+2px
            self.header_title_pos = (248, header_y)
            self.close_x_pos = (546, header_y + 4)
        else:
            self.header_title_pos = (248, 136)
            self.close_x_pos = (530, 140)
        self.claim_all_box = (210, 820, 180, 48)
        self.single_claim_box = (410, 420, 110, 42)
        self.already_claimed_box = (410, 520, 110, 42)

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 35, dtype=np.uint8)
        if self.screen == "city":
            sx, sy = self.scroll_pos
            sh, sw = self.tpl_scroll.shape[:2]
            frame[sy : sy + sh, sx : sx + sw] = self.tpl_scroll
        elif self.screen == "dialog":
            if self.tpl_header_title is not None:
                tx, ty = self.header_title_pos
                th, tw = self.tpl_header_title.shape[:2]
                # Draw parchment header bar across dialog width
                bar_y1 = max(0, ty - 8)
                bar_y2 = min(1080, ty + th + 10)
                frame[bar_y1:bar_y2, 26:582] = (148, 186, 214)
                frame[ty : ty + th, tx : tx + tw] = self.tpl_header_title
            if self.decoy_close_x_pos is not None:
                dx, dy = self.decoy_close_x_pos
                ch, cw = self.tpl_close_x.shape[:2]
                frame[dy : dy + ch, dx : dx + cw] = self.tpl_close_x
            if not self.hide_close_x_template:
                cx, cy = self.close_x_pos
                ch, cw = self.tpl_close_x.shape[:2]
                frame[cy : cy + ch, cx : cx + cw] = self.tpl_close_x
            if self.has_claim_all:
                bx, by, bw, bh = self.claim_all_box
                frame[by : by + bh, bx : bx + bw] = (40, 200, 80)
            if self.single_claims_left > 0:
                bx, by, bw, bh = self.single_claim_box
                frame[by : by + bh, bx : bx + bw] = (40, 185, 240)
            if self.has_already_claimed_text:
                bx, by, bw, bh = self.already_claimed_box
                frame[by : by + bh, bx : bx + bw] = (40, 180, 180)
        elif self.screen == "reward_popup":
            # Darkened overlay hides top-right X
            frame[:, :] = 15
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        h, w = crop.shape[:2]
        if self.screen == "dialog":
            # claim_all ROI: [0.05, 0.15, 0.95, 0.95] -> width ~548, origin (30, 162)
            # claim_single ROI: [0.45, 0.15, 0.95, 0.92] -> width ~304, origin (274, 162)
            results: list[list[Any]] = []
            if w > 400:
                ox, oy = 30, 162
                if self.has_claim_all:
                    bx, by, bw, bh = self.claim_all_box
                    results.append([_box_xywh(bx - ox, by - oy, bw, bh), "全部領取", 0.97])
                if self.single_claims_left > 0:
                    bx, by, bw, bh = self.single_claim_box
                    results.append([_box_xywh(bx - ox, by - oy, bw, bh), "領取", 0.96])
                if self.has_already_claimed_text:
                    bx, by, bw, bh = self.already_claimed_box
                    results.append([_box_xywh(bx - ox, by - oy, bw, bh), "已領取", 0.96])
            else:
                ox, oy = 274, 162
                if self.single_claims_left > 0:
                    bx, by, bw, bh = self.single_claim_box
                    results.append([_box_xywh(bx - ox, by - oy, bw, bh), "領取", 0.96])
                if self.has_already_claimed_text:
                    bx, by, bw, bh = self.already_claimed_box
                    results.append([_box_xywh(bx - ox, by - oy, bw, bh), "已領取", 0.96])
            return results

        if self.screen == "reward_popup":
            return [[_box_xywh(140, 720, 200, 30), self.popup_prompt_text, 0.95]]
        return []

    @staticmethod
    def _hit(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
        bx, by, bw, bh = box
        return bx <= x <= bx + bw and by <= y <= by + bh

    def _open_popup(self, layers: int, return_to: str = "dialog") -> None:
        if layers > 0:
            self.return_screen = return_to
            self.popup_layers_left = layers
            self.screen = "reward_popup"

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            sx, sy = self.scroll_pos
            sh, sw = self.tpl_scroll.shape[:2]
            if self._hit(x, y, (sx, sy, sw, sh)):
                if self.popup_on_dialog_open > 0:
                    layers = self.popup_on_dialog_open
                    self.popup_on_dialog_open = 0
                    self._open_popup(layers, return_to="dialog")
                else:
                    self.screen = "dialog"
            return

        if self.screen == "reward_popup":
            self.popup_dismissed += 1
            self.dismiss_clicks.append((x, y))
            self.popup_layers_left = max(0, self.popup_layers_left - 1)
            if self.popup_layers_left == 0:
                self.screen = self.return_screen
            return

        if self.screen == "dialog":
            if self.has_claim_all and self._hit(x, y, self.claim_all_box):
                self.claim_all_clicked += 1
                self.has_claim_all = False
                self._open_popup(self.claim_popup_chain, return_to="dialog")
                return
            if self.single_claims_left > 0 and self._hit(x, y, self.single_claim_box):
                self.single_claim_clicked += 1
                self.single_claims_left -= 1
                if self.single_claim_opens_popup:
                    self._open_popup(self.claim_popup_chain, return_to="dialog")
                return
            cx, cy = self.close_x_pos
            ch, cw = self.tpl_close_x.shape[:2]
            if self._hit(x, y, (cx, cy, cw, ch)):
                self.screen = "city"
                return
            if self.decoy_close_x_pos is not None:
                dx, dy = self.decoy_close_x_pos
                if self._hit(x, y, (dx, dy, cw, ch)):
                    self.decoy_close_clicked += 1


def _make_ctx(
    game: SimulatedDailyQuestsGame,
    *,
    rng_seed: int | None = None,
) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("daily_quests")
    cfg = dict(cfg)
    cfg.update(
        {
            "dialog_open_timeout_sec": 0.4,
            "close_wait_timeout_sec": 0.4,
            "before_dismiss_min_sec": 0.0,
            "before_dismiss_max_sec": 0.0,
            "after_dismiss_min_sec": 0.0,
            "after_dismiss_max_sec": 0.0,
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
            ),
            rng=random.Random(rng_seed) if rng_seed is not None else None,
        ),
        notifier=notifier,
        task_config=cfg,
    )
    return ctx, notifier


def test_daily_quests_claim_all_dismiss_and_close_to_town() -> None:
    game = SimulatedDailyQuestsGame(has_claim_all=True, single_claims=0)
    ctx, notifier = _make_ctx(game)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == ["全部領取"]
    assert report.details["returned_to_town"] is True
    assert game.claim_all_clicked == 1
    assert game.popup_dismissed == 1
    assert game.screen == "city"
    assert any("每日任務" in m for m in notifier.history)


def test_daily_quests_claims_single_buttons_and_ignores_already_claimed() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False,
        single_claims=2,
        has_already_claimed_text=True,
        single_claim_opens_popup=True,
    )
    ctx, _ = _make_ctx(game)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == ["領取", "領取"]
    assert game.single_claim_clicked == 2
    assert game.popup_dismissed == 2
    assert game.screen == "city"


def test_daily_quests_nothing_to_claim_closes_x_cleanly() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False, single_claims=0, has_already_claimed_text=True
    )
    ctx, notifier = _make_ctx(game)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == []
    assert report.details["returned_to_town"] is True
    assert game.popup_dismissed == 0
    assert game.screen == "city"
    assert any("無可領取" in m for m in notifier.history)


def test_daily_quests_detects_click_anywhere_exit_and_clicks_random_spot() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=True,
        single_claims=1,
        popup_prompt_text="點擊任意處退出",
        claim_popup_chain=2,
    )
    ctx, _ = _make_ctx(game, rng_seed=42)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == ["全部領取", "領取"]
    assert report.details["dismissed_popups"] == 4
    assert report.details["returned_to_town"] is True
    assert game.popup_dismissed == 4
    assert game.screen == "city"
    # All random clicks stay inside the 608x1080 viewport and vary across dismissals
    assert len(set(game.dismiss_clicks)) >= 3
    for px, py in game.dismiss_clicks:
        assert 0 <= px <= 608
        assert 0 <= py <= 1080


def test_daily_quests_dismisses_click_anywhere_exit_blocking_startup() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=True,
        single_claims=0,
        popup_prompt_text="點擊任意處退出",
        initial_screen="city",
        initial_exit_overlays=1,
    )
    ctx, _ = _make_ctx(game, rng_seed=7)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == ["全部領取"]
    assert report.details["dismissed_popups"] == 2
    assert report.details["returned_to_town"] is True
    assert game.popup_dismissed == 2
    assert game.screen == "city"


def test_daily_quests_dismisses_click_anywhere_exit_on_dialog_open() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False,
        single_claims=0,
        popup_prompt_text="點擊任意處退出",
        popup_on_dialog_open=1,
    )
    ctx, _ = _make_ctx(game, rng_seed=99)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == []
    assert report.details["dismissed_popups"] == 1
    assert report.details["returned_to_town"] is True
    assert game.popup_dismissed == 1
    assert game.screen == "city"


def test_daily_quests_dismisses_click_anywhere_exit_before_closing_x() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False,
        single_claims=0,
        popup_prompt_text="點擊任意處退出",
        initial_screen="dialog",
        initial_exit_overlays=1,
    )
    ctx, _ = _make_ctx(game, rng_seed=123)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["dismissed_popups"] == 1
    assert report.details["returned_to_town"] is True
    assert game.popup_dismissed == 1
    assert game.screen == "city"


def test_daily_quests_closes_via_growth_quests_header_right_x_over_decoy() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False,
        single_claims=0,
        header_title_template="daily_quests/title_growth_quests.png",
        header_y=430,  # Below legacy 0.35 (378px) ROI cutoff
        decoy_close_x_pos=(530, 70),
    )
    ctx, _ = _make_ctx(game, rng_seed=11)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["returned_to_town"] is True
    assert game.decoy_close_clicked == 0
    assert game.screen == "city"


def test_daily_quests_closes_via_daily_quests_header_right_x() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=True,
        single_claims=0,
        popup_prompt_text="點擊任意處退出",
        header_title_template="daily_quests/title_daily_quests.png",
        header_y=420,
    )
    ctx, _ = _make_ctx(game, rng_seed=22)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_actions"] == ["全部領取"]
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


def test_daily_quests_title_anchor_fallback_clicks_right_of_growth_title() -> None:
    game = SimulatedDailyQuestsGame(
        has_claim_all=False,
        single_claims=0,
        header_title_template="daily_quests/title_growth_quests.png",
        header_y=430,
        hide_close_x_template=True,
    )
    ctx, _ = _make_ctx(game, rng_seed=33)

    report = DailyQuestsTask().run(ctx)

    assert report.success is True
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


def test_registry_discovers_daily_quests() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("daily_quests") == "python-plugin"
