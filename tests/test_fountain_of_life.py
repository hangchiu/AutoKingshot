"""End-to-end simulation tests for FountainOfLifeTask (生命之泉) on 608x1080 frames."""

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
from tasks.plugins.fountain_of_life import FountainOfLifeTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SimulatedFountainOfLifeGame:
    """Simulates Kingshot's 6-step Fountain of Life UI using real cropped assets."""

    def __init__(
        self,
        has_fountain_item: bool = True,
        drop_positions: list[tuple[int, int]] | None = None,
        close_arrow_flipped: bool = True,
        stubborn_drop_indices: set[int] | None = None,
        start_screen: str = "city",
    ) -> None:
        # city -> sidebar -> daily_list -> fountain -> city
        self.screen = start_screen
        self.has_fountain_item = has_fountain_item
        self.close_arrow_flipped = close_arrow_flipped
        self.stubborn_drop_indices = set(stubborn_drop_indices or set())

        self.tpl_left_arrow = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/left_arrow.png")
        )
        self.tpl_left_arrow_close = cv2.imread(
            str(PROJECT_ROOT / "assets/fountain_of_life/left_arrow_close.png")
        )
        self.tpl_tab_daily = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/tab_daily.png")
        )
        self.tpl_fountain_icon = cv2.imread(
            str(PROJECT_ROOT / "assets/fountain_of_life/fountain_icon.png")
        )
        self.tpl_fountain_title = cv2.imread(
            str(PROJECT_ROOT / "assets/fountain_of_life/fountain_title.png")
        )
        self.tpl_water_drop = cv2.imread(
            str(PROJECT_ROOT / "assets/fountain_of_life/water_drop.png")
        )
        self.tpl_back = cv2.imread(
            str(PROJECT_ROOT / "assets/auto_decree/btn_back.png")
        )
        assert self.tpl_left_arrow is not None
        assert self.tpl_left_arrow_close is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_fountain_icon is not None
        assert self.tpl_fountain_title is not None
        assert self.tpl_water_drop is not None
        assert self.tpl_back is not None

        self.left_arrow_pos = (4, 470)
        self.close_arrow_pos = (368, 470)
        self.tab_daily_pos = (140, 260)
        self.fountain_row_pos = (24, 420)
        self.fountain_icon_pos = (36, 434)
        self.fountain_title_pos = (152, 426)
        self.back_pos = (16, 24)

        default_drops = [(120, 340), (310, 460), (460, 580), (200, 690)]
        self.active_drops: list[tuple[int, int, int]] = [
            (idx, pos[0], pos[1])
            for idx, pos in enumerate(
                default_drops if drop_positions is None else drop_positions
            )
        ]
        self.collected_drop_ids: list[int] = []
        self.sidebar_closed_by_arrow = False

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 38, dtype=np.uint8)
        if self.screen == "city":
            self._paste(frame, self.tpl_left_arrow, self.left_arrow_pos)
            return frame

        if self.screen in ("sidebar", "daily_list"):
            self._paste(frame, self.tpl_tab_daily, self.tab_daily_pos)
            arrow_tpl = (
                self.tpl_left_arrow_close
                if self.close_arrow_flipped
                else self.tpl_left_arrow
            )
            self._paste(frame, arrow_tpl, self.close_arrow_pos)
            if self.screen == "daily_list" and self.has_fountain_item:
                self._paste(frame, self.tpl_fountain_icon, self.fountain_icon_pos)
                self._paste(frame, self.tpl_fountain_title, self.fountain_title_pos)
            return frame

        if self.screen == "fountain":
            self._paste(frame, self.tpl_back, self.back_pos)
            for _, dx, dy in self.active_drops:
                self._paste(frame, self.tpl_water_drop, (dx, dy))
            return frame

        return frame

    @staticmethod
    def _paste(frame: np.ndarray, tpl: np.ndarray, pos: tuple[int, int]) -> None:
        x, y = pos
        h, w = tpl.shape[:2]
        frame[y : y + h, x : x + w] = tpl

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], shape: tuple[int, int]) -> bool:
        bx, by = pos
        bh, bw = shape
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            if self._hit(x, y, self.left_arrow_pos, self.tpl_left_arrow.shape[:2]):
                self.screen = "sidebar"
            return

        if self.screen == "sidebar":
            if self._hit(x, y, self.tab_daily_pos, self.tpl_tab_daily.shape[:2]):
                self.screen = "daily_list"
            return

        if self.screen == "daily_list":
            if self.has_fountain_item and (
                self._hit(x, y, self.fountain_icon_pos, self.tpl_fountain_icon.shape[:2])
                or self._hit(
                    x, y, self.fountain_title_pos, self.tpl_fountain_title.shape[:2]
                )
            ):
                self.screen = "fountain"
                return

            arrow_tpl = (
                self.tpl_left_arrow_close
                if self.close_arrow_flipped
                else self.tpl_left_arrow
            )
            if self._hit(x, y, self.close_arrow_pos, arrow_tpl.shape[:2]):
                self.sidebar_closed_by_arrow = True
                self.screen = "city"
                return

        if self.screen == "fountain":
            dh, dw = self.tpl_water_drop.shape[:2]
            for idx, (drop_id, dx, dy) in enumerate(self.active_drops):
                if self._hit(x, y, (dx, dy), (dh, dw)):
                    self.collected_drop_ids.append(drop_id)
                    if drop_id not in self.stubborn_drop_indices:
                        self.active_drops.pop(idx)
                    return

            if self._hit(x, y, self.back_pos, self.tpl_back.shape[:2]):
                self.screen = "city"


def _make_ctx(
    game: SimulatedFountainOfLifeGame, extra_cfg: dict[str, Any] | None = None
) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("fountain_of_life")
    cfg = dict(cfg)
    cfg.update(
        {
            "sidebar_open_timeout_sec": 0.4,
            "item_find_timeout_sec": 0.25,
            "after_enter_min_sec": 0.0,
            "after_enter_max_sec": 0.0,
            "scene_load_timeout_sec": 0.3,
            "water_drop_initial_timeout_sec": 0.2,
            "rescan_after_empty_sec": 0.05,
            "after_drop_click_min_sec": 0.0,
            "after_drop_click_max_sec": 0.0,
            "back_wait_timeout_sec": 0.3,
        }
    )
    if extra_cfg:
        cfg.update(extra_cfg)

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=game.render, on_click=game.handle_click),
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=False),
            reference_size=(608, 1080),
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


def test_fountain_of_life_full_six_step_flow() -> None:
    game = SimulatedFountainOfLifeGame(has_fountain_item=True)
    ctx, notifier = _make_ctx(game)

    report = FountainOfLifeTask().run(ctx)

    assert report.success is True
    assert report.details["entered_fountain"] is True
    assert report.details["drops_clicked"] == 4
    assert report.details["returned_to_town"] is True
    assert game.active_drops == []
    assert sorted(game.collected_drop_ids) == [0, 1, 2, 3]
    assert game.screen == "city"
    assert any("4 個水滴" in m for m in notifier.history)


def test_fountain_of_life_not_found_clicks_flipped_left_arrow_to_close() -> None:
    game = SimulatedFountainOfLifeGame(has_fountain_item=False, close_arrow_flipped=True)
    ctx, notifier = _make_ctx(game)

    report = FountainOfLifeTask().run(ctx)

    assert report.success is True
    assert report.details["entered_fountain"] is False
    assert report.details["sidebar_closed_via"] == "left_arrow"
    assert report.details["drops_clicked"] == 0
    assert game.sidebar_closed_by_arrow is True
    assert game.screen == "city"
    assert any("無「生命之泉」" in m for m in notifier.history)


def test_fountain_of_life_not_found_clicks_unflipped_left_arrow_to_close() -> None:
    game = SimulatedFountainOfLifeGame(has_fountain_item=False, close_arrow_flipped=False)
    ctx, _ = _make_ctx(game)

    report = FountainOfLifeTask().run(ctx)

    assert report.success is True
    assert report.details["entered_fountain"] is False
    assert report.details["sidebar_closed_via"] == "left_arrow"
    assert game.sidebar_closed_by_arrow is True
    assert game.screen == "city"


def test_fountain_of_life_same_spot_guard_prevents_infinite_loop() -> None:
    # Drop #0 refuses to vanish; Drop #1 vanishes normally. Task must stop cleanly and return to town.
    game = SimulatedFountainOfLifeGame(
        has_fountain_item=True,
        drop_positions=[(160, 380), (400, 560)],
        stubborn_drop_indices={0},
    )
    ctx, _ = _make_ctx(game, extra_cfg={"max_same_spot_clicks": 2})

    report = FountainOfLifeTask().run(ctx)

    assert report.success is True
    assert report.details["drops_clicked"] == 3  # 2 clicks on stubborn #0 + 1 click on #1
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"
    assert game.collected_drop_ids.count(0) == 2
    assert game.collected_drop_ids.count(1) == 1


def test_fountain_of_life_zoomed_rippled_and_finger_occluded_drops() -> None:
    """Verify zoomed-in camera (1.2x/1.35x), yellow/white ripple glow, and guiding finger overlay."""
    tpl_drop = cv2.imread(str(PROJECT_ROOT / "assets/fountain_of_life/water_drop.png"))
    tpl_zoomed = cv2.imread(
        str(PROJECT_ROOT / "assets/fountain_of_life/water_drop_zoomed.png")
    )
    tpl_back = cv2.imread(
        str(PROJECT_ROOT / "assets/fountain_of_life/btn_back.png"),
        cv2.IMREAD_UNCHANGED,
    )
    assert tpl_drop is not None and tpl_zoomed is not None and tpl_back is not None
    assert tpl_back.shape[2] == 4

    # Build 3 distinct drops on a grass-like canvas with blue & green decoys:
    # 0: 1.0x normal bubble
    # 1: 1.25x scaled drop with yellow-white ripple glow
    # 2: real zoomed drop (water_drop_zoomed) with simulated white guiding finger overlapping bottom-right
    def _wrap_bubble(drop_img: np.ndarray, add_ripple: bool = False, add_finger: bool = False) -> np.ndarray:
        dh, dw = drop_img.shape[:2]
        pad = 10
        box = np.full((dh + pad * 2, dw + pad * 2, 3), (50, 248, 80), dtype=np.uint8)
        cv2.rectangle(box, (1, 1), (box.shape[1] - 2, box.shape[0] - 2), (20, 20, 20), 2)
        box[pad : pad + dh, pad : pad + dw] = drop_img
        if add_ripple:
            glow = np.full_like(box, (180, 255, 255))
            box = cv2.addWeighted(box, 0.78, glow, 0.22, 0)
        if add_finger:
            # Draw white/gray gloved finger over bottom-right corner of the green bubble
            fh, fw = box.shape[:2]
            cv2.rectangle(box, (int(fw * 0.55), int(fh * 0.78)), (fw - 1, fh - 1), (225, 225, 225), -1)
        return box

    drop_imgs = [
        (0, (90, 280), _wrap_bubble(tpl_drop)),
        (
            1,
            (360, 400),
            _wrap_bubble(
                cv2.resize(tpl_drop, (33, 38), interpolation=cv2.INTER_CUBIC),
                add_ripple=True,
            ),
        ),
        (2, (200, 560), _wrap_bubble(tpl_zoomed, add_ripple=True, add_finger=True)),
    ]
    active = list(drop_imgs)
    state = {"screen": "fountain", "collected": []}
    back_pos = (16, 24)

    def render() -> np.ndarray:
        frame = np.full((1080, 608, 3), (82, 176, 135), dtype=np.uint8)
        if state["screen"] != "fountain":
            return frame
        # Bright stone/grass pattern behind top-left back arrow to verify alpha-masked matching
        frame[0:90, 0:90] = (145, 140, 155)
        frame[45:90, 45:90] = (45, 145, 70)
        # Grass decoys that must NOT be clicked
        cv2.circle(frame, (490, 700), 22, (230, 180, 40), -1)
        cv2.rectangle(frame, (440, 240), (500, 300), (60, 250, 80), -1)
        bh, bw = tpl_back.shape[:2]
        roi_patch = frame[back_pos[1] : back_pos[1] + bh, back_pos[0] : back_pos[0] + bw]
        fg = tpl_back[:, :, 3] >= 128
        roi_patch[fg] = tpl_back[:, :, :3][fg]
        for _, (dx, dy), img in active:
            ih, iw = img.shape[:2]
            frame[dy : dy + ih, dx : dx + iw] = img
        return frame

    def on_click(x: int, y: int) -> None:
        if state["screen"] != "fountain":
            return
        for idx, (drop_id, (dx, dy), img) in enumerate(active):
            ih, iw = img.shape[:2]
            if dx <= x <= dx + iw and dy <= y <= dy + ih:
                state["collected"].append(drop_id)
                active.pop(idx)
                return
        bh, bw = tpl_back.shape[:2]
        if back_pos[0] <= x <= back_pos[0] + bw and back_pos[1] <= y <= back_pos[1] + bh:
            state["screen"] = "city"

    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("fountain_of_life")
    cfg = dict(cfg)
    cfg.update(
        {
            "water_drop_initial_timeout_sec": 0.2,
            "rescan_after_empty_sec": 0.05,
            "after_drop_click_min_sec": 0.0,
            "after_drop_click_max_sec": 0.0,
            "back_wait_timeout_sec": 0.3,
        }
    )
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=render, on_click=on_click),
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=False),
            reference_size=(608, 1080),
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
        notifier=Notifier(beep_on_notify=False),
        task_config=cfg,
    )

    report = FountainOfLifeTask().run(ctx)

    assert report.success is True
    assert report.details["drops_clicked"] == 3
    assert report.details["returned_to_town"] is True
    assert sorted(state["collected"]) == [0, 1, 2]
    assert state["screen"] == "city"


def test_registry_discovers_fountain_of_life() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("fountain_of_life") == "python-plugin"
