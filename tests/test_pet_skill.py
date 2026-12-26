"""End-to-end simulation tests for PetSkillTask (寵物技能) on 608x1080 frames."""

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
from tasks.plugins.pet_skill import PetSkillTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_pet_card(hammer_badge: np.ndarray, on_cooldown: bool, bg_bgr: tuple[int, int, int]) -> np.ndarray:
    """Build a synthetic 98x98 pet card matching Kingshot's layout with the real hammer_badge."""
    card = np.full((98, 98, 3), bg_bgr, dtype=np.uint8)
    cv2.rectangle(card, (2, 2), (95, 95), (245, 245, 245), 3)
    bh, bw = hammer_badge.shape[:2]
    card[3 : 3 + bh, 2 : 2 + bw] = hammer_badge
    if on_cooldown:
        # Dark translucent countdown banner across middle band (y=36..72) with red digits
        card[36:72, 4:94] = (25, 25, 30)
        cv2.putText(card, "20:38", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 50, 240), 2)
    return card


class SimulatedPetSkillGame:
    """Simulates Kingshot's 4-step Pet Skill modal using real cropped assets."""

    def __init__(self, pet_cooldowns: list[bool]) -> None:
        self.screen = "city"  # city -> modal -> city
        self.pet_cooldowns = list(pet_cooldowns)
        self.selected_pet: int | None = None
        self.used_pets: list[int] = []

        self.tpl_paw = cv2.imread(str(PROJECT_ROOT / "assets/pet_skill/paw_icon.png"))
        self.tpl_hammer = cv2.imread(str(PROJECT_ROOT / "assets/pet_skill/hammer_badge.png"))
        self.tpl_use = cv2.imread(str(PROJECT_ROOT / "assets/pet_skill/btn_use.png"))
        self.tpl_close_x = cv2.imread(str(PROJECT_ROOT / "assets/pet_skill/btn_close_x.png"))
        assert self.tpl_paw is not None
        assert self.tpl_hammer is not None
        assert self.tpl_use is not None
        assert self.tpl_close_x is not None

        self.paw_pos = (530, 760)
        self.use_pos = (268, 860)
        self.close_x_pos = (535, 160)

        # Up to 4 pets per row in a 608x1080 modal
        self.pet_positions = [
            (72 + (i % 4) * 116, 360 + (i // 4) * 118)
            for i in range(len(self.pet_cooldowns))
        ]
        self.pet_colors = [
            (220, 170, 90),
            (120, 165, 235),
            (190, 130, 160),
            (110, 180, 220),
            (150, 195, 120),
        ]

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 40, dtype=np.uint8)
        if self.screen == "city":
            px, py = self.paw_pos
            ph, pw = self.tpl_paw.shape[:2]
            frame[py : py + ph, px : px + pw] = self.tpl_paw
            return frame

        # Pet Skill modal: close X + hammer-pet cards + '使用' button (when ready pet selected)
        cx, cy = self.close_x_pos
        ch, cw = self.tpl_close_x.shape[:2]
        frame[cy : cy + ch, cx : cx + cw] = self.tpl_close_x

        for idx, (x, y) in enumerate(self.pet_positions):
            card = _make_pet_card(
                self.tpl_hammer,
                on_cooldown=self.pet_cooldowns[idx],
                bg_bgr=self.pet_colors[idx % len(self.pet_colors)],
            )
            frame[y : y + 98, x : x + 98] = card

        if self.selected_pet is not None and not self.pet_cooldowns[self.selected_pet]:
            ux, uy = self.use_pos
            uh, uw = self.tpl_use.shape[:2]
            frame[uy : uy + uh, ux : ux + uw] = self.tpl_use

        return frame

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], size: tuple[int, int]) -> bool:
        bx, by = pos
        bw, bh = size
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            ph, pw = self.tpl_paw.shape[:2]
            if self._hit(x, y, self.paw_pos, (pw, ph)):
                self.screen = "modal"
            return

        if self.screen == "modal":
            # Check pet cards
            for idx, pos in enumerate(self.pet_positions):
                if self._hit(x, y, pos, (98, 98)):
                    self.selected_pet = idx
                    return

            # Check '使用' button
            uh, uw = self.tpl_use.shape[:2]
            if self.selected_pet is not None and self._hit(x, y, self.use_pos, (uw, uh)):
                if not self.pet_cooldowns[self.selected_pet]:
                    self.pet_cooldowns[self.selected_pet] = True
                    self.used_pets.append(self.selected_pet)
                return

            # Check close 'X'
            ch, cw = self.tpl_close_x.shape[:2]
            if self._hit(x, y, self.close_x_pos, (cw, ch)):
                self.screen = "city"


def _make_ctx(game: SimulatedPetSkillGame) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("pet_skill")
    cfg = dict(cfg)
    cfg.update(
        {
            "dialog_open_timeout_sec": 0.4,
            "use_button_timeout_sec": 0.4,
            "close_wait_timeout_sec": 0.4,
            "after_pet_select_min_sec": 0.0,
            "after_pet_select_max_sec": 0.0,
            "after_use_min_sec": 0.0,
            "after_use_max_sec": 0.0,
        }
    )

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


def test_pet_skill_uses_ready_hammer_pets_skips_cooldown_and_closes_x() -> None:
    # 5 hammer pets: #0 ready, #1 cooldown, #2 ready, #3 cooldown, #4 ready
    game = SimulatedPetSkillGame(pet_cooldowns=[False, True, False, True, False])
    ctx, notifier = _make_ctx(game)

    report = PetSkillTask().run(ctx)

    assert report.success is True
    assert report.details["detected_hammer_pets"] == 5
    assert report.details["used_count"] == 3
    assert report.details["cooldown_count"] == 2
    assert report.details["returned_to_town"] is True
    assert game.used_pets == [0, 2, 4]
    assert game.screen == "city"
    assert any("已使用 3 個" in m for m in notifier.history)


def test_pet_skill_all_on_cooldown_skips_and_closes_to_town() -> None:
    game = SimulatedPetSkillGame(pet_cooldowns=[True, True, True])
    ctx, notifier = _make_ctx(game)

    report = PetSkillTask().run(ctx)

    assert report.success is True
    assert report.details["used_count"] == 0
    assert report.details["cooldown_count"] == 3
    assert report.details["returned_to_town"] is True
    assert game.used_pets == []
    assert game.screen == "city"
    assert any("冷卻中" in m for m in notifier.history)


def test_registry_discovers_pet_skill() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("pet_skill") == "python-plugin"
