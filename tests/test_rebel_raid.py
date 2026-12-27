"""End-to-end simulation tests for RebelRaidTask (叛軍突襲) on 608x1080 frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine
from tasks.plugins.rebel_raid import RebelRaidTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SimulatedRebelRaidGame:
    """Simulates Kingshot's Rebel Raid UI using real committed template assets."""

    def __init__(
        self,
        has_rebel_icon: bool = True,
        icon_pos: tuple[int, int] = (18, 120),
        show_quick_challenge: bool = True,
        quick_challenge_grayscale: bool = False,
        show_claim_reward: bool = True,
        drop_first_icon_click: bool = False,
        drop_first_qc_click: bool = False,
        draw_different_timer: bool = True,
    ) -> None:
        self.screen = "city"  # city -> challenge_modal -> reward_modal -> done
        self.has_rebel_icon = has_rebel_icon
        self.icon_pos = icon_pos
        self.show_quick_challenge = show_quick_challenge
        self.quick_challenge_grayscale = quick_challenge_grayscale
        self.show_claim_reward = show_claim_reward
        self.drop_first_icon_click = drop_first_icon_click
        self.drop_first_qc_click = drop_first_qc_click
        self.draw_different_timer = draw_different_timer

        self.icon_clicks = 0
        self.qc_clicks = 0
        self.claim_clicks = 0

        self.tpl_icon = cv2.imread(str(PROJECT_ROOT / "assets/rebel_raid/rebel_icon.png"))
        self.tpl_qc = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_raid/btn_quick_challenge.png")
        )
        self.tpl_claim = cv2.imread(
            str(PROJECT_ROOT / "assets/rebel_raid/btn_claim_reward.png")
        )
        assert self.tpl_icon is not None
        assert self.tpl_qc is not None
        assert self.tpl_claim is not None

        self.qc_pos = (240, 740)
        self.claim_pos = (240, 780)

    @staticmethod
    def _paste(frame: np.ndarray, tpl: np.ndarray, pos: tuple[int, int]) -> None:
        x, y = pos
        h, w = tpl.shape[:2]
        frame[y : y + h, x : x + w] = tpl

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 36, dtype=np.uint8)

        if self.screen == "city":
            if self.has_rebel_icon:
                self._paste(frame, self.tpl_icon, self.icon_pos)
                if self.draw_different_timer:
                    # Draw a different red countdown timer below the cropped portrait
                    ix, iy = self.icon_pos
                    ih, _iw = self.tpl_icon.shape[:2]
                    cv2.putText(
                        frame,
                        "01:45:09",
                        (ix + 6, iy + ih + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (40, 40, 235),
                        2,
                    )
        elif self.screen == "challenge_modal":
            if self.show_quick_challenge:
                btn = self.tpl_qc
                if self.quick_challenge_grayscale:
                    gray = cv2.cvtColor(btn, cv2.COLOR_BGR2GRAY)
                    btn = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                self._paste(frame, btn, self.qc_pos)
        elif self.screen == "reward_modal":
            if self.show_claim_reward:
                self._paste(frame, self.tpl_claim, self.claim_pos)

        return frame

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], shape: tuple[int, int]) -> bool:
        bx, by = pos
        bh, bw = shape
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            if self.has_rebel_icon and self._hit(
                x, y, self.icon_pos, self.tpl_icon.shape[:2]
            ):
                self.icon_clicks += 1
                if self.drop_first_icon_click and self.icon_clicks == 1:
                    return
                self.screen = "challenge_modal"
        elif self.screen == "challenge_modal":
            if self.show_quick_challenge and self._hit(
                x, y, self.qc_pos, self.tpl_qc.shape[:2]
            ):
                self.qc_clicks += 1
                if self.drop_first_qc_click and self.qc_clicks == 1:
                    return
                self.screen = "reward_modal"
        elif self.screen == "reward_modal":
            if self.show_claim_reward and self._hit(
                x, y, self.claim_pos, self.tpl_claim.shape[:2]
            ):
                self.claim_clicks += 1
                self.screen = "done"


def _make_ctx(
    game: SimulatedRebelRaidGame,
    ocr_backend=None,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[TaskContext, Notifier]:
    with (PROJECT_ROOT / "tasks/configs/rebel_raid.yaml").open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    cfg.update(
        {
            "rebel_icon_timeout_sec": 0.3,
            "quick_challenge_timeout_sec": 0.3,
            "claim_reward_timeout_sec": 0.3,
            "after_icon_click_min_sec": 0.0,
            "after_icon_click_max_sec": 0.0,
            "after_quick_challenge_min_sec": 0.0,
            "after_quick_challenge_max_sec": 0.0,
            "after_claim_reward_min_sec": 0.0,
            "after_claim_reward_max_sec": 0.0,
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
            config=VisionConfig(enable_ocr=ocr_backend is not None),
            reference_size=(608, 1080),
            ocr_backend=ocr_backend,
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


def test_rebel_raid_full_happy_path() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, draw_different_timer=True)
    ctx, notifier = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert report.details["found_icon"] is True
    assert report.details["quick_challenged"] is True
    assert report.details["reward_claimed"] is True
    assert game.icon_clicks == 1
    assert game.qc_clicks == 1
    assert game.claim_clicks == 1
    assert game.screen == "done"
    assert any("收下獎勵" in msg for msg in notifier.history)


def test_rebel_raid_ends_cleanly_when_icon_not_found() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=False)
    ctx, notifier = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert report.details["found_icon"] is False
    assert report.details["quick_challenged"] is False
    assert report.details["reward_claimed"] is False
    assert report.details["reason"] == "icon_not_found"
    assert game.icon_clicks == 0
    assert game.qc_clicks == 0
    assert game.claim_clicks == 0
    assert game.screen == "city"
    assert any("無叛軍突襲圖示" in msg for msg in notifier.history)


def test_rebel_raid_ignores_icon_outside_top_left_roi() -> None:
    # Placed in bottom-right corner outside top-left ROI [0.0, 0.0, 0.50, 0.45]
    game = SimulatedRebelRaidGame(has_rebel_icon=True, icon_pos=(460, 820))
    ctx, _ = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert report.details["found_icon"] is False
    assert report.details["reason"] == "icon_not_found"
    assert game.icon_clicks == 0


def test_rebel_raid_retries_icon_click_when_first_tap_dropped() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, drop_first_icon_click=True)
    ctx, _ = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert game.icon_clicks == 2
    assert game.qc_clicks == 1
    assert game.claim_clicks == 1
    assert game.screen == "done"


def test_rebel_raid_retries_quick_challenge_when_first_tap_dropped() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, drop_first_qc_click=True)
    ctx, _ = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert game.icon_clicks == 1
    assert game.qc_clicks == 2
    assert game.claim_clicks == 1
    assert game.screen == "done"


def test_rebel_raid_skips_when_quick_challenge_disabled_grayscale() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, quick_challenge_grayscale=True)

    # Provide OCR fallback pointing at the grayscale quick_challenge button inside ROI [0.05, 0.25, 0.95, 0.95]
    # Frame ROI origin: x1 = int(0.05*608)=30, y1 = int(0.25*1080)=270; qc_pos=(240,740) -> local=(210,470)
    # With ocr_upscale_factor=2.0 -> upscaled=(420, 940) to (676, 1018)
    def _ocr(_img: np.ndarray):
        if game.screen == "challenge_modal":
            return [[[[420, 940], [676, 940], [676, 1018], [420, 1018]], "快速挑戰", 0.97]]
        return []

    ctx, notifier = _make_ctx(game, ocr_backend=_ocr)

    report = RebelRaidTask().run(ctx)

    assert report.success is True
    assert report.details["found_icon"] is True
    assert report.details["quick_challenged"] is False
    assert report.details["reward_claimed"] is False
    assert report.details["reason"] == "quick_challenge_disabled"
    assert game.qc_clicks == 0
    assert any("不可點擊" in msg for msg in notifier.history)


def test_rebel_raid_fails_when_quick_challenge_missing() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, show_quick_challenge=False)
    ctx, _ = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is False
    assert report.details["step"] == "quick_challenge"
    assert report.details["found_icon"] is True
    assert report.details["quick_challenged"] is False


def test_rebel_raid_fails_when_claim_reward_missing() -> None:
    game = SimulatedRebelRaidGame(has_rebel_icon=True, show_claim_reward=False)
    ctx, _ = _make_ctx(game)

    report = RebelRaidTask().run(ctx)

    assert report.success is False
    assert report.details["step"] == "claim_reward"
    assert report.details["found_icon"] is True
    assert report.details["quick_challenged"] is True
    assert report.details["reward_claimed"] is False


def test_registry_discovers_rebel_raid_and_config_enables_it() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("rebel_raid") == "python-plugin"

    task, task_cfg = reg.create_task("rebel_raid")
    assert task.name == "rebel_raid"
    assert task_cfg.get("task_name") == "rebel_raid"

    with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as fh:
        app_cfg = yaml.safe_load(fh)
    assert "rebel_raid" in app_cfg.get("enabled_tasks", [])
