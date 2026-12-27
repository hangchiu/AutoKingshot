"""End-to-end simulation tests for OnlineRewardTask (線上獎勵) on 608x1080 frames."""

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
from tasks.plugins.online_reward import OnlineRewardTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_badge(size: tuple[int, int], bg_bgr: tuple[int, int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    for _ in range(5):
        p1 = (int(rng.integers(3, w - 3)), int(rng.integers(3, h - 3)))
        p2 = (int(rng.integers(3, w - 3)), int(rng.integers(3, h - 3)))
        color = (
            int(rng.integers(20, 255)),
            int(rng.integers(20, 255)),
            int(rng.integers(20, 255)),
        )
        cv2.line(img, p1, p2, color, 2)
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (255, 255, 255), 2)
    return img


def _save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())


class SimulatedOnlineRewardGame:
    """Simulates Kingshot's 5-step Online Reward UI using real left_arrow & tab_daily assets."""

    def __init__(
        self,
        assets_dir: Path,
        has_online_reward: bool = True,
        show_close_arrow: bool = True,
        arrow_click_offset: tuple[int, int] = (0, 0),
    ) -> None:
        self.screen = "city"  # city -> sidebar -> daily_list -> arrow_guide -> reward_popup -> done
        self.has_online_reward = has_online_reward
        self.show_close_arrow = show_close_arrow
        self.arrow_click_offset = arrow_click_offset
        self.reward_claimed = False
        self.popup_dismissed = False
        self.sidebar_collapsed = False
        self.sidebar_collapsed_via_arrow = False
        self.clicked_right_blank = False

        # Load the real cropped templates committed in assets/online_reward/
        self.tpl_left_arrow = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/left_arrow.png"))
        self.tpl_close_arrow = cv2.imread(
            str(PROJECT_ROOT / "assets/online_reward/left_arrow_close.png")
        )
        self.tpl_tab_daily = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/tab_daily.png"))
        assert self.tpl_left_arrow is not None
        assert self.tpl_close_arrow is not None
        assert self.tpl_tab_daily is not None

        self.tpl_online_reward = _make_badge((44, 150), (40, 175, 220), seed=31)
        self.tpl_system_arrow = _make_badge((48, 48), (30, 210, 250), seed=32)

        _save_png(assets_dir / "online_reward/left_arrow.png", self.tpl_left_arrow)
        _save_png(assets_dir / "online_reward/left_arrow_close.png", self.tpl_close_arrow)
        _save_png(assets_dir / "online_reward/tab_daily.png", self.tpl_tab_daily)
        _save_png(assets_dir / "online_reward/btn_online_reward.png", self.tpl_online_reward)
        _save_png(assets_dir / "online_reward/system_arrow.png", self.tpl_system_arrow)

        self.left_arrow_pos = (4, 470)
        self.close_arrow_pos = (335, 470)
        self.tab_daily_pos = (140, 260)
        self.online_reward_pos = (50, 420)
        self.system_arrow_pos = (280, 520)

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 32, dtype=np.uint8)
        if self.screen == "city":
            x, y = self.left_arrow_pos
            h, w = self.tpl_left_arrow.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_left_arrow
        elif self.screen == "sidebar":
            x, y = self.tab_daily_pos
            h, w = self.tpl_tab_daily.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_tab_daily
            if self.show_close_arrow:
                cx, cy = self.close_arrow_pos
                ch, cw = self.tpl_close_arrow.shape[:2]
                frame[cy : cy + ch, cx : cx + cw] = self.tpl_close_arrow
        elif self.screen == "daily_list":
            x, y = self.tab_daily_pos
            h, w = self.tpl_tab_daily.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_tab_daily
            if self.show_close_arrow:
                cx, cy = self.close_arrow_pos
                ch, cw = self.tpl_close_arrow.shape[:2]
                frame[cy : cy + ch, cx : cx + cw] = self.tpl_close_arrow
            if self.has_online_reward:
                rx, ry = self.online_reward_pos
                rh, rw = self.tpl_online_reward.shape[:2]
                frame[ry : ry + rh, rx : rx + rw] = self.tpl_online_reward
        elif self.screen == "arrow_guide":
            ax, ay = self.system_arrow_pos
            ah, aw = self.tpl_system_arrow.shape[:2]
            frame[ay : ay + ah, ax : ax + aw] = self.tpl_system_arrow
        return frame

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], shape: tuple[int, int]) -> bool:
        bx, by = pos
        bh, bw = shape
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            if self._hit(x, y, self.left_arrow_pos, self.tpl_left_arrow.shape[:2]):
                self.screen = "sidebar"
        elif self.screen == "sidebar":
            if self._hit(x, y, self.tab_daily_pos, self.tpl_tab_daily.shape[:2]):
                self.screen = "daily_list"
        elif self.screen == "daily_list":
            if self.has_online_reward and self._hit(
                x, y, self.online_reward_pos, self.tpl_online_reward.shape[:2]
            ):
                self.screen = "arrow_guide"
            elif self.show_close_arrow and self._hit(
                x, y, self.close_arrow_pos, self.tpl_close_arrow.shape[:2]
            ):
                self.sidebar_collapsed = True
                self.sidebar_collapsed_via_arrow = True
                self.screen = "city"
            elif x > 450:
                self.clicked_right_blank = True
        elif self.screen == "arrow_guide":
            ax, ay = self.system_arrow_pos
            ah, aw = self.tpl_system_arrow.shape[:2]
            target_pos = (ax + self.arrow_click_offset[0], ay + self.arrow_click_offset[1])
            if self._hit(x, y, target_pos, (ah, aw)):
                self.reward_claimed = True
                self.screen = "reward_popup"
        elif self.screen == "reward_popup":
            self.popup_dismissed = True
            self.screen = "done"


def _make_ctx(
    tmp_path: Path,
    game: SimulatedOnlineRewardGame,
    ocr_backend=None,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[TaskContext, Notifier]:
    cfg: dict[str, Any] = {
        "left_arrow": {
            "type": "template",
            "template": "online_reward/left_arrow.png",
            "roi": [0.0, 0.15, 0.15, 0.85],
            "threshold": 0.78,
        },
        "close_left_arrow": {
            "type": "template",
            "template": "online_reward/left_arrow_close.png",
            "roi": [0.0, 0.15, 0.92, 0.85],
            "threshold": 0.78,
            "scales": [0.92, 0.96, 1.0, 1.04, 1.08],
        },
        "daily_tab": {
            "type": "template",
            "template": "online_reward/tab_daily.png",
            "roi": [0.0, 0.15, 0.70, 0.70],
            "threshold": 0.78,
        },
        "online_reward_item": {
            "type": "template",
            "template": "online_reward/btn_online_reward.png",
            "roi": [0.0, 0.18, 0.75, 0.88],
            "threshold": 0.78,
        },
        "system_arrow": {
            "type": "template",
            "template": "online_reward/system_arrow.png",
            "roi": [0.0, 0.08, 1.0, 0.92],
            "threshold": 0.75,
        },
        "online_reward_find_timeout_sec": 0.3,
        "close_arrow_timeout_sec": 0.3,
        "system_arrow_timeout_sec": 0.5,
        "sidebar_open_timeout_sec": 0.5,
        "after_item_click_min_sec": 0.0,
        "after_item_click_max_sec": 0.0,
        "before_dismiss_min_sec": 0.0,
        "before_dismiss_max_sec": 0.0,
        "check_countdown_before_click": ocr_backend is not None,
    }
    if extra_cfg:
        cfg.update(extra_cfg)

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=game.render, on_click=game.handle_click),
        vision=VisionEngine(
            assets_dir=tmp_path,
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


def test_online_reward_full_five_step_flow(tmp_path: Path) -> None:
    game = SimulatedOnlineRewardGame(assets_dir=tmp_path, has_online_reward=True)
    ctx, notifier = _make_ctx(tmp_path, game)

    report = OnlineRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is True
    assert game.reward_claimed is True
    assert game.popup_dismissed is True
    assert game.screen == "done"
    assert any("線上獎勵" in msg for msg in notifier.history)


def test_online_reward_not_available_collapses_sidebar_via_left_arrow(tmp_path: Path) -> None:
    game = SimulatedOnlineRewardGame(assets_dir=tmp_path, has_online_reward=False)
    ctx, notifier = _make_ctx(tmp_path, game)

    report = OnlineRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["sidebar_collapsed"] is True
    assert game.sidebar_collapsed is True
    assert game.sidebar_collapsed_via_arrow is True
    assert game.clicked_right_blank is False
    assert game.screen == "city"
    assert any("無可領取" in msg for msg in notifier.history)


def test_online_reward_skips_when_countdown_timer_detected(tmp_path: Path) -> None:
    game = SimulatedOnlineRewardGame(assets_dir=tmp_path, has_online_reward=True)
    ctx, notifier = _make_ctx(
        tmp_path,
        game,
        ocr_backend=lambda _img: [[[[10, 10], [80, 10], [80, 30], [10, 30]], "04:32", 0.96]],
    )

    report = OnlineRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["sidebar_collapsed"] is True
    assert game.reward_claimed is False
    assert game.sidebar_collapsed is True
    assert game.sidebar_collapsed_via_arrow is True
    assert game.clicked_right_blank is False
    assert game.screen == "city"
    assert any("倒數" in msg for msg in notifier.history)


def test_online_reward_does_not_click_right_blank_when_close_arrow_missing(
    tmp_path: Path,
) -> None:
    game = SimulatedOnlineRewardGame(
        assets_dir=tmp_path, has_online_reward=False, show_close_arrow=False
    )
    ctx, notifier = _make_ctx(tmp_path, game)

    report = OnlineRewardTask().run(ctx)

    assert report.success is True
    assert report.details["claimed"] is False
    assert report.details["sidebar_collapsed"] is False
    assert game.sidebar_collapsed is False
    assert game.clicked_right_blank is False
    assert any("無可領取" in msg for msg in notifier.history)


def test_online_reward_supports_system_arrow_click_offset(tmp_path: Path) -> None:
    game = SimulatedOnlineRewardGame(
        assets_dir=tmp_path, has_online_reward=True, arrow_click_offset=(0, 40)
    )
    ctx, _ = _make_ctx(
        tmp_path, game, extra_cfg={"system_arrow_click_offset": [0, 40]}
    )

    report = OnlineRewardTask().run(ctx)

    assert report.success is True
    assert game.reward_claimed is True
    assert game.popup_dismissed is True


def test_online_reward_yaml_uses_left_close_arrow_template() -> None:
    with (PROJECT_ROOT / "tasks/configs/online_reward.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert cfg["collapse_sidebar_if_none"] is True
    assert cfg["close_left_arrow"]["template"] == "online_reward/left_arrow_close.png"
    assert "sidebar_collapse_point" not in cfg
    assert (PROJECT_ROOT / "assets/online_reward/left_arrow_close.png").is_file()


def test_registry_discovers_online_reward() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("online_reward") == "python-plugin"
