"""End-to-end simulation tests for AutoDecreeTask (自動點擊法令) on 608x1080 frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from core.controller import MockController
from core.engine import TaskContext
from core.exceptions import StopRequested
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine
from tasks.plugins.auto_decree import AutoDecreeTask


def _make_badge(
    size: tuple[int, int], bg_bgr: tuple[int, int, int], seed: int
) -> np.ndarray:
    """Create a uniquely patterned colored badge for reliable OpenCV matching."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    for _ in range(5):
        p1 = (int(rng.integers(4, w - 4)), int(rng.integers(4, h - 4)))
        p2 = (int(rng.integers(4, w - 4)), int(rng.integers(4, h - 4)))
        color = (
            int(rng.integers(20, 255)),
            int(rng.integers(20, 255)),
            int(rng.integers(20, 255)),
        )
        cv2.line(img, p1, p2, color, 2)
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (250, 250, 250), 2)
    return img


def _to_gray_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def _save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())


class SimulatedKingshotGame:
    """Simulates a 608x1080 Kingshot UI for testing the full AutoDecreeTask flow."""

    def __init__(
        self,
        assets_dir: Path,
        initial_cooldowns: dict[str, bool],
        detail_only_cooldowns: set[str] | None = None,
    ) -> None:
        self.screen = "city"  # "city" | "decree_list" | "decree_detail"
        self.selected_decree: str | None = None
        self.cooldowns = dict(initial_cooldowns)
        self.detail_only_cooldowns = set(detail_only_cooldowns or set())
        self.published_history: list[str] = []

        # Create template assets
        self.tpl_scales = _make_badge((48, 48), (40, 170, 230), seed=1)
        self.tpl_title = _make_badge((44, 180), (50, 120, 200), seed=2)
        self.tpl_publish = _make_badge((54, 160), (40, 200, 70), seed=3)
        self.tpl_close = _make_badge((36, 36), (40, 60, 220), seed=4)
        self.tpl_decrees = {
            "urgent_production": _make_badge((76, 120), (30, 160, 240), seed=11),
            "accelerate_construction": _make_badge((76, 120), (220, 140, 30), seed=12),
            "efficient_work": _make_badge((76, 120), (60, 200, 120), seed=13),
        }

        _save_png(assets_dir / "auto_decree/scales_icon.png", self.tpl_scales)
        _save_png(assets_dir / "auto_decree/decree_window_title.png", self.tpl_title)
        _save_png(assets_dir / "auto_decree/btn_publish.png", self.tpl_publish)
        _save_png(assets_dir / "auto_decree/btn_close.png", self.tpl_close)
        _save_png(
            assets_dir / "auto_decree/decree_urgent_production.png",
            self.tpl_decrees["urgent_production"],
        )
        _save_png(
            assets_dir / "auto_decree/decree_accelerate_construction.png",
            self.tpl_decrees["accelerate_construction"],
        )
        _save_png(
            assets_dir / "auto_decree/decree_efficient_work.png",
            self.tpl_decrees["efficient_work"],
        )
        real_back = cv2.imread(
            str(Path(__file__).resolve().parent.parent / "assets/auto_decree/btn_back.png")
        )
        assert real_back is not None
        self.tpl_back = real_back
        _save_png(assets_dir / "auto_decree/btn_back.png", self.tpl_back)

        # Layout coordinates on 608x1080
        self.scales_pos = (520, 180)  # (x, y)
        self.back_pos = (16, 24)
        self.title_pos = (214, 110)
        self.decree_positions = {
            "urgent_production": (70, 310),
            "accelerate_construction": (244, 310),
            "efficient_work": (418, 310),
        }
        self.publish_pos = (224, 760)
        self.close_pos = (520, 160)

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 28, dtype=np.uint8)
        if self.screen == "city":
            x, y = self.scales_pos
            h, w = self.tpl_scales.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_scales
            return frame

        # Decree list or detail view shows the back arrow + title + cards
        bx, by = self.back_pos
        bh_back, bw_back = self.tpl_back.shape[:2]
        frame[by : by + bh_back, bx : bx + bw_back] = self.tpl_back

        tx, ty = self.title_pos
        th, tw = self.tpl_title.shape[:2]
        frame[ty : ty + th, tx : tx + tw] = self.tpl_title

        for key, (dx, dy) in self.decree_positions.items():
            badge = self.tpl_decrees[key]
            bh, bw = badge.shape[:2]
            if self.cooldowns.get(key, False) and key not in self.detail_only_cooldowns:
                frame[dy : dy + bh, dx : dx + bw] = _to_gray_bgr(badge)
            else:
                frame[dy : dy + bh, dx : dx + bw] = badge

        if self.screen == "decree_detail" and self.selected_decree is not None:
            px, py = self.publish_pos
            ph, pw = self.tpl_publish.shape[:2]
            if self.cooldowns.get(self.selected_decree, False):
                frame[py : py + ph, px : px + pw] = _to_gray_bgr(self.tpl_publish)
            else:
                frame[py : py + ph, px : px + pw] = self.tpl_publish

            cx, cy = self.close_pos
            ch, cw = self.tpl_close.shape[:2]
            frame[cy : cy + ch, cx : cx + cw] = self.tpl_close

        return frame

    @staticmethod
    def _hit(x: int, y: int, pos: tuple[int, int], shape: tuple[int, int]) -> bool:
        bx, by = pos
        bh, bw = shape
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            if self._hit(x, y, self.scales_pos, self.tpl_scales.shape[:2]):
                self.screen = "decree_list"
            return

        if self.screen == "decree_detail":
            if self._hit(x, y, self.publish_pos, self.tpl_publish.shape[:2]):
                assert self.selected_decree is not None
                if not self.cooldowns.get(self.selected_decree, False):
                    self.cooldowns[self.selected_decree] = True
                    self.published_history.append(self.selected_decree)
                    self.screen = "decree_list"
                    self.selected_decree = None
                return
            if self._hit(x, y, self.close_pos, self.tpl_close.shape[:2]):
                self.screen = "decree_list"
                self.selected_decree = None
                return

        if self.screen == "decree_list":
            if self._hit(x, y, self.back_pos, self.tpl_back.shape[:2]):
                self.screen = "city"
                return
            for key, pos in self.decree_positions.items():
                if self._hit(x, y, pos, self.tpl_decrees[key].shape[:2]):
                    self.selected_decree = key
                    self.screen = "decree_detail"
                    return


def _build_ctx(
    tmp_path: Path,
    game: SimulatedKingshotGame,
    should_stop=None,
) -> tuple[TaskContext, MockController, Notifier]:
    app_cfg = AppConfig()
    controller = MockController(frame_provider=game.render, on_click=game.handle_click)
    vision = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=False),
        reference_size=(608, 1080),
    )
    humanizer = Humanizer(
        config=HumanizeConfig(
            click_jitter_ratio=0.05,
            click_hold_min_sec=0.0,
            click_hold_max_sec=0.0,
            action_delay_min_sec=0.0,
            action_delay_max_sec=0.0,
        ),
        should_stop=should_stop,
    )
    notifier = Notifier(beep_on_notify=False)

    task_cfg: dict[str, Any] = {
        "scales_icon": {
            "type": "template",
            "template": "auto_decree/scales_icon.png",
            "threshold": 0.80,
        },
        "decree_window_marker": {
            "type": "template",
            "template": "auto_decree/decree_window_title.png",
            "threshold": 0.80,
        },
        "decrees": [
            {
                "id": "urgent_production",
                "name": "立即生產",
                "detect": {
                    "type": "template",
                    "template": "auto_decree/decree_urgent_production.png",
                    "threshold": 0.80,
                },
            },
            {
                "id": "accelerate_construction",
                "name": "加速建造",
                "detect": {
                    "type": "template",
                    "template": "auto_decree/decree_accelerate_construction.png",
                    "threshold": 0.80,
                },
            },
            {
                "id": "efficient_work",
                "name": "效率工作",
                "detect": {
                    "type": "template",
                    "template": "auto_decree/decree_efficient_work.png",
                    "threshold": 0.80,
                },
            },
        ],
        "cooldown_box_expand": [0.0, 0.0, 0.0, 0.0],
        "cooldown_detection": {
            "use_ocr_timer": False,
            "use_card_saturation": True,
            "card_saturation_threshold": 40.0,
            "check_publish_button_saturation": True,
            "publish_min_saturation": 45.0,
        },
        "publish_button": {
            "type": "template",
            "template": "auto_decree/btn_publish.png",
            "threshold": 0.80,
        },
        "detail_close_button": {
            "type": "template",
            "template": "auto_decree/btn_close.png",
            "threshold": 0.80,
        },
        "window_open_timeout_sec": 1.0,
        "publish_wait_timeout_sec": 1.0,
    }
    ctx = TaskContext(
        app_config=app_cfg,
        controller=controller,
        vision=vision,
        humanizer=humanizer,
        notifier=notifier,
        task_config=task_cfg,
    )
    return ctx, controller, notifier


def test_auto_decree_publishes_available_and_skips_cooldown(tmp_path: Path) -> None:
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": False,
            "accelerate_construction": True,  # on cooldown
            "efficient_work": False,
        },
    )
    ctx, _, notifier = _build_ctx(tmp_path, game)

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["urgent_production", "efficient_work"]
    assert report.details["published"] == ["立即生產", "效率工作"]
    assert len(report.details["cooldown"]) == 1
    assert report.details["cooldown"][0]["name"] == "加速建造"
    assert any("無閒置法令" in msg for msg in notifier.history)


def test_auto_decree_all_on_cooldown_notifies_no_idle_decree(tmp_path: Path) -> None:
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": True,
        },
    )
    ctx, _, notifier = _build_ctx(tmp_path, game)

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == []
    assert len(report.details["cooldown"]) == 3
    assert any("無閒置法令" in msg for msg in notifier.history)


def test_auto_decree_detail_publish_button_gray_safeguard(tmp_path: Path) -> None:
    """Even if a decree card looks colorful, a grayed-out '發佈' button must not be clicked."""
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": False,
            "efficient_work": True,
        },
        detail_only_cooldowns={"urgent_production"},
    )
    ctx, _, notifier = _build_ctx(tmp_path, game)

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["accelerate_construction"]
    assert report.details["published"] == ["加速建造"]
    assert {c["name"] for c in report.details["cooldown"]} == {"立即生產", "效率工作"}
    assert any("無閒置法令" in msg for msg in notifier.history)


def test_auto_decree_respects_emergency_stop(tmp_path: Path) -> None:
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": False,
            "accelerate_construction": False,
            "efficient_work": False,
        },
    )
    ctx, _, _ = _build_ctx(tmp_path, game, should_stop=lambda: True)

    with pytest.raises(StopRequested):
        AutoDecreeTask().run(ctx)


def test_auto_decree_clicks_back_arrow_to_return_to_town(tmp_path: Path) -> None:
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": True,
        },
    )
    ctx, _, notifier = _build_ctx(tmp_path, game)
    ctx.task_config["close_after_done"] = True
    ctx.task_config["close_wait_timeout_sec"] = 0.4
    ctx.task_config["close_button"] = {
        "type": "template",
        "template": "auto_decree/btn_back.png",
        "roi": [0.0, 0.0, 0.50, 0.25],
        "threshold": 0.78,
        "check_color": True,
    }

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert any("無閒置法令" in msg for msg in notifier.history)
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


def test_auto_decree_matches_real_publish_button_template(tmp_path: Path) -> None:
    real_pub = cv2.imread(
        str(Path(__file__).resolve().parent.parent / "assets/auto_decree/btn_publish.png")
    )
    assert real_pub is not None

    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": False,
        },
    )
    game.tpl_publish = real_pub
    _save_png(tmp_path / "auto_decree/btn_publish.png", real_pub)

    ctx, _, _ = _build_ctx(tmp_path, game)
    ctx.task_config["publish_button"] = {
        "type": "auto",
        "template": "auto_decree/btn_publish.png",
        "ocr_text": ["頒布", "頒佈", "颁布", "發佈", "發布", "发布"],
        "roi": [0.10, 0.50, 0.90, 0.96],
        "threshold": 0.78,
    }

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["efficient_work"]
    assert report.details["published"] == ["效率工作"]


def test_auto_decree_card_cooldown_template_skips_colorful_card(tmp_path: Path) -> None:
    """Colorful card showing real cooldown_card.png ('冷卻中') below it is skipped without clicking."""
    assets_root = Path(__file__).resolve().parent.parent / "assets/auto_decree"
    real_cd_card = cv2.imread(str(assets_root / "cooldown_card.png"))
    assert real_cd_card is not None

    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": False,
            "accelerate_construction": True,
            "efficient_work": False,
        },
        # Keep accelerate_construction card colorful (saturation > 42), only mark via cooldown_card.png
        detail_only_cooldowns={"accelerate_construction"},
    )
    _save_png(tmp_path / "auto_decree/cooldown_card.png", real_cd_card)

    orig_render = game.render

    def render_with_card_cooldown() -> np.ndarray:
        frame = orig_render()
        if game.screen == "decree_list":
            dx, dy = game.decree_positions["accelerate_construction"]
            ch, cw = real_cd_card.shape[:2]
            # Place '冷卻中' right below the accelerate_construction card
            frame[dy + 82 : dy + 82 + ch, dx + 20 : dx + 20 + cw] = real_cd_card
        return frame

    game.render = render_with_card_cooldown  # type: ignore[method-assign]

    ctx, controller, _ = _build_ctx(tmp_path, game)
    ctx.task_config["cooldown_box_expand"] = [0.06, 0.12, 0.06, 0.14]
    ctx.task_config["cooldown_detection"]["cooldown_templates"] = [
        "auto_decree/cooldown_card.png"
    ]

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["urgent_production", "efficient_work"]
    assert report.details["cooldown"][0]["name"] == "加速建造"
    assert "cooldown_card.png" in report.details["cooldown"][0]["reason"]
    # Verify accelerate_construction card was never clicked (only scales + 2 decrees + 2 publish = 5 clicks)
    assert len(controller.clicks) == 5


def test_auto_decree_detail_cooldown_clicks_top_left_back_to_list_and_continues(
    tmp_path: Path,
) -> None:
    """If card cooldown check misses and opens detail page showing '冷卻中', click top-left back arrow to return to list and continue."""
    assets_root = Path(__file__).resolve().parent.parent / "assets/auto_decree"
    real_cd_detail = cv2.imread(str(assets_root / "cooldown_detail.png"))
    real_detail_back = cv2.imread(str(assets_root / "btn_detail_back.png"))
    assert real_cd_detail is not None
    assert real_detail_back is not None

    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": False,
        },
        # Simulate card check missing 'accelerate_construction' -> clicks into detail page
        detail_only_cooldowns={"accelerate_construction"},
    )
    _save_png(tmp_path / "auto_decree/cooldown_detail.png", real_cd_detail)
    _save_png(tmp_path / "auto_decree/btn_detail_back.png", real_detail_back)

    detail_back_pos = (14, 22)
    orig_render = game.render
    orig_click = game.handle_click

    def render_detail_with_cooldown() -> np.ndarray:
        frame = orig_render()
        if game.screen == "decree_detail" and game.selected_decree == "accelerate_construction":
            # Replace detail screen with real top-left back arrow + real '冷卻中' (no publish button)
            frame = np.full((1080, 608, 3), 35, dtype=np.uint8)
            bx, by = detail_back_pos
            bh, bw = real_detail_back.shape[:2]
            frame[by : by + bh, bx : bx + bw] = real_detail_back
            ch, cw = real_cd_detail.shape[:2]
            frame[780 : 780 + ch, 260 : 260 + cw] = real_cd_detail
        return frame

    def handle_click_with_detail_back(x: int, y: int) -> None:
        if game.screen == "decree_detail" and game.selected_decree == "accelerate_construction":
            bx, by = detail_back_pos
            bh, bw = real_detail_back.shape[:2]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                game.screen = "decree_list"
                game.selected_decree = None
                return
        orig_click(x, y)

    game.render = render_detail_with_cooldown  # type: ignore[method-assign]
    game.handle_click = handle_click_with_detail_back  # type: ignore[method-assign]

    ctx, _, notifier = _build_ctx(tmp_path, game)
    ctx.task_config["cooldown_detection"]["detail_cooldown_templates"] = [
        "auto_decree/cooldown_detail.png"
    ]
    ctx.task_config["detail_back_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_detail_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]
    ctx.task_config["close_after_done"] = True
    ctx.task_config["close_wait_timeout_sec"] = 0.4
    ctx.task_config["close_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    # Returned to list from cooldown detail page and still published '效率工作'!
    assert game.published_history == ["efficient_work"]
    assert report.details["published"] == ["效率工作"]
    cd_map = {c["name"]: c["reason"] for c in report.details["cooldown"]}
    assert "加速建造" in cd_map and "cooldown_detail.png" in cd_map["加速建造"]
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"
    assert any("無閒置法令" in m for m in notifier.history)


def test_auto_decree_ignores_rule_description_cooldown_time_text(tmp_path: Path) -> None:
    """Rule description text like '冷卻時間：24小時' must NOT block publishing an active decree."""
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": False,
        },
    )
    ctx, _, _ = _build_ctx(tmp_path, game)
    # Enable fake OCR returning the rule description text '冷卻時間：24小時' on the detail screen
    ctx.vision = VisionEngine(
        assets_dir=tmp_path,
        config=VisionConfig(enable_ocr=True, ocr_upscale_factor=1.0),
        reference_size=(608, 1080),
        ocr_backend=lambda _img: [
            [[[10, 10], [180, 10], [180, 34], [10, 34]], "冷卻時間：24小時", 0.98]
        ],
    )
    ctx.task_config["cooldown_detection"]["use_ocr_timer"] = True
    ctx.task_config["cooldown_detection"]["use_card_saturation"] = True

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["efficient_work"]
    assert report.details["published"] == ["效率工作"]


def test_auto_decree_matches_real_scales_icon_bottom_right_with_scale_drift(
    tmp_path: Path,
) -> None:
    """Built-in cropped scales_icon.png matches in bottom-right ROI even with varied bg and slight scale drift."""
    real_scales = cv2.imread(
        str(Path(__file__).resolve().parent.parent / "assets/auto_decree/scales_icon.png")
    )
    assert real_scales is not None

    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": True,
            "efficient_work": False,
        },
    )
    _save_png(tmp_path / "auto_decree/scales_icon.png", real_scales)

    # Render a slightly scaled (1.06x) real scales icon in the bottom-right corner on a bright snowy bg
    scaled_w = int(round(real_scales.shape[1] * 1.06))
    scaled_h = int(round(real_scales.shape[0] * 1.06))
    drifted_scales = cv2.resize(real_scales, (scaled_w, scaled_h), interpolation=cv2.INTER_CUBIC)
    scales_pos = (528, 825)
    game.tpl_scales = drifted_scales
    game.scales_pos = scales_pos

    orig_render = game.render

    def render_snowy_city() -> np.ndarray:
        if game.screen == "city":
            frame = np.full((1080, 608, 3), (235, 230, 220), dtype=np.uint8)
            x, y = game.scales_pos
            h, w = game.tpl_scales.shape[:2]
            frame[y : y + h, x : x + w] = game.tpl_scales
            return frame
        return orig_render()

    game.render = render_snowy_city  # type: ignore[method-assign]

    ctx, _, _ = _build_ctx(tmp_path, game)
    ctx.task_config["scales_icon"] = {
        "type": "template",
        "template": "auto_decree/scales_icon.png",
        "roi": [0.50, 0.50, 1.0, 1.0],
        "threshold": 0.76,
        "check_color": True,
        "max_color_diff": 35.0,
        "scales": [1.0, 0.96, 1.04, 0.92, 1.08],
    }

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["efficient_work"]
    assert report.details["published"] == ["效率工作"]


def test_auto_decree_stays_on_detail_after_publish_returns_to_list_and_completes_all(
    tmp_path: Path,
) -> None:
    """If publishing a decree keeps the game on the detail screen, back out to the list to finish remaining decrees before exiting to town."""
    assets_root = Path(__file__).resolve().parent.parent / "assets/auto_decree"
    real_cd_detail = cv2.imread(str(assets_root / "cooldown_detail.png"))
    real_detail_back = cv2.imread(str(assets_root / "btn_detail_back.png"))
    assert real_cd_detail is not None
    assert real_detail_back is not None

    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": False,
            "accelerate_construction": True,
            "efficient_work": False,
        },
    )
    _save_png(tmp_path / "auto_decree/cooldown_detail.png", real_cd_detail)
    _save_png(tmp_path / "auto_decree/btn_detail_back.png", real_detail_back)

    detail_back_pos = (14, 22)
    orig_render = game.render
    orig_click = game.handle_click

    def render_full_detail() -> np.ndarray:
        if game.screen == "decree_detail" and game.selected_decree is not None:
            frame = np.full((1080, 608, 3), 35, dtype=np.uint8)
            bx, by = detail_back_pos
            bh, bw = real_detail_back.shape[:2]
            frame[by : by + bh, bx : bx + bw] = real_detail_back
            if game.cooldowns.get(game.selected_decree, False):
                ch, cw = real_cd_detail.shape[:2]
                frame[780 : 780 + ch, 260 : 260 + cw] = real_cd_detail
            else:
                px, py = game.publish_pos
                ph, pw = game.tpl_publish.shape[:2]
                frame[py : py + ph, px : px + pw] = game.tpl_publish
            return frame
        return orig_render()

    def handle_click_stay_on_detail(x: int, y: int) -> None:
        if game.screen == "decree_detail" and game.selected_decree is not None:
            if game._hit(x, y, game.publish_pos, game.tpl_publish.shape[:2]):
                if not game.cooldowns.get(game.selected_decree, False):
                    game.cooldowns[game.selected_decree] = True
                    game.published_history.append(game.selected_decree)
                    # Stay on detail screen (do NOT auto-return to decree_list)
                return
            bx, by = detail_back_pos
            bh, bw = real_detail_back.shape[:2]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                game.screen = "decree_list"
                game.selected_decree = None
                return
        orig_click(x, y)

    game.render = render_full_detail  # type: ignore[method-assign]
    game.handle_click = handle_click_stay_on_detail  # type: ignore[method-assign]

    ctx, _, _ = _build_ctx(tmp_path, game)
    ctx.task_config["return_to_list_timeout_sec"] = 0.05
    ctx.task_config["decree_locate_timeout_sec"] = 0.05
    ctx.task_config["detail_back_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_detail_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]
    ctx.task_config["close_after_done"] = True
    ctx.task_config["close_wait_timeout_sec"] = 0.2
    ctx.task_config["close_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]

    report = AutoDecreeTask().run(ctx)

    assert report.success is True
    assert game.published_history == ["urgent_production", "efficient_work"]
    assert report.details["all_decrees_completed"] is True
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


def test_auto_decree_does_not_return_to_town_if_any_decree_unchecked(
    tmp_path: Path,
) -> None:
    """Do NOT click top-left back arrow to exit to town if any of the 3 target decrees could not be evaluated/executed."""
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": True,
            "accelerate_construction": False,
            "efficient_work": False,
        },
    )
    orig_render = game.render

    def render_missing_accelerate() -> np.ndarray:
        frame = orig_render()
        if game.screen == "decree_list":
            # Hide accelerate_construction card so it cannot be located/evaluated
            dx, dy = game.decree_positions["accelerate_construction"]
            bh, bw = game.tpl_decrees["accelerate_construction"].shape[:2]
            frame[dy : dy + bh, dx : dx + bw] = 28
        return frame

    game.render = render_missing_accelerate  # type: ignore[method-assign]

    ctx, _, _ = _build_ctx(tmp_path, game)
    ctx.task_config["decrees"][1]["detect"]["threshold"] = 0.95
    ctx.task_config["decree_list_max_passes"] = 2
    ctx.task_config["decree_locate_timeout_sec"] = 0.05
    ctx.task_config["return_to_list_timeout_sec"] = 0.05
    ctx.task_config["require_all_decrees_before_close"] = True
    ctx.task_config["close_after_done"] = True
    ctx.task_config["close_wait_timeout_sec"] = 0.2
    ctx.task_config["close_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]

    report = AutoDecreeTask().run(ctx)

    assert report.success is False
    assert game.published_history == ["efficient_work"]
    assert report.details["not_found"] == ["加速建造"]
    assert report.details["all_decrees_completed"] is False
    assert report.details["returned_to_town"] is False
    # Must remain on decree_list and NOT exit back to city!
    assert game.screen == "decree_list"


def test_auto_decree_dismiss_detail_never_exits_to_town_when_already_on_list(
    tmp_path: Path,
) -> None:
    """If clicking a decree card drops/lags and stays on decree_list, dismiss_detail must NOT click back arrow to town; retry pass completes all 3 then exits."""
    game = SimulatedKingshotGame(
        assets_dir=tmp_path,
        initial_cooldowns={
            "urgent_production": False,
            "accelerate_construction": True,
            "efficient_work": False,
        },
    )
    dropped_once = {"done": False}
    orig_click = game.handle_click

    def handle_click_drop_first_urgent(x: int, y: int) -> None:
        if (
            game.screen == "decree_list"
            and not dropped_once["done"]
            and game._hit(
                x,
                y,
                game.decree_positions["urgent_production"],
                game.tpl_decrees["urgent_production"].shape[:2],
            )
        ):
            dropped_once["done"] = True
            return  # Simulate lagged click: remain on decree_list
        orig_click(x, y)

    game.handle_click = handle_click_drop_first_urgent  # type: ignore[method-assign]

    ctx, _, _ = _build_ctx(tmp_path, game)
    ctx.task_config["decree_list_max_passes"] = 2
    ctx.task_config["decree_locate_timeout_sec"] = 0.05
    ctx.task_config["publish_wait_timeout_sec"] = 0.05
    ctx.task_config["return_to_list_timeout_sec"] = 0.05
    ctx.task_config["detail_back_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]
    ctx.task_config["close_after_done"] = True
    ctx.task_config["close_wait_timeout_sec"] = 0.2
    ctx.task_config["close_buttons"] = [
        {
            "type": "template",
            "template": "auto_decree/btn_back.png",
            "roi": [0.0, 0.0, 0.50, 0.25],
            "threshold": 0.76,
            "check_color": True,
        }
    ]

    report = AutoDecreeTask().run(ctx)

    assert dropped_once["done"] is True
    assert report.success is True
    assert set(game.published_history) == {"urgent_production", "efficient_work"}
    assert report.details["all_decrees_completed"] is True
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


