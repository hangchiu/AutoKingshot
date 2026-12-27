"""End-to-end simulation tests for PetTreasureTask (寵物尋寶) on 608x1080 frames."""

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
from tasks.plugins.pet_treasure import PetTreasureTask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _box_from_xywh(x: int, y: int, w: int, h: int) -> list[list[float]]:
    return [
        [float(x), float(y)],
        [float(x + w), float(y)],
        [float(x + w), float(y + h)],
        [float(x), float(y + h)],
    ]


def _paste_bgra(canvas: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    """Paste a BGR or BGRA template onto `canvas` at `(x, y)`."""
    h, w = img.shape[:2]
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        roi = canvas[y : y + h, x : x + w].astype(np.float32)
        canvas[y : y + h, x : x + w] = np.clip(bgr * alpha + roi * (1.0 - alpha), 0, 255).astype(
            np.uint8
        )
    else:
        canvas[y : y + h, x : x + w] = img[:, :, :3]


class SimulatedPetTreasureGame:
    """Simulates Kingshot's Pet Treasure flow using real committed templates."""

    def __init__(
        self,
        has_pet_item: bool = True,
        item_countdown_text: str | None = None,
        has_alliance_icon: bool = True,
        alliance_has_red_dot: bool = True,
        alliance_uses_back_arrow: bool = False,
        has_claim_all: bool = True,
        claim_all_gray: bool = False,
        remaining_attempts: int = 5,
        split_count_ocr_boxes: bool = False,
        mixed_script_count_ocr: bool = False,
        render_label_template: bool = True,
        use_quick_hunt_template: bool = True,
    ) -> None:
        # city -> sidebar -> daily_list -> pet_page -> alliance_page -> reward_popup -> alliance_page -> pet_page -> city
        self.screen = "city"
        self.has_pet_item = has_pet_item
        self.item_countdown_text = item_countdown_text
        self.has_alliance_icon = has_alliance_icon
        self.alliance_has_red_dot = alliance_has_red_dot
        self.alliance_uses_back_arrow = alliance_uses_back_arrow
        self.has_claim_all = has_claim_all
        self.claim_all_gray = claim_all_gray
        self.remaining_attempts = remaining_attempts
        self.split_count_ocr_boxes = split_count_ocr_boxes
        self.mixed_script_count_ocr = mixed_script_count_ocr
        self.render_label_template = render_label_template
        self.use_quick_hunt_template = use_quick_hunt_template

        self.entered_alliance_treasure = False
        self.claimed_all = False
        self.popup_dismissed = False
        self.quick_hunt_count = 0
        self.sidebar_collapsed = False

        # Load real templates committed in assets/
        self.tpl_left_arrow = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/left_arrow.png"))
        self.tpl_tab_daily = cv2.imread(str(PROJECT_ROOT / "assets/online_reward/tab_daily.png"))
        self.tpl_back = cv2.imread(str(PROJECT_ROOT / "assets/auto_decree/btn_back.png"))
        self.tpl_close_x = cv2.imread(str(PROJECT_ROOT / "assets/daily_quests/btn_close_x.png"))
        self.tpl_alliance = cv2.imread(
            str(PROJECT_ROOT / "assets/pet_treasure/alliance_treasure_icon.png"),
            cv2.IMREAD_UNCHANGED,
        )
        self.tpl_label_count = cv2.imread(
            str(PROJECT_ROOT / "assets/pet_treasure/label_remaining_count.png"),
            cv2.IMREAD_UNCHANGED,
        )
        self.tpl_quick_hunt = cv2.imread(
            str(PROJECT_ROOT / "assets/pet_treasure/btn_quick_hunt.png")
        )
        assert self.tpl_left_arrow is not None
        assert self.tpl_tab_daily is not None
        assert self.tpl_back is not None
        assert self.tpl_close_x is not None
        assert self.tpl_alliance is not None
        assert self.tpl_label_count is not None
        assert self.tpl_quick_hunt is not None

        # Layout coordinates on 608x1080
        self.left_arrow_pos = (4, 470)
        self.tab_daily_pos = (140, 260)
        self.back_pos = (16, 24)
        self.close_x_pos = (520, 120)
        self.pet_item_box = (40, 440, 140, 36)  # x, y, w, h
        self.alliance_pos = (480, 740)
        self.label_count_pos = (180, 910)
        self.claim_all_box = (210, 820, 180, 48)
        self.quick_hunt_pos = (250, 960)
        qh, qw = self.tpl_quick_hunt.shape[:2]
        self.quick_hunt_box = (self.quick_hunt_pos[0], self.quick_hunt_pos[1], qw, qh)

    def render(self) -> np.ndarray:
        frame = np.full((1080, 608, 3), 30, dtype=np.uint8)
        if self.screen == "city":
            x, y = self.left_arrow_pos
            h, w = self.tpl_left_arrow.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_left_arrow
        elif self.screen in ("sidebar", "daily_list"):
            x, y = self.tab_daily_pos
            h, w = self.tpl_tab_daily.shape[:2]
            frame[y : y + h, x : x + w] = self.tpl_tab_daily
        elif self.screen == "pet_page":
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            frame[by : by + bh, bx : bx + bw] = self.tpl_back

            if self.has_alliance_icon:
                ax, ay = self.alliance_pos
                _paste_bgra(frame, self.tpl_alliance, ax, ay)
                if self.alliance_has_red_dot and not self.claimed_all:
                    # Vivid red notification dot at top-right rim of the chest icon
                    ah, aw = self.tpl_alliance.shape[:2]
                    cv2.circle(frame, (ax + aw - 2, ay - 2), 7, (20, 20, 245), -1)

            if self.render_label_template:
                lx, ly = self.label_count_pos
                _paste_bgra(frame, self.tpl_label_count, lx, ly)

            qx, qy, qw, qh = self.quick_hunt_box
            if self.use_quick_hunt_template:
                frame[qy : qy + qh, qx : qx + qw] = self.tpl_quick_hunt
            else:
                frame[qy : qy + qh, qx : qx + qw] = (200, 190, 40)
        elif self.screen == "alliance_page":
            if self.alliance_uses_back_arrow:
                bx, by = self.back_pos
                bh, bw = self.tpl_back.shape[:2]
                frame[by : by + bh, bx : bx + bw] = self.tpl_back
            else:
                xx, xy = self.close_x_pos
                xh, xw = self.tpl_close_x.shape[:2]
                frame[xy : xy + xh, xx : xx + xw] = self.tpl_close_x

            if self.has_claim_all and not self.claimed_all:
                cx, cy, cw, ch = self.claim_all_box
                color = (120, 120, 120) if self.claim_all_gray else (40, 200, 80)
                frame[cy : cy + ch, cx : cx + cw] = color
        return frame

    def fake_ocr(self, crop: np.ndarray) -> list[list[Any]]:
        """Return OCR results in coordinates relative to the cropped ROI (with upscale=1.0)."""
        h, w = crop.shape[:2]

        if self.screen == "daily_list":
            # Full/wide daily list scan vs narrow countdown box scan
            if w < 380 and h < 120:
                if self.item_countdown_text:
                    return [[_box_from_xywh(10, 10, 80, 20), self.item_countdown_text, 0.96]]
                return []
            if not self.has_pet_item:
                return []
            # daily_list item ROI is [0.0, 0.18, 0.75, 0.88] -> origin (0, 194)
            px, py, pw, ph = self.pet_item_box
            return [[_box_from_xywh(px, py - 194, pw, ph), "寵物尋寶", 0.97]]

        if self.screen == "alliance_page":
            # claim_all ROI [0.05, 0.20, 0.95, 0.98] -> origin (30, 216)
            if self.has_claim_all and not self.claimed_all and h >= 500:
                cx, cy, cw, ch = self.claim_all_box
                return [[_box_from_xywh(cx - 30, cy - 216, cw, ch), "全部領取", 0.96]]
            return []

        if self.screen == "reward_popup":
            return [[_box_from_xywh(160, 120, 180, 30), "點擊空白處繼續", 0.94]]

        if self.screen == "pet_page":
            # 1) Template-anchored padded strip OCR (small height ~87px)
            if h < 140 and w < 360:
                if self.mixed_script_count_ocr:
                    label = f"今日剩餘寻寶次数：{self.remaining_attempts}"
                else:
                    label = f"今日剩餘尋寶次數：{self.remaining_attempts}"
                return [[_box_from_xywh(24, 24, min(w - 30, 210), 26), label, 0.99]]

            # 2) Full remaining_count_roi [0.0, 0.05, 1.0, 0.99] -> h ~ 1015
            if h >= 700:
                if self.split_count_ocr_boxes:
                    return [
                        [_box_from_xywh(180, 850, 175, 24), "今日剩餘尋寶次數：", 0.95],
                        [_box_from_xywh(362, 850, 46, 24), f"{self.remaining_attempts}/5", 0.96],
                    ]
                text = (
                    f"今日剩餘寻寶次数：{self.remaining_attempts}"
                    if self.mixed_script_count_ocr
                    else f"今日剩餘尋寶次數：{self.remaining_attempts}"
                )
                return [[_box_from_xywh(180, 850, 220, 24), text, 0.96]]

            # 3) quick_hunt button ROI [0.02, 0.45, 0.98, 0.99] -> origin (12, 486)
            qx, qy, qw, qh = self.quick_hunt_box
            return [[_box_from_xywh(qx - 12, qy - 486, qw, qh), "快速尋寶", 0.96]]

        return []

    @staticmethod
    def _hit(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
        bx, by, bw, bh = box
        return bx <= x <= bx + bw and by <= y <= by + bh

    def handle_click(self, x: int, y: int) -> None:
        if self.screen == "city":
            lx, ly = self.left_arrow_pos
            lh, lw = self.tpl_left_arrow.shape[:2]
            if self._hit(x, y, (lx, ly, lw, lh)):
                self.screen = "sidebar"
            return

        if self.screen == "sidebar":
            tx, ty = self.tab_daily_pos
            th, tw = self.tpl_tab_daily.shape[:2]
            if self._hit(x, y, (tx, ty, tw, th)):
                self.screen = "daily_list"
            return

        if self.screen == "daily_list":
            if self.has_pet_item and self._hit(x, y, self.pet_item_box):
                self.screen = "pet_page"
                return
            if x > 450:
                self.sidebar_collapsed = True
                self.screen = "city"
            return

        if self.screen == "reward_popup":
            self.popup_dismissed = True
            self.screen = "alliance_page"
            return

        if self.screen == "alliance_page":
            if self.has_claim_all and not self.claimed_all and self._hit(x, y, self.claim_all_box):
                self.claimed_all = True
                self.screen = "reward_popup"
                return
            if self.alliance_uses_back_arrow:
                bx, by = self.back_pos
                bh, bw = self.tpl_back.shape[:2]
                if self._hit(x, y, (bx, by, bw, bh)):
                    self.screen = "pet_page"
            else:
                xx, xy = self.close_x_pos
                xh, xw = self.tpl_close_x.shape[:2]
                if self._hit(x, y, (xx, xy, xw, xh)):
                    self.screen = "pet_page"
            return

        if self.screen == "pet_page":
            if self.has_alliance_icon:
                ax, ay = self.alliance_pos
                ah, aw = self.tpl_alliance.shape[:2]
                if self._hit(x, y, (ax, ay, aw, ah)):
                    self.entered_alliance_treasure = True
                    self.screen = "alliance_page"
                    return
            if self._hit(x, y, self.quick_hunt_box):
                self.quick_hunt_count += 1
                self.remaining_attempts = max(0, self.remaining_attempts - 1)
                return
            bx, by = self.back_pos
            bh, bw = self.tpl_back.shape[:2]
            if self._hit(x, y, (bx, by, bw, bh)):
                self.screen = "city"


def _make_ctx(game: SimulatedPetTreasureGame) -> tuple[TaskContext, Notifier]:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    _, cfg = reg.create_task("pet_treasure")
    cfg = dict(cfg)
    cfg.update(
        {
            "sidebar_open_timeout_sec": 0.4,
            "item_find_timeout_sec": 0.3,
            "alliance_treasure_timeout_sec": 0.3,
            "claim_all_timeout_sec": 0.3,
            "quick_hunt_timeout_sec": 0.3,
            "back_wait_timeout_sec": 0.4,
            "after_enter_min_sec": 0.0,
            "after_enter_max_sec": 0.0,
            "after_alliance_click_min_sec": 0.0,
            "after_alliance_click_max_sec": 0.0,
            "before_dismiss_min_sec": 0.0,
            "before_dismiss_max_sec": 0.0,
            "remaining_count_retries": 1,
            "remaining_count_poll_sec": 0.0,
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


def test_pet_treasure_alliance_red_dot_claim_all_and_quick_hunt_5() -> None:
    """When 聯盟寶藏 has red dot and remaining=5, click 聯盟寶藏 -> 全部領取 -> 快速尋寶 -> return."""
    game = SimulatedPetTreasureGame(
        alliance_has_red_dot=True, has_claim_all=True, remaining_attempts=5
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["alliance_treasure_found"] is True
    assert report.details["alliance_treasure_red_dot"] is True
    assert report.details["claimed_all"] is True
    assert report.details["remaining_attempts"] == 5
    assert report.details["quick_hunt_clicks"] == 1
    assert report.details["returned_to_town"] is True
    assert game.entered_alliance_treasure is True
    assert game.claimed_all is True
    assert game.popup_dismissed is True
    assert game.quick_hunt_count == 1
    assert game.screen == "city"


def test_pet_treasure_alliance_subpage_returns_via_back_arrow_before_quick_hunt() -> None:
    """When 聯盟寶藏 uses a top-left back arrow instead of X, return to Pet Treasure then quick hunt."""
    game = SimulatedPetTreasureGame(
        alliance_has_red_dot=True,
        alliance_uses_back_arrow=True,
        has_claim_all=True,
        remaining_attempts=5,
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is True
    assert report.details["remaining_attempts"] == 5
    assert report.details["quick_hunt_clicks"] == 1
    assert report.details["returned_to_town"] is True
    assert game.screen == "city"


def test_pet_treasure_alliance_no_red_dot_skips_claim_and_runs_quick_hunt() -> None:
    """When 聯盟寶藏 has NO red dot, do NOT click it, check remaining > 0 and click 快速尋寶."""
    game = SimulatedPetTreasureGame(
        alliance_has_red_dot=False, has_claim_all=True, remaining_attempts=5
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["alliance_treasure_found"] is True
    assert report.details["alliance_treasure_red_dot"] is False
    assert report.details["claimed_all"] is False
    assert report.details["remaining_attempts"] == 5
    assert report.details["quick_hunt_clicks"] == 1
    assert report.details["returned_to_town"] is True
    assert game.entered_alliance_treasure is False
    assert game.claimed_all is False
    assert game.quick_hunt_count == 1
    assert game.screen == "city"


def test_pet_treasure_split_ocr_count_boxes_and_mixed_script() -> None:
    """Handles split OCR boxes and mixed Traditional/Simplified characters without label template."""
    game = SimulatedPetTreasureGame(
        has_alliance_icon=False,
        remaining_attempts=2,
        split_count_ocr_boxes=True,
        render_label_template=False,
        use_quick_hunt_template=False,
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is False
    assert report.details["remaining_attempts"] == 2
    assert report.details["quick_hunt_clicks"] == 1
    assert game.screen == "city"

    # Mixed Traditional/Simplified single-box OCR
    game_mixed = SimulatedPetTreasureGame(
        alliance_has_red_dot=False,
        remaining_attempts=4,
        mixed_script_count_ocr=True,
        render_label_template=False,
    )
    ctx_mixed, _ = _make_ctx(game_mixed)
    report_mixed = PetTreasureTask().run(ctx_mixed)
    assert report_mixed.success is True
    assert report_mixed.details["remaining_attempts"] == 4
    assert report_mixed.details["quick_hunt_clicks"] == 1
    assert game_mixed.screen == "city"


def test_pet_treasure_zero_remaining_attempts_skips_quick_hunt_and_returns_to_town() -> None:
    game = SimulatedPetTreasureGame(
        alliance_has_red_dot=True, claim_all_gray=True, remaining_attempts=0
    )
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["claimed_all"] is False
    assert report.details["remaining_attempts"] == 0
    assert report.details["quick_hunt_clicks"] == 0
    assert report.details["returned_to_town"] is True
    assert game.quick_hunt_count == 0
    assert game.screen == "city"


def test_pet_treasure_skips_when_sidebar_item_counting_down() -> None:
    game = SimulatedPetTreasureGame(item_countdown_text="01:24:10")
    ctx, notifier = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_page"] is False
    assert game.sidebar_collapsed is True
    assert game.screen == "city"
    assert any("倒數" in m for m in notifier.history)


def test_pet_treasure_not_found_in_daily_collapses_sidebar() -> None:
    game = SimulatedPetTreasureGame(has_pet_item=False)
    ctx, _ = _make_ctx(game)

    report = PetTreasureTask().run(ctx)

    assert report.success is True
    assert report.details["entered_page"] is False
    assert game.sidebar_collapsed is True
    assert game.screen == "city"


def test_registry_discovers_pet_treasure() -> None:
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("pet_treasure") == "python-plugin"

