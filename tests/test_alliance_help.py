"""End-to-end tests for the zero-code YAML Alliance Help (聯盟互助) workflow."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_alliance_help_task():
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(PROJECT_ROOT / "tasks/configs")
    return reg, reg.create_task("alliance_help")


def test_alliance_help_registered_as_yaml_workflow() -> None:
    reg, (task, _) = _load_alliance_help_task()
    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("alliance_help") == "yaml-workflow"
    assert task.name == "alliance_help"


def test_alliance_help_clicks_real_template_until_gone() -> None:
    _, (task, task_cfg) = _load_alliance_help_task()
    # Speed up delay for unit test
    task.definition = dict(task.definition)
    task.definition["nodes"] = {
        k: (dict(v, delay_after_sec=0.0) if k == "click_help" else v)
        for k, v in task.definition["nodes"].items()
    }

    tpl = cv2.imread(str(PROJECT_ROOT / "assets/alliance_help/btn_help.png"))
    assert tpl is not None
    th, tw = tpl.shape[:2]

    state = {"remaining_helps": 2}
    pos_x, pos_y = 480, 740

    def render() -> np.ndarray:
        # Use a completely different background color to verify background-invariance
        frame = np.full((1080, 608, 3), (90, 140, 60), dtype=np.uint8)
        if state["remaining_helps"] > 0:
            frame[pos_y : pos_y + th, pos_x : pos_x + tw] = tpl
            # Draw a different orange badge number above-right to prove badge-invariance
            cv2.circle(frame, (pos_x + tw, pos_y - 4), 10, (0, 165, 255), -1)
        return frame

    def on_click(x: int, y: int) -> None:
        if pos_x <= x <= pos_x + tw and pos_y <= y <= pos_y + th and state["remaining_helps"] > 0:
            state["remaining_helps"] -= 1

    notifier = Notifier(beep_on_notify=False)
    controller = MockController(frame_provider=render, on_click=on_click)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=controller,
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
        task_config=task_cfg,
    )

    report = task.run(ctx)

    assert report.success is True
    assert state["remaining_helps"] == 0
    assert len(controller.clicks) == 2
    assert report.details["executed_nodes"] == [
        "check_start",
        "click_help",
        "click_help",
        "done_notify",
    ]
    assert any("已完成聯盟互助" in msg for msg in notifier.history)


def test_alliance_help_when_no_icon_visible() -> None:
    _, (task, task_cfg) = _load_alliance_help_task()
    empty_frame = np.full((1080, 608, 3), 40, dtype=np.uint8)

    notifier = Notifier(beep_on_notify=False)
    controller = MockController(frame_provider=lambda: empty_frame)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=controller,
        vision=VisionEngine(
            assets_dir=PROJECT_ROOT / "assets",
            config=VisionConfig(enable_ocr=False),
            reference_size=(608, 1080),
        ),
        humanizer=Humanizer(
            HumanizeConfig(
                click_hold_min_sec=0.0,
                click_hold_max_sec=0.0,
                action_delay_min_sec=0.0,
                action_delay_max_sec=0.0,
            )
        ),
        notifier=notifier,
        task_config=task_cfg,
    )

    report = task.run(ctx)

    assert report.success is True
    assert controller.clicks == []
    assert report.details["executed_nodes"] == ["check_start", "no_help_notify"]
    assert any("無可點擊的聯盟互助" in msg for msg in notifier.history)
