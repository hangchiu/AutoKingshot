"""Tests for zero-code YamlWorkflowTask engine and plugin/YAML auto-discovery."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.controller import MockController
from core.engine import TaskContext, TaskRegistry, YamlWorkflowTask
from core.humanize import Humanizer
from core.models import AppConfig, HumanizeConfig, VisionConfig
from core.notifier import Notifier
from core.vision import VisionEngine


def _make_btn(color: tuple[int, int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((44, 110, 3), color, dtype=np.uint8)
    for _ in range(4):
        p1 = (int(rng.integers(3, 106)), int(rng.integers(3, 40)))
        p2 = (int(rng.integers(3, 106)), int(rng.integers(3, 40)))
        cv2.line(img, p1, p2, (255, 255, 255), 2)
    return img


def _save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())


def test_yaml_workflow_loop_until_gone_and_global_interrupt(tmp_path: Path) -> None:
    btn_claim = _make_btn((40, 200, 80), seed=21)
    btn_popup_close = _make_btn((40, 40, 220), seed=22)
    _save_png(tmp_path / "claim.png", btn_claim)
    _save_png(tmp_path / "popup.png", btn_popup_close)

    state = {"claims_left": 2, "popup_open": True}

    def render() -> np.ndarray:
        frame = np.full((1080, 608, 3), 25, dtype=np.uint8)
        if state["popup_open"]:
            frame[120:164, 460:570] = btn_popup_close
            return frame
        if state["claims_left"] > 0:
            frame[500:544, 240:350] = btn_claim
        return frame

    def on_click(x: int, y: int) -> None:
        if state["popup_open"] and 460 <= x <= 570 and 120 <= y <= 164:
            state["popup_open"] = False
        elif state["claims_left"] > 0 and 240 <= x <= 350 and 500 <= y <= 544:
            state["claims_left"] -= 1

    workflow_def = {
        "entry": "claim_all",
        "global_interrupts": [
            {
                "name": "close_ad_popup",
                "detect": {"type": "template", "template": "popup.png"},
            }
        ],
        "nodes": {
            "claim_all": {
                "detect": {"type": "template", "template": "claim.png"},
                "action": "click_match",
                "loop_until_gone": True,
                "timeout_sec": 0.5,
                "next": ["finish"],
            },
            "finish": {
                "action": "notify",
                "message": "全部領取完成",
                "next": [],
            },
        },
    }

    notifier = Notifier(beep_on_notify=False)
    ctx = TaskContext(
        app_config=AppConfig(),
        controller=MockController(frame_provider=render, on_click=on_click),
        vision=VisionEngine(assets_dir=tmp_path, config=VisionConfig(enable_ocr=False)),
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
    )

    report = YamlWorkflowTask("test_event", workflow_def).run(ctx)

    assert report.success is True
    assert state["popup_open"] is False
    assert state["claims_left"] == 0
    assert report.details["executed_nodes"] == ["claim_all", "claim_all", "finish"]
    assert any("全部領取完成" in m for m in notifier.history)


def test_registry_discovers_builtin_plugins_and_yaml_workflows() -> None:
    project_root = Path(__file__).resolve().parent.parent
    reg = TaskRegistry()
    reg.load_plugins_from_package("tasks.plugins")
    reg.load_yaml_configs(project_root / "tasks/configs")

    tasks = {name: kind for name, kind, _ in reg.list_tasks()}
    assert tasks.get("auto_decree") == "python-plugin"
    assert tasks.get("example_daily_claim") == "yaml-workflow"
