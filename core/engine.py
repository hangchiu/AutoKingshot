"""Task plugin system, declarative YAML workflow engine, and orchestrator."""

from __future__ import annotations

import abc
import importlib
import logging
import pkgutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type

import numpy as np
import yaml

from core.controller import BaseController
from core.exceptions import ConfigError, StepTimeoutError, StopRequested
from core.humanize import Humanizer
from core.models import AppConfig, MatchResult, ROI, TaskReport
from core.notifier import Notifier
from core.vision import VisionEngine

logger = logging.getLogger(__name__)


@dataclass
class TaskContext:
    """Shared runtime services injected into every task."""

    app_config: AppConfig
    controller: BaseController
    vision: VisionEngine
    humanizer: Humanizer
    notifier: Notifier
    task_config: dict[str, Any] = field(default_factory=dict)
    debug_save: bool = False

    def grab(self) -> np.ndarray:
        self.humanizer.check_stop()
        return self.controller.grab_frame()

    def click_match(self, match: MatchResult) -> tuple[int, int]:
        self.humanizer.check_stop()
        px, py = self.humanizer.jitter_point_in_match(match)
        hold = self.humanizer.random_hold_duration()
        self.controller.click(px, py, hold_sec=hold)
        return px, py

    def click_normalized(self, nx: float, ny: float, jitter_px: int = 4) -> tuple[int, int]:
        self.humanizer.check_stop()
        rect = self.controller.get_window_rect()
        px = int(round(nx * rect.width))
        py = int(round(ny * rect.height))
        px, py = self.humanizer.jitter_point(px, py, radius=jitter_px)
        hold = self.humanizer.random_hold_duration()
        self.controller.click(px, py, hold_sec=hold)
        return px, py

    def find_target(
        self,
        frame: np.ndarray,
        spec: dict[str, Any],
    ) -> MatchResult | None:
        """Unified target detector supporting template, ocr, or template-then-ocr fallback."""
        detect_type = spec.get("type", "auto")
        roi = ROI.from_list(spec.get("roi"))

        if detect_type == "template":
            return self._match_template_spec(frame, spec, roi)
        if detect_type == "ocr":
            return self._match_ocr_spec(frame, spec, roi)
        if detect_type == "auto":
            # Prefer template image when the file exists; fall back to OCR keywords
            if spec.get("template") and self.vision.has_template(spec["template"]):
                match = self._match_template_spec(frame, spec, roi)
                if match is not None:
                    return match
            if spec.get("ocr_text"):
                return self._match_ocr_spec(frame, spec, roi)
            return None
        if detect_type == "any":
            for sub in spec.get("targets", []):
                m = self.find_target(frame, sub)
                if m is not None:
                    return m
            return None
        raise ConfigError(f"不支援的 detect.type: {detect_type}")

    def _match_template_spec(
        self, frame: np.ndarray, spec: dict[str, Any], roi: ROI
    ) -> MatchResult | None:
        tpl = spec.get("template") or spec.get("image")
        if not tpl:
            return None
        return self.vision.find_template(
            frame=frame,
            template_path=tpl,
            roi=roi,
            threshold=spec.get("threshold"),
            check_color=bool(spec.get("check_color", False)),
            max_color_diff=spec.get("max_color_diff"),
            scales=spec.get("scales"),
        )

    def _match_ocr_spec(
        self, frame: np.ndarray, spec: dict[str, Any], roi: ROI
    ) -> MatchResult | None:
        text = spec.get("ocr_text") or spec.get("text")
        if not text:
            return None
        return self.vision.find_text(
            frame=frame,
            target_texts=text,
            roi=roi,
            exact=bool(spec.get("exact", False)),
            min_confidence=float(spec.get("min_confidence", 0.5)),
        )

    def wait_for_target(
        self,
        spec: dict[str, Any],
        timeout_sec: float = 5.0,
        poll_sec: float = 0.3,
    ) -> tuple[MatchResult | None, np.ndarray]:
        """Poll the screen until `spec` is detected or timeout expires."""
        deadline = time.monotonic() + timeout_sec
        last_frame = self.grab()
        while True:
            match = self.find_target(last_frame, spec)
            if match is not None:
                return match, last_frame
            if time.monotonic() >= deadline:
                return None, last_frame
            self.humanizer.sleep(poll_sec)
            last_frame = self.grab()


class BaseTask(abc.ABC):
    """Base class for all Python task plugins."""

    name: str = ""
    description: str = ""

    @abc.abstractmethod
    def run(self, ctx: TaskContext) -> TaskReport:
        """Execute this task and return a structured report."""


class YamlWorkflowTask(BaseTask):
    """Zero-code declarative state-machine task loaded from a YAML file.

    Enables adding new routine events simply by dropping screenshots into `assets/`
    and writing a node graph in `tasks/configs/<event>.yaml`.
    """

    def __init__(self, task_name: str, definition: dict[str, Any]) -> None:
        self.name = task_name
        self.description = str(definition.get("description", "YAML 宣告式活動任務"))
        self.definition = definition

    def run(self, ctx: TaskContext) -> TaskReport:
        nodes: dict[str, dict[str, Any]] = self.definition.get("nodes", {})
        entry = self.definition.get("entry")
        if not entry or entry not in nodes:
            raise ConfigError(f"YAML 任務 '{self.name}' 缺少有效的 entry 節點: {entry}")

        interrupts: list[dict[str, Any]] = self.definition.get("global_interrupts", [])
        max_steps = int(self.definition.get("max_steps", 40))

        candidates: list[str] = [entry]
        executed_nodes: list[str] = []
        notifications: list[str] = []

        for step_idx in range(max_steps):
            ctx.humanizer.check_stop()
            if not candidates:
                break

            matched_node_name, match_res, frame = self._resolve_next_node(
                ctx, candidates, nodes, interrupts
            )
            if matched_node_name is None:
                msg = f"步驟 {step_idx + 1} 逾時，候選節點皆未匹配: {candidates}"
                logger.warning("[%s] %s", self.name, msg)
                return TaskReport(
                    task_name=self.name,
                    success=False,
                    summary=msg,
                    details={"executed_nodes": executed_nodes},
                    notifications=notifications,
                )

            node = nodes[matched_node_name]
            executed_nodes.append(matched_node_name)
            self._execute_node_action(ctx, matched_node_name, node, match_res, notifications)

            if node.get("loop_until_gone", False):
                # Keep checking the same node first, then fall through to `next`
                candidates = [matched_node_name] + list(node.get("next", []))
            else:
                candidates = list(node.get("next", []))

        summary = f"完成 YAML 流程，共執行 {len(executed_nodes)} 個節點。"
        return TaskReport(
            task_name=self.name,
            success=True,
            summary=summary,
            details={"executed_nodes": executed_nodes},
            notifications=notifications,
        )

    def _resolve_next_node(
        self,
        ctx: TaskContext,
        candidates: list[str],
        nodes: dict[str, dict[str, Any]],
        interrupts: list[dict[str, Any]],
    ) -> tuple[str | None, MatchResult | None, np.ndarray]:
        timeout_sec = max(
            float(nodes[name].get("timeout_sec", 4.0)) for name in candidates if name in nodes
        )
        poll_sec = 0.35
        deadline = time.monotonic() + timeout_sec
        frame = ctx.grab()

        while True:
            # 1. Check candidate nodes in priority order
            for node_name in candidates:
                node = nodes.get(node_name)
                if not node:
                    continue
                detect_spec = node.get("detect")
                if not detect_spec:
                    return node_name, None, frame
                match = ctx.find_target(frame, detect_spec)
                if match is not None:
                    return node_name, match, frame

            # 2. Check global interrupts (e.g., unexpected popup close button)
            handled_interrupt = False
            for intr in interrupts:
                detect_spec = intr.get("detect")
                if not detect_spec:
                    continue
                imatch = ctx.find_target(frame, detect_spec)
                if imatch is not None:
                    logger.info(
                        "[%s] 觸發全局異常處理: %s",
                        self.name,
                        intr.get("name", "popup"),
                    )
                    ctx.click_match(imatch)
                    ctx.humanizer.random_delay(0.4, 0.7)
                    handled_interrupt = True
                    break

            if time.monotonic() >= deadline and not handled_interrupt:
                return None, None, frame

            if not handled_interrupt:
                ctx.humanizer.sleep(poll_sec)
            frame = ctx.grab()

    def _execute_node_action(
        self,
        ctx: TaskContext,
        node_name: str,
        node: dict[str, Any],
        match: MatchResult | None,
        notifications: list[str],
    ) -> None:
        action = node.get("action", "click_match")
        logger.info("[%s] 執行節點 '%s' (action=%s)", self.name, node_name, action)

        if action == "click_match":
            if match is None:
                raise StepTimeoutError(f"節點 '{node_name}' 需要 click_match 但無匹配目標")
            ctx.click_match(match)
        elif action == "click_point":
            pt = node.get("point")
            if not pt or len(pt) != 2:
                raise ConfigError(f"節點 '{node_name}' 的 click_point 必須提供 [nx, ny]")
            ctx.click_normalized(float(pt[0]), float(pt[1]))
        elif action == "swipe":
            src = node["from"]
            dst = node["to"]
            rect = ctx.controller.get_window_rect()
            ctx.controller.swipe(
                int(src[0] * rect.width),
                int(src[1] * rect.height),
                int(dst[0] * rect.width),
                int(dst[1] * rect.height),
                duration_sec=float(node.get("duration_sec", 0.35)),
            )
        elif action == "notify":
            msg = str(node.get("message", node_name))
            ctx.notifier.notify(self.name, msg)
            notifications.append(msg)
        elif action == "wait":
            ctx.humanizer.sleep(float(node.get("seconds", 1.0)))
        elif action == "noop":
            pass
        else:
            raise ConfigError(f"不支援的節點動作: {action}")

        delay_sec = node.get("delay_after_sec")
        if delay_sec is not None:
            ctx.humanizer.sleep(float(delay_sec))
        elif action in ("click_match", "click_point", "swipe"):
            ctx.humanizer.random_delay()


class TaskRegistry:
    """Global registry supporting both Python plugin tasks and YAML workflow tasks."""

    def __init__(self) -> None:
        self._plugins: dict[str, Type[BaseTask]] = {}
        self._yaml_tasks: dict[str, dict[str, Any]] = {}
        self._task_configs: dict[str, dict[str, Any]] = {}

    def register_plugin(self, name: str, task_cls: Type[BaseTask]) -> None:
        task_cls.name = name
        self._plugins[name] = task_cls

    def load_plugins_from_package(self, package_name: str = "tasks.plugins") -> None:
        """Auto-discover and register all concrete BaseTask subclasses in `package_name`."""
        pkg = importlib.import_module(package_name)
        for mod_info in pkgutil.iter_modules(pkg.__path__, prefix=f"{package_name}."):
            module = importlib.import_module(mod_info.name)
            for attr in vars(module).values():
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BaseTask)
                    and attr is not BaseTask
                    and attr is not YamlWorkflowTask
                    and getattr(attr, "name", "")
                ):
                    self.register_plugin(attr.name, attr)

    def load_yaml_configs(self, configs_dir: str | Path) -> None:
        """Load task YAML files.

        - If `kind: workflow` (or `nodes:` present without matching Python plugin),
          register as a zero-code `YamlWorkflowTask`.
        - Always store the YAML content in `_task_configs[name]` so Python plugins
          can read their externalized configuration cleanly.
        """
        cfg_dir = Path(configs_dir)
        if not cfg_dir.is_dir():
            return
        for yaml_file in sorted(cfg_dir.glob("*.yaml")):
            with yaml_file.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            task_name = str(data.get("task_name") or yaml_file.stem)
            self._task_configs[task_name] = data
            if data.get("kind") == "workflow" or (
                "nodes" in data and task_name not in self._plugins
            ):
                self._yaml_tasks[task_name] = data

    def list_tasks(self) -> list[tuple[str, str, str]]:
        """Return list of (name, kind, description)."""
        rows: list[tuple[str, str, str]] = []
        for name, cls in sorted(self._plugins.items()):
            rows.append((name, "python-plugin", cls.description or ""))
        for name, data in sorted(self._yaml_tasks.items()):
            if name not in self._plugins:
                rows.append((name, "yaml-workflow", str(data.get("description", ""))))
        return rows

    def create_task(self, name: str) -> tuple[BaseTask, dict[str, Any]]:
        cfg = self._task_configs.get(name, {})
        if name in self._plugins:
            return self._plugins[name](), cfg
        if name in self._yaml_tasks:
            return YamlWorkflowTask(name, self._yaml_tasks[name]), cfg
        raise ConfigError(
            f"找不到任務 '{name}'。可用任務: {[r[0] for r in self.list_tasks()]}"
        )


# Global default registry + decorator for ergonomic plugin registration
REGISTRY = TaskRegistry()


def register_task(name: str):
    """Decorator to register a `BaseTask` subclass into the global registry."""

    def _decorator(cls: Type[BaseTask]) -> Type[BaseTask]:
        REGISTRY.register_plugin(name, cls)
        return cls

    return _decorator


class TaskOrchestrator:
    """Runs one or more tasks sequentially with shared services and error isolation."""

    def __init__(
        self,
        app_config: AppConfig,
        controller: BaseController,
        vision: VisionEngine,
        humanizer: Humanizer,
        notifier: Notifier,
        registry: TaskRegistry = REGISTRY,
        debug_save: bool = False,
    ) -> None:
        self.app_config = app_config
        self.controller = controller
        self.vision = vision
        self.humanizer = humanizer
        self.notifier = notifier
        self.registry = registry
        self.debug_save = debug_save

    def run_tasks(self, task_names: list[str] | None = None) -> list[TaskReport]:
        targets = task_names if task_names is not None else self.app_config.enabled_tasks
        reports: list[TaskReport] = []

        if self.app_config.window.bring_to_front:
            self.controller.bring_to_front()

        for name in targets:
            self.humanizer.check_stop()
            task, task_cfg = self.registry.create_task(name)
            ctx = TaskContext(
                app_config=self.app_config,
                controller=self.controller,
                vision=self.vision,
                humanizer=self.humanizer,
                notifier=self.notifier,
                task_config=task_cfg,
                debug_save=self.debug_save,
            )
            logger.info("========== 開始執行任務: %s ==========", name)
            try:
                report = task.run(ctx)
            except StopRequested:
                raise
            except Exception as exc:
                logger.exception("任務 '%s' 執行發生未預期錯誤: %s", name, exc)
                report = TaskReport(
                    task_name=name,
                    success=False,
                    summary=f"執行失敗: {exc}",
                )
            logger.info(
                "========== 任務結束: %s | success=%s | %s ==========",
                name,
                report.success,
                report.summary,
            )
            reports.append(report)
        return reports
