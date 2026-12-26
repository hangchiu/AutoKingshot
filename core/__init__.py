"""AutoKingshot core framework package."""

from core.controller import BaseController, MockController, Win32Controller
from core.engine import (
    REGISTRY,
    BaseTask,
    TaskContext,
    TaskOrchestrator,
    TaskRegistry,
    YamlWorkflowTask,
    register_task,
)
from core.exceptions import (
    AutoKingshotError,
    ConfigError,
    StepTimeoutError,
    StopRequested,
    WindowNotFoundError,
)
from core.models import AppConfig, MatchResult, ROI, TaskReport, WindowRect
from core.vision import VisionEngine

__all__ = [
    "AppConfig",
    "AutoKingshotError",
    "BaseController",
    "BaseTask",
    "ConfigError",
    "MatchResult",
    "MockController",
    "REGISTRY",
    "ROI",
    "StepTimeoutError",
    "StopRequested",
    "TaskContext",
    "TaskOrchestrator",
    "TaskRegistry",
    "TaskReport",
    "VisionEngine",
    "Win32Controller",
    "WindowNotFoundError",
    "WindowRect",
    "YamlWorkflowTask",
    "register_task",
]
