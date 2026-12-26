"""Core data models and configuration structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from core.exceptions import ConfigError


@dataclass(frozen=True)
class WindowRect:
    """Client area rectangle of the target game window in screen coordinates."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(frozen=True)
class ROI:
    """Normalized Region of Interest in [0.0, 1.0] relative to the game frame."""

    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.x1 < self.x2 <= 1.0 and 0.0 <= self.y1 < self.y2 <= 1.0):
            raise ConfigError(
                f"Invalid ROI ({self.x1}, {self.y1}, {self.x2}, {self.y2}); "
                "must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1."
            )

    @classmethod
    def from_list(cls, values: list[float] | tuple[float, ...] | None) -> ROI:
        if not values:
            return cls()
        if len(values) != 4:
            raise ConfigError(f"ROI must have 4 elements [x1, y1, x2, y2], got {values}")
        return cls(float(values[0]), float(values[1]), float(values[2]), float(values[3]))

    def to_pixels(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        """Convert normalized ROI into integer pixel bounds (x1, y1, x2, y2)."""
        px1 = max(0, min(frame_width - 1, int(round(self.x1 * frame_width))))
        py1 = max(0, min(frame_height - 1, int(round(self.y1 * frame_height))))
        px2 = max(px1 + 1, min(frame_width, int(round(self.x2 * frame_width))))
        py2 = max(py1 + 1, min(frame_height, int(round(self.y2 * frame_height))))
        return px1, py1, px2, py2


@dataclass(frozen=True)
class MatchResult:
    """A visual match (template or OCR) in frame pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    confidence: float
    label: str = ""
    method: str = "template"

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass
class TaskReport:
    """Execution summary returned by every task."""

    task_name: str
    success: bool
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    notifications: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WindowInfo:
    """Metadata for a discovered top-level desktop window."""

    hwnd: int
    title: str
    process_name: str
    rect: WindowRect


DEFAULT_TITLE_KEYWORDS: list[str] = ["Kingshot", "奔奔王國", "Google Play Games"]
DEFAULT_PREFERRED_PROCESSES: list[str] = ["crosvm.exe"]
DEFAULT_EXCLUDE_TITLE_KEYWORDS: list[str] = [
    "AutoKingshot",
    "Visual Studio Code",
    "PowerShell",
    "Command Prompt",
    "GitHub",
]
DEFAULT_EXCLUDE_PROCESSES: list[str] = [
    "code.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "explorer.exe",
    "windowsterminal.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "python.exe",
    "py.exe",
    "antigravity.exe",
]


@dataclass
class WindowConfig:
    title_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_TITLE_KEYWORDS))
    preferred_processes: list[str] = field(
        default_factory=lambda: list(DEFAULT_PREFERRED_PROCESSES)
    )
    exclude_title_keywords: list[str] = field(
        default_factory=lambda: list(DEFAULT_EXCLUDE_TITLE_KEYWORDS)
    )
    exclude_processes: list[str] = field(
        default_factory=lambda: list(DEFAULT_EXCLUDE_PROCESSES)
    )
    exact_title: str = ""
    reference_width: int = 608
    reference_height: int = 1080
    bring_to_front: bool = True


@dataclass
class HumanizeConfig:
    click_jitter_ratio: float = 0.25
    click_hold_min_sec: float = 0.04
    click_hold_max_sec: float = 0.09
    action_delay_min_sec: float = 0.45
    action_delay_max_sec: float = 0.85


@dataclass
class VisionConfig:
    default_template_threshold: float = 0.82
    enable_ocr: bool = True
    ocr_upscale_factor: float = 2.0
    color_check_max_diff: float = 35.0
    debug_save_dir: str = "debug_captures"


@dataclass
class AppConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    humanize: HumanizeConfig = field(default_factory=HumanizeConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    emergency_stop_key: str = "F12"
    beep_on_notify: bool = True
    enabled_tasks: list[str] = field(default_factory=lambda: ["auto_decree"])
    assets_dir: str = "assets"
    task_configs_dir: str = "tasks/configs"

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        config_path = Path(path)
        if not config_path.exists():
            return cls()

        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        win_raw = raw.get("window", {})
        ref_res = win_raw.get("reference_resolution", [608, 1080])
        if len(ref_res) != 2:
            raise ConfigError("window.reference_resolution must be [width, height]")

        window = WindowConfig(
            title_keywords=list(win_raw.get("title_keywords", DEFAULT_TITLE_KEYWORDS)),
            preferred_processes=list(
                win_raw.get("preferred_processes", DEFAULT_PREFERRED_PROCESSES)
            ),
            exclude_title_keywords=list(
                win_raw.get("exclude_title_keywords", DEFAULT_EXCLUDE_TITLE_KEYWORDS)
            ),
            exclude_processes=list(
                win_raw.get("exclude_processes", DEFAULT_EXCLUDE_PROCESSES)
            ),
            exact_title=str(win_raw.get("exact_title", "") or ""),
            reference_width=int(ref_res[0]),
            reference_height=int(ref_res[1]),
            bring_to_front=bool(win_raw.get("bring_to_front", True)),
        )

        hum_raw = raw.get("humanize", {})
        humanize = HumanizeConfig(
            click_jitter_ratio=float(hum_raw.get("click_jitter_ratio", 0.25)),
            click_hold_min_sec=float(hum_raw.get("click_hold_min_sec", 0.04)),
            click_hold_max_sec=float(hum_raw.get("click_hold_max_sec", 0.09)),
            action_delay_min_sec=float(hum_raw.get("action_delay_min_sec", 0.45)),
            action_delay_max_sec=float(hum_raw.get("action_delay_max_sec", 0.85)),
        )

        vis_raw = raw.get("vision", {})
        vision = VisionConfig(
            default_template_threshold=float(
                vis_raw.get("default_template_threshold", 0.82)
            ),
            enable_ocr=bool(vis_raw.get("enable_ocr", True)),
            ocr_upscale_factor=float(vis_raw.get("ocr_upscale_factor", 2.0)),
            color_check_max_diff=float(vis_raw.get("color_check_max_diff", 35.0)),
            debug_save_dir=str(vis_raw.get("debug_save_dir", "debug_captures")),
        )

        return cls(
            window=window,
            humanize=humanize,
            vision=vision,
            emergency_stop_key=str(raw.get("emergency_stop_key", "F12")),
            beep_on_notify=bool(raw.get("beep_on_notify", True)),
            enabled_tasks=list(raw.get("enabled_tasks", ["auto_decree"])),
            assets_dir=str(raw.get("assets_dir", "assets")),
            task_configs_dir=str(raw.get("task_configs_dir", "tasks/configs")),
        )
