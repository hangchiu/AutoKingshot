"""Unit tests for smart Win11 / Google Play Games window selection."""

from __future__ import annotations

from core.controller import select_best_window
from core.models import WindowConfig, WindowInfo, WindowRect


def test_excludes_vscode_browser_explorer_and_picks_crosvm_game() -> None:
    cfg = WindowConfig(reference_width=608, reference_height=1080)
    windows = [
        WindowInfo(
            hwnd=1,
            title="AutoKingshot - Visual Studio Code",
            process_name="Code.exe",
            rect=WindowRect(0, 0, 1920, 1080),
        ),
        WindowInfo(
            hwnd=2,
            title="hangchiu/AutoKingshot - Google Chrome",
            process_name="chrome.exe",
            rect=WindowRect(0, 0, 1920, 1080),
        ),
        WindowInfo(
            hwnd=3,
            title="Google Play Games",
            process_name="client.exe",
            rect=WindowRect(100, 50, 1280, 720),
        ),
        WindowInfo(
            hwnd=4,
            title="奔奔王國",
            process_name="crosvm.exe",
            rect=WindowRect(200, 0, 608, 1080),
        ),
    ]

    best = select_best_window(windows, cfg)
    assert best is not None
    assert best.hwnd == 4
    assert best.process_name == "crosvm.exe"


def test_picks_closest_608x1080_window_over_launcher() -> None:
    cfg = WindowConfig(reference_width=608, reference_height=1080)
    windows = [
        WindowInfo(
            hwnd=10,
            title="Google Play Games",
            process_name="Service.exe",
            rect=WindowRect(0, 0, 1400, 900),
        ),
        WindowInfo(
            hwnd=11,
            title="Kingshot",
            process_name="GameRunner.exe",
            rect=WindowRect(300, 0, 608, 1080),
        ),
    ]

    best = select_best_window(windows, cfg)
    assert best is not None
    assert best.hwnd == 11


def test_exact_title_override() -> None:
    cfg = WindowConfig(exact_title="My Custom Kingshot")
    windows = [
        WindowInfo(
            hwnd=20,
            title="Google Play Games",
            process_name="crosvm.exe",
            rect=WindowRect(0, 0, 608, 1080),
        ),
        WindowInfo(
            hwnd=21,
            title="My Custom Kingshot",
            process_name="custom.exe",
            rect=WindowRect(0, 0, 608, 1080),
        ),
    ]

    best = select_best_window(windows, cfg)
    assert best is not None
    assert best.hwnd == 21
