"""Custom exceptions for AutoKingshot."""


class AutoKingshotError(Exception):
    """Base exception for all AutoKingshot errors."""


class StopRequested(AutoKingshotError):
    """Raised when the user triggers the emergency stop hotkey or Ctrl+C."""


class WindowNotFoundError(AutoKingshotError):
    """Raised when the target Google Play Games / Kingshot window cannot be found."""


class StepTimeoutError(AutoKingshotError):
    """Raised when a workflow step exceeds its configured timeout."""


class ConfigError(AutoKingshotError):
    """Raised when a YAML task or application configuration is invalid."""
