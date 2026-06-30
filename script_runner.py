"""Windows script bindings for matched gestures.

Scripts are loaded from ``gesture_scripts.json`` and must live inside the local
``scripts/`` folder. This keeps gesture data separate from actions and avoids
inline shell command strings.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig
from utils import sanitize_gesture_name


SUPPORTED_EXTENSIONS = {".bat", ".cmd", ".ps1"}


@dataclass(frozen=True)
class ScriptBinding:
    """A gesture-to-script mapping."""

    gesture: str
    script: str
    enabled: bool = True


@dataclass
class ScriptStatus:
    """Current script state for the HUD."""

    script: str = "NONE"
    state: str = "NONE"
    detail: str = ""


class WindowsScriptRunner:
    """Run one mapped Windows script once per continuous gesture match."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.scripts_dir.mkdir(parents=True, exist_ok=True)
        self._bindings = self._load_bindings()
        self._active_match: str | None = None
        self._last_status = ScriptStatus()

    def _load_bindings(self) -> dict[str, ScriptBinding]:
        if not self.config.script_bindings_file.exists():
            return {}

        try:
            with open(self.config.script_bindings_file, "r", encoding="utf-8") as config_file:
                payload = json.load(config_file)
        except (OSError, json.JSONDecodeError):
            return {}

        bindings: dict[str, ScriptBinding] = {}
        for gesture, value in payload.items():
            safe_gesture = sanitize_gesture_name(gesture)
            if isinstance(value, str):
                bindings[safe_gesture] = ScriptBinding(safe_gesture, value, True)
            elif isinstance(value, dict):
                script = str(value.get("script", ""))
                enabled = bool(value.get("enabled", True))
                bindings[safe_gesture] = ScriptBinding(safe_gesture, script, enabled)
        return bindings

    def status_for(self, gesture_name: str | None) -> ScriptStatus:
        """Return configured script status for a gesture without running it."""
        if not gesture_name:
            return ScriptStatus()

        binding = self._bindings.get(sanitize_gesture_name(gesture_name))
        if binding is None:
            return ScriptStatus()
        if not binding.enabled:
            return ScriptStatus(script=binding.script, state="DISABLED")
        return ScriptStatus(script=binding.script, state="READY")

    def reset_match(self) -> None:
        """Allow the same script to run again after the gesture is released."""
        self._active_match = None

    def trigger(self, gesture_name: str) -> ScriptStatus:
        """Run the script mapped to a gesture once per continuous match."""
        safe_gesture = sanitize_gesture_name(gesture_name)
        binding = self._bindings.get(safe_gesture)
        if binding is None:
            self._last_status = ScriptStatus()
            return self._last_status
        if not binding.enabled:
            self._last_status = ScriptStatus(binding.script, "DISABLED")
            return self._last_status
        if self._active_match == safe_gesture:
            return self._last_status

        script_path = self._resolve_script(binding.script)
        if script_path is None:
            self._last_status = ScriptStatus(binding.script, "INVALID PATH")
            return self._last_status
        if script_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            self._last_status = ScriptStatus(binding.script, "UNSUPPORTED")
            return self._last_status
        if not script_path.exists():
            self._last_status = ScriptStatus(binding.script, "MISSING")
            return self._last_status

        try:
            subprocess.Popen(
                self._build_command(script_path),
                cwd=str(self.config.scripts_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
        except OSError as exc:
            self._last_status = ScriptStatus(binding.script, "FAILED", str(exc))
            return self._last_status

        self._active_match = safe_gesture
        self._last_status = ScriptStatus(binding.script, "TRIGGERED")
        return self._last_status

    def _resolve_script(self, script_name: str) -> Path | None:
        if not script_name:
            return None

        scripts_root = self.config.scripts_dir.resolve()
        script_path = (scripts_root / script_name).resolve()
        if not script_path.is_relative_to(scripts_root):
            return None
        return script_path

    @staticmethod
    def _build_command(script_path: Path) -> list[str]:
        suffix = script_path.suffix.lower()
        if suffix in {".bat", ".cmd"}:
            return ["cmd.exe", "/c", str(script_path)]
        if suffix == ".ps1":
            return [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
            ]
        return [str(script_path)]
