"""
Per-Bot Isolated Configuration Manager with Hot Reload.
One JSON file per bot under godseye/configs/<bot>.json.
A bot receives a BotConfigView scoped strictly to its own file.
"""
import copy
import json
import os
from typing import Any, Dict, Optional

DEFAULT_CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class BotConfigView:
    """Scoped, hot-reloading config handle for a single bot."""

    def __init__(self, bot_name: str, defaults: Optional[Dict[str, Any]] = None, config_dir: str = DEFAULT_CONFIG_DIR):
        self.bot_name = bot_name
        self.config_dir = config_dir
        os.makedirs(self.config_dir, exist_ok=True)
        self.path = os.path.join(self.config_dir, f"{bot_name}.json")
        self._defaults = copy.deepcopy(defaults or {})
        self._last_mtime: float = -1.0
        self._data: Dict[str, Any] = {}
        self._ensure_file()
        self.reload_if_changed()

    def _ensure_file(self) -> None:
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self._defaults, f, indent=2)

    def reload_if_changed(self) -> bool:
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return False
        if mtime != self._last_mtime:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self._data = _deep_merge(self._defaults, raw)
            self._last_mtime = mtime
            return True
        return False

    def get_all(self) -> Dict[str, Any]:
        self.reload_if_changed()
        return copy.deepcopy(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        self.reload_if_changed()
        return copy.deepcopy(self._data.get(key, default))

    def save(self, new_data: Dict[str, Any]) -> None:
        merged = _deep_merge(self._defaults, new_data)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
        self._last_mtime = -1.0
        self.reload_if_changed()


def load_bot_config_raw(bot_name: str, config_dir: str = DEFAULT_CONFIG_DIR) -> Dict[str, Any]:
    path = os.path.join(config_dir, f"{bot_name}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_bot_config_raw(bot_name: str, data: Dict[str, Any], config_dir: str = DEFAULT_CONFIG_DIR) -> None:
    os.makedirs(config_dir, exist_ok=True)
    path = os.path.join(config_dir, f"{bot_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
