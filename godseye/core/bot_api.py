"""
Bot Contract & Runtime Context:
Every bot module exposes strictly:
  NAME: str
  OWNS: str
  def health() -> dict
  def run(ctx) -> None
  def lane() -> dict
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from godseye.core.bus import BotBusView, EventBus
from godseye.core.config import BotConfigView


@dataclass
class BotContext:
    bus: BotBusView
    config: BotConfigView
    store_name: str
    date_str: str
    capture: Any = None
    clock: Any = None
    # Ephemeral in-memory frame cache for the current tick (never persisted as video)
    current_frame: Any = None
    shared_runtime: Dict[str, Any] = field(default_factory=dict)


def make_bot_context(
    bot_name: str,
    event_bus: EventBus,
    defaults: Optional[Dict[str, Any]],
    store_name: str,
    date_str: str,
    config_dir: Optional[str] = None,
    capture: Any = None,
    clock: Any = None,
    current_frame: Any = None,
    shared_runtime: Optional[Dict[str, Any]] = None,
) -> BotContext:
    cfg = (
        BotConfigView(bot_name, defaults=defaults, config_dir=config_dir)
        if config_dir
        else BotConfigView(bot_name, defaults=defaults)
    )
    return BotContext(
        bus=BotBusView(event_bus, bot_name),
        config=cfg,
        store_name=store_name,
        date_str=date_str,
        capture=capture,
        clock=clock,
        current_frame=current_frame,
        shared_runtime=shared_runtime or {},
    )


def validate_bot_contract(module: Any) -> None:
    for attr in ("NAME", "OWNS", "health", "run", "lane"):
        if not hasattr(module, attr):
            raise TypeError(f"Bot module {module} missing required contract attribute '{attr}'.")
    if not isinstance(module.NAME, str) or not module.NAME.strip():
        raise TypeError(f"Bot module {module} NAME must be a non-empty string.")
    if not isinstance(module.OWNS, str) or not module.OWNS.strip():
        raise TypeError(f"Bot module {module} OWNS must be a non-empty sentence.")
    for fn_name in ("health", "run", "lane"):
        if not callable(getattr(module, fn_name)):
            raise TypeError(f"Bot module {module}.{fn_name} must be callable.")
