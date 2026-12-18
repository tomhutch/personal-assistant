from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TurnContext:
    satellite_id: str
    speak: Callable[[str], None]
    alarm: Callable[[], None]
    transcript: Callable[[str], None]
    area: str | None = None
    media_player_entity_id: str | None = None
