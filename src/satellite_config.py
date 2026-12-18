import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SatelliteConfig:
    satellite_id: str
    host: str
    noise_psk: str = field(repr=False)
    port: int = 6053
    area: str | None = None
    media_player_entity_id: str | None = None


def load_satellites() -> list[SatelliteConfig]:
    raw = os.getenv("SATELLITES", "[]")
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("SATELLITES must be a JSON array") from exc
    if not isinstance(entries, list):
        raise ValueError("SATELLITES must be a JSON array")
    result = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each satellite must be an object")
        allowed = {"id", "host", "noise_psk", "port", "area", "media_player_entity_id"}
        if entry.keys() - allowed:
            raise ValueError("Unknown satellite configuration field")
        satellite_id = entry.get("id")
        host = entry.get("host")
        key = entry.get("noise_psk")
        port = entry.get("port", 6053)
        if not all(isinstance(value, str) and value.strip() for value in (satellite_id, host, key)):
            raise ValueError("Each satellite requires a non-empty id, host and noise_psk")
        if satellite_id in seen:
            raise ValueError(f"Duplicate satellite id: {satellite_id}")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("Satellite port must be between 1 and 65535")
        for field in ("area", "media_player_entity_id"):
            if field in entry and (not isinstance(entry[field], str) or not entry[field].strip()):
                raise ValueError(f"Satellite {field} must be a non-empty string")
        seen.add(satellite_id)
        result.append(SatelliteConfig(
            satellite_id=satellite_id,
            host=host,
            noise_psk=key,
            port=port,
            area=entry.get("area"),
            media_player_entity_id=entry.get("media_player_entity_id"),
        ))
    return result
