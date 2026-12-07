"""Adapt one verified, offline game-status payload to public replay events."""
from __future__ import annotations

from rl_bt.match_timeline import ROUND_PROFILES, TimedField
from rl_bt.referee_protocol import decode_payload


_GAME_TYPE = {"ul": 4, "uc": 1}


def game_status_events(verified_payload, *, profile: str, byte_order: str,
                       received_ms: int, sampled_ms: int) -> tuple[TimedField, ...]:
    """Convert 0x0001; use caller-aligned round times, never raw NTP or receipt.

    ``stage_remaining_s`` is the packet's current phase clock. The replay
    frame separately reports ``remaining_ms`` from its own round clock.
    """
    if not isinstance(profile, str) or profile not in _GAME_TYPE:
        raise ValueError("Expected an explicit ul or uc profile")
    if sampled_ms is None:
        raise ValueError("A reconciled source timestamp is required")
    status = decode_payload(0x0001, verified_payload, byte_order=byte_order)
    if status.game_type != _GAME_TYPE[profile]:
        raise ValueError(f"game_type does not match the {profile} profile")
    if not 0 <= status.game_progress <= 5:
        raise ValueError("Undefined game_progress")
    if status.game_progress == 4 and status.stage_remaining_s * 1000 > ROUND_PROFILES[profile].duration_ms:
        raise ValueError("stage_remaining_s exceeds the configured round duration")
    return tuple(TimedField(received_ms, field, getattr(status, field), source_ms=sampled_ms)
                 for field in ("game_type", "game_progress", "stage_remaining_s"))
