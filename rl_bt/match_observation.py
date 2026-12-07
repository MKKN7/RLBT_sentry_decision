"""Project offline public replay frames into identical inputs for two policies."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from rl_bt.match_timeline import Frame


def _number(value, field):
    if isinstance(value, Real):
        try:
            result = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(result):
                return result
    raise ValueError(f"{field!r} must be a finite scalar")


@dataclass(frozen=True, slots=True)
class MaskedObservation:
    values: tuple[float, ...]
    known: tuple[bool, ...]

    def as_vector(self) -> tuple[float, ...]:
        """Values first, then equally ordered validity bits."""
        return self.values + tuple(float(bit) for bit in self.known)


@dataclass(frozen=True, slots=True)
class ObservationSchema:
    """An explicit allowlist and feature order; no cached or latent substitution."""

    fields: tuple[str, ...]
    unknown_value: float = 0.

    def __post_init__(self):
        if (not isinstance(self.fields, tuple) or not self.fields
                or any(not isinstance(name, str) or not name.strip() for name in self.fields)
                or len(set(self.fields)) != len(self.fields)):
            raise ValueError("fields must be a nonempty tuple of unique names")
        object.__setattr__(self, "unknown_value", _number(self.unknown_value, "unknown_value"))

    def project(self, frame: Frame) -> MaskedObservation:
        """Read only fields that are public and fresh in the given replay frame."""
        if not isinstance(frame, Frame):
            raise TypeError("Expected an offline replay Frame")
        known = tuple(field in frame.fields for field in self.fields)
        values = tuple(_number(frame.fields[field].value, field) if present else self.unknown_value
                       for field, present in zip(self.fields, known))
        return MaskedObservation(values, known)
