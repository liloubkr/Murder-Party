"""Suspect temper: pressure makes a suspect angry, time calms them down.

Each suspect has a temper in points. Pressure adds points (a broken lie, shown evidence, a
direct accusation, a repeated question); every `COOL_SECONDS` seconds one point fades. At
`SILENT_AT` the suspect refuses to talk and only speaks again once the temper has fallen
below `TALKS_AGAIN_BELOW`, so silence lasts about a minute. Shown evidence still works
during a silence: hard proof is never refused.

The scale is wide on purpose (playtest, #187): one lie broken by shown evidence makes a
suspect irritated, not angry, a second push soon after makes them angry, and only a
sustained barrage silences them; each mood lasts long enough to be read.

The clock is injectable so that tests do not wait.
"""

import time
from collections.abc import Callable

from pydantic import BaseModel

TEMPER_MAX = 10.0
SILENT_AT = 10.0
TALKS_AGAIN_BELOW = 8.0
COOL_SECONDS = 30.0
RISE_BROKEN_LIE = 2.0
RISE_EVIDENCE = 1.0
RISE_ACCUSATION = 1.5
RISE_REPEAT = 1.0
LABELS = ((1.5, "Calm"), (5.0, "Irritated"), (TEMPER_MAX + 1, "Angry"))


class Temper(BaseModel):
    """A suspect's temper as front-ends show it."""

    level: float
    label: str
    silent: bool
    seconds_left: int


CALM = Temper(level=0.0, label="Calm", silent=False, seconds_left=0)


class TemperTracker:
    """Temper of every suspect of one game."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Create a tracker; `clock` returns seconds (monotonic in production)."""
        self._clock = clock
        self._points: dict[str, float] = {}
        self._updated: dict[str, float] = {}
        self._silent: set[str] = set()

    def raise_by(self, suspect_id: str, amount: float) -> None:
        """Add pressure; the suspect falls silent when the temper reaches the top."""
        points = min(TEMPER_MAX, self._cooled(suspect_id) + amount)
        self._points[suspect_id] = points
        if points >= SILENT_AT:
            self._silent.add(suspect_id)

    def is_silent(self, suspect_id: str) -> bool:
        """Return True while the suspect refuses to talk."""
        self._cooled(suspect_id)
        return suspect_id in self._silent

    def read(self, suspect_id: str) -> Temper:
        """Current temper of a suspect."""
        points = self._cooled(suspect_id)
        silent = suspect_id in self._silent
        label = "Refuses to talk" if silent else next(n for top, n in LABELS if points < top)
        wait = int((points - TALKS_AGAIN_BELOW) * COOL_SECONDS) + 1 if silent else 0
        return Temper(level=points / TEMPER_MAX, label=label, silent=silent, seconds_left=wait)

    def _cooled(self, suspect_id: str) -> float:
        """Apply the cooling since the last update and return the points."""
        now = self._clock()
        elapsed = now - self._updated.get(suspect_id, now)
        points = max(0.0, self._points.get(suspect_id, 0.0) - elapsed / COOL_SECONDS)
        self._points[suspect_id] = points
        self._updated[suspect_id] = now
        if points < TALKS_AGAIN_BELOW:
            self._silent.discard(suspect_id)
        return points
