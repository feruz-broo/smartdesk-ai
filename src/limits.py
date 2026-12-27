"""Usage limits of the app (Step 18): questions per minute, questions and money per day.

The numbers are in src/config.py. The counters are in memory: a restart of the app sets them
to zero. They are our own brake, not a bill: the real limit is the money on the DeepSeek account.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

from src import config

log = logging.getLogger(__name__)

SLOW_DOWN_TEXT = "Too many questions in a minute. Please wait a little and ask again."
DAY_LIMIT_TEXT = "The demo has reached its limit for today. Please come back tomorrow."


class UsageLimits:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.lock = threading.Lock()  # Streamlit runs every visitor in a separate thread
        self.recent: deque[tuple[float, str]] = deque()  # questions of the last minute
        self.day = -1
        self.questions = 0
        self.usd = 0.0
        self.warned = False

    def take(self, user_id: str) -> str | None:
        """Count one question. Returns why it is not allowed, or None if it is."""
        with self.lock:
            self._new_day()
            now = self.clock()
            while self.recent and self.recent[0][0] <= now - 60:
                self.recent.popleft()
            if self.questions >= config.QUESTIONS_PER_DAY or self.usd >= config.USD_PER_DAY:
                return DAY_LIMIT_TEXT
            mine = sum(1 for _, who in self.recent if who == user_id)
            if (
                mine >= config.QUESTIONS_PER_MINUTE
                or len(self.recent) >= config.QUESTIONS_PER_MINUTE_ALL
            ):
                return SLOW_DOWN_TEXT
            self.recent.append((now, user_id))
            self.questions += 1
            self._warn()
            return None

    def add_cost(self, usd: float) -> None:
        with self.lock:
            self._new_day()
            self.usd += usd
            self._warn()

    def used_share(self) -> float:
        """Used part of the daily limit, 0.0 to 1.0: questions or money, the larger one."""
        with self.lock:
            self._new_day()
            return self._share()

    def _share(self) -> float:
        parts = (self.questions / config.QUESTIONS_PER_DAY, self.usd / config.USD_PER_DAY)
        return min(1.0, max(parts))

    def _new_day(self) -> None:
        today = int(self.clock() // 86_400)
        if today != self.day:
            self.day, self.questions, self.usd, self.warned = today, 0, 0.0, False

    def _warn(self) -> None:
        """Once a day, into the log of the server."""
        if not self.warned and self._share() >= config.LIMIT_WARNING_SHARE:
            self.warned = True
            log.warning("daily limit: %d questions, $%.4f used", self.questions, self.usd)
