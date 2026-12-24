"""A cache whose entries expire, for slow outside lists that change daily."""

import threading
import time
from collections.abc import Callable
from functools import update_wrapper
from typing import Any

SECONDS_PER_HOUR = 3600


class ExpiringCache[ResultT]:
    """Caches results per argument tuple and recomputes one after max_age_hours.

    max_age_hours is a function, so the age comes from settings at call time.
    The lock keeps threads that miss at the same moment from fetching twice.
    """

    def __init__(
        self,
        compute: Callable[..., ResultT],
        get_max_age_hours: Callable[[], float],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._compute = compute
        self._get_max_age_hours = get_max_age_hours
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[tuple[Any, ...], tuple[float, ResultT]] = {}
        update_wrapper(self, compute)

    def __call__(self, *args: Any) -> ResultT:
        max_age_seconds = self._get_max_age_hours() * SECONDS_PER_HOUR
        with self._lock:
            entry = self._entries.get(args)
            if entry is not None and self._clock() - entry[0] < max_age_seconds:
                return entry[1]
            result = self._compute(*args)
            self._entries[args] = (self._clock(), result)
            return result

    def clear(self) -> None:
        """Forget every entry, so the next call computes again."""
        with self._lock:
            self._entries.clear()


def cache_for_hours(
    get_max_age_hours: Callable[[], float],
) -> Callable[[Callable[..., Any]], ExpiringCache[Any]]:
    """Decorator form of ExpiringCache: @cache_for_hours(lambda: 24)."""

    def decorate(compute: Callable[..., Any]) -> ExpiringCache[Any]:
        return ExpiringCache(compute, get_max_age_hours)

    return decorate
