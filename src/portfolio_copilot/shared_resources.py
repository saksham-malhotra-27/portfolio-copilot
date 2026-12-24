"""One shared resource per process, such as a pool, safe when threads first ask for it together."""

import threading
from collections.abc import Callable
from functools import update_wrapper


class SharedResource[ResourceT]:
    """Creates the resource on the first call and returns the same one after that.

    functools.cache can run the factory once per thread when threads race on the
    first call, leaving extra pools nobody closes. The lock makes them take turns.
    """

    def __init__(self, create: Callable[[], ResourceT]) -> None:
        self._create = create
        self._lock = threading.Lock()
        self._resource: ResourceT | None = None
        update_wrapper(self, create)

    def __call__(self) -> ResourceT:
        with self._lock:
            if self._resource is None:
                self._resource = self._create()
            return self._resource

    @property
    def is_created(self) -> bool:
        """True once the resource exists, so shutdown can skip ones never opened."""
        return self._resource is not None

    def forget(self) -> None:
        """Drop the resource so the next call creates a new one. Does not close it."""
        with self._lock:
            self._resource = None
