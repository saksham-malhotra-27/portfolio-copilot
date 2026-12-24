"""Unit tests for the expiring cache, with a fake clock instead of real time."""

from portfolio_copilot.expiring_cache import SECONDS_PER_HOUR, ExpiringCache


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_results_are_reused_until_they_expire_then_recomputed():
    clock = FakeClock()
    calls = []

    def fetch(name: str) -> str:
        calls.append(name)
        return f"{name}-v{len(calls)}"

    cached = ExpiringCache(fetch, lambda: 24, clock)

    assert cached("nifty") == "nifty-v1"
    clock.now = 23 * SECONDS_PER_HOUR
    assert cached("nifty") == "nifty-v1"
    clock.now = 25 * SECONDS_PER_HOUR
    assert cached("nifty") == "nifty-v2"
    assert calls == ["nifty", "nifty"]


def test_each_argument_has_its_own_entry():
    calls = []
    cached = ExpiringCache(lambda name: calls.append(name) or name, lambda: 24)

    cached("nifty 50")
    cached("nifty bank")
    cached("nifty 50")

    assert calls == ["nifty 50", "nifty bank"]


def test_errors_are_not_cached():
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("down")
        return "ok"

    cached = ExpiringCache(flaky, lambda: 24)

    try:
        cached()
    except ValueError:
        pass
    assert cached() == "ok"
