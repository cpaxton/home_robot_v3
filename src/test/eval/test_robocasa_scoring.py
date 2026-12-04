import pytest

from emet.eval.robocasa_scoring import native_success_after_settle


@pytest.mark.parametrize(
    ("timestamps", "fail_at", "expected"),
    [
        ([0, 0.5, 1.0], None, True),
        ([0, 0.5, 1.0], 0.5, False),
        ([0, 0.5], None, False),
        ([0, 0], None, False),
    ],
)
def test_native_success_requires_continuous_settling(timestamps, fail_at, expected):
    samples = iter(timestamps)
    now = next(samples)

    def advance():
        nonlocal now
        timestamp = next(samples, None)
        if timestamp is None:
            return False
        now = timestamp
        return True

    assert native_success_after_settle(lambda: now != fail_at, lambda: now, advance) is expected
