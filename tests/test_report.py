from app_ab_testing.analyze import Result
from app_ab_testing.report import decide


def result(low: float, high: float) -> Result:
    return Result(0.2, 0.2, (low + high) / 2, 0.001, low, high, 0.5)


SAFE = result(-0.002, 0.003)


def test_srm_beats_everything():
    assert decide(False, result(0.01, 0.02), SAFE).startswith("INVALID")


def test_guardrail_can_block_a_win():
    assert decide(True, result(0.01, 0.02), result(0.001, 0.006)).startswith("HOLD")


def test_ship_small_and_inconclusive():
    assert decide(True, result(0.002, 0.02), SAFE).startswith("SHIP")
    assert decide(True, result(-0.004, 0.005), SAFE).startswith("DON'T SHIP")
    assert decide(True, result(-0.004, 0.02), SAFE).startswith("INCONCLUSIVE")
