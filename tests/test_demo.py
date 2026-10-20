import importlib.util
import time
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1] / "demo" / "demo.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("d0", "kappa2", "gain", "crisis"),
    [(2.5, 20.0, 0.0, False), (3.5, 20.0, 0.0, True), (3.5, 20.0, 0.2, False), (1.0, 85.0, 0.0, True), (0.0, 100.0, 0.0, True)],
)
def test_demo_scenarios_are_fast(demo, d0: float, kappa2: float, gain: float, crisis: bool) -> None:
    start = time.perf_counter()
    result = demo.compute(d0, kappa2, gain)
    assert time.perf_counter() - start < 2.0
    assert (result.status == 1) == crisis
    assert demo.describe(result).startswith("debt crisis" if crisis else "economy converges")
