import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).parents[1] / "module_qudo"
sys.path.insert(0, str(MODULE_DIR))

from qudo_module import tn_qudo_solver
from tensor_qudo_module import tn_qudo_solver_tensor


def test_qudo_solver_handles_a_small_deterministic_problem() -> None:
    weights = {(0, 0): 0.0, (0, 1): 1.0, (1, 1): 0.0}
    linear_terms = np.array([-1.0, -1.0])
    dimensions = np.array([2, 2])

    solution = tn_qudo_solver(weights, linear_terms, dimensions, tau=10)

    assert solution == [1, 0]


def test_tensor_qudo_solver_handles_a_small_deterministic_problem() -> None:
    weights = {
        (i, j, xi, xj): 0.0 if (xi, xj) == (1, 0) else 1.0
        for i in range(2)
        for j in range(i, min(i + 2, 2))
        for xi in range(2)
        for xj in range(2)
    }

    solution = tn_qudo_solver_tensor(
        weights,
        n_variables=2,
        dimensions=2,
        tau=10,
    )

    assert solution == [1, 0]


def test_streamlit_demo_loads_without_exceptions() -> None:
    app = AppTest.from_file(str(MODULE_DIR / "app.py")).run(timeout=30)

    assert not app.exception
