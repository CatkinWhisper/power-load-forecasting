import numpy as np
import pytest

from src.eval.metrics import evaluate


def test_perfect_prediction_gives_zero_error():
    y = np.array([100.0, 200.0, 300.0])
    m = evaluate(y, y)
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["mape"] == 0.0


def test_known_values():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    m = evaluate(y_true, y_pred)
    assert m["mae"] == pytest.approx(15.0)
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["mape"] == pytest.approx((10.0 / 100 + 20.0 / 200) / 2 * 100)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate(np.array([1.0, 2.0]), np.array([1.0]))
