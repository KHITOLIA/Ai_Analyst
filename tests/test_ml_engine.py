import pandas as pd
import pytest

from modules.ml_engine import MLEngine


@pytest.fixture
def sample_frame():
    return pd.DataFrame({
        "age": [21, 25, 29, 31, 35, 39, 42, 46, 50, 54,
                23, 27, 33, 37, 41, 45, 49, 53, 57, 60,
                24, 28, 32, 36, 40, 44, 48, 52, 56, 59],
        "income": [25, 30, 34, 38, 42, 48, 51, 55, 61, 68,
                   27, 32, 36, 40, 45, 49, 54, 59, 64, 70,
                   28, 33, 37, 41, 46, 50, 56, 60, 65, 72],
        "city": ["A", "B", "A", "C", "B"] * 6,
        "bought": ["no", "no", "no", "yes", "yes"] * 6,
        "spend": [100, 120, 140, 180, 210, 230, 250, 280, 300, 330,
                  110, 130, 150, 190, 220, 240, 260, 290, 310, 340,
                  115, 135, 155, 195, 225, 245, 265, 295, 315, 345],
    })


def test_classification_returns_metrics(sample_frame):
    result = MLEngine.train(
        sample_frame, "bought", ["age", "income", "city"],
        task="classification", model_name="random_forest",
    )
    assert "accuracy" in result["metrics"]
    assert result["test_rows"] > 0
    assert result["sample_predictions"]


def test_regression_returns_metrics(sample_frame):
    result = MLEngine.train(
        sample_frame, "spend", ["age", "income", "city"],
        task="regression", model_name="linear",
    )
    assert "mae" in result["metrics"]
    assert "rmse" in result["metrics"]


def test_target_cannot_be_feature(sample_frame):
    with pytest.raises(ValueError, match="cannot also be a feature"):
        MLEngine.train(sample_frame, "spend", ["age", "spend"], task="regression")


def test_unknown_column_is_rejected(sample_frame):
    with pytest.raises(ValueError, match="Unknown feature"):
        MLEngine.train(sample_frame, "spend", ["unknown"], task="regression")
