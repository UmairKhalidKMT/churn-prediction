import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import load_model, predict_churn_proba 

MODEL_PATH = ROOT_DIR / "models" / "churn_model.joblib"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Run src/train.py first to generate churn_model.joblib",
)


@pytest.fixture(scope="module")
def loaded():
    model, threshold = load_model(MODEL_PATH)
    return model, threshold


def _sample_customer() -> dict:
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.5,
        "TotalCharges": 377.5,
    }


def test_model_loads(loaded):
    model, threshold = loaded
    assert model is not None
    assert hasattr(model, "predict_proba")
    assert 0.0 < threshold < 1.0


def test_prediction_probability_between_zero_and_one(loaded):
    model, threshold = loaded
    result = predict_churn_proba(_sample_customer(), model=model, threshold=threshold)
    prob = result["churn_probability"]
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_missing_column_raises_error(loaded):
    model, threshold = loaded
    incomplete_customer = _sample_customer()
    del incomplete_customer["Contract"]
    with pytest.raises((ValueError, KeyError)):
        predict_churn_proba(incomplete_customer, model=model, threshold=threshold)


def test_prediction_uses_the_saved_threshold(loaded):
    _, saved_threshold = loaded
    result = predict_churn_proba(_sample_customer())
    assert result["threshold"] == saved_threshold
    assert result["churn_prediction"] == int(result["churn_probability"] >= saved_threshold)


def test_explicit_model_without_threshold_raises(loaded):
    model, _ = loaded
    with pytest.raises(ValueError, match="threshold"):
        predict_churn_proba(_sample_customer(), model=model)