"""Tests unitaires : un cas normal et un cas limite par fonction."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import model_pipeline as mp


@pytest.fixture
def csv_path(tmp_path):
    """Cree un petit CSV factice au meme format que Churn_Modelling.csv."""
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Nom"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": ["France"] * n,
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.random(n) * 10000,
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.random(n) * 50000,
            "Exited": [0, 1] * (n // 2),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def prepared(csv_path, tmp_path):
    return mp.prepare_data(csv_path, str(tmp_path / "scaler.joblib"))


def test_prepare_data_normal(prepared):
    x_train, x_test, y_train, y_test = prepared
    assert len(x_train) == 48 and len(x_test) == 12
    assert x_train.shape[1] == 9  # 9 caracteristiques


def test_prepare_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.prepare_data(str(tmp_path / "absent.csv"))


def test_prepare_data_drops_missing_values(csv_path, tmp_path):
    df = pd.read_csv(csv_path)
    df.loc[0, "CreditScore"] = None
    df.to_csv(csv_path, index=False)
    x_train, x_test, _, _ = mp.prepare_data(csv_path, str(tmp_path / "s.joblib"))
    assert len(x_train) + len(x_test) == 59


def test_train_model_normal(prepared):
    x_train, _, y_train, _ = prepared
    model = mp.train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)
    assert len(model.estimators_) == 100


def test_train_model_size_mismatch(prepared):
    x_train, _, y_train, _ = prepared
    with pytest.raises(ValueError):
        mp.train_model(x_train, y_train[:5])


def test_evaluate_model_normal(prepared):
    x_train, x_test, y_train, y_test = prepared
    model = mp.train_model(x_train, y_train)
    assert 0.0 <= mp.evaluate_model(model, x_test, y_test) <= 1.0


def test_evaluate_model_perfect_score(prepared):
    x_train, _, y_train, _ = prepared
    model = mp.train_model(x_train, y_train)
    assert mp.evaluate_model(model, x_train, y_train) == 1.0


def test_save_and_load_model(prepared, tmp_path):
    x_train, x_test, y_train, _ = prepared
    model = mp.train_model(x_train, y_train)
    path = str(tmp_path / "m.joblib")
    mp.save_model(model, path)
    loaded = mp.load_model(path)
    assert (loaded.predict(x_test) == model.predict(x_test)).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_model(str(tmp_path / "absent.joblib"))


def test_predict_normal(prepared, tmp_path):
    x_train, x_test, y_train, _ = prepared
    path = str(tmp_path / "m.joblib")
    mp.save_model(mp.train_model(x_train, y_train), path)
    predictions = mp.predict(x_test, path)
    assert len(predictions) == len(x_test)
    assert set(predictions) <= {0, 1}


def test_predict_missing_model(prepared, tmp_path):
    _, x_test, _, _ = prepared
    with pytest.raises(FileNotFoundError):
        mp.predict(x_test, str(tmp_path / "absent.joblib"))
