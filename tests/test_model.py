import pandas as pd
import pytest

from train_model import load_data, prepare_data, build_model


@pytest.fixture(scope="module")
def trained_model():
    df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(df)

    model = build_model()
    model.fit(X_train, y_train)

    return model


def test_dataset_dimensions():
    df = load_data()

    assert df.shape == (10000, 14)


def test_missing_values():
    df = load_data()

    assert df.isnull().sum().sum() == 0


def test_train_test_split():
    df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(df)

    assert len(X_train) == 8000
    assert len(X_test) == 2000


def test_normal_prediction(trained_model):
    data = pd.DataFrame([[
        "L", 300, 310, 1500, 40, 100
    ]], columns=[
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ])

    prediction = trained_model.predict(data)[0]

    assert prediction == 0


def test_failure_prediction(trained_model):
    data = pd.DataFrame([[
        "L", 303, 310, 1400, 65, 240
    ]], columns=[
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ])

    prediction = trained_model.predict(data)[0]

    assert prediction == 1


def test_probability_range(trained_model):
    df = load_data()

    _, X_test, _, _ = prepare_data(df)

    probabilities = trained_model.predict_proba(X_test)

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
