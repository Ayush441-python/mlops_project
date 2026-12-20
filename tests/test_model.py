import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from src.predict import predict


def test_prediction_output():

    # Arrange
    input_data = np.random.rand(2, 10)
    # Act
    result = predict(input_data)
    # Assert
    assert len(result) == 2


def test_prediction_not_nan():

    input_data = np.random.rand(2, 10)
    result = predict(input_data)
    assert not np.isnan(result).any()


def test_prediction_is_numeric():

    input_data = np.random.rand(2, 10)
    result = predict(input_data)
    assert np.issubdtype(result.dtype, np.number)


def test_prediction_shape():

    input_data = np.random.rand(5, 10)
    result = predict(input_data)
    assert result.shape == (5,)



def test_model_training():

    data = load_diabetes()

    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)

    assert predictions.shape == y_test.shape