import numpy as np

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