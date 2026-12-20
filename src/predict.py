import joblib
import numpy as np

model = joblib.load("models/model.pkl")

def predict(input_data):
    input_data = np.array(input_data)

    prediction = model.predict(input_data)
    return prediction