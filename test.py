import joblib
import numpy as np

model = joblib.load("models/yield_model.joblib")
crop_encoder = joblib.load("models/yield_crop_encoder.joblib")
soil_encoder = joblib.load("models/yield_soil_encoder.joblib")

crop = crop_encoder.transform(["Wheat"])[0]
soil = soil_encoder.transform(["Loamy"])[0]

X = np.array([[
    crop, soil, 25, 800, 65, 6.5, 60, 35, 35
]])

prediction = model.predict(X)[0]

print("Predicted Wheat Yield:", prediction)