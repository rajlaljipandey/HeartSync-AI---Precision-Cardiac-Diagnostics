import joblib
import pandas as pd
import numpy as np

# 1. Load Advanced Model
model = joblib.load('src/ayushman_advanced.pkl')
print("🔥 Ayushman-Predict Advanced Engine Ready!\n")

def get_input():
    print("--- Enter Clinical Data ---")
    # Purane 13 parameters
    age = float(input("Age: "))
    sex = float(input("Sex (1:M, 0:F): "))
    cp = float(input("Chest Pain (0-3): "))
    trestbps = float(input("Resting BP: "))
    chol = float(input("Cholesterol: "))
    fbs = float(input("Fasting BS (>120? 1:Y, 0:N): "))
    restecg = float(input("Resting ECG (0-2): "))
    thalach = float(input("Max HR: "))
    exang = float(input("Exercise Angina (1:Y, 0:N): "))
    oldpeak = float(input("ST Depression: "))
    slope = float(input("Slope (0-2): "))
    ca = float(input("Major Vessels (0-3): "))
    thal = float(input("Thalassemia (1-3): "))

    # 2. FEATURE ENGINEERING (Yahi asli magic hai)
    age_bp_factor = (age * trestbps) / 100
    chol_hr_ratio = chol / thalach

    return np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, age_bp_factor, chol_hr_ratio]])

# Prediction
data = get_input()
prob = model.predict_proba(data)[0][1]

print(f"\n{'='*30}\nRISK SCORE: {prob*100:.2f}%\n{'='*30}")
if prob > 0.5:
    print("⚠️ STATUS: HIGH RISK DETECTED")
else:
    print("✅ STATUS: PATIENT IS HEALTHY")