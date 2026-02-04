import joblib
import pandas as pd
import numpy as np

# 1. Trained Model load karna
try:
    model = joblib.load('src/ayushman_model.pkl')
    print("✅ Ayushman-Predict Engine Loaded Successfully!\n")
except:
    print("❌ Error: Model not found. Please train the model first.")
    exit()

def get_patient_input():
    print("--- Enter Patient Details for Risk Assessment ---")
    age = float(input("Age: "))
    sex = float(input("Sex (1: Male, 0: Female): "))
    cp = float(input("Chest Pain Type (0-3): "))
    trestbps = float(input("Resting BP: "))
    chol = float(input("Cholesterol: "))
    fbs = float(input("Fasting Blood Sugar (>120 mg/dl? 1:Yes, 0:No): "))
    restecg = float(input("Resting ECG results (0-2): "))
    thalach = float(input("Max Heart Rate achieved: "))
    exang = float(input("Exercise Induced Angina (1:Yes, 0:No): "))
    oldpeak = float(input("ST depression induced by exercise: "))
    slope = float(input("Slope of peak exercise ST segment (0-2): "))
    ca = float(input("Number of major vessels (0-3): "))
    thal = float(input("Thalassemia (1:Normal, 2:Fixed, 3:Reversible): "))
    
    return np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])

# 2. Prediction karna
patient_data = get_patient_input()
prediction = model.predict(patient_data)
probability = model.predict_proba(patient_data)[0][1]

print("\n" + "="*40)
print("🔍 DIAGNOSIS RESULT")
print("="*40)

if prediction[0] == 1:
    print(f"⚠️ RESULT: HIGH RISK DETECTED")
    print(f"📈 Confidence: {probability*100:.2f}%")
    print("📍 Advice: Please consult a specialist immediately.")
else:
    print(f"✅ RESULT: LOW RISK / HEALTHY")
    print(f"📈 Confidence: {(1-probability)*100:.2f}%")
    print("📍 Advice: Maintain a healthy lifestyle and regular checkups.")

print("="*40)