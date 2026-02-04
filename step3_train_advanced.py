import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Data Load Karna
df = pd.read_csv('data/ayushman_clean.csv')

# 2. FEATURE ENGINEERING (Naye "Formula" Parameters)
# Inse model ko patient ki halat behtar samajh aati hai
df['age_bp_factor'] = (df['age'] * df['trestbps']) / 100
df['chol_hr_ratio'] = df['chol'] / df['thalach']

# 3. Features aur Target alag karna
X = df.drop('target', axis=1)
y = df['target']

# 80% training aur 20% testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🚀 Training Advanced Ayushman Model...")

# 4. Advanced XGBoost Setup
# Humne estimators badha diye hain taaki model zyada seekhe
model = XGBClassifier(
    n_estimators=300, 
    learning_rate=0.05, 
    max_depth=6,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# 5. Accuracy Check
y_pred = model.predict(X_test)
print(f"\n✨ Advanced Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print(classification_report(y_test, y_pred))

# 6. Save the new model (Naye naam se save karenge)
joblib.dump(model, 'src/ayushman_advanced.pkl')
print("\n✅ Model saved as: src/ayushman_advanced.pkl")