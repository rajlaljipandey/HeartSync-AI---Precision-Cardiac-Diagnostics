import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Ensure src and logs folders exist
if not os.path.exists('src'): os.makedirs('src')
if not os.path.exists('logs'): os.makedirs('logs')

# 1. Load Clean Data
df = pd.read_csv('data/ayushman_clean.csv')

# 2. Features (X) aur Target (y) split karna
X = df.drop('target', axis=1)
y = df['target']

# 3. Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🧠 Training Ayushman-Predict Model (XGBoost)...")

# 4. Initialize Model (Using CPU for stability, but XGBoost is GPU-ready)
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    use_label_encoder=False,
    eval_metric='logloss'
)

# Training
model.fit(X_train, y_train)

# 5. Evaluation
y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred)

# Save Report to Logs for your 50+ page documentation
with open('logs/model_performance.txt', 'w') as f:
    f.write("--- XGBoost Model Performance ---\n")
    f.write(report)

# 6. Save the trained model
joblib.dump(model, 'src/ayushman_model.pkl')

print("✅ Model Trained and Saved to 'src/ayushman_model.pkl'")
print("\n--- Model Performance Preview ---")
print(report)