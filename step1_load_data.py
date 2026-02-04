import pandas as pd
import os

# Data folder check karna
if not os.path.exists('data'): 
    os.makedirs('data')

# Heart Disease Dataset URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

print("⏳ Downloading Ayushman-Predict Dataset...")
try:
    # '?' ko NaN treat karenge
    df = pd.read_csv(url, names=columns, na_values="?")
    
    # Missing values ko median se bharna
    df.fillna(df.median(), inplace=True)
    
    # Target ko binary banana (0: No Risk, 1: Risk)
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    
    # Clean data save karna
    df.to_csv('data/ayushman_clean.csv', index=False)
    
    print("✅ Success: Data saved in 'data/ayushman_clean.csv'")
    print(f"📊 Total Records: {len(df)}")
except Exception as e:
    print(f"❌ Error: {e}")