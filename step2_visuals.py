import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure docs folder exists
if not os.path.exists('docs'): os.makedirs('docs')

# Load the clean data we just created
df = pd.read_csv('data/ayushman_clean.csv')

print("📊 Generating Visuals for Report...")

# 1. Target Distribution (Kitne log sick hain vs healthy)
plt.figure(figsize=(8, 6))
sns.countplot(x='target', data=df, palette='viridis')
plt.title('Distribution of Health Risk (0: Healthy, 1: At Risk)')
plt.savefig('docs/target_distribution.png')

# 2. Correlation Heatmap (Report ka sabse imp graph)
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.savefig('docs/correlation_matrix.png')

# 3. Age vs Risk (Kis age mein khatra zyada hai?)
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='age', hue='target', kde=True, multiple="stack")
plt.title('Age vs Health Risk Analysis')
plt.savefig('docs/age_risk_analysis.png')

print("✅ All graphs saved in 'docs/' folder!")