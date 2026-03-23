import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# Paths
ROOT = Path(__file__).parent.parent.resolve()
data_path = ROOT / 'dataset' / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
models_dir = ROOT / 'models'
models_dir.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(data_path)

# Preprocessing
df = df[df['TotalCharges'] != ' ']
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce')
df = df.dropna()

# Target and features
y = df['Churn'].map({'No': 0, 'Yes': 1})
X = df.drop(['customerID', 'Churn'], axis=1)

# Identify numeric features
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

# One-hot encoding
X_encoded = pd.get_dummies(X)
feature_columns = X_encoded.columns.tolist()

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

# Train models
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'RandomForest': RandomForestClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"Trained {name}")

# Save best model (RandomForest as example)
best_model = models['RandomForest']
joblib.dump(best_model, models_dir / 'churn_model.sav')
joblib.dump(scaler, models_dir / 'scaler.sav')
joblib.dump(feature_columns, models_dir / 'feature_columns.pkl')
joblib.dump(numeric_features, models_dir / 'numeric_features.pkl')
print(f"Saved model and artifacts to {models_dir}")
