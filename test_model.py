"""Quick test of model loading and prediction."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path('.').resolve()
models_dir = ROOT / 'models'

# Load artifacts
model = joblib.load(models_dir / 'churn_model.sav')
scaler = joblib.load(models_dir / 'scaler.sav')
feature_columns = joblib.load(models_dir / 'feature_columns.pkl')
numeric_features = joblib.load(models_dir / 'numeric_features.pkl')

print("✓ Model and artifacts loaded successfully")
print(f"  Feature count: {len(feature_columns)}")
print(f"  Numeric features: {numeric_features}")

# Test with sample input
input_dict = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 12,
    'PhoneService': 'Yes',
    'InternetService': 'DSL',
    'Contract': 'Month-to-month',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 70.0,
    'TotalCharges': '840.0'
}

# Create DataFrame and encode
df = pd.DataFrame([input_dict])
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce')

for col in numeric_features:
    if col not in df.columns:
        print(f"ERROR: {col} not in df")
    
df_encoded = pd.get_dummies(df)
df_aligned = pd.concat([df_encoded], ignore_index=True).reindex(columns=feature_columns, fill_value=0)

print(f"✓ Preprocessing successful: shape {df_aligned.shape}")

# Scale
X_num = df_aligned[numeric_features]
X_scaled_num = scaler.transform(X_num)
df_aligned.loc[:, numeric_features] = X_scaled_num

print(f"✓ Scaling successful")

# Predict
proba = model.predict_proba(df_aligned)[0]
pred = model.predict(df_aligned)[0]

print(f"✓ Prediction successful")
print(f"  Prediction: {pred} (0=Stay, 1=Churn)")
print(f"  Probability: [{proba[0]:.3f}, {proba[1]:.3f}]")
print(f"  Churn probability: {proba[1]*100:.2f}%")
