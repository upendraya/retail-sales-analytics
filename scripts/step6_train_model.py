# step6_train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# -----------------------------
# 1. Setup output folder
# -----------------------------
model_folder = os.path.join('..', 'outputs', 'ml_model')
os.makedirs(model_folder, exist_ok=True)

# -----------------------------
# 2. Load feature-engineered dataset
# -----------------------------
df = pd.read_csv(os.path.join('..', 'data', 'master_with_features.csv'))
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df[df['Date'].notna()]

# -----------------------------
# 3. Feature Selection
# -----------------------------
# Example features: Store, Dept, Year, Month, Week, DayOfWeek
features = ['Store','Dept','Year','Month','Week','DayOfWeek']
target = 'Weekly_Sales'

X = df[features]
y = df[target]

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 5. Train Model
# -----------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
print(f"Model Evaluation:\nRMSE: {rmse:.2f}\nR2 Score: {r2:.2f}")

# -----------------------------
# 7. Save Trained Model
# -----------------------------
model_path = os.path.join(model_folder, 'rf_sales_model.pkl')
joblib.dump(model, model_path)
print(f"Trained model saved at: {model_path}")
