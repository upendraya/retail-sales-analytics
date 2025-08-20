# step6b_train_gbr_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# -----------------------------
# 1. Setup output folder
# -----------------------------
model_folder = os.path.join('..', 'outputs', 'ml_model')
os.makedirs(model_folder, exist_ok=True)

# -----------------------------
# 2. Load dataset
# -----------------------------
df = pd.read_csv(os.path.join('..', 'data', 'master_with_features.csv'))
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df[df['Date'].notna()]

# -----------------------------
# 3. Feature Selection
# -----------------------------
features = ['Store','Dept','Year','Month','Week','DayOfWeek']
target = 'Weekly_Sales'

X = df[features]
y = df[target]

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 5. Train Gradient Boosting Model
# -----------------------------
gbr_model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
gbr_model.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
y_pred = gbr_model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
print(f"Gradient Boosting Model Evaluation:\nRMSE: {rmse:.2f}\nR2 Score: {r2:.2f}")

# -----------------------------
# 7. Save Trained Model
# -----------------------------
model_path = os.path.join(model_folder, 'gbr_sales_model.pkl')
joblib.dump(gbr_model, model_path)
print(f"Gradient Boosting model saved at: {model_path}")
