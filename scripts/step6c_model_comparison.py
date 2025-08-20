# step6c_model_comparison.py
import joblib

# Load models
rf_model = joblib.load('../outputs/ml_model/rf_sales_model.pkl')
gbr_model = joblib.load('../outputs/ml_model/gbr_sales_model.pkl')

# RMSE & R² from your previous runs (or you can recompute)
comparison = [
    {'Model': 'Random Forest', 'RMSE': 5144.81, 'R2': 0.95},
    {'Model': 'Gradient Boosting', 'RMSE': 7999.30, 'R2': 0.87}
]

# Print nicely
print("Model Comparison:")
for c in comparison:
    print(f"{c['Model']:20} | RMSE: {c['RMSE']:10.2f} | R2: {c['R2']:.2f}")




# step6c_model_comparison.py
import matplotlib.pyplot as plt
import os

# -----------------------------
# 1. Setup output folder
# -----------------------------
comparison_folder = os.path.join('..', 'outputs', 'ml_model', 'comparison')
os.makedirs(comparison_folder, exist_ok=True)

# -----------------------------
# 2. Model metrics
# -----------------------------
models = ['Random Forest', 'Gradient Boosting']
rmse = [5144.81, 7999.30]
r2 = [0.95, 0.87]

# -----------------------------
# 3. RMSE Comparison Plot
# -----------------------------
plt.figure(figsize=(8,4))
plt.bar(models, rmse, color='skyblue')
plt.title('RMSE Comparison')
plt.ylabel('RMSE')
plt.tight_layout()
plt.savefig(os.path.join(comparison_folder, 'rmse_comparison.png'))
plt.close()

# -----------------------------
# 4. R2 Score Comparison Plot
# -----------------------------
plt.figure(figsize=(8,4))
plt.bar(models, r2, color='lightgreen')
plt.title('R2 Score Comparison')
plt.ylabel('R2')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig(os.path.join(comparison_folder, 'r2_comparison.png'))
plt.close()

# -----------------------------
# 5. Print Table in Console
# -----------------------------
print("Model Comparison:")
for i, model in enumerate(models):
    print(f"{model:20} | RMSE: {rmse[i]:10.2f} | R2: {r2[i]:.2f}")

print(f"\nComparison plots saved in folder: {comparison_folder}")
