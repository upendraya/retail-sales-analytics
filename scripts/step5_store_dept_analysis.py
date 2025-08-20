# step5_store_dept_analysis.py
# Organized Store & Department Sales Analysis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------
# Base output folder for all Phase 5 plots
# -----------------------------
base_output_folder = os.path.join('..', 'outputs', 'phase5_store_dept_analysis')
os.makedirs(base_output_folder, exist_ok=True)

# Load dataset
df = pd.read_csv(os.path.join('..', 'data', 'master_with_features.csv'))
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df[df['Date'].notna()]

# -----------------------------
# Top 10 Stores by Total Sales
# -----------------------------
top_stores = df.groupby('Store')['Weekly_Sales'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=top_stores.index, y=top_stores.values)
plt.title('Top 10 Stores by Total Sales')
plt.xlabel('Store')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(base_output_folder, 'top_10_stores.png'))
plt.close()

# -----------------------------
# Bottom 10 Stores by Total Sales
# -----------------------------
bottom_stores = df.groupby('Store')['Weekly_Sales'].sum().sort_values().head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=bottom_stores.index, y=bottom_stores.values)
plt.title('Bottom 10 Stores by Total Sales')
plt.xlabel('Store')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(base_output_folder, 'bottom_10_stores.png'))
plt.close()

# -----------------------------
# Top 10 Departments by Total Sales
# -----------------------------
top_depts = df.groupby('Dept')['Weekly_Sales'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=top_depts.index, y=top_depts.values)
plt.title('Top 10 Departments by Total Sales')
plt.xlabel('Department')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(base_output_folder, 'top_10_departments.png'))
plt.close()

# -----------------------------
# Department Sales Trend over Time
# -----------------------------
dept_sales_over_time = df.groupby(['Date','Dept'])['Weekly_Sales'].sum().unstack()
plt.figure(figsize=(14,8))
dept_sales_over_time.plot(ax=plt.gca())
plt.title('Department Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend(title='Dept', bbox_to_anchor=(1.05,1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(base_output_folder, 'department_sales_over_time.png'))
plt.close()

# -----------------------------
# Monthly Sales per Store (heatmap)
# -----------------------------
monthly_store_sales = df.pivot_table(values='Weekly_Sales', index='Store', columns='Month', aggfunc='sum')
plt.figure(figsize=(12,8))
sns.heatmap(monthly_store_sales, cmap='YlGnBu', annot=False)
plt.title('Monthly Sales per Store')
plt.xlabel('Month')
plt.ylabel('Store')
plt.tight_layout()
plt.savefig(os.path.join(base_output_folder, 'monthly_sales_per_store.png'))
plt.close()

print(f"Store & Department Analysis complete! Plots saved in '{base_output_folder}'")
