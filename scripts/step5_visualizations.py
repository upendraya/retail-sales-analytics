# step5_visualizations.py
# Visualizations for Retail Sales Analysis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure outputs folder exists
output_folder = os.path.join('..', 'outputs')
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Load feature-engineered dataset
df = pd.read_csv(os.path.join('..', 'data', 'master_with_features.csv'))

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Remove rows with invalid dates
df = df[df['Date'].notna()]

# -----------------------------
# Total Sales Over Time
# -----------------------------
sales_over_time = df.groupby('Date')['Weekly_Sales'].sum()
plt.figure(figsize=(12,6))
sales_over_time.plot()
plt.title('Total Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'total_sales_over_time.png'))
plt.close()

# -----------------------------
# Monthly Sales Trend
# -----------------------------
monthly_sales = df.groupby('Month')['Weekly_Sales'].sum()
plt.figure(figsize=(8,5))
sns.barplot(x=monthly_sales.index, y=monthly_sales.values)
plt.title('Monthly Sales Trend')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'monthly_sales.png'))
plt.close()

# -----------------------------
# Weekly Sales Trend
# -----------------------------
weekly_sales = df.groupby('Week')['Weekly_Sales'].sum()
plt.figure(figsize=(10,5))
sns.lineplot(x=weekly_sales.index, y=weekly_sales.values)
plt.title('Weekly Sales Trend')
plt.xlabel('Week')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'weekly_sales.png'))
plt.close()

# -----------------------------
# Day of Week Sales
# -----------------------------
dow_sales = df.groupby('DayOfWeek')['Weekly_Sales'].sum()
plt.figure(figsize=(8,5))
sns.barplot(x=dow_sales.index, y=dow_sales.values)
plt.title('Day of Week Sales')
plt.xlabel('Day of Week (0=Monday)')
plt.ylabel('Sales')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'dow_sales.png'))
plt.close()

# -----------------------------
# Holiday vs Non-Holiday Sales
# -----------------------------
if 'IsHoliday' in df.columns:
    holiday_sales = df[df['IsHoliday'] == True]['Weekly_Sales'].sum()
    non_holiday_sales = df[df['IsHoliday'] == False]['Weekly_Sales'].sum()

    plt.figure(figsize=(6,4))
    sns.barplot(x=['Holiday','Non-Holiday'], y=[holiday_sales, non_holiday_sales])
    plt.title('Holiday vs Non-Holiday Sales')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'holiday_sales.png'))
    plt.close()

# -----------------------------
# Store Type Analysis
# -----------------------------
if 'Type' in df.columns:
    sales_by_type = df.groupby('Type')['Weekly_Sales'].sum()
    plt.figure(figsize=(6,4))
    sns.barplot(x=sales_by_type.index, y=sales_by_type.values)
    plt.title('Sales by Store Type')
    plt.xlabel('Store Type')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'sales_by_store_type.png'))
    plt.close()

# -----------------------------
# Correlation Heatmap
# -----------------------------
plt.figure(figsize=(10,7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'correlation_heatmap.png'))
plt.close()

print(f"All visualizations saved in '{output_folder}' folder.")
