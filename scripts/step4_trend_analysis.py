# step4_trend_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------
# Paths
data_path = r'D:\RetailSalesAnalysis\data\master_with_features.csv'
output_folder = r'D:\RetailSalesAnalysis\outputs'

# Create outputs folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# -----------------------------
# Load dataset
df = pd.read_csv(data_path)

# Remove rows with invalid dates
df = df[df['Date'].notna()]

# Convert Date to datetime (safety)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

# -----------------------------
# Monthly sales trend
monthly_sales = df.groupby('Month')['Weekly_Sales'].sum()
plt.figure(figsize=(10,5))
sns.barplot(x=monthly_sales.index, y=monthly_sales.values, palette='viridis')
plt.title('Total Sales by Month')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.savefig(os.path.join(output_folder, 'monthly_sales.png'))
plt.show()

# Weekly sales trend
weekly_sales = df.groupby('Week')['Weekly_Sales'].sum()
plt.figure(figsize=(12,5))
weekly_sales.plot()
plt.title('Total Sales by Week of Year')
plt.xlabel('Week')
plt.ylabel('Sales')
plt.savefig(os.path.join(output_folder, 'weekly_sales.png'))
plt.show()

# Day of Week trend
dow_sales = df.groupby('DayOfWeek')['Weekly_Sales'].sum()
plt.figure(figsize=(8,4))
sns.barplot(x=dow_sales.index, y=dow_sales.values, palette='magma')
plt.title('Total Sales by Day of Week (0=Mon,6=Sun)')
plt.xlabel('Day of Week')
plt.ylabel('Sales')
plt.savefig(os.path.join(output_folder, 'dow_sales.png'))
plt.show()

# -----------------------------
# Yearly sales trend
yearly_sales = df.groupby('Year')['Weekly_Sales'].sum()
plt.figure(figsize=(10,5))
yearly_sales.plot(marker='o')
plt.title('Total Sales by Year')
plt.xlabel('Year')
plt.ylabel('Sales')
plt.savefig(os.path.join(output_folder, 'yearly_sales.png'))
plt.show()

# -----------------------------
# Holiday vs Non-Holiday
if 'IsHoliday' in df.columns:
    holiday_sales = df[df['IsHoliday'] == True]['Weekly_Sales'].sum()
    non_holiday_sales = df[df['IsHoliday'] == False]['Weekly_Sales'].sum()

    plt.figure(figsize=(6,4))
    sns.barplot(x=['Holiday', 'Non-Holiday'], y=[holiday_sales, non_holiday_sales], palette='coolwarm')
    plt.title('Total Sales: Holiday vs Non-Holiday')
    plt.ylabel('Sales')
    plt.savefig(os.path.join(output_folder, 'holiday_sales.png'))
    plt.show()

print("All trend plots created and saved in 'outputs' folder!")
