# step3_feature_engineering.py

import pandas as pd

# Load master dataset
df = pd.read_csv(r'D:\RetailSalesAnalysis\data\master_dataset.csv')

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

# Create new date-based features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Week'] = df['Date'].dt.isocalendar().week
df['DayOfWeek'] = df['Date'].dt.dayofweek  # Monday=0, Sunday=6

# Check for invalid dates
num_invalid_dates = df['Date'].isna().sum()
if num_invalid_dates > 0:
    print(f"Warning: {num_invalid_dates} rows have invalid dates (NaT)")

# Save processed dataset
df.to_csv(r'D:\RetailSalesAnalysis\data\master_with_features.csv', index=False)

print("Feature engineering complete! New columns added: Year, Month, Week, DayOfWeek")
print(df.head())
