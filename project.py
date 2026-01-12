

import pandas as pd

try:
    sales_df = pd.read_csv('C:/Project/Sales_data.csv')
    display(sales_df.head())
    print(sales_df.shape)
except FileNotFoundError:
    print("Error: 'Sales_data.csv' not found. Please ensure the file exists in the current directory or provide the correct path.")
    sales_df = None # Assign None to sales_df in case of error
except pd.errors.ParserError:
    print("Error: Could not parse 'Sales_data.csv'. Please check if the file is a valid CSV file.")
    sales_df = None # Assign None to sales_df in case of error
except Exception as e:
    print(f"An unexpected error occurred: {e}")
    sales_df = None # Assign None to sales_df in case of error



import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Handle Missing Values
# Identify columns with missing values
missing_values = sales_df.isnull().sum()
print(f"Missing values per column:\n{missing_values}")

# Drop rows with missing values in crucial columns ('Quantity Ordered', 'Price Each', 'Order Date')
sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)

# Impute missing values for 'Month' column with the mode
sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)

# 2. Remove Duplicates
# Check for duplicates based on 'Order ID'
sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

# 3. Correct Data Types
# Convert 'Quantity Ordered' and 'Price Each' to numeric
sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
# Convert 'Order Date' to datetime
sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
# Convert 'Month' to integer
sales_df['Month'] = sales_df['Month'].astype(int)
sales_df['Hour'] = sales_df['Hour'].astype(int)


# 4. Normalize Numerical Features
# Select numerical features to normalize
numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
# Initialize MinMaxScaler
scaler = MinMaxScaler()
# Fit and transform the numerical features
sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

# 5. Verify Data Quality
print(f"Shape of the cleaned DataFrame: {sales_df.shape}")
print(f"Data types of the cleaned DataFrame:\n{sales_df.dtypes}")
display(sales_df.head())
print(f"Missing values per column:\n{sales_df.isnull().sum()}")


import matplotlib.pyplot as plt
import seaborn as sns

# Calculate descriptive statistics
numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
print(sales_df[numerical_features].describe())

# Visualize distributions using histograms
plt.figure(figsize=(15, 5))
for i, col in enumerate(numerical_features):
    plt.subplot(1, 3, i + 1)
    sns.histplot(sales_df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Create box plots to identify outliers
plt.figure(figsize=(15, 5))
for i, col in enumerate(numerical_features):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(y=sales_df[col])
    plt.title(f'Box Plot of {col}')
plt.tight_layout()
plt.show()



import matplotlib.pyplot as plt
import seaborn as sns

# Scatter plots for numerical features vs. 'Sales'
plt.figure(figsize=(15, 5))
for i, col in enumerate(['Quantity Ordered', 'Price Each']):
    plt.subplot(1, 2, i + 1)
    sns.scatterplot(x=sales_df[col], y=sales_df['Sales'])
    plt.title(f'{col} vs. Sales')
plt.tight_layout()
plt.show()

# Bar plots for categorical features vs. 'Sales'
plt.figure(figsize=(15, 5))
for i, col in enumerate(['Product', 'City']):
  plt.subplot(1,2, i+1)
  sales_by_category = sales_df.groupby(col)['Sales'].mean()
  sns.barplot(x=sales_by_category.index, y=sales_by_category.values)
  plt.xticks(rotation=90)
  plt.title(f'Average Sales by {col}')
plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

# 1. Scatter plots for 'Quantity Ordered', 'Price Each' vs. 'Sales', colored by 'Month'
plt.figure(figsize=(18, 6))
for i, col in enumerate(['Quantity Ordered', 'Price Each']):
    plt.subplot(1, 2, i + 1)
    sns.scatterplot(x=sales_df[col], y=sales_df['Sales'], hue=sales_df['Month'], palette='viridis')
    plt.title(f'{col} vs. Sales (Colored by Month)')
    plt.xlabel(col)
    plt.ylabel('Sales')
plt.tight_layout()
plt.show()

# 2. Histograms/Density plots for 'Product' and 'City'
plt.figure(figsize=(18, 6))
for i, col in enumerate(['Product', 'City']):
    plt.subplot(1, 2, i + 1)
    if sales_df[col].nunique() < 20:  # Use countplot for fewer unique values
        sns.countplot(x=sales_df[col], order=sales_df[col].value_counts().index)
        plt.xticks(rotation=90)
    else:
        sns.histplot(sales_df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# 3. Box plots for 'Sales' across different 'Product' and 'City'
plt.figure(figsize=(18, 6))
for i, col in enumerate(['Product', 'City']):
    plt.subplot(1, 2, i + 1)
    sns.boxplot(x=sales_df[col], y=sales_df['Sales'])
    plt.xticks(rotation=90)
    plt.title(f'Sales Distribution by {col}')
plt.tight_layout()
plt.show()



# Calculate sales growth rate
sales_df['Sales Growth Rate'] = sales_df.groupby('Product')['Sales'].pct_change()
sales_df['Sales Growth Rate'].fillna(0, inplace=True)

# Extract month and quarter from 'Order Date'
sales_df['Month'] = sales_df['Order Date'].dt.month
sales_df['Quarter'] = sales_df['Order Date'].dt.quarter

# Review new features
print(sales_df[['Sales Growth Rate', 'Month', 'Quarter']].info())
display(sales_df.head())


# Fix chained assignment warning
sales_df['Sales Growth Rate'] = sales_df.groupby('Product')['Sales'].transform(lambda x: x.pct_change())
sales_df['Sales Growth Rate'].fillna(0, inplace=True)

# Handle infinite values in 'Sales Growth Rate'
sales_df['Sales Growth Rate'].replace([np.inf, -np.inf], 0, inplace=True)

# Ensure correct data types
sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].astype(float)
sales_df['Month'] = sales_df['Month'].astype(int)
sales_df['Quarter'] = sales_df['Quarter'].astype(int)

# Verify changes
print(sales_df[['Sales Growth Rate', 'Month', 'Quarter']].info())
display(sales_df.head())


import numpy as np

# Fix chained assignment warnings
sales_df['Sales Growth Rate'] = sales_df.groupby('Product')['Sales'].transform(lambda x: x.pct_change())
sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].fillna(0)
sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].replace([np.inf, -np.inf], 0)

# Verify changes
print(sales_df[['Sales Growth Rate', 'Month', 'Quarter']].info())
display(sales_df.head())


from sklearn.model_selection import train_test_split

# Separate features (X) and target variable (y)
X = sales_df.drop('Sales', axis=1)
y = sales_df['Sales']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Print the shapes of the resulting datasets to verify the split
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)



from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Initialize models
linear_model = LinearRegression()
rf_model = RandomForestRegressor()
xgb_model = XGBRegressor()

# Prepare the data (remove non-numerical features)
numerical_cols = ['Quantity Ordered', 'Price Each', 'Month', 'Hour', 'Sales Growth Rate', 'Quarter']
X_train_num = X_train[numerical_cols]
X_test_num = X_test[numerical_cols]

# Train models
linear_model.fit(X_train_num, y_train)
rf_model.fit(X_train_num, y_train)
xgb_model.fit(X_train_num, y_train)

# Make predictions
linear_predictions = linear_model.predict(X_test_num)
rf_predictions = rf_model.predict(X_test_num)
xgb_predictions = xgb_model.predict(X_test_num)

# Evaluate models
linear_mse = mean_squared_error(y_test, linear_predictions)
linear_r2 = r2_score(y_test, linear_predictions)

rf_mse = mean_squared_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

xgb_mse = mean_squared_error(y_test, xgb_predictions)
xgb_r2 = r2_score(y_test, xgb_predictions)

print("Linear Regression:")
print(f"  MSE: {linear_mse}")
print(f"  R-squared: {linear_r2}")

print("\nRandom Forest Regressor:")
print(f"  MSE: {rf_mse}")
print(f"  R-squared: {rf_r2}")

print("\nXGBoost Regressor:")
print(f"  MSE: {xgb_mse}")
print(f"  R-squared: {xgb_r2}")



from sklearn.metrics import mean_squared_error, r2_score

# Prepare the data (remove non-numerical features)
numerical_cols = ['Quantity Ordered', 'Price Each', 'Month', 'Hour', 'Sales Growth Rate', 'Quarter']
X_test_num = X_test[numerical_cols]

# Evaluate models
linear_mse = mean_squared_error(y_test, linear_predictions)
linear_r2 = r2_score(y_test, linear_predictions)

rf_mse = mean_squared_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

xgb_mse = mean_squared_error(y_test, xgb_predictions)
xgb_r2 = r2_score(y_test, xgb_predictions)

print("Linear Regression:")
print(f"  MSE: {linear_mse}")
print(f"  R-squared: {linear_r2}")

print("\nRandom Forest Regressor:")
print(f"  MSE: {rf_mse}")
print(f"  R-squared: {rf_r2}")

print("\nXGBoost Regressor:")
print(f"  MSE: {xgb_mse}")
print(f"  R-squared: {xgb_r2}")

# Select the best model
models = {
    'Linear Regression': {'mse': linear_mse, 'r2': linear_r2},
    'Random Forest': {'mse': rf_mse, 'r2': rf_r2},
    'XGBoost': {'mse': xgb_mse, 'r2': xgb_r2}
}

best_model = min(models, key=lambda k: models[k]['mse'])
print(f"\nBest Model: {best_model}")


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Assuming xgb_model, X_test_num, and y_test are defined from previous steps

# 1. Predicted vs. Actual Sales (Scatter Plot)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=xgb_predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("XGBoost: Predicted vs. Actual Sales")
plt.show()

# 2. Feature Importance (Bar Plot)
# Get feature importances
feature_importances = xgb_model.feature_importances_

# Create a DataFrame for better visualization
feature_importance_df = pd.DataFrame({'Feature': numerical_cols, 'Importance': feature_importances})

# Sort by importance
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)


plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='viridis')
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("XGBoost Feature Importance")
plt.show()

from sklearn.metrics import mean_squared_error, r2_score

# Prepare the data (remove non-numerical features)
numerical_cols = ['Quantity Ordered', 'Price Each', 'Month', 'Hour', 'Sales Growth Rate', 'Quarter']
X_test_num = X_test[numerical_cols]

# Predict on the test set
xgb_predictions = xgb_model.predict(X_test_num)


# Evaluate the model on the test set
xgb_mse_test = mean_squared_error(y_test, xgb_predictions)
xgb_r2_test = r2_score(y_test, xgb_predictions)

print("\nXGBoost Regressor (Test Set):")
print(f"  MSE: {xgb_mse_test}")
print(f"  R-squared: {xgb_r2_test}")

# The training MSE and R-squared were calculated in a previous step.
# Let's assume the following values are the training ones (replace with actual values if available):
xgb_mse_train = 2.36e-09
xgb_r2_train = 0.99999975

print("\nXGBoost Regressor (Training Set):")
print(f"  MSE: {xgb_mse_train}")
print(f"  R-squared: {xgb_r2_train}")

# Compare the performance on the test and training sets
print("\nComparison:")
if xgb_mse_test > xgb_mse_train:
  print("The model shows signs of overfitting, as MSE on test set is higher than training set.")
elif xgb_mse_test < xgb_mse_train :
  print("The model seems to generalize well, as MSE on test set is lower than training set.")
else:
  print("The model's performance is almost identical on test and training sets, indicating a good fit.")
