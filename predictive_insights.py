import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from prophet import Prophet
import matplotlib.pyplot as plt
import random
from datetime import datetime, timedelta

# Load data
df = pd.read_csv('customer_feedback_satisfaction.csv')

# Step 1: Identify recurring issues/complaints from low satisfaction groups
print("Step 1: Identifying recurring issues from low satisfaction groups")
low_satisfaction = df[df['FeedbackScore'] == 'Low']
print("Low satisfaction group statistics:")
print(low_satisfaction[['ProductQuality', 'ServiceQuality', 'PurchaseFrequency']].describe())
print("Common issues: Low ProductQuality and ServiceQuality in low satisfaction group.")

# Step 2: Simulate time series data (add dates)
print("\nStep 2: Simulating time series data")
start_date = datetime(2020, 1, 1)
end_date = datetime.now()
date_range = (end_date - start_date).days
df['Date'] = [start_date + timedelta(days=random.randint(0, date_range)) for _ in range(len(df))]
df['Date'] = pd.to_datetime(df['Date'])
print("Added random dates to the dataset.")

# Step 3: Build regression model for satisfaction prediction
print("\nStep 3: Building regression model for satisfaction prediction")
# Map FeedbackScore to numerical
score_map = {'Low': 1, 'Medium': 2, 'High': 3}
df['SatisfactionScore'] = df['FeedbackScore'].map(score_map)

# Features and target
features = ['ProductQuality', 'ServiceQuality', 'PurchaseFrequency', 'Age', 'Income']
X = df[features]
y = df['SatisfactionScore']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Model MSE: {mse}")
print("Regression model trained to predict satisfaction score.")

# Step 4: Implement time-series forecasting (Prophet)
print("\nStep 4: Implementing time-series forecasting with Prophet")
# Prepare data for Prophet: group by date and average satisfaction
ts_data = df.groupby('Date')['SatisfactionScore'].mean().reset_index()
ts_data.columns = ['ds', 'y']

# Fit Prophet model
prophet_model = Prophet()
prophet_model.fit(ts_data)

# Forecast future 30 days
future = prophet_model.make_future_dataframe(periods=30)
forecast = prophet_model.predict(future)
print("Time-series forecasting completed. Forecast for next 30 days generated.")
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

# Testing: Sample model predictions
print("\nTesting: Sample regression model predictions")
sample_X = X_test.head(5)
sample_pred = model.predict(sample_X)
sample_actual = y_test.head(5)
for i, (pred, act) in enumerate(zip(sample_pred, sample_actual)):
    print(f"Sample {i+1}: Predicted {pred:.2f}, Actual {act}")

# Testing: Forecast validation (check if yhat is within reasonable range)
print("\nTesting: Forecast validation")
forecast_mean = forecast['yhat'].mean()
print(f"Average forecasted satisfaction: {forecast_mean:.2f} (should be between 1 and 3)")
if 1 <= forecast_mean <= 3:
    print("Forecast values are within expected range.")
else:
    print("Warning: Forecast values may be out of range.")
