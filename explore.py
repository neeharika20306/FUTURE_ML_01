import pandas as pd

df = pd.read_csv("train.csv")

df['date'] = pd.to_datetime(df['date'])

daily_sales = df.groupby('date')['sales'].sum().reset_index()
daily_sales['year'] = daily_sales['date'].dt.year
daily_sales['month'] = daily_sales['date'].dt.month
daily_sales['day'] = daily_sales['date'].dt.day
daily_sales['dayofweek'] = daily_sales['date'].dt.dayofweek

print(daily_sales.head())

print("\nShape:")
print(daily_sales.shape)

import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

plt.plot(daily_sales['date'], daily_sales['sales'])

plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.show()

train = daily_sales[:-30]
test = daily_sales[-30:]

print("Training records:", len(train))
print("Testing records:", len(test))

train = train.copy()
test = test.copy()

train['day_num'] = range(len(train))
test['day_num'] = range(len(train), len(train) + len(test))

from sklearn.linear_model import LinearRegression
features = ['year', 'month', 'day', 'dayofweek']

X_train = train[features]
y_train = train['sales']

X_test = test[features]
y_test = test['sales']

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE:", mae)
print("RMSE:", rmse)

import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

plt.plot(test['date'], y_test, label='Actual Sales')
plt.plot(test['date'], predictions, label='Predicted Sales')

plt.title("Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()