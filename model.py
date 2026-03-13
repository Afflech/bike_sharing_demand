import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_log_error
import numpy as np

df = pd.read_csv('train.csv')
df['datetime'] = pd.to_datetime(df['datetime'])

df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month
df['day'] = df['datetime'].dt.day
df['hour'] = df['datetime'].dt.hour
df['dayofweek'] = df['datetime'].dt.day_of_week

df = df.drop(columns = 'datetime')

Q1 = df['count'].quantile(0.25)
Q3 = df['count'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR


df['count'] = df['count'].clip(upper=upper_bound)

features = [
    'season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 'humidity', 'windspeed',
    'hour', 'month', 'year', 'dayofweek'
]

X = df[features]
y = df['count']

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

y_train_log = np.log1p(y_train)

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=6,
    random_state=42
)

xgb_model.fit(X_train,y_train_log)

y_pred_log = xgb_model.predict(X_test)
y_pred = np.expm1(y_pred_log)
y_pred = np.maximum(y_pred, 0)

rmsle = np.sqrt(mean_squared_log_error(y_test, y_pred))
print(rmsle)



df_test = pd.read_csv('test.csv')

submission_datetime = df_test['datetime'].copy()

df_test['datetime'] = pd.to_datetime(df_test['datetime'])
df_test['year'] = df_test['datetime'].dt.year
df_test['month'] = df_test['datetime'].dt.month
df_test['day'] = df_test['datetime'].dt.day
df_test['hour'] = df_test['datetime'].dt.hour
df_test['dayofweek'] = df_test['datetime'].dt.dayofweek

features = [
    'season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 'humidity', 'windspeed',
    'hour', 'month', 'year', 'dayofweek'
]
X_test_submit = df_test[features]

test_pred_log = xgb_model.predict(X_test_submit)

test_pred = np.expm1(test_pred_log)

test_pred = np.maximum(test_pred, 0)

submission = pd.DataFrame({
    'datetime': submission_datetime,
    'count': test_pred
})

submission.to_csv('submission.csv', index=False)

xgb_model.save_model('bike_demand_xgboost.json')