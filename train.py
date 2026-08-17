import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

np.random.seed(42)
n = 500

df = pd.DataFrame({
    "previous_demand": np.random.randint(20, 300, n),
    "price": np.round(np.random.uniform(10, 500, n), 2),
    "month": np.random.randint(1, 13, n),
    "promotion": np.random.randint(0, 2, n),
})

noise = np.random.normal(0, 12, n)
df["demand"] = (
    0.72 * df["previous_demand"]
    - 0.035 * df["price"]
    + 5 * df["promotion"]
    + 2 * df["month"]
    + noise
).clip(lower=0).round().astype(int)

df.to_csv("medicine_demand.csv", index=False)

X = df.drop(columns="demand")
y = df["demand"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=150, random_state=42
    ),
}

best_name = None
best_model = None
best_rmse = float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    print(f"\n{name}")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.3f}")

    if rmse < best_rmse:
        best_rmse = rmse
        best_name = name
        best_model = model

joblib.dump(best_model, "medicine_demand_model.joblib")
print(f"\nSelected model: {best_name}")
