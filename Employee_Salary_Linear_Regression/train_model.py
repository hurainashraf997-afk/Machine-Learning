import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_FILE = "Employee_Salaries.csv"
MODEL_FILE = "salary_model.joblib"

df = pd.read_csv(DATA_FILE)
df = df[["YearsExperience", "Salary"]].dropna()
df["YearsExperience"] = pd.to_numeric(df["YearsExperience"], errors="coerce")
df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
df = df.dropna()

X = df[["YearsExperience"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

joblib.dump(model, MODEL_FILE)

print("Model training completed!")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"R2 Score: {r2:.3f}")
print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"Model saved as: {MODEL_FILE}")
