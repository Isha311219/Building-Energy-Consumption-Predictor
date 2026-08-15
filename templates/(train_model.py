# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt

# ----- Step 1: Create a sample dataset -----
# For demo, we'll generate synthetic data
np.random.seed(42)
data = {
    "SquareFootage": np.random.randint(500, 5000, 200),
    "Occupants": np.random.randint(1, 10, 200),
    "Appliances": np.random.randint(1, 20, 200),
    "Temperature": np.random.randint(15, 35, 200)
}
df = pd.DataFrame(data)
df["EnergyConsumption"] = (
    df["SquareFootage"] * 0.5 +
    df["Occupants"] * 50 +
    df["Appliances"] * 30 +
    df["Temperature"] * 20 +
    np.random.normal(0, 200, 200)  # noise
)

# ----- Step 2: Train-test split -----
X = df.drop("EnergyConsumption", axis=1)
y = df["EnergyConsumption"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----- Step 3: Model Training -----
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----- Step 4: Evaluation -----
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print("MSE:", mse)
print("R² Score:", r2)

# ----- Step 5: Save Model -----
joblib.dump(model, "energy_model.pkl")

# ----- Step 6: Graphical Comparison -----
plt.scatter(y_test, y_pred, alpha=0.7, color="blue")
plt.xlabel("Actual Energy Consumption")
plt.ylabel("Predicted Energy Consumption")
plt.title("Predicted vs Actual Energy Consumption")
plt.savefig("static/prediction_plot.png")
plt.show()
