import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import joblib

# Dummy dataset
data = {
    'BuildingType': ['Residential', 'Commercial', 'Industrial', 'Residential', 'Commercial'],
    'SquareFootage': [1200, 5000, 10000, 800, 7000],
    'Occupants': [4, 50, 200, 3, 70],
    'Appliances': [10, 200, 500, 8, 250],
    'Temperature': [25, 22, 20, 30, 18],
    'DayType': ['Weekday', 'Weekend', 'Weekday', 'Weekend', 'Weekday'],
    'EnergyConsumption': [400, 3000, 12000, 350, 5000]
}

df = pd.DataFrame(data)

# Convert categorical to numerical
df = pd.get_dummies(df, drop_first=True)

X = df.drop('EnergyConsumption', axis=1)
y = df['EnergyConsumption']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Save both model and scaler
joblib.dump(model, 'energy_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("✅ Model and scaler saved as energy_model.pkl and scaler.pkl")
