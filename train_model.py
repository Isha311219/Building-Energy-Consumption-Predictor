import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import joblib

#  Step 1: Create dummy dataset (instead of reading CSV)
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

#  Step 2: Preprocess categorical columns
df = pd.get_dummies(df, columns=['BuildingType', 'DayType'], drop_first=True)

X = df.drop('EnergyConsumption', axis=1)
y = df['EnergyConsumption']

#  Step 3: Scale numerical data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#  Step 4: Train model
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

#  Step 5: Save model and scaler
joblib.dump(model, 'energy_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print(" Model and Scaler saved (energy_model.pkl, scaler.pkl)")
