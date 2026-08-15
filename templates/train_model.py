import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Example dataset (replace with your own later)
data = {
    'square_feet': [1000, 1500, 2000, 2500, 3000],
    'occupants': [2, 3, 4, 5, 6],
    'appliances': [5, 10, 15, 20, 25],
    'temperature': [22, 23, 21, 20, 19],
    'energy_consumption': [200, 250, 300, 350, 400]
}
df = pd.DataFrame(data)

X = df[['square_feet', 'occupants', 'appliances', 'temperature']]
y = df['energy_consumption']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, 'energy_model.pkl')

print("✅ Model trained and saved as energy_model.pkl")
