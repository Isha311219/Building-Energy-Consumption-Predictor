import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Load dataset
data = pd.read_csv('energy_data.csv')

# Features and target
X = data[['sqft', 'occupants', 'appliances', 'temperature']]
y = data['energy_consumption']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Random Forest Regression
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model, scaler, and test data
joblib.dump(model, 'energy_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Save test data for actual comparisons
test_data = pd.DataFrame(X_test, columns=['sqft','occupants','appliances','temperature'])
test_data['actual_energy'] = y_test.values
test_data.to_csv('test_data.csv', index=False)

# Model evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
