from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
from datetime import datetime

app = Flask(__name__)

# Load Model and Scaler
model = joblib.load('energy_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load test data
test_data = pd.read_csv('test_data.csv')

# Step 1: Rename dataset columns to match our input variable names
test_data = test_data.rename(columns={
    'BuildingType': 'building_type',
    'SquareFootage': 'sqft',
    'Occupants': 'occupants',
    'Appliances': 'appliances',
    'Temperature': 'temperature',
    'DayOfWeek': 'day_type'
}, errors='ignore')

# Ensure actual energy column exists (if your CSV does not have it)
if 'actual_energy' not in test_data.columns:
    test_data['actual_energy'] = None

# Create Prediction History File
history_file = "predictions_history.csv"
if not os.path.exists(history_file):
    pd.DataFrame(columns=['timestamp','building_type','day_type','sqft','occupants','appliances','temperature','predicted','actual']).to_csv(history_file, index=False)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Step 2: Collect inputs from form
        building_type = request.form['building_type']
        day_type = request.form['day_type']
        sqft = float(request.form['sqft'])
        occupants = float(request.form['occupants'])
        appliances = float(request.form['appliances'])
        temperature = float(request.form['temperature'])

        # Create DataFrame for model input
        input_df = pd.DataFrame([{
            'building_type': building_type,
            'day_type': day_type,
            'sqft': sqft,
            'occupants': occupants,
            'appliances': appliances,
            'temperature': temperature
        }])

        # Convert categorical → numeric encoding
        input_df = pd.get_dummies(input_df)

        # Step 3: Align input columns with model's expected features
        input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

        # Scale input & Predict
        input_scaled = scaler.transform(input_df)
        predicted_energy = model.predict(input_scaled)[0]

        # Match closest record from test data for actual comparison
        test_features = pd.get_dummies(test_data[['building_type','day_type','sqft','occupants','appliances','temperature']])
        test_features = test_features.reindex(columns=model.feature_names_in_, fill_value=0)

        distances = np.linalg.norm(test_features.values - input_df.values, axis=1)
        closest_index = distances.argmin()
        actual_energy = test_data.iloc[closest_index]['actual_energy']

        # Save prediction history
        new_entry = pd.DataFrame([[datetime.now(), building_type, day_type, sqft, occupants, appliances, temperature, predicted_energy, actual_energy]],
                                 columns=['timestamp','building_type','day_type','sqft','occupants','appliances','temperature','predicted','actual'])
        history = pd.read_csv(history_file)
        history = pd.concat([history, new_entry], ignore_index=True)
        history.to_csv(history_file, index=False)

        # --- Graph 1: Predicted vs Actual ---
        plt.figure(figsize=(5,4))
        plt.bar(['Predicted', 'Actual'], [predicted_energy, actual_energy], width=0.4)
        plt.ylabel('Energy Consumption (kWh)')
        plt.title('Predicted vs Actual Energy')
        bar_path = os.path.join('static', 'energy_bar.png')
        plt.savefig(bar_path)
        plt.close()

        # --- Graph 2: Prediction History ---
        plt.figure(figsize=(6,4))
        plt.plot(history.index, history['predicted'], marker='o', label='Predicted')
        plt.plot(history.index, history['actual'], marker='x', label='Actual')
        plt.xlabel("Prediction #")
        plt.ylabel("Energy Consumption (kWh)")
        plt.title("Prediction Trend Over Time")
        plt.legend()
        line_path = os.path.join('static', 'energy_history.png')
        plt.savefig(line_path)
        plt.close()

        return render_template('result.html',
                               prediction=round(predicted_energy, 2),
                               actual=round(actual_energy, 2) if actual_energy is not None else "N/A",
                               bar_url=bar_path,
                               line_url=line_path)

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == '__main__':
    app.run(debug=True)
