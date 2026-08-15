# 🏢 Building Energy Consumption Predictor

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![HTML5/CSS3](https://img.shields.io/badge/Frontend-HTML5%20%2F%20CSS3-E34F26?style=for-the-badge&logo=html5&logoColor=white)

An end-to-end Machine Learning web application designed to forecast building energy consumption (in kWh) based on structural, occupancy, and environmental parameters. Built with Python, Flask, and Scikit-Learn, this tool provides instant predictions through an intuitive user interface to support smart energy management and efficiency optimization.

## 🚀 Key Features

* **Real-Time Predictions:** Instant calculation of energy consumption based on user inputs.
* **Interactive UI:** Clean, responsive web interface built for simple parameter entry.
* **Feature Processing:** Automated feature scaling and preprocessing pipeline using custom-trained standard scalers.
* **History Tracking:** Logs prediction history for performance comparison and historical auditing.
* **ML Analytics:**   Supervised regression model trained on key operational and climate metrics.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Web Framework:** Flask
* **Machine Learning & Data Processing:** Scikit-Learn, Pandas, NumPy
* **Model Serialization:** Pickle (`.pkl`)
* **Frontend:** HTML5, CSS3, JavaScript

---

## 📂 Project Structure

```text
Building-Energy-Consumption-Predictor/
│
├── templates/                 # Web interface HTML templates
│   ├── index.html             # Input parameter form UI
│   └── result.html            # Prediction result display UI
│
├── app.py                     # Main Flask web application server & routing
├── train_model.py             # Script to preprocess dataset & train ML model
├── energy_data.csv            # Primary dataset for training
├── test_data.csv              # Validation dataset
├── energy_model.pkl           # Serialized machine learning model
├── scaler.pkl                 # Serialized feature scaling pipeline
├── predictions_history.csv    # Dynamic log of calculated predictions
└── requirements.txt           # Python dependencies and packages
