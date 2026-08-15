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


## 📸 Screenshots
<img width="862" height="802" alt="Screenshot 2025-08-22 223659" src="https://github.com/user-attachments/assets/a03741a8-5524-4865-8d25-9d6059606ee2" />

<img width="383" height="437" alt="WhatsApp Image 2026-08-15 at 3 42 31 PM" src="https://github.com/user-attachments/assets/0b0c4238-021f-4a9b-8ea5-1501990f1d8a" />


⚙️ How to Run Locally
Prerequisites
Make sure you have Python 3.9+ installed on your system.

1. Clone the Repository
Bash
git clone [https://github.com/Isha311219/Building-Energy-Consumption-Predictor.git](https://github.com/Isha311219/Building-Energy-Consumption-Predictor.git)
cd Building-Energy-Consumption-Predictor
2. Set Up a Virtual Environment
Windows (PowerShell):

PowerShell
python -m venv .venv
.venv\Scripts\Activate
macOS/Linux:

Bash
python3 -m venv .venv
source .venv/bin/activate
3. Install Dependencies
Bash
pip install -r requirements.txt
4. (Optional) Retrain the Model
If you want to train the model from scratch on fresh data:

Bash
python train_model.py
5. Start the Application
Bash
python app.py


📡 Sample API Endpoints & Routes
Route       Method     Description
/           GET        Renders the main user input form
/predict    POST       Accepts form input values, processes features, and returns energy prediction
