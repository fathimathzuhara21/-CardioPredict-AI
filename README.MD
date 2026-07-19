# ❤️ CardioPredict AI – Heart Disease Risk Screening

A machine learning web application built with **Streamlit** that predicts the likelihood of heart disease based on common clinical parameters. The application uses a **K-Nearest Neighbors (KNN)** model trained with **scikit-learn** and provides instant risk predictions through an interactive user interface.

> ⚠️ **Disclaimer:** This project is intended for educational purposes only and should not be used as a substitute for professional medical advice or diagnosis.

---

## 🚀 Features

- Interactive Streamlit web interface
- Heart disease risk prediction using Machine Learning
- K-Nearest Neighbors (KNN) classification model
- Data preprocessing using MinMaxScaler
- Hyperparameter tuning with GridSearchCV
- Real-time predictions from user input
- Simple and user-friendly design

---

## 📂 Project Structure

```text
heart_disease_prediction/
│
├── app.py
├── train_model.py
├── notebooks/
│   └── heart_deployment_project.ipynb
├── data/
│   └── heart.csv
├── model_knn.save
├── scaler_knn.save
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

This project uses the **Heart Disease UCI Dataset**, which contains patient clinical information used to predict the presence of heart disease.

### Features

- Age
- Sex
- Chest Pain Type (cp)
- Resting Blood Pressure (trestbps)
- Cholesterol (chol)
- Fasting Blood Sugar (fbs)
- Resting ECG (restecg)
- Maximum Heart Rate (thalach)
- Exercise-Induced Angina (exang)
- ST Depression (oldpeak)
- Slope
- Number of Major Vessels (ca)
- Thalassemia (thal)

**Target**

- 0 → No Heart Disease
- 1 → Heart Disease

Place the dataset (`heart.csv`) inside the **data/** folder before training the model.

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## 🤖 Machine Learning Pipeline

1. Load dataset
2. Data preprocessing
3. Feature scaling using MinMaxScaler
4. Train-test split (70:30)
5. Hyperparameter tuning using GridSearchCV
6. Train the KNN classifier
7. Save the trained model and scaler
8. Deploy with Streamlit

---

## ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/yourusername/heart-disease-prediction.git

cd heart-disease-prediction
```

Create a virtual environment.

```bash
python -m venv venv
```

Activate the environment.

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install the required packages.

```bash
pip install -r requirements.txt
```

---

## 🏋️ Train the Model

```bash
python train_model.py
```

This generates:

- model_knn.save
- scaler_knn.save

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (usually):

```
http://localhost:8501
```

---

## 📈 Model Details

| Item | Description |
|------|-------------|
| Algorithm | K-Nearest Neighbors (KNN) |
| Library | Scikit-learn |
| Scaling | MinMaxScaler |
| Hyperparameter Tuning | GridSearchCV |
| Train-Test Split | 70 : 30 |

---

## 📁 Files

| File | Description |
|------|-------------|
| app.py | Streamlit application |
| train_model.py | Model training script |
| heart_deployment_project.ipynb | Data analysis and model development |
| model_knn.save | Trained KNN model |
| scaler_knn.save | Saved feature scaler |
| requirements.txt | Project dependencies |

---

## 📌 Future Improvements

- Improve model accuracy using advanced algorithms
- Add probability-based risk scoring
- Deploy on Streamlit Community Cloud
- Enhance UI with charts and visualizations
- Add model explainability using SHAP

---

## 👩‍💻 Author

**Fathimath Zuhara**

Aspiring Data Analyst | Python | SQL | Power BI | Tableau | Machine Learning

---

⭐ If you found this project useful, consider giving it a star!