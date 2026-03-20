# 🏠 House Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-success)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project focuses on predicting **house prices** using Machine Learning techniques.  
The goal is to build a robust regression model using real-world housing data and apply proper **data preprocessing, feature engineering, and model evaluation techniques**.

---

## 🎯 Problem Statement

To predict the **median house value** based on various features like:
- Income level
- Location (ocean proximity)
- Housing characteristics

---

## 📊 Dataset

- Dataset used: `housing.csv`
- Source: California Housing Dataset
- Features include:
  - Median Income
  - Housing Median Age
  - Total Rooms
  - Population
  - Ocean Proximity (Categorical)

---

## ⚙️ Tech Stack

- Python 🐍
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn

---

## 🔧 Workflow

1. Data Loading & Understanding  
2. Data Preprocessing  
   - Handling missing values (Median Imputation)
   - Feature scaling (StandardScaler)
   - Encoding categorical data (OneHotEncoder)  
3. Stratified Sampling using income category  
4. Pipeline Creation using:
   - `Pipeline`
   - `ColumnTransformer`  
5. Model Training:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor  
6. Model Evaluation using:
   - RMSE
   - Cross Validation  

---

## 🧠 Models Used

| Model                  | Description |
|----------------------|------------|
| Linear Regression     | Baseline model |
| Decision Tree         | Captures non-linear patterns |
| Random Forest         | Ensemble model for better accuracy |

---

## 📈 Evaluation Metric

- Root Mean Squared Error (RMSE)
- Cross-validation (cv=10)

---

## 📌 Key Learnings

- Importance of **data preprocessing pipelines**
- Handling categorical and numerical features separately
- Avoiding data leakage using proper train-test split
- Understanding model bias vs variance
- Importance of ensemble methods like Random Forest

---

## 📂 Project Structure
```
 Project_gurgoan/
 │
 ├── .DS_Store
 ├── .gitattributes
 ├── .gitignore
 ├── housing.csv
 ├── input copy.csv
 ├── input.csv
 ├── main 2.py
 ├── main.py
 ├── main_old.py
 ├── output.csv
```

---

## 🚀 Future Improvements

- Hyperparameter tuning (GridSearchCV)
- Feature engineering for better accuracy
- Deploy model using Flask / FastAPI
- Build interactive UI

---

## 🤝 Connect with Me

If you liked this project or have suggestions, feel free to connect!

🔗 LinkedIn: *https://www.linkedin.com/in/om-thombare-9a13462b2/*

---

## ⭐ Show Your Support

If you found this helpful, give it a ⭐ on GitHub!
