# Student Performance Prediction

A Machine Learning project that analyzes student data and provides three services: final grade prediction, academic performance classification, and student clustering.

## Live Application

[Open Student Performance Prediction App](https://student-performance-prediction-hefe6jvbktjn5pg6pk8z59.streamlit.app)

## Project Objectives

- Predict students' final grades using Regression.
- Classify students into Low, Medium, and High performance levels.
- Group similar students using Clustering.
- Explore patterns and factors related to academic performance.

## Dataset

- **Source:** UCI Student Performance Dataset.
- **Dataset used:** Mathematics (`student-mat.csv`).
- **Number of records:** 395.
- **Number of original features:** 33.

## Machine Learning Techniques

### 1. Regression
Models:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Best model: Random Forest Regressor.

### 2. Classification
Models:
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier
- Random Forest Classifier

Best model: Random Forest Classifier.

### 3. Clustering
Algorithm:
- K-Means

The clustering process uses selected student features to identify groups with similar academic characteristics.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
student-performance-prediction/
│
├── app.py
├── requirements.txt
│
└── models/
    ├── regression_model.pkl
    ├── classification_model.pkl
    ├── clustering_model.pkl
    ├── clustering_scaler.pkl
    ├── cluster_features.pkl
    └── feature_columns.pkl
```

## How to Run Locally

1. Clone the repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Results

The project compares multiple machine learning algorithms and selects the best-performing models based on evaluation metrics.

The Streamlit application provides an interactive interface for all three machine learning services.

## Author

Machine Learning Course Project
