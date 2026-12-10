
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

model_path = os.path.join(os.path.dirname(__file__), 'models') + '/'

regression_model = joblib.load(model_path + 'regression_model.pkl')
classification_model = joblib.load(model_path + 'classification_model.pkl')
clustering_model = joblib.load(model_path + 'clustering_model.pkl')
clustering_scaler = joblib.load(model_path + 'clustering_scaler.pkl')

feature_columns = joblib.load(model_path + 'feature_columns.pkl')
cluster_features = joblib.load(model_path + 'cluster_features.pkl')

st.title("Student Performance Prediction")

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Choose a service",
    ["Grade Prediction", "Performance Classification", "Student Clustering"]
)

st.title(page)

if page in ["Grade Prediction", "Performance Classification", "Student Clustering"]:

    st.subheader("Predict Final Student Grade")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 15, 22, 17)
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
        traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
        studytime = st.selectbox("Study Time", [1, 2, 3, 4])
        failures = st.selectbox("Past Failures", [0, 1, 2, 3])

    with col2:
        absences = st.number_input("Absences", 0, 100, 0)
        G1 = st.number_input("First Period Grade", 0, 20, 10)
        G2 = st.number_input("Second Period Grade", 0, 20, 10)


    col1, col2 = st.columns(2)

    with col1:
        famrel = st.selectbox("Family Relationship", [1, 2, 3, 4, 5])
        freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5])
        goout = st.selectbox("Going Out", [1, 2, 3, 4, 5])

    with col2:
        Dalc = st.selectbox("Workday Alcohol Consumption", [1, 2, 3, 4, 5])
        Walc = st.selectbox("Weekend Alcohol Consumption", [1, 2, 3, 4, 5])
        health = st.selectbox("Health Status", [1, 2, 3, 4, 5])

    col1, col2 = st.columns(2)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parents' Status", ["T", "A"])
        Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"])

    with col2:
        Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("Reason for Choosing School", ["home", "reputation", "course", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])

    col1, col2 = st.columns(2)

    with col1:
        schoolsup = st.selectbox("Extra Educational Support", ["yes", "no"])
        famsup = st.selectbox("Family Educational Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
        activities = st.selectbox("Extra Activities", ["yes", "no"])

    with col2:
        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("In a Relationship", ["yes", "no"])

    if st.button("Run Prediction"):

        input_row = {col: 0 for col in feature_columns}

        numeric_values = {
            'age': age,
            'Medu': Medu,
            'Fedu': Fedu,
            'traveltime': traveltime,
            'studytime': studytime,
            'failures': failures,
            'famrel': famrel,
            'freetime': freetime,
            'goout': goout,
            'Dalc': Dalc,
            'Walc': Walc,
            'health': health,
            'absences': absences,
            'G1': G1,
            'G2': G2
        }

        input_row.update(numeric_values)

        categorical_values = {
            'school': school,
            'sex': sex,
            'address': address,
            'famsize': famsize,
            'Pstatus': Pstatus,
            'Mjob': Mjob,
            'Fjob': Fjob,
            'reason': reason,
            'guardian': guardian
        }

        dummy_mapping = {
            'school': {'MS': 'school_MS'},
            'sex': {'M': 'sex_M'},
            'address': {'U': 'address_U'},
            'famsize': {'LE3': 'famsize_LE3'},
            'Pstatus': {'T': 'Pstatus_T'},
            'Mjob': {
                'health': 'Mjob_health',
                'other': 'Mjob_other',
                'services': 'Mjob_services',
                'teacher': 'Mjob_teacher'
            },
            'Fjob': {
                'health': 'Fjob_health',
                'other': 'Fjob_other',
                'services': 'Fjob_services',
                'teacher': 'Fjob_teacher'
            },
            'reason': {
                'home': 'reason_home',
                'other': 'reason_other',
                'reputation': 'reason_reputation'
            },
            'guardian': {
                'mother': 'guardian_mother',
                'other': 'guardian_other'
            }
        }

        for category, value in categorical_values.items():
            if value in dummy_mapping.get(category, {}):
                input_row[dummy_mapping[category][value]] = 1

        yes_values = {
            'schoolsup': schoolsup,
            'famsup': famsup,
            'paid': paid,
            'activities': activities,
            'nursery': nursery,
            'higher': higher,
            'internet': internet,
            'romantic': romantic
        }

        for key, value in yes_values.items():
            if value == 'yes':
                input_row[key + '_yes'] = 1

        input_df = pd.DataFrame([input_row])
        input_df = input_df[feature_columns]

        if page == "Grade Prediction":
            prediction = regression_model.predict(input_df)
            st.success(f"Predicted Final Grade: {prediction[0]:.2f} / 20")

        elif page == "Performance Classification":
            prediction = classification_model.predict(input_df)
            st.success(f"Predicted Performance: {prediction[0]}")

        elif page == "Student Clustering":
            cluster_input = input_df[cluster_features]
            cluster_scaled = clustering_scaler.transform(cluster_input)
            cluster = clustering_model.predict(cluster_scaled)
            st.success(f"Student belongs to Cluster: {cluster[0]}")
