import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model/titanic_model.pkl")

st.title("🚢 Titanic Survival Prediction App")

st.write("Upload passenger data or enter details manually to predict survival.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    predictions = model.predict(data)
    data["Survived_Prediction"] = predictions
    st.dataframe(data)
    st.download_button("Download predictions", data.to_csv(index=False), "predictions.csv")

else:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", 0, 100, 25)
    sibsp = st.number_input("Siblings/Spouses", 0, 10, 0)
    parch = st.number_input("Parents/Children", 0, 10, 0)
    fare = st.number_input("Fare", 0.0, 600.0, 32.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"])

    if st.button("Predict"):
        input_data = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Embarked": [embarked]
        })
        result = model.predict(input_data)[0]
        st.success("✅ Survived" if result == 1 else "❌ Did Not Survive")
